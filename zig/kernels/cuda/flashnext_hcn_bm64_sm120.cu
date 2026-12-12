// WP4-P4: Blackwell sm_120a BM=64 HC read-out prompt tiles (flashnext_hcn.cuh's exact bit-for-bit chain).
//
// Improvements over flashnext_hcn.cu (fn_hcn_down4 / fn_hcn_up3):
//   1. fn_hcn_down_bm64_q4: BM=64, BN=128 (8 warps = 256 threads, 2 n8-tiles/warp, 2 SMEM stages = 18432 B),
//      streams B fragments per k16 step -> <= 128 regs, 0 spills -> 2-3 CTAs/SM (vs 206 regs / 1 CTA/SM baseline)
//      and fills all 170 SMs on Qwen4-35B (N=260 -> 3 col tiles -> 192 CTAs at 4096 rows vs 128 baseline).
//   2. fn_hcn_up_bm64_q4: BM=64, BN=32 (8 warps = 256 threads, K=256), streams B fragments per k16 step,
//      loads H directly via coalesced __ldg after GEMM, computes rinv on the fly, and reduces XSM via warp shuffle
//      in exact serial column order -> 32768 B SMEM (3 CTAs/SM = 768 threads/SM vs 2 CTAs/SM baseline), ~74 regs,
//      0 spills, and 25% fewer CTAs / weight reads than MT=3 (BM=48).
// Gated on TF_FLASHNEXT_HC_PREFILL_FAST=1 (default OFF); flashnext_hcn stays the default path.

#include "flashnext_hcn.cuh"

namespace hcn_bm64 {
using namespace qmm_frag;
using tf_glue::bf;
using tf_glue::rbf;

constexpr int BM = 64;
constexpr int DN_THREADS = 256;  // 8 warps, 2 n8-tiles each = 128 columns a CTA
constexpr int DN_N8 = 16;        // n8-tiles a CTA covers (128 columns)
constexpr int DN_STAGES = 2;     // two 64x64 bf16 stages (16384 B) + rinv_s (2048 B) = 18432 B
constexpr int DN_STAGE_BYTES = BM * 128;
constexpr int DN_SMEM = DN_STAGES * DN_STAGE_BYTES + BM * hcn::DN_SS * 4;
static_assert(DN_SMEM == 18432, "fn_hcn_down_bm64_q4 dynamic SMEM matches cuda_tile_kernels");

constexpr int UP_K = 256;        // Qwen4-35B-A3B low-rank width (KG = 4 groups of 64)
constexpr int UP_KG = UP_K / 64;
constexpr int UP_SMEM = BM * UP_K * 2;  // 32768 B (reused for 4 x 64 x 32 f32 mix terms = 32768 B)
static_assert(UP_SMEM == 32768, "fn_hcn_up_bm64_q4 dynamic SMEM matches cuda_tile_kernels");

__device__ __forceinline__ void down_bm64_body(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                               const float* __restrict__ SCALE, const uint2* __restrict__ W,
                                               float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC,
                                               int SS, float eps) {
    extern __shared__ __align__(128) unsigned char buf[];
    float* rinv_s = reinterpret_cast<float*>(buf + DN_STAGES * DN_STAGE_BYTES);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int KG = K / 64, per = KG / SK;
    const int nt = (N + DN_N8 * 8 - 1) / (DN_N8 * 8);
    const int ct = blockIdx.x % nt, m0 = (blockIdx.x / nt) * BM;

    for (int i = tid; i < BM * SS; i += DN_THREADS)
        rinv_s[(i / SS) * hcn::DN_SS + i % SS] = hcn::rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);

    const uint2* wp[2];
    bool valid[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n8 = ct * DN_N8 + warp * 2 + j;
        valid[j] = n8 * 8 < N;
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 1024 + (n8 & 7) * 128 + lane;
    }

    auto stage = [&](int s) { return buf + s * DN_STAGE_BYTES; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * 8; c += DN_THREADS) {
            const int r = c >> 3, ch = c & 7, row = min(m0 + r, M - 1);
            cp16z(p + r * 128 + swz<8>(r, ch) * 16, H + static_cast<size_t>(row) * K + g * 64 + ch * 8, m0 + r < M);
        }
    };

    float acc[4][2][4], tot[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                tot[i][j][e] = 0.0f;
            }

    load(0, 0);
    commit();

    for (int it = 0; it < KG; ++it) {
        wait<0>();
        __syncthreads();
        if (it + 1 < KG) load((it + 1) & 1, it + 1);
        commit();

        unsigned char* p = stage(it & 1);
        const int s_id = (it * 64) / D;
        for (int c = tid; c < BM * 8; c += DN_THREADS) {
            const int r = c >> 3, ch = c & 7;
            uint4* cell = reinterpret_cast<uint4*>(p + r * 128 + swz<8>(r, ch) * 16);
            const uint4 raw = *cell;
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            const float rv = rinv_s[r * hcn::DN_SS + s_id];
            const float4 sa = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8));
            const float4 sb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8 + 4));
            const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
            __nv_bfloat16 o8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                o8[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(hv[i]), rv), sv[i]));
            *cell = *reinterpret_cast<const uint4*>(o8);
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint2 b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                b[j] = valid[j] ? __ldg(wp[j] + static_cast<size_t>(it) * 1024 + kt * 32) : make_uint2(0u, 0u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, p + r * 128 + swz<8>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (valid[j]) mma(acc[i][j], a, b[j].x, b[j].y);
            }
        }
        if ((it + 1) % per == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        tot[i][j][e] = it + 1 == per ? acc[i][j][e] : __fadd_rn(tot[i][j][e], acc[i][j][e]);
                        acc[i][j][e] = 0.0f;
                    }
        }
    }
    wait<0>();

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (!valid[j]) continue;
            const int col = (ct * DN_N8 + warp * 2 + j) * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + g8 + h * 8;
                if (row >= M) continue;
                float* dst = PART + static_cast<size_t>(row) * N + col;
                if (col + 1 < N) {
                    if ((N & 1) == 0)
                        *reinterpret_cast<float2*>(dst) = make_float2(tot[i][j][2 * h], tot[i][j][2 * h + 1]);
                    else {
                        dst[0] = tot[i][j][2 * h];
                        dst[1] = tot[i][j][2 * h + 1];
                    }
                } else if (col < N) {
                    dst[0] = tot[i][j][2 * h];
                }
            }
        }
}

__device__ __forceinline__ void up_bm64_body(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                             const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                             float* __restrict__ XSM, int M, int D, int NC, float eps) {
    constexpr int SS = 4;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* As = buf;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int dt = D / 32;
    const int m0 = (blockIdx.x / dt) * BM, d0 = (blockIdx.x % dt) * 32;
    const int sw = warp >> 1, q0 = (warp & 1) * 2;

    const uint2* wp[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c8 = sw * D + d0 + (q0 + j) * 8;
        wp[j] = W + static_cast<size_t>(c8 >> 6) * UP_KG * 1024 + ((c8 >> 3) & 7) * 128 + lane;
    }

    for (int c = tid; c < BM * (UP_K / 8); c += 256) {
        const int r = c / (UP_K / 8), cc = c % (UP_K / 8), g = cc >> 3, ch = cc & 7, row = min(m0 + r, M - 1);
        cp16z(As + r * (UP_K * 2) + g * 128 + swz<8>(r, ch) * 16, ACT + static_cast<size_t>(row) * UP_K + cc * 8,
              m0 + r < M);
    }
    commit();
    wait<0>();
    __syncthreads();

    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int g = 0; g < UP_KG; ++g)
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint2 b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = __ldg(wp[j] + g * 1024 + kt * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, As + r * (UP_K * 2) + g * 128 + swz<8>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < 2; ++j) mma(acc[i][j], a, b[j].x, b[j].y);
            }
        }
    __syncthreads();  // As (32768 B) is dead; reuse whole buffer for part[4][64][32] (32768 B)
    float* part = reinterpret_cast<float*>(As);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = i * 16 + g8;
        const int r1 = r0 + 8;
        const float rv0 = hcn::rinv_of(PSS, min(m0 + r0, M - 1), sw, NC, SS, D, eps);
        const float rv1 = hcn::rinv_of(PSS, min(m0 + r1, M - 1), sw, NC, SS, D, eps);
        const long long hbase0 = static_cast<long long>(min(m0 + r0, M - 1)) * (SS * D) + sw * D + d0;
        const long long hbase1 = static_cast<long long>(min(m0 + r1, M - 1)) * (SS * D) + sw * D + d0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int dd0 = (q0 + j) * 8 + 2 * t4;
            const __nv_bfloat162 h0 = m0 + r0 < M ? __ldg(reinterpret_cast<const __nv_bfloat162*>(H + hbase0 + dd0))
                                                  : __floats2bfloat162_rn(0.0f, 0.0f);
            const __nv_bfloat162 h1 = m0 + r1 < M ? __ldg(reinterpret_cast<const __nv_bfloat162*>(H + hbase1 + dd0))
                                                  : __floats2bfloat162_rn(0.0f, 0.0f);
            const float hv0[2] = {__bfloat162float(h0.x), __bfloat162float(h0.y)};
            const float hv1[2] = {__bfloat162float(h1.x), __bfloat162float(h1.y)};
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float sc = __ldg(SCALE + sw * D + d0 + dd0 + e);
                const float nv0 = rbf(__fmul_rn(__fmul_rn(hv0[e], rv0), sc));
                const float nv1 = rbf(__fmul_rn(__fmul_rn(hv1[e], rv1), sc));
                part[(sw * BM + r0) * 32 + dd0 + e] = tf_glue::hc_mix_term(rbf(acc[i][j][e]), nv0);
                part[(sw * BM + r1) * 32 + dd0 + e] = tf_glue::hc_mix_term(rbf(acc[i][j][2 + e]), nv1);
            }
        }
    }
    __syncthreads();
    // Each warp owns one row at a time across its 32 lanes (dd = lane): exact bit-for-bit XSM sum via shuffle.
    for (int rr = warp; rr < BM; rr += 8) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * BM + rr) * 32 + lane]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        if (m0 + rr < M) MIXED[static_cast<size_t>(m0 + rr) * D + d0 + lane] = __float2bfloat16_rn(m);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __shfl_sync(0xffffffffu, m, k);
            if (lane == 0) sum = __fadd_rn(sum, v);
        }
        if (lane == 0 && m0 + rr < M) XSM[static_cast<size_t>(m0 + rr) * dt + d0 / 32] = sum;
    }
}

}  // namespace hcn_bm64

extern "C" __global__ void __launch_bounds__(hcn_bm64::DN_THREADS, 2) fn_hcn_down_bm64_q4(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
    const uint2* __restrict__ W, float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS,
    float eps) {
    hcn_bm64::down_bm64_body(H, PSS, SCALE, W, PART, M, N, K, SK, D, NC, SS, eps);
}

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up_bm64_q4(
    const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W, const __nv_bfloat16* __restrict__ H,
    const float* __restrict__ PSS, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
    float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn_bm64::up_bm64_body(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}
