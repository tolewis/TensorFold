// WP-3D + Wave 6e: fn_gdn_chain_v8 — 1-wave 32x4 bit-exact GDN prefill chain (Qwen4-35B-A3B: NK=16, NV=32, DK=128, DV=128).
//
// Grid = (NV=32, V_SPLITS=4, 1) = 128 blocks (1 CTA/SM on 170-SM RTX 5090, zero 2-CTA wave imbalance).
// Each CTA owns 32 exact aligned V-rows (dv0 = blockIdx.y * 32 .. +31) at TPR = 4 threads/row (L = 8 float4s = 32 state regs +
// 32 K regs in registers, zero second LDS.128 of K) -> 128 threads = 4 warps/SM (1 warp/scheduler), 0 spills.
// Double-buffered 32-row cp.async.cg SMEM (78,848 B: K/Q/V all 16-byte cp16 + o_smem coalesced float4 __stcs flush),
// pipelined tree<4>(prev_ox) overlapping output reduction with next-token s*g/s*k, and deferred PDL grid_launch at exit.
// Exact tree<4> order (XOR 16,8,4,2,1), bf() RTNE rounding, and cut0/cut1 state cuts match fn_gdn_rows bit-for-bit (0 ULP).
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/act.cuh"
#include "common/reduce.cuh"
#include "flashnext_pdl.cuh"

namespace gdn_vsplit {
constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
constexpr int V_SPLITS = 4, ROWS_PER_BLK = DV / V_SPLITS, TPR = 4, THREADS = ROWS_PER_BLK * TPR, STEPS = 32;
constexpr int L = 32 / TPR;  // 8 float4 lanes per thread (32 FP32 state elements + 32 K elements in regs)
constexpr int K_OFF = 0, Q_OFF = 512, V_OFF = 1024, GB_OFF = 1152;
constexpr int ROW_BYTES = 1168;                    // 16-byte aligned: 512 + 512 + 128 + 16
constexpr int STAGE_BYTES = STEPS * ROW_BYTES;     // 37,376 B
constexpr int O_BYTES = STEPS * ROWS_PER_BLK * 4;  // 4,096 B
constexpr int SMEM_BYTES = 2 * STAGE_BYTES + O_BYTES;  // 78,848 B

static_assert(V_SPLITS == 4 && ROWS_PER_BLK == 32 && THREADS == 128 && L == 8 && (ROW_BYTES % 16) == 0 && SMEM_BYTES == 78848, "gdn_vsplit geometry");

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Exact warp_sum / gdn_tpr::tree<4> order: in-thread 8 -> 1 (XOR 16, 8, 4), then warp XOR shuffles 2, 1.
template <int T>
__device__ __forceinline__ float tree(float (&x)[32 / T]) {
#pragma unroll
    for (int h = 16 / T; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i) x[i] = x[i] + x[i + h];
    float r = x[0];
#pragma unroll
    for (int m = T / 2; m >= 1; m >>= 1) r = r + __shfl_xor_sync(0xffffffffu, r, m);
    return r;
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void load_stage(unsigned char* buf, const float* __restrict__ kn, const float* __restrict__ qn,
                                           const float* __restrict__ v, const float* __restrict__ gb,
                                           int hv, int hk, int dv0, int r0, int n, int tid) {
    const int kq_total = n * 32;
    for (int idx = tid; idx < kq_total; idx += THREADS) {
        const int rr = idx >> 5, ch = idx & 31;
        const size_t kbase = ((size_t)(r0 + rr) * NK + hk) * DK + ch * 4;
        unsigned char* d = buf + rr * ROW_BYTES;
        cp16(d + K_OFF + ch * 16, kn + kbase);
        cp16(d + Q_OFF + ch * 16, qn + kbase);
    }
    const int v4_total = n * (ROWS_PER_BLK / 4);
    for (int idx = tid; idx < v4_total; idx += THREADS) {
        const int rr = idx >> 3, v4i = idx & 7;
        cp16(buf + rr * ROW_BYTES + V_OFF + v4i * 16,
             v + ((size_t)(r0 + rr) * NV + hv) * DV + dv0 + v4i * 4);
    }
    if (tid < n) {
        cp8(buf + tid * ROW_BYTES + GB_OFF, gb + ((size_t)(r0 + tid) * NV + hv) * 2);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <bool CUTS>
__device__ __forceinline__ void body(const float* __restrict__ qn, const float* __restrict__ kn,
                                     const float* __restrict__ v, const float* __restrict__ gb,
                                     const float* __restrict__ state_in, float* __restrict__ state_out,
                                     int rows, float* __restrict__ ys_out,
                                     int cut0, float* __restrict__ cut0_state,
                                     int cut1, float* __restrict__ cut1_state) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* o_smem = reinterpret_cast<float*>(smem + 2 * STAGE_BYTES);
    const int hv = blockIdx.x, hk = hv / (NV / NK);
    const int dv0 = blockIdx.y * ROWS_PER_BLK;
    const int tid = threadIdx.x;
    const int local_row = tid >> 2, t = tid & 3;
    const int row = dv0 + local_row;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)row * DK;

    float s[L][4];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (l * TPR + t) * 4);
        s[l][0] = sv.x; s[l][1] = sv.y; s[l][2] = sv.z; s[l][3] = sv.w;
    }

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) {
        const int n0 = rows < STEPS ? rows : STEPS;
        load_stage(smem, kn, qn, v, gb, hv, hk, dv0, 0, n0, tid);
    }
    for (int bi = 0; bi < batches; ++bi) {
        const int r0 = bi * STEPS;
        const int n = (rows - r0) < STEPS ? (rows - r0) : STEPS;
        if (bi + 1 < batches) {
            const int nr0 = (bi + 1) * STEPS;
            const int nr = (rows - nr0) < STEPS ? (rows - nr0) : STEPS;
            load_stage(smem + ((bi + 1) & 1) * STAGE_BYTES, kn, qn, v, gb, hv, hk, dv0, nr0, nr, tid);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const unsigned char* base = smem + (bi & 1) * STAGE_BYTES;
        __syncthreads();

        float prev_ox[L];
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* d = base + rr * ROW_BYTES;
            const float vv = reinterpret_cast<const float*>(d + V_OFF)[local_row];
            const float2 gbv = *reinterpret_cast<const float2*>(d + GB_OFF);
            const float g = gbv.x, beta = gbv.y;
            float4 k4[L];
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                k4[l] = *reinterpret_cast<const float4*>(d + K_OFF + (l * TPR + t) * 16);
                const float kk[4] = {k4[l].x, k4[l].y, k4[l].z, k4[l].w};
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * g;
                    kv = kv + s[l][i] * kk[i];
                }
                x[l] = kv;
            }
            if (rr > 0) {
                const float po = bf(tree<TPR>(prev_ox));
                if (t == 0) o_smem[(rr - 1) * ROWS_PER_BLK + local_row] = po;
            }
            const float kv = tree<TPR>(x);
            const float delta = (vv - kv) * beta;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 q4 = *reinterpret_cast<const float4*>(d + Q_OFF + (l * TPR + t) * 16);
                const float kk[4] = {k4[l].x, k4[l].y, k4[l].z, k4[l].w};
                const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] + kk[i] * delta;
                    o = o + s[l][i] * qq[i];
                }
                prev_ox[l] = o;
            }
            if constexpr (CUTS) {
                const int done = r0 + rr + 1;
                if (done == cut0 || done == cut1) {
                    float* cs_out = (done == cut0) ? cut0_state : cut1_state;
#pragma unroll
                    for (int l = 0; l < L; ++l) {
                        *reinterpret_cast<float4*>(cs_out + sbase + (l * TPR + t) * 4) =
                            make_float4(s[l][0], s[l][1], s[l][2], s[l][3]);
                    }
                }
            }
        }
        if (n > 0) {
            const float po = bf(tree<TPR>(prev_ox));
            if (t == 0) o_smem[(n - 1) * ROWS_PER_BLK + local_row] = po;
        }
        __syncthreads();
        const int v4_total = n * (ROWS_PER_BLK / 4);
        for (int idx = tid; idx < v4_total; idx += THREADS) {
            const int rr = idx >> 3, v4i = idx & 7;
            const float4 ov = *reinterpret_cast<const float4*>(o_smem + rr * ROWS_PER_BLK + v4i * 4);
            __stcs(reinterpret_cast<float4*>(ys_out + ((size_t)(r0 + rr) * NV + hv) * DV + dv0 + v4i * 4), ov);
        }
        if (bi + 1 < batches) __syncthreads();
    }
#pragma unroll
    for (int l = 0; l < L; ++l) {
        *reinterpret_cast<float4*>(state_out + sbase + (l * TPR + t) * 4) =
            make_float4(s[l][0], s[l][1], s[l][2], s[l][3]);
    }
}
}  // namespace gdn_vsplit

extern "C" __global__ void __launch_bounds__(gdn_vsplit::THREADS, 1) fn_gdn_chain_v8(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
    const float* __restrict__ gb, const float* __restrict__ state_in, float* __restrict__ state_out,
    int rows, float* __restrict__ ys_out, int cut0, float* __restrict__ cut0_state,
    int cut1, float* __restrict__ cut1_state) {
    // Wait for fn_gdn_front via PDL, but defer grid_launch until exit so 131k-CTA fn_gdn_norm
    // does not pack idle warp/SM slots in grid_wait during the 4096-row recurrence loop.
    qmm_frag::grid_wait();
    using namespace gdn_vsplit;
    if (cut0 == 0 && cut1 == 0)
        body<false>(qn, kn, v, gb, state_in, state_out, rows, ys_out, 0, nullptr, 0, nullptr);
    else
        body<true>(qn, kn, v, gb, state_in, state_out, rows, ys_out, cut0, cut0_state, cut1, cut1_state);
    qmm_frag::grid_launch();
}

// ---------------------------------------------------------------------------
// WP7-4b: zero-barrier, full-parallelism 0-ULP decode GDN (TF_FLASHNEXT_GDN_DECODE_FUSE=1),
// Qwen4-35B-A3B geometry (NK=16, NV=32, DK=DV=128, TAPS=4):
//   1. fn_gdn_rows_v7 / fn_gdn_rows_late_v7: full 256-CTA grid (32, 8, 1), block 128, exact stock
//      recurrence upgraded to 16B float4 state_in / state_out loads and stores (4x fewer state ops).
//   2. fn_gdn_norm_shift_v7: full (rows, 32, 1) grid, block 128, exact stock fn_gdn_norm with
//      vectorized 16B uint4 conv-window shift (fn_shift_window) piggybacked on r == 0 && hv < 8.
//      Eliminates all 30 GDN fn_shift_window launches/round with zero cluster barriers and 0 ULP.
// ---------------------------------------------------------------------------
namespace gdn_decode_v7 {
constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
constexpr int C = 2 * NK * DK + NV * DV;
constexpr int PW = C + NV * DV + 2 * NV;
static_assert(C == 8192 && PW == 12352, "gdn_decode_v7 geometry");
static_assert((C % 8) == 0 && (PW % 8) == 0, "16B uint4 conv-shift alignment");

using tf_common::sigmoidf_;
using tf_common::warp_sum;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <bool LATE>
__device__ __forceinline__ void rows_vec4(const float* __restrict__ qn, const float* __restrict__ kn,
                                          const float* __restrict__ v, const float* __restrict__ gb,
                                          float* __restrict__ state_in, float* __restrict__ state_out,
                                          int rows, float* __restrict__ ys_out,
                                          const unsigned* __restrict__ ctl, int log_rows, int store_above) {
    const int hv = blockIdx.x, hk = hv / (NV / NK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    const unsigned first = LATE ? (*ctl & 0xffffu) : 0u;
    const unsigned np = LATE ? (*ctl >> 16) : 0u;

    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4));
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }

    const unsigned total = np + (unsigned)rows;
    for (unsigned p = 0; p < total; ++p) {
        if (LATE && p == np && (int)np > store_above) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4) =
                    make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        const size_t lr = LATE ? (size_t)((first + p) % (unsigned)log_rows) : (size_t)p;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kn + (lr * NK + hk) * DK + lane * 4));
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(v + lr * NV * DV + hv * DV + row0));
        const float kk[4] = { k4.x, k4.y, k4.z, k4.w };
        const float vv[4] = { v4.x, v4.y, v4.z, v4.w };
        const float g = __ldg(gb + (lr * NV + hv) * 2);
        const float beta = __ldg(gb + (lr * NV + hv) * 2 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
        if (LATE && p < np) continue;
        const size_t r = LATE ? (size_t)(p - np) : (size_t)p;
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qn + (r * NK + hk) * DK + lane * 4));
        const float qq[4] = { q4.x, q4.y, q4.z, q4.w };
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o4[j] = bf(warp_sum(o));
        }
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + (r * NV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4) =
            make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

__device__ __forceinline__ void norm_shift(const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
                                           const __nv_bfloat16* __restrict__ norm_w, float eps,
                                           __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                           __nv_bfloat16* __restrict__ cs, __nv_bfloat16* __restrict__ keep_hist,
                                           int rows) {
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    ys[t] = ys_in[((size_t)r * NV + hv) * DV + t];
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float yn = bf(bf(ys[t] * rinv) * __bfloat162float(norm_w[t]));
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    const float o = bf(yn * sigmoidf_(z));
    out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;

    // Piggyback keep_hist save + fn_shift_window on r == 0, hv < 8:
    // 8 * 128 = 1024 threads x 8 bf16 (uint4) = 8192 = C channels.
    // Safe: fn_gdn_front finished before fn_gdn_rows; gdn_norm only reads P[:, C:] and never reads cs.
    if (r == 0 && hv < 8) {
        const int ch = (hv * 128 + t) * 8;
        uint4 old[3];
        if (keep_hist != nullptr || rows < 3) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (keep_hist != nullptr || j >= rows) {
                    old[j] = *reinterpret_cast<const uint4*>(cs + (size_t)j * C + ch);
                }
            }
        }
        uint4 next[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src = j + rows;
            next[j] = src < 3
                ? old[src]
                : *reinterpret_cast<const uint4*>(P + (size_t)(src - 3) * PW + ch);
        }
        if (keep_hist != nullptr) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                *reinterpret_cast<uint4*>(keep_hist + (size_t)j * C + ch) = old[j];
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            *reinterpret_cast<uint4*>(cs + (size_t)j * C + ch) = next[j];
        }
    }
}

}  // namespace gdn_decode_v7

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_v7(
        const float* qn, const float* kn, const float* v, const float* gb,
        float* state_in, float* state_out, int rows, float* ys_out) {
    flashnext_pdl::enter();
    gdn_decode_v7::rows_vec4<false>(qn, kn, v, gb, state_in, state_out, rows, ys_out, nullptr, 1, 0);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late_v7(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) {
    flashnext_pdl::enter();
    const float* vl = log + (size_t)log_rows * gdn_decode_v7::NK * gdn_decode_v7::DK;
    gdn_decode_v7::rows_vec4<true>(qn, log, vl, vl + (size_t)log_rows * gdn_decode_v7::NV * gdn_decode_v7::DV,
                                   state_in, state_out, rows, ys_out, ctl, log_rows, store_above);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_shift_v7(
        const float* ys_in, const __nv_bfloat16* P, const __nv_bfloat16* norm_w,
        float eps, __nv_bfloat16* out, float* xs, __nv_bfloat16* cs, __nv_bfloat16* keep_hist, int rows) {
    flashnext_pdl::enter();
    gdn_decode_v7::norm_shift(ys_in, P, norm_w, eps, out, xs, cs, keep_hist, rows);
}
