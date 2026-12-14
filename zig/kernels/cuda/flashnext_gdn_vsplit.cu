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

#include <cooperative_groups.h>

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
// WP7-4: fused decode GDN (TF_FLASHNEXT_GDN_DECODE_FUSE=1), Qwen4-35B-A3B geometry (NK=16, NV=32,
// DK=DV=128, TAPS=4). fn_gdn_front_shift_v7 folds fn_gdn_front + fn_shift_window into one launch:
// grid (1, NK+NV, 1), block 256; each CTA loops the rows and holds the 3 conv-window rows of its
// disjoint channels in registers (raw bf16 bits, written back at the end). fn_gdn_rows_norm_v7 and
// fn_gdn_rows_late_norm_v7 fold fn_gdn_rows + fn_gdn_norm into one cluster launch: grid (NV=32, 4, 1),
// cluster (1, 4, 1), block 256; each warp holds 4 state rows in the stock 4x4 layout, and the readout
// sum runs across the 4 CTAs of a head over DSMEM in the exact XOR 16/8/4/2/1 order of fn_gdn_norm's
// warp-0 butterfly (partial s[L] of lane L = CTA(L/8), warp(L%8)). All 0 ULP vs the stock kernels.
// Cluster DSMEM needs sm_90+; the sm_80 image traps on entry. No shared memory: registers plus 44 B.
// ---------------------------------------------------------------------------
namespace gdn_decode_v7 {
constexpr int NK = 16, NV = 32, DK = 128, DV = 128, TAPS = 4;
constexpr int C = 2 * NK * DK + NV * DV;
constexpr int PW = C + NV * DV + 2 * NV;
static_assert(C == 8192 && PW == 12352, "gdn_decode_v7 geometry");

using tf_common::sigmoidf_;
using tf_common::softplusf_;
using tf_common::warp_sum;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// The stock fn_gdn_rows recurrence, bit for bit: s = s*g; kv = sum s*kk; warp_sum; delta = (v-kv)*beta;
// s += kk*delta over the 4 rows a warp holds, one j at a time.
__device__ __forceinline__ void rows_step(float s[][4], const float kk[4], const float vv[4], float g, float beta) {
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
}

// fn_gdn_front + fn_shift_window, one CTA per front unit (u = head index), looping the rows.
// LOG: k/v/gates go to the ring log at row (first + np + r) % log_rows and qn stays at r.
template <bool LOG>
__device__ __forceinline__ void front_shift(const __nv_bfloat16* P, __nv_bfloat16* cs, const __nv_bfloat16* cw,
                                            const float* a_log, const float* dt_bias, float* qn,
                                            float* kn, float* v, float* gb, int rows,
                                            const unsigned* ctl, int log_rows) {
    const int u = blockIdx.y, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const unsigned kr_base = LOG ? ((*ctl & 0xffffu) + (*ctl >> 16)) : 0u;
    if (u < NK) {
        const int hk = u;
        __shared__ float x[2][DK];
        const int ch = t < DK ? hk * DK + t : NK * DK + hk * DK + (t - DK);
        const float w0 = __bfloat162float(cw[ch * TAPS + 0]);
        const float w1 = __bfloat162float(cw[ch * TAPS + 1]);
        const float w2 = __bfloat162float(cw[ch * TAPS + 2]);
        const float w3 = __bfloat162float(cw[ch * TAPS + 3]);
        __nv_bfloat16 r0 = cs[ch];
        __nv_bfloat16 r1 = cs[C + ch];
        __nv_bfloat16 r2 = cs[2 * C + ch];
        float c0 = __bfloat162float(r0);
        float c1 = __bfloat162float(r1);
        float c2 = __bfloat162float(r2);
        for (int r = 0; r < rows; ++r) {
            const int kr = LOG ? (int)((kr_base + (unsigned)r) % (unsigned)log_rows) : r;
            const __nv_bfloat16 pr = P[(size_t)r * PW + ch];
            const float p_new = __bfloat162float(pr);
            float acc = 0.0f;
            acc = acc + w0 * c0;
            acc = acc + w1 * c1;
            acc = acc + w2 * c2;
            acc = acc + w3 * p_new;
            const float act = bf(acc / (1.0f + expf(-acc)));
            x[t / DK][t % DK] = act;
            __syncthreads();
            if (warp < 2) {
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = x[warp][lane * 4 + i];
                    ss = ss + v4[i] * v4[i];
                }
                ss = warp_sum(ss);
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
                float* dst = warp == 0 ? qn + ((size_t)r * NK + hk) * DK : kn + ((size_t)kr * NK + hk) * DK;
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v4[i] * inv;
            }
            __syncthreads();
            r0 = r1; r1 = r2; r2 = pr;
            c0 = c1; c1 = c2; c2 = p_new;
        }
        cs[ch] = r0;
        cs[C + ch] = r1;
        cs[2 * C + ch] = r2;
    } else {
        const int hv = u - NK;
        if (t < DV) {
            const int ch = 2 * NK * DK + hv * DV + t;
            const float w0 = __bfloat162float(cw[ch * TAPS + 0]);
            const float w1 = __bfloat162float(cw[ch * TAPS + 1]);
            const float w2 = __bfloat162float(cw[ch * TAPS + 2]);
            const float w3 = __bfloat162float(cw[ch * TAPS + 3]);
            __nv_bfloat16 r0 = cs[ch];
            __nv_bfloat16 r1 = cs[C + ch];
            __nv_bfloat16 r2 = cs[2 * C + ch];
            float c0 = __bfloat162float(r0);
            float c1 = __bfloat162float(r1);
            float c2 = __bfloat162float(r2);
            for (int r = 0; r < rows; ++r) {
                const int kr = LOG ? (int)((kr_base + (unsigned)r) % (unsigned)log_rows) : r;
                const __nv_bfloat16 pr = P[(size_t)r * PW + ch];
                const float p_new = __bfloat162float(pr);
                float acc = 0.0f;
                acc = acc + w0 * c0;
                acc = acc + w1 * c1;
                acc = acc + w2 * c2;
                acc = acc + w3 * p_new;
                const float act = bf(acc / (1.0f + expf(-acc)));
                v[(size_t)kr * NV * DV + hv * DV + t] = act;
                r0 = r1; r1 = r2; r2 = pr;
                c0 = c1; c1 = c2; c2 = p_new;
            }
            cs[ch] = r0;
            cs[C + ch] = r1;
            cs[2 * C + ch] = r2;
        } else if (t == DV) {
            const float nea = -expf(a_log[hv]);
            const float dtb = dt_bias[hv];
            for (int r = 0; r < rows; ++r) {
                const int kr = LOG ? (int)((kr_base + (unsigned)r) % (unsigned)log_rows) : r;
                const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
                const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
                gb[((size_t)kr * NV + hv) * 2] = expf(nea * softplusf_(a + dtb));
                gb[((size_t)kr * NV + hv) * 2 + 1] = bf(sigmoidf_(b));
            }
        }
    }
}

// fn_gdn_rows + fn_gdn_norm, one cluster of 4 CTAs per value head. LATE: rows before np come from the
// ring log (store_above decides whether the pre-readout state write-back happens), readout rows from
// qn and the live row buffers. The norm sum keeps fn_gdn_norm's exact lane order over DSMEM partials.
template <bool LATE>
__device__ __forceinline__ void rows_norm(const float* qn, const float* kn, const float* v, const float* gb,
                                          float* state_in, float* state_out, int rows,
                                          const __nv_bfloat16* P, const __nv_bfloat16* norm_w, float eps,
                                          __nv_bfloat16* out, float* xs,
                                          const unsigned* ctl, int log_rows, int store_above) {
    const int hv = blockIdx.x, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hk = hv / (NV / NK);
    const int row0 = b * 32 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    __shared__ float s_y[32];
    __shared__ float s_w[8];
    __shared__ float rinv;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4);
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }
    const unsigned first = LATE ? (*ctl & 0xffffu) : 0u;
    const unsigned np = LATE ? (*ctl >> 16) : 0u;
    const unsigned total = np + (unsigned)rows;
    for (unsigned p = 0; p < total; ++p) {
        if (LATE && p == np && (int)np > store_above) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4) =
                    make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        float kk[4], vv[4], g, beta;
        const size_t lr = LATE ? (size_t)((first + p) % (unsigned)log_rows) : (size_t)p;
        const float4 k4 = *reinterpret_cast<const float4*>(kn + (lr * NK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(v + lr * NV * DV + hv * DV + row0);
        kk[0] = k4.x; kk[1] = k4.y; kk[2] = k4.z; kk[3] = k4.w;
        vv[0] = v4.x; vv[1] = v4.y; vv[2] = v4.z; vv[3] = v4.w;
        g = gb[(lr * NV + hv) * 2];
        beta = gb[(lr * NV + hv) * 2 + 1];
        rows_step(s, kk, vv, g, beta);
        if (LATE && p < np) continue;
        const size_t r = LATE ? (p - np) : p;
        const float4 q4 = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK + hk) * DK + lane * 4);
        const float qq[4] = { q4.x, q4.y, q4.z, q4.w };
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o4[j] = bf(warp_sum(o));
        }
        if (lane == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_y[warp * 4 + j] = o4[j];
                ss = ss + o4[j] * o4[j];
            }
            s_w[warp] = ss;
        }
        __syncthreads();
#if __CUDA_ARCH__ >= 900
        auto cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (threadIdx.x == 0) {
            float p02[8], p13[8], q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float w0 = cluster.map_shared_rank(s_w, 0)[i];
                const float w1 = cluster.map_shared_rank(s_w, 1)[i];
                const float w2 = cluster.map_shared_rank(s_w, 2)[i];
                const float w3 = cluster.map_shared_rank(s_w, 3)[i];
                p02[i] = w0 + w2;
                p13[i] = w1 + w3;
                q[i] = p02[i] + p13[i];
            }
            const float u0 = q[0] + q[4], u1 = q[1] + q[5], u2 = q[2] + q[6], u3 = q[3] + q[7];
            const float v0 = u0 + u2, v1 = u1 + u3;
            const float ss_total = v0 + v1;
            rinv = 1.0f / sqrtf(ss_total / (float)DV + eps);
        }
        __syncthreads();
        if (warp == 0) {
            const int d = b * 32 + lane;
            const float yn = bf(bf(s_y[lane] * rinv) * __bfloat162float(norm_w[d]));
            const float z = __bfloat162float(P[r * PW + C + hv * DV + d]);
            const float o = bf(yn * sigmoidf_(z));
            out[r * NV * DV + hv * DV + d] = __float2bfloat16_rn(o);
            const float gs = warp_sum(o);
            if (lane == 0) xs[r * (NV * DV / 32) + hv * (DV / 32) + b] = gs;
        }
        cluster.sync();
#else
        __trap();
#endif
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4) =
            make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

}  // namespace gdn_decode_v7

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_shift_v7(
        const __nv_bfloat16* P, __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* kn, float* v, float* gb, int rows) {
    flashnext_pdl::enter();
    gdn_decode_v7::front_shift<false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, rows, nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_shift_v7(
        const __nv_bfloat16* P, __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* log, const unsigned* ctl, int log_rows, int rows) {
    flashnext_pdl::enter();
    float* vl = log + (size_t)log_rows * gdn_decode_v7::NK * gdn_decode_v7::DK;
    gdn_decode_v7::front_shift<true>(P, cs, cw, a_log, dt_bias, qn, log, vl,
                                     vl + (size_t)log_rows * gdn_decode_v7::NV * gdn_decode_v7::DV,
                                     rows, ctl, log_rows);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_rows_norm_v7(
        const float* qn, const float* kn, const float* v, const float* gb,
        float* state_in, float* state_out, int rows,
        const __nv_bfloat16* P, const __nv_bfloat16* norm_w, float eps,
        __nv_bfloat16* out, float* xs) {
    flashnext_pdl::enter();
    gdn_decode_v7::rows_norm<false>(qn, kn, v, gb, state_in, state_out, rows, P, norm_w, eps, out, xs, nullptr, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_rows_late_norm_v7(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows,
        const __nv_bfloat16* P, const __nv_bfloat16* norm_w, float eps,
        __nv_bfloat16* out, float* xs) {
    flashnext_pdl::enter();
    const float* vl = log + (size_t)log_rows * gdn_decode_v7::NK * gdn_decode_v7::DK;
    gdn_decode_v7::rows_norm<true>(qn, log, vl, vl + (size_t)log_rows * gdn_decode_v7::NV * gdn_decode_v7::DV,
                                   state_in, state_out, rows, P, norm_w, eps, out, xs, ctl, log_rows, store_above);
}
