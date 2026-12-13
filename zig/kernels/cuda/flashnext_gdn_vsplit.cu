// WP-3D + Wave 6d: fn_gdn_chain_v8 — GQA-2x high-occupancy bit-exact GDN prefill chain (Qwen4-35B-A3B: NK=16, NV=32, DK=128, DV=128).
//
// Grid = (NK=16, V_SPLITS=10, 1) = 160 blocks (1 CTA/SM on 170-SM RTX 5090, zero 2-CTA imbalance).
// Each CTA shares K/Q in SMEM across both value heads (hv = 2*hk, 2*hk+1), owning 13 (splits 0..7) or 12 (splits 8..9)
// V-rows per head (<= 26 rows/CTA) at TPR = 16 threads/row (L = 2 float4s/thread = 8 state regs + 8 K regs in registers,
// zero second LDS.128 of K) -> 416 threads = 13 warps/SM saturating all 4 warp schedulers.
// Double-buffered cp.async SMEM (36,864 B, STEPS = 16 rows). Exact tree<16> reduction order (XOR 16,8,4,2,1),
// bf() RTNE rounding, and cut0/cut1 state cuts match fn_gdn_rows bit-for-bit (0 ULP).
#include <cuda_bf16.h>
#include <stdint.h>

#include "flashnext_pdl.cuh"

namespace gdn_vsplit {
constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
constexpr int V_SPLITS = 10, MAX_ROWS = 13, HEADS_PER_BLK = NV / NK;  // 8*13 + 2*12 = 128
constexpr int TPR = 16, THREADS = HEADS_PER_BLK * MAX_ROWS * TPR, STEPS = 16;
constexpr int L = 32 / TPR;  // 2 float4 lanes per thread (8 FP32 state elements per thread)
constexpr int K_OFF = 0, Q_OFF = 512, V_OFF = 1024, GB_OFF = 1136;
constexpr int ROW_BYTES = 1152;                 // 128-byte aligned: 512 + 512 + 104 (+8 pad) + 16
constexpr int STAGE_BYTES = STEPS * ROW_BYTES;  // 18,432 B
constexpr int SMEM_BYTES = 2 * STAGE_BYTES;     // 36,864 B

static_assert(V_SPLITS == 10 && HEADS_PER_BLK == 2 && THREADS == 416 && L == 2 && (ROW_BYTES % 16) == 0 && SMEM_BYTES == 36864, "gdn_vsplit geometry");

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Exact warp_sum / gdn_tpr::tree<16> order: in-thread 2 -> 1 (XOR 16), then warp XOR shuffles 8, 4, 2, 1.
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
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void load_stage(unsigned char* buf, const float* __restrict__ kn, const float* __restrict__ qn,
                                           const float* __restrict__ v, const float* __restrict__ gb,
                                           int hk, int dv0, int nrows, int r0, int n, int tid) {
    const int kq_total = n * 32;
    for (int idx = tid; idx < kq_total; idx += THREADS) {
        const int rr = idx >> 5, ch = idx & 31;
        const size_t kbase = ((size_t)(r0 + rr) * NK + hk) * DK + ch * 4;
        unsigned char* d = buf + rr * ROW_BYTES;
        cp16(d + K_OFF + ch * 16, kn + kbase);
        cp16(d + Q_OFF + ch * 16, qn + kbase);
    }
    for (int idx = tid; idx < kq_total; idx += THREADS) {
        const int rr = idx >> 5, rem = idx & 31;
        if (rem < HEADS_PER_BLK * MAX_ROWS) {
            const int hs = rem < MAX_ROWS ? 0 : 1;
            const int lr = hs ? (rem - MAX_ROWS) : rem;
            if (lr < nrows) {
                cp4(buf + rr * ROW_BYTES + V_OFF + rem * 4,
                    v + ((size_t)(r0 + rr) * NV + (hk * HEADS_PER_BLK + hs)) * DV + dv0 + lr);
            }
        }
    }
    if (tid < n * HEADS_PER_BLK) {
        const int rr = tid >> 1, hs = tid & 1;
        cp8(buf + rr * ROW_BYTES + GB_OFF + hs * 8,
            gb + ((size_t)(r0 + rr) * NV + (hk * HEADS_PER_BLK + hs)) * 2);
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
    const int hk = blockIdx.x, split = blockIdx.y;
    const int nrows = split < 8 ? 13 : 12;
    const int dv0 = split < 8 ? (split * 13) : (104 + (split - 8) * 12);
    const int tid = threadIdx.x;
    const int row_idx = tid >> 4, t = tid & 15;
    const int head_sub = row_idx < MAX_ROWS ? 0 : 1;
    const int local_row = head_sub ? (row_idx - MAX_ROWS) : row_idx;
    const bool active = local_row < nrows;
    const int hv = hk * HEADS_PER_BLK + head_sub;
    const int row = dv0 + local_row;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)row * DK;

    float s[L][4];
    if (active) {
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (l * TPR + t) * 4);
            s[l][0] = sv.x; s[l][1] = sv.y; s[l][2] = sv.z; s[l][3] = sv.w;
        }
    } else {
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = 0.0f;
    }

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) {
        const int n0 = rows < STEPS ? rows : STEPS;
        load_stage(smem, kn, qn, v, gb, hk, dv0, nrows, 0, n0, tid);
    }
    for (int bi = 0; bi < batches; ++bi) {
        const int r0 = bi * STEPS;
        const int n = (rows - r0) < STEPS ? (rows - r0) : STEPS;
        if (bi + 1 < batches) {
            const int nr0 = (bi + 1) * STEPS;
            const int nr = (rows - nr0) < STEPS ? (rows - nr0) : STEPS;
            load_stage(smem + ((bi + 1) & 1) * STAGE_BYTES, kn, qn, v, gb, hk, dv0, nrows, nr0, nr, tid);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const unsigned char* base = smem + (bi & 1) * STAGE_BYTES;
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* d = base + rr * ROW_BYTES;
            const float vv = active ? reinterpret_cast<const float*>(d + V_OFF)[row_idx] : 0.0f;
            const float2 gbv = reinterpret_cast<const float2*>(d + GB_OFF)[head_sub];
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
                x[l] = o;
            }
            const float o = bf(tree<TPR>(x));
            if constexpr (CUTS) {
                if (active) {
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
            if (active && t == 0) ys_out[((size_t)(r0 + rr) * NV + hv) * DV + row] = o;
        }
        if (bi + 1 < batches) __syncthreads();
    }
    if (active) {
#pragma unroll
        for (int l = 0; l < L; ++l) {
            *reinterpret_cast<float4*>(state_out + sbase + (l * TPR + t) * 4) =
                make_float4(s[l][0], s[l][1], s[l][2], s[l][3]);
        }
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
