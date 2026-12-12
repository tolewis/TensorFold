// WP4-D4: SM120 high-occupancy 0-ULP Qwen4 decode HC pre-mix kernels (dims=2048, streams=4, low=256).
//
// 1. fn_hc_wbn_q4_{0,moe,slices}: replaces hc_writeback + fn_hc_normalize_cols with ONE SM120 cluster-DSMEM
//    launch at grid = (M, 8, 1), cluster = (1, 8, 1), block = (256, 1, 1).
//    - 8x more CTAs than Wave 3's 5-CTA fn_hc_writeback_norm_* (40..128 CTAs vs 5..16 CTAs).
//    - Keeps hv[4] in registers across the cluster barrier (4 regs vs 32 regs, zero global re-read of H or PSS).
//    - 0-ULP bit-exact: identical warp_sum, serial w=0..7, serial c=0..7 via cluster.map_shared_rank, rms_scale,
//      and two BF16 rounding points.
// 2. fn_hc_reduce_act_sk1_q4: register-only SK=1 specialization of fn_hc_reduce_act (0 SMEM, ~18 regs vs 63 regs
//    and 4 KiB SMEM), 0-ULP bit-exact using warp-shuffle serial group sums.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fold.cuh"
#include "common/glue_math.cuh"
#include "flashnext_pdl.cuh"

using namespace tf_glue;

namespace tf_hc_pre_q4 {

constexpr int D = 2048;
constexpr int NC = D / 256;  // 8 column slices per row = cluster size (1, 8, 1)
constexpr int SS = 4;

__device__ __forceinline__ float bsig(float x) { return rbf(tf_sigmoid(x)); }
__device__ __forceinline__ float bsilu(float x) { return rbf(tf_silu(x)); }

template <int MODE>
__device__ __forceinline__ void wbn_cluster_q4(const __nv_bfloat16* __restrict__ H,
                                               __nv_bfloat16* __restrict__ HOUT,
                                               float* __restrict__ PSS,
                                               const float* __restrict__ BR,
                                               const __nv_bfloat16* __restrict__ INJ,
                                               const float* __restrict__ Y,
                                               const float* __restrict__ WTS,
                                               const float* __restrict__ SCALE,
                                               __nv_bfloat16* __restrict__ NORM,
                                               long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    flashnext_pdl::enter();
#if __CUDA_ARCH__ >= 900
    __shared__ float red[8][SS];
    __shared__ float pss_peer[SS];
    __shared__ float rinv[SS];

    const int r = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = c * 256 + tid;

    float branch = 0.0f;
    if constexpr (MODE == 4) {
        float acc = BR[static_cast<long long>(r) * D + d];
        if (WORLD == 0) acc = __fadd_rn(acc, 0.0f);
        for (int k = 1; k < WORLD; ++k) {
            acc = __fadd_rn(acc, BR[k * RS + static_cast<long long>(r) * D + d]);
        }
        branch = rbf(acc);
    } else if constexpr (MODE == 2) {
        float acc = 0.0f;
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            acc = __fmaf_rn(Y[at * D + d], WTS[at], acc);
        }
        branch = rbf(acc);
    }

    float hv[SS];
#pragma unroll
    for (int s = 0; s < SS; ++s) {
        const long long at = static_cast<long long>(r) * SS * D + static_cast<long long>(s) * D + d;
        float v = bf(H[at]);
        if constexpr (MODE != 0) {
            v = rbf(__fmaf_rn(branch, bf(INJ[r * SS + s]), v));
            HOUT[at] = __float2bfloat16_rn(v);
        }
        hv[s] = v;
        const float ss = warp_sum(__fmul_rn(v, v));
        if (lane == 0) red[warp][s] = ss;
    }
    __syncthreads();

    if (tid < SS) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[w][tid]);
        PSS[(static_cast<long long>(r) * NC + c) * SS + tid] = total;
        pss_peer[tid] = total;
    }

    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();

    if (tid < SS) {
        float all = 0.0f;
#pragma unroll
        for (int peer = 0; peer < NC; ++peer) {
            const float* theirs = cluster.map_shared_rank(pss_peer, peer);
            all = __fadd_rn(all, theirs[tid]);
        }
        rinv[tid] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < SS; ++s) {
        const int col = s * D + d;
        NORM[static_cast<long long>(r) * SS * D + col] =
            __float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[s], rinv[s]), SCALE[col]));
    }
    cluster.sync();
#else
    (void)H; (void)HOUT; (void)PSS; (void)BR; (void)INJ; (void)Y; (void)WTS;
    (void)SCALE; (void)NORM; (void)RS; (void)eps; (void)TOPK; (void)SLOTS; (void)WORLD;
    __trap();
#endif
}

}  // namespace tf_hc_pre_q4

extern "C" __global__ void __launch_bounds__(256)
    fn_hc_wbn_q4_0(const __nv_bfloat16* __restrict__ H, float* __restrict__ PSS,
                   const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM, float eps) {
    tf_hc_pre_q4::wbn_cluster_q4<0>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_hc_wbn_q4_moe(const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
                     const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y, const float* __restrict__ WTS,
                     const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                     float eps, int TOPK, int SLOTS) {
    tf_hc_pre_q4::wbn_cluster_q4<2>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_hc_wbn_q4_slices(const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
                        const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ, long long RS,
                        const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                        float eps, int WORLD) {
    tf_hc_pre_q4::wbn_cluster_q4<4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD);
}

// Register-only SK=1 specialization of fn_hc_reduce_act (0 SMEM, 0 syncthreads, exact serial warp group sum).
// Grid: (M, 1, 1), Block: (288, 1, 1) when HAS_INJ != 0 else (256, 1, 1), LOW=256, S=4.
extern "C" __global__ void __launch_bounds__(288)
    fn_hc_reduce_act_sk1_q4(const float* __restrict__ PART, __nv_bfloat16* __restrict__ ACT,
                            float* __restrict__ XS, __nv_bfloat16* __restrict__ INJ,
                            int S, int LOW, int HAS_INJ, int NDN) {
    flashnext_pdl::enter();
    const int r = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    if (i < LOW) {
        const float v = rbf(__fdiv_rn(rbf(PART[static_cast<long long>(r) * NDN + i]), static_cast<float>(S)));
        const float a = tf_hc_pre_q4::bsilu(v);
        ACT[static_cast<long long>(r) * LOW + i] = __float2bfloat16_rn(a);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float ak = __shfl_sync(0xffffffffu, a, k);
            sum = __fadd_rn(sum, ak);
        }
        if ((i & 31) == 0) {
            XS[static_cast<long long>(r) * (LOW / 32) + (i >> 5)] = sum;
        }
    } else if (HAS_INJ && i < LOW + S) {
        const float v = rbf(__fdiv_rn(rbf(PART[static_cast<long long>(r) * NDN + i]), static_cast<float>(S)));
        INJ[static_cast<long long>(r) * S + (i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, tf_hc_pre_q4::bsig(v)));
    }
}
