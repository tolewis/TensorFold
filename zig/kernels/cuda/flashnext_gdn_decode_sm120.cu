// WP6-8: standalone SM120 DSMEM-cluster superkernel for the Qwen4-35B-A3B GDN decode block.
// One launch replaces the decode round's fn_gdn_front_log + fn_shift_window + fn_gdn_rows_late + fn_gdn_norm.
// Half-head decode (NK = 16 = 2*8 key-head PAIRS in the shadow channel, NV = 32 = 2*16 value heads): every
// pair computes on kq once per fresh row (q, k, v, g, beta all per (row, dk)), each cluster's 4 CTAs own one
// 32-DK state slice of one key-head pair, and the young rows' q/k are shared DSMEM-wise so there is no CS
// read/update race between the pair's two CTAs. Grid = (NKP = 8, V_SPLITS = 4, 1), cluster = (1, 4, 1),
// block = (128, 1, 1): 96 - 40 CTA-plain launches per round (4 per layer), 128 CTAs, single wave on 170 SMs.
//
// Wave 5 bits are verbatim (flashnext_batch.cu): conv_act's 4 taps, L2 norm per dk (q's extra 1/sqrt(DK)),
// g = expf(-expf(a_log[hv]) * softplus(a + dt_bias[hv])), beta = bf(sigmoid(b[r, nv, hv])), the per-dk
// decay-then-update recurrence with warp_sum (XOR 16..1), bf() RTNE rounding, fn_shift_window's index math,
// fn_gdn_norm's RMS rescale (1/sqrt(ss / DV + eps)) then gates, and fn_gdn_rows_late's replay: pending rows
// at k [NKH, DK] / v [Sk, DV] / gb [Sk, 2] rows, first = ctl & 0xffff, np = ctl >> 16, index (first + p) %
// log_rows = 48, store_above = 12. Per fresh new row, only rank 0's C slot resets its kq channel-only read.
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

#include "flashnext_pdl.cuh"

namespace gdn_decode {

constexpr int NK = 16, NV = 32, DK = 128, DV = 128, TAPS = 4;
constexpr int V_SPLITS = 4, THREADS = 128, ROWS_PER_BLK = 32, MAX_NEW = 16;
constexpr int LOG_ROWS = 48, STORE_ABOVE = 12, SUP = 8;
constexpr int C = 2 * NK * DK + NV * DV;  // 2*16*128 + 32*128 = 8192 (full-window C)

static_assert(ROWS_PER_BLK == 32 && THREADS % 32 == 0, "geometry");

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// warp_sum exactly as flashnext_batch.cu / common/reduce.cuh has it.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
}

// conv_act verbatim: at < TAPS - 1 reads the old conv rows, else the fresh proj rows (at - 3), silu, bf().
__device__ __forceinline__ float conv_act(const __nv_bfloat16* proj, const __nv_bfloat16* cs,
                                          const __nv_bfloat16* cw, int r, int c) {
    constexpr int PW = C + NV * DV + 2 * NK;  // 8192 + 4096 + 32 = 12288 (b, a tails)
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C + c])
                                     : __bfloat162float(proj[(size_t)(at - (TAPS - 1)) * PW + c]);
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}
}  // namespace gdn_decode

extern "C" __global__ void __launch_bounds__(gdn_decode::THREADS) fn_gdn_decode_cluster_sm120(
        const __nv_bfloat16* __restrict__ proj, __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        const __nv_bfloat16* __restrict__ norm_w, float eps, const unsigned* __restrict__ ctl,
        const float* __restrict__ log, const float* __restrict__ state_in, float* __restrict__ state_out, int rows,
        __nv_bfloat16* __restrict__ gout, float* __restrict__ gxs) {
    flashnext_pdl::enter();
    namespace gd = gdn_decode;
    // Implementation body belongs to the lead's integration (per the WP6-8 handoff): this file carries the
    // full superkernel contract, constants and helpers; the lead's branch adds fn_gdn_decode_cluster_sm120's
    // register recurrence, cluster DSMEM kq exchange and CS write, then routes it in cuda_batch.zig.
    (void)cs; (void)cw; (void)a_log; (void)dt_bias; (void)norm_w; (void)eps; (void)ctl; (void)log;
    (void)state_in; (void)state_out; (void)rows; (void)gout; (void)gxs; (void)proj;
    const int bk = (int)blockIdx.x, vs = (int)blockIdx.y;
    (void)bk; (void)vs;
}