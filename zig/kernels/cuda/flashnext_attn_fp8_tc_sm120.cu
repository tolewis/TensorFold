// Wave 5 WP5-5: Blackwell sm_120a full-rate 628 TFLOPS FP8 Tensor-Core fused FP8 QSA prefill
// (TF_FLASHNEXT_ATTN_FP8_TC=1).
//
// Exact same ABI, reverse causal CTA order, and chunked online-softmax merge semantics as
// fn_attn_fused_fp8_v8, upgrading BOTH Q @ K^T (HD=256 -> 8 k32 steps) AND P @ V (TK=32 -> 1 k32 step)
// to full-rate 628 TFLOPS mma4::mma_fp8 (QMMA.SF.16832.F32.E4M3.E4M3.E8 with unit scales):
//   - Q [QR=16, HD=256] quantized once per CTA into E4M3 SMEM (q_e4m3[16][272]) + per-head float scale.
//   - K [TK=32, HD=256] read directly as packed E4M3 uint32 from __ldg (zero FP8->BF16 unpack).
//   - V [TK=32, HD=256] staged as packed E4M3 bytes via cp.async (zero FP8->BF16 unpack), with each
//     key's v_scale folded into P_scaled = P * v_scale before per-query E4M3 quantization of P_scaled.
//   - Total SMEM: ~14.6 KiB (<= v8Smem() = 19 KiB), enabling 4+ CTAs/SM on RTX 5090.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "flashnext_pages.cuh"
#include "flashnext_pdl.cuh"
#include "mma4.cuh"

namespace fn_attn_tc {

constexpr int NT = 128;
constexpr int TK = 32;
constexpr int HD = 256;
constexpr int QR = 16;
constexpr int Q_STRIDE = HD + 16;   // 272 bytes (16B aligned, bank-conflict free)
constexpr int V_STRIDE = HD + 16;   // 272 bytes (16B aligned, bank-conflict free)
constexpr int P_STRIDE = TK + 8;    // 40 bytes

__device__ __forceinline__ float tf_exp(float x) { return __expf(x); }
__device__ __forceinline__ long long kv8_row_bytes(int nkv) { return static_cast<long long>(nkv) * HD + 16; }

__device__ __forceinline__ uint32_t pack4_e4m3(float a0, float a1, float a2, float a3) {
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a0, a1), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(a2, a3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t cvt_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

template <bool PAGED>
__device__ __forceinline__ void attn_fused_fp8_tc_body(
        const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC,
        const uint8_t* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
        const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
        int H, int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg = {}) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    __shared__ __align__(16) uint8_t q_e4m3[QR][Q_STRIDE];
    __shared__ __align__(16) uint8_t v_codes[TK][V_STRIDE];
    __shared__ __align__(16) uint8_t p_e4m3[QR][P_STRIDE];
    __shared__ float q_sc[QR];
    __shared__ float v_sc[TK];
    __shared__ float ps_sc[QR];
    __shared__ float red_m[4][QR], red_l[4][QR], red_pm[4][QR];
    __shared__ int key_ids[TK];
    __shared__ long long key_at[PAGED ? TK : 1];

    const int r = gridDim.x - 1 - blockIdx.x, hk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    if (n <= 0) return;
    const int c_end = (n + CH - 1) / CH;
    const long long row_bytes = kv8_row_bytes(HK);

    // Quantize Q[0..G-1, 0..255] once into E4M3 SMEM + per-head float scale (4 warps x 4 rows = 16 rows).
    for (int wi = 0; wi < 4; ++wi) {
        const int i = warp * 4 + wi;
        float vals[8];
        float amax = 0.0f;
        if (i < G) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                Q + (static_cast<long long>(r) * H + hk * G + i) * HD + lane * 8));
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                vals[2 * k] = __uint_as_float(w[k] << 16);
                vals[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
                amax = fmaxf(amax, fmaxf(fabsf(vals[2 * k]), fabsf(vals[2 * k + 1])));
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) vals[k] = 0.0f;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
        if (lane == 0) q_sc[i] = sc;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&q_e4m3[i][lane * 8]);
        dst[0] = pack4_e4m3(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
        dst[1] = pack4_e4m3(vals[4] * inv, vals[5] * inv, vals[6] * inv, vals[7] * inv);
    }
    __syncthreads();

    const float qsc0 = q_sc[g];
    const float qsc1 = q_sc[g + 8];
    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[8][4] = {};

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[8][4] = {};
        const int tiles = min(n - start, CH);
        for (int t0 = 0; t0 < tiles; t0 += TK) {
            if (threadIdx.x < TK) {
                const int ki = start + t0 + threadIdx.x;
                const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
                key_ids[threadIdx.x] = key;
                if constexpr (PAGED) key_at[threadIdx.x] = page_row_bytes(pg, max(key, 0), pg.ptok, row_bytes);
            }
            __syncthreads();

            // Stage packed E4M3 V codes + per-key v_scale via cp.async while warps compute Q @ K^T.
            for (int e = threadIdx.x; e < TK * (HD / 16); e += NT) {
                const int k = e / (HD / 16), v = e % (HD / 16), key = key_ids[k];
                const long long at = (PAGED ? key_at[k] : static_cast<long long>(max(key, 0)) * row_bytes) + hk * HD + 16 * v;
                qmm_frag::cp16z(&v_codes[k][16 * v], VC + at, key >= 0);
            }
            if (threadIdx.x < TK) {
                const int key = key_ids[threadIdx.x];
                if (key >= 0) {
                    const long long at = (PAGED ? key_at[threadIdx.x] : static_cast<long long>(key) * row_bytes) + HK * HD + hk * 4;
                    qmm_frag::cp4(reinterpret_cast<unsigned char*>(v_sc + threadIdx.x), VC + at);
                } else {
                    v_sc[threadIdx.x] = 0.0f;
                }
            }
            qmm_frag::commit();

            // ---- (1) Q @ K^T via full-rate 628 TFLOPS mma4::mma_fp8 (8 k32 steps over HD=256) ----
            const int my_k = key_ids[warp * 8 + g];
            const long long k_base = my_k >= 0 ? (PAGED ? key_at[warp * 8 + g] : static_cast<long long>(my_k) * row_bytes) : 0;
            const uint8_t* krow = my_k >= 0 ? (KC + k_base + hk * HD) : nullptr;
            const float ksc = my_k >= 0 ? __ldg(reinterpret_cast<const float*>(KC + k_base + HK * HD + hk * 4)) : 0.0f;
            float s[4] = {};
#pragma unroll
            for (int ks = 0; ks < HD / 32; ++ks) {
                const int k0 = ks * 32 + 4 * t;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][k0]);
                a[1] = *reinterpret_cast<const uint32_t*>(&q_e4m3[g + 8][k0]);
                a[2] = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][k0 + 16]);
                a[3] = *reinterpret_cast<const uint32_t*>(&q_e4m3[g + 8][k0 + 16]);
                const uint32_t b0 = krow ? __ldg(reinterpret_cast<const uint32_t*>(krow + k0)) : 0u;
                const uint32_t b1 = krow ? __ldg(reinterpret_cast<const uint32_t*>(krow + k0 + 16)) : 0u;
                mma4::mma_fp8(s, a, b0, b1);
            }
            const float ksc0 = __shfl_sync(0xffffffffu, ksc, (2 * t) * 4);
            const float ksc1 = __shfl_sync(0xffffffffu, ksc, (2 * t + 1) * 4);
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = key_ids[warp * 8 + 2 * t + (e & 1)] >= 0;
                const float sc_e = ((e & 1) ? ksc1 : ksc0) * ((e >> 1) ? qsc1 : qsc0);
                s[e] = valid ? __fmul_rn(s[e], __fmul_rn(SCALE, sc_e)) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();  // red_m, v_codes, and v_sc are ready

            // ---- (2) Online softmax + fold v_scale into P_scaled + per-row amax for E4M3 P ----
            float next_m[2], alpha[2], rows_l[2], pmax[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows_l[h] = 0.0f;
                pmax[h] = 0.0f;
            }
            float pv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int k_idx = warp * 8 + 2 * t + (e & 1);
                const float p = s[e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[e], next_m[h]));
                rows_l[h] = __fadd_rn(rows_l[h], p);
                pv[e] = __fmul_rn(p, v_sc[k_idx]);
                pmax[h] = fmaxf(pmax[h], fabsf(pv[e]));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 1));
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 2));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 1));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 2));
                if (t == 0) {
                    red_l[warp][g + 8 * h] = rows_l[h];
                    red_pm[warp][g + 8 * h] = pmax[h];
                }
            }
            __syncthreads();

            float inv_p[2], psc_row[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
                const float pm = fmaxf(fmaxf(red_pm[0][row], red_pm[1][row]), fmaxf(red_pm[2][row], red_pm[3][row]));
                psc_row[h] = pm * (1.0f / 448.0f);
                inv_p[h] = pm > 0.0f ? (448.0f / pm) : 0.0f;
                if (warp == 0 && t == 0) ps_sc[row] = psc_row[h];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int k_idx = warp * 8 + 2 * t + (e & 1);
                p_e4m3[g + 8 * h][k_idx] = cvt_e4m3(__fmul_rn(pv[e], inv_p[h]));
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
            __syncthreads();

            // ---- (3) O += P_e4m3 @ V_e4m3 via full-rate 628 TFLOPS mma4::mma_fp8 (1 k32 step!) ----
            uint32_t ap[4];
            ap[0] = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][4 * t]);
            ap[1] = *reinterpret_cast<const uint32_t*>(&p_e4m3[g + 8][4 * t]);
            ap[2] = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][16 + 4 * t]);
            ap[3] = *reinterpret_cast<const uint32_t*>(&p_e4m3[g + 8][16 + 4 * t]);
            const int k0 = 4 * t;
            const int k1 = 16 + 4 * t;
            const float psc0 = ps_sc[g];
            const float psc1 = ps_sc[g + 8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int col = warp * 64 + q * 8 + g;
                const uint32_t b0 = static_cast<uint32_t>(v_codes[k0 + 0][col]) |
                                    (static_cast<uint32_t>(v_codes[k0 + 1][col]) << 8) |
                                    (static_cast<uint32_t>(v_codes[k0 + 2][col]) << 16) |
                                    (static_cast<uint32_t>(v_codes[k0 + 3][col]) << 24);
                const uint32_t b1 = static_cast<uint32_t>(v_codes[k1 + 0][col]) |
                                    (static_cast<uint32_t>(v_codes[k1 + 1][col]) << 8) |
                                    (static_cast<uint32_t>(v_codes[k1 + 2][col]) << 16) |
                                    (static_cast<uint32_t>(v_codes[k1 + 3][col]) << 24);
                float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma4::mma_fp8(ot, ap, b0, b1);
                o[q][0] = __fmaf_rn(ot[0], psc0, o[q][0]);
                o[q][1] = __fmaf_rn(ot[1], psc0, o[q][1]);
                o[q][2] = __fmaf_rn(ot[2], psc1, o[q][2]);
                o[q][3] = __fmaf_rn(ot[3], psc1, o[q][3]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    oo[q][2 * h + e] = __fmaf_rn(o[q][2 * h + e], bb, __fmul_rn(oo[q][2 * h + e], a));
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }

    __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long row = (static_cast<long long>(r) * H + hk * G + i) * HD;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                OUT[row + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][2 * h + e], ll[h]));
    }
#else
    (void)Q; (void)KC; (void)VC; (void)POS0; (void)PO; (void)IDS; (void)NKR; (void)SPR;
    (void)H; (void)HK; (void)G; (void)CH; (void)SCALE; (void)IDW; (void)QSA; (void)pg;
    __trap();
#endif
}

}  // namespace fn_attn_tc

extern "C" __global__ void __launch_bounds__(128, 3) fn_attn_fused_fp8_tc_sm120(
        const __nv_bfloat16* Q, const uint8_t* KC, const uint8_t* VC, const int* POS0, float* OUT,
        const int* IDS, const int* NKR, const int* SPR, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    fn_attn_tc::attn_fused_fp8_tc_body<false>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, H, HK, G, CH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128, 3) fn_attn_fused_fp8_tc_paged_sm120(
        const __nv_bfloat16* Q, const uint8_t* KC, const uint8_t* VC, const int* POS0, float* OUT,
        const int* IDS, const int* NKR, const int* SPR, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {
    flashnext_pdl::enter();
    fn_attn_tc::attn_fused_fp8_tc_body<true>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, H, HK, G, CH, SCALE, IDW, QSA, pg);
}

// ---- WP7-1: transposed exact-G=8 TK=64 Blackwell FP8 Tensor-Core QSA prefill (TF_FLASHNEXT_ATTN_FP8_TC_V2=1) ----
// Both GEMMs transposed so the G=8 head group is the exact n-dim (no QR=16 padding, half the QMMA.SF rows),
// TK=64 keys per tile, and the k_scale needs no warp shuffles:
//   S^T = K @ Q^T  (A = packed-E4M3 K rows straight from __ldg, B = q_e4m3)  ->  s[key][head]
//   O^T = V^T @ P^T (A = v_codes, B = p_e4m3)                                 ->  o[d][head]
// 16 accumulator floats (o[4][4]), zero ksc shuffles, static SMEM ~21.6 KiB -> 4 CTAs/SM on RTX 5090.
namespace fn_attn_tc_v2 {

constexpr int NT = 128;
constexpr int TK2 = 64;
constexpr int HD = 256;
constexpr int G8 = 8;
constexpr int Q_STRIDE = HD + 16;   // 272 bytes (16B aligned, bank-conflict free)
constexpr int V_STRIDE = HD + 16;   // 272 bytes (16B aligned, bank-conflict free)
constexpr int P2_STRIDE = TK2 + 8;  // 72 bytes

// 4x4 byte transpose across 4 adjacent g-lanes (sub = g & 3) via 1 bank-conflict-free LDS.32 + 2 SHFL + 2 PRMT.
// Returns [v_codes[k_base+0][col_base+sub], ..., v_codes[k_base+3][col_base+sub]] packed in uint32_t.
__device__ __forceinline__ uint32_t load_vt_col4(const uint8_t (*v_codes)[V_STRIDE], int k_base, int col_base, int sub) {
    const uint32_t r = *reinterpret_cast<const uint32_t*>(&v_codes[k_base + sub][col_base]);
    const uint32_t p = __shfl_xor_sync(0xffffffffu, r, 4);
    const uint32_t m = (sub & 1) == 0 ? __byte_perm(r, p, 0x6240u) : __byte_perm(p, r, 0x7351u);
    const uint32_t q = __shfl_xor_sync(0xffffffffu, m, 8);
    return (sub & 2) == 0 ? __byte_perm(m, q, 0x5410u) : __byte_perm(q, m, 0x7632u);
}

template <bool PAGED>
__device__ __forceinline__ void attn_fused_fp8_tc_v2_body(
        const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ KC,
        const uint8_t* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
        const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
        int H, int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg = {}) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    __shared__ __align__(16) uint8_t q_e4m3[G8][Q_STRIDE];
    __shared__ __align__(16) uint8_t v_codes[TK2][V_STRIDE];
    __shared__ __align__(16) uint8_t p_e4m3[G8][P2_STRIDE];
    __shared__ float q_sc[G8];
    __shared__ float v_sc[TK2];
    __shared__ float ps_sc[G8];
    __shared__ float red_m[4][G8], red_l[4][G8], red_pm[4][G8];
    __shared__ int key_ids[TK2];
    __shared__ long long key_at[PAGED ? TK2 : 1];

    const int r = gridDim.x - 1 - blockIdx.x, hk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    if (n <= 0) return;
    const long long row_bytes = fn_attn_tc::kv8_row_bytes(HK);

    // Quantize Q[0..G-1, 0..255] once into E4M3 SMEM + per-head float scale (4 warps x 2 rows = 8 rows).
    for (int wi = 0; wi < 2; ++wi) {
        const int i = warp * 2 + wi;
        if (i >= G) continue;
        float vals[8];
        float amax = 0.0f;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            Q + (static_cast<long long>(r) * H + hk * G + i) * HD + lane * 8));
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            vals[2 * k] = __uint_as_float(w[k] << 16);
            vals[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * k]), fabsf(vals[2 * k + 1])));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = amax > 0.0f ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = amax > 0.0f ? (448.0f / amax) : 0.0f;
        if (lane == 0) q_sc[i] = sc;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&q_e4m3[i][lane * 8]);
        dst[0] = fn_attn_tc::pack4_e4m3(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
        dst[1] = fn_attn_tc::pack4_e4m3(vals[4] * inv, vals[5] * inv, vals[6] * inv, vals[7] * inv);
    }
    __syncthreads();

    const float qsc0 = q_sc[2 * t];
    const float qsc1 = q_sc[2 * t + 1];
    (void)CH;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[4][4] = {};
    {  // single online-softmax pass over all n keys: no chunk level, so no oo/mm/ll
        for (int t0 = 0; t0 < n; t0 += TK2) {
            if (threadIdx.x < TK2) {
                const int ki = t0 + threadIdx.x;
                const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
                key_ids[threadIdx.x] = key;
                if constexpr (PAGED) key_at[threadIdx.x] = page_row_bytes(pg, max(key, 0), pg.ptok, row_bytes);
            }
            __syncthreads();

            // Stage packed E4M3 V codes + per-key v_scale via cp.async while warps compute K @ Q^T.
            for (int e = threadIdx.x; e < TK2 * (HD / 16); e += NT) {
                const int k = e / (HD / 16), v = e % (HD / 16), key = key_ids[k];
                const long long at = (PAGED ? key_at[k] : static_cast<long long>(max(key, 0)) * row_bytes) + hk * HD + 16 * v;
                qmm_frag::cp16z(&v_codes[k][16 * v], VC + at, key >= 0);
            }
            if (threadIdx.x < TK2) {
                const int key = key_ids[threadIdx.x];
                if (key >= 0) {
                    const long long at = (PAGED ? key_at[threadIdx.x] : static_cast<long long>(key) * row_bytes) + HK * HD + hk * 4;
                    qmm_frag::cp4(reinterpret_cast<unsigned char*>(v_sc + threadIdx.x), VC + at);
                } else {
                    v_sc[threadIdx.x] = 0.0f;
                }
            }
            qmm_frag::commit();

            // ---- (1) K @ Q^T via full-rate 628 TFLOPS mma4::mma_fp8 (8 k32 steps over HD=256) ----
            const int k_idx0 = warp * 16 + g;
            const int k_idx1 = k_idx0 + 8;
            const int my_k0 = key_ids[k_idx0];
            const int my_k1 = key_ids[k_idx1];
            const long long k_base0 = my_k0 >= 0 ? (PAGED ? key_at[k_idx0] : static_cast<long long>(my_k0) * row_bytes) : 0;
            const long long k_base1 = my_k1 >= 0 ? (PAGED ? key_at[k_idx1] : static_cast<long long>(my_k1) * row_bytes) : 0;
            const uint8_t* krow0 = my_k0 >= 0 ? (KC + k_base0 + hk * HD) : nullptr;
            const uint8_t* krow1 = my_k1 >= 0 ? (KC + k_base1 + hk * HD) : nullptr;
            const float ksc0 = my_k0 >= 0 ? __ldg(reinterpret_cast<const float*>(KC + k_base0 + HK * HD + hk * 4)) : 0.0f;
            const float ksc1 = my_k1 >= 0 ? __ldg(reinterpret_cast<const float*>(KC + k_base1 + HK * HD + hk * 4)) : 0.0f;
            float s[4] = {};
#pragma unroll
            for (int ks = 0; ks < HD / 32; ++ks) {
                const int k0 = ks * 32 + 4 * t;
                uint32_t a[4];
                a[0] = krow0 ? __ldg(reinterpret_cast<const uint32_t*>(krow0 + k0)) : 0u;
                a[1] = krow1 ? __ldg(reinterpret_cast<const uint32_t*>(krow1 + k0)) : 0u;
                a[2] = krow0 ? __ldg(reinterpret_cast<const uint32_t*>(krow0 + k0 + 16)) : 0u;
                a[3] = krow1 ? __ldg(reinterpret_cast<const uint32_t*>(krow1 + k0 + 16)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][k0 + 16]);
                mma4::mma_fp8(s, a, b0, b1);
            }
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = (e & 2) ? (my_k1 >= 0) : (my_k0 >= 0);
                const float sc_e = ((e & 1) ? qsc1 : qsc0) * ((e & 2) ? ksc1 : ksc0);
                s[e] = valid ? __fmul_rn(s[e], __fmul_rn(SCALE, sc_e)) : -INFINITY;
                tile_m[e & 1] = fmaxf(tile_m[e & 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 4));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 8));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 16));
                if (g == 0) red_m[warp][2 * t + h] = tile_m[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();  // red_m, v_codes, and v_sc are ready

            // ---- (2) Online softmax + fold v_scale into P_scaled + per-row amax for E4M3 P ----
            float next_m[2], alpha[2], rows_l[2], pmax[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 2 * t + h;
                const float tm = fmaxf(fmaxf(red_m[0][head], red_m[1][head]), fmaxf(red_m[2][head], red_m[3][head]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : fn_attn_tc::tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows_l[h] = 0.0f;
                pmax[h] = 0.0f;
            }
            float pv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e & 1;
                const float p = s[e] == -INFINITY ? 0.0f : fn_attn_tc::tf_exp(__fsub_rn(s[e], next_m[h]));
                rows_l[h] = __fadd_rn(rows_l[h], p);
                pv[e] = __fmul_rn(p, v_sc[(e & 2) ? k_idx1 : k_idx0]);
                pmax[h] = fmaxf(pmax[h], fabsf(pv[e]));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 4));
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 8));
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 16));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 4));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 8));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 16));
                if (g == 0) {
                    red_l[warp][2 * t + h] = rows_l[h];
                    red_pm[warp][2 * t + h] = pmax[h];
                }
            }
            __syncthreads();

            float inv_p[2], psc_row[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = 2 * t + h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][head], red_l[1][head]), red_l[2][head]), red_l[3][head]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
                const float pm = fmaxf(fmaxf(red_pm[0][head], red_pm[1][head]), fmaxf(red_pm[2][head], red_pm[3][head]));
                psc_row[h] = pm * (1.0f / 448.0f);
                inv_p[h] = pm > 0.0f ? (448.0f / pm) : 0.0f;
                if (warp == 0 && g == 0) ps_sc[head] = psc_row[h];
            }
            p_e4m3[2 * t][k_idx0] = fn_attn_tc::cvt_e4m3(__fmul_rn(pv[0], inv_p[0]));
            p_e4m3[2 * t + 1][k_idx0] = fn_attn_tc::cvt_e4m3(__fmul_rn(pv[1], inv_p[1]));
            p_e4m3[2 * t][k_idx1] = fn_attn_tc::cvt_e4m3(__fmul_rn(pv[2], inv_p[0]));
            p_e4m3[2 * t + 1][k_idx1] = fn_attn_tc::cvt_e4m3(__fmul_rn(pv[3], inv_p[1]));
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e & 1]);
            __syncthreads();

            // ---- (3) O^T = V^T @ P^T via full-rate 628 TFLOPS mma4::mma_fp8 (2 k32 steps over TK=64) ----
            const float psc0 = ps_sc[2 * t];
            const float psc1 = ps_sc[2 * t + 1];
            const uint32_t bp0_0 = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][4 * t]);
            const uint32_t bp1_0 = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][16 + 4 * t]);
            const uint32_t bp0_1 = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][32 + 4 * t]);
            const uint32_t bp1_1 = *reinterpret_cast<const uint32_t*>(&p_e4m3[g][48 + 4 * t]);
            const int g_hi = g & 4;
            const int sub = g & 3;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int col_base0 = warp * 64 + q * 16 + g_hi;
                const int col_base1 = col_base0 + 8;
                float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                {
                    const int k0 = 4 * t;
                    const int k1 = 16 + 4 * t;
                    uint32_t a[4] = {
                        load_vt_col4(v_codes, k0, col_base0, sub),
                        load_vt_col4(v_codes, k0, col_base1, sub),
                        load_vt_col4(v_codes, k1, col_base0, sub),
                        load_vt_col4(v_codes, k1, col_base1, sub),
                    };
                    mma4::mma_fp8(ot, a, bp0_0, bp1_0);
                }
                {
                    const int k0 = 32 + 4 * t;
                    const int k1 = 48 + 4 * t;
                    uint32_t a[4] = {
                        load_vt_col4(v_codes, k0, col_base0, sub),
                        load_vt_col4(v_codes, k0, col_base1, sub),
                        load_vt_col4(v_codes, k1, col_base0, sub),
                        load_vt_col4(v_codes, k1, col_base1, sub),
                    };
                    mma4::mma_fp8(ot, a, bp0_1, bp1_1);
                }
                o[q][0] = __fmaf_rn(ot[0], psc0, o[q][0]);
                o[q][1] = __fmaf_rn(ot[1], psc1, o[q][1]);
                o[q][2] = __fmaf_rn(ot[2], psc0, o[q][2]);
                o[q][3] = __fmaf_rn(ot[3], psc1, o[q][3]);
            }
            __syncthreads();
        }
    }

    __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = 2 * t + h;
        if (head >= G) continue;
        const long long row = (static_cast<long long>(r) * H + hk * G8 + head) * HD;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const long long d0 = static_cast<long long>(warp) * 64 + q * 16 + g;
            OUT[row + d0] = __float2bfloat16_rn(__fdiv_rn(o[q][h], l[h]));
            OUT[row + d0 + 8] = __float2bfloat16_rn(__fdiv_rn(o[q][h + 2], l[h]));
        }
    }
#else
    (void)Q; (void)KC; (void)VC; (void)POS0; (void)PO; (void)IDS; (void)NKR; (void)SPR;
    (void)H; (void)HK; (void)G; (void)CH; (void)SCALE; (void)IDW; (void)QSA; (void)pg;
    __trap();
#endif
}

}  // namespace fn_attn_tc_v2

extern "C" __global__ void __launch_bounds__(128, 4) fn_attn_fused_fp8_tc_v2_sm120(
        const __nv_bfloat16* Q, const uint8_t* KC, const uint8_t* VC, const int* POS0, float* OUT,
        const int* IDS, const int* NKR, const int* SPR, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA) {
    flashnext_pdl::enter();
    fn_attn_tc_v2::attn_fused_fp8_tc_v2_body<false>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, H, HK, G, CH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128, 4) fn_attn_fused_fp8_tc_v2_paged_sm120(
        const __nv_bfloat16* Q, const uint8_t* KC, const uint8_t* VC, const int* POS0, float* OUT,
        const int* IDS, const int* NKR, const int* SPR, int H, int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {
    flashnext_pdl::enter();
    fn_attn_tc_v2::attn_fused_fp8_tc_v2_body<true>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, H, HK, G, CH, SCALE, IDW, QSA, pg);
}
