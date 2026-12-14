// Wave 5 WP5-4: Blackwell sm_120a W4A8 MoE down_proj (MXFP8 E4M3 activations x NVFP4 weights -> QMMA.SF.16832).
//
// Weights stay in Nvfp4Experts' native packed layout ([E][n/32][k/32][36 uint4]); zero repacking.
// SwiGLU BF16 activations are quantized once per pass by tf_nvfp4_w4a8_quant_x_sm120 into E4M3 codes
// in the exact {0,2,1,3} nibble order of the packed weights + 1 UE8M0 scale byte per k32 group.
// Inside tf_nvfp4_w4a8_down_f32_sm120, each lane directly loads its 4 weight uint32s (ZERO shuffles!),
// decodes e2m1x2 -> f16x2 via hardware cvt.rn.f16x2.e2m1x2, scales the h=0 and h=1 16-element blocks
// by their exact E4M3 block scales normalized to a shared per-k32 UE8M0 exponent eb, converts to E4M3x2,
// and executes full-rate 628 TFLOPS tf_common::mma_mx_e4m3 (QMMA.SF.16832.F32.E4M3.E4M3.E8).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "common/block_scale_mma.cuh"
#include "experts.cuh"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#include <cuda_fp4.h>
#define TF_W4A8_NATIVE 1
#else
#define TF_W4A8_NATIVE 0
#endif

namespace tf_w4a8 {

constexpr int WM = 4;                  // M warps: 32 rows each
constexpr int WN = 2;                  // N warps: one 32-column block each
constexpr int BM = 32 * WM;            // 128 rows per pass
constexpr int THREADS = WM * WN * 32;  // 256
constexpr int STAGES = 4;              // 4-stage cp.async pipeline (~21.5 KiB SMEM -> 4 CTAs/SM)
constexpr int BLK4 = 36;               // uint4 per (column block, k32 group): 32 code quads + 4 scale quads
constexpr int RT = 2;                  // m16 tiles per M-warp

struct Stage {
    uint4 a[BM * 2];      // 128 rows x 32 bytes E4M3 = 4096 B
    uint8_t sa[BM];       // 128 UE8M0 scale bytes (1 per row for this k32 group)
    uint4 w[WN][BLK4];    // 2 column blocks x 36 uint4 = 1152 B
};

__device__ __forceinline__ float max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

// ceil(log2(max(amax, 1e-30) / 448)) clamped to [-126, 126] so 2^e and 2^-e are normal IEEE floats.
__device__ __forceinline__ int ue8m0_exp(float amax) {
    const float p = fmaxf(amax, 1e-30f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(p);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    return e;
}

__device__ __forceinline__ float pow2_neg(int e) {
    return __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
}

__device__ __forceinline__ void unpack8_bf16(const uint4& v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint32_t pack4_e4m3(float a0, float a1, float a2, float a3) {
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a0, a1), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(a2, a3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t clean_e4m3_byte(uint32_t b) {
    b &= 0x7Fu;
    return (b == 0x7Fu) ? 0x7Eu : b;
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

#if TF_W4A8_NATIVE
// Hardware Blackwell sm_120a e2m1x2 -> f16x2 decode (low nibble -> .x, high nibble -> .y).
__device__ __forceinline__ __half2 e2m1x2_to_h2(uint32_t byte_pair) {
    const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_pair & 0xFFu), __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&r);
}

// Convert 4 packed NVFP4 nibbles (two bytes b_lo, b_hi) scaled by h2 scale into 4 packed E4M3 bytes.
__device__ __forceinline__ uint32_t fp4_quad_to_e4m3(uint32_t b_lo, uint32_t b_hi, __half2 sc) {
    const __half2 v0 = __hmul2(e2m1x2_to_h2(b_lo), sc);
    const __half2 v1 = __hmul2(e2m1x2_to_h2(b_hi), sc);
    const uint16_t c0 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(v0), __NV_SATFINITE, __NV_E4M3);
    const uint16_t c1 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(v1), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16);
}
#endif

}  // namespace tf_w4a8

// Quantize BF16 rows [rows, K] (stride ldx) -> MXFP8 E4M3 codes [rows, K] in {0,2,1,3} nibble order + UE8M0 sa [rows, K/32].
// One warp per row (8 rows per 256-thread CTA); each lane processes one or more k32 groups independently.
extern "C" __global__ void __launch_bounds__(256)
    tf_nvfp4_w4a8_quant_x_sm120(const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K,
                                uint8_t* __restrict__ codes, uint8_t* __restrict__ sa) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int kg = K >> 5;
    const uint4* src_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    uint32_t* dst_row = reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(row) * K);
    uint8_t* sa_row = sa + static_cast<size_t>(row) * kg;
    for (int g = lane; g < kg; g += 32) {
        float f[32];
        tf_w4a8::unpack8_bf16(__ldg(src_row + g * 4 + 0), f + 0);
        tf_w4a8::unpack8_bf16(__ldg(src_row + g * 4 + 1), f + 8);
        tf_w4a8::unpack8_bf16(__ldg(src_row + g * 4 + 2), f + 16);
        tf_w4a8::unpack8_bf16(__ldg(src_row + g * 4 + 3), f + 24);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = tf_w4a8::max_nan(amax, fabsf(f[i]));
        const int e = tf_w4a8::ue8m0_exp(amax);
        const float inv = tf_w4a8::pow2_neg(e);
        sa_row[g] = static_cast<uint8_t>(e + 127);
        uint32_t* out32 = dst_row + g * 8;
        // Store each 4-element chunk in {0, 2, 1, 3} order to match Nvfp4Experts' zero-shuffle B layout.
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int base = c * 4;
            out32[c] = tf_w4a8::pack4_e4m3(f[base + 0] * inv, f[base + 2] * inv,
                                           f[base + 1] * inv, f[base + 3] * inv);
        }
    }
}

// W4A8 down_f32 MoE prompt tile (same ABI & epilogue as tf_nvfp4_fact128_down_f32 / tf_nvfp4_w4a4_down_f32_sm120).
extern "C" __global__ void __launch_bounds__(tf_w4a8::THREADS, 2)
    tf_nvfp4_w4a8_down_f32_sm120(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, int slots,
                                 const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                 const int* __restrict__ items, const int* __restrict__ counts,
                                 const int* __restrict__ members, void* __restrict__ out, int N, int skip) {
#if TF_W4A8_NATIVE
    __shared__ __align__(16) tf_w4a8::Stage st[tf_w4a8::STAGES];
    const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, warp = tid >> 5;
    const int wm = warp & (tf_w4a8::WM - 1), wn = warp / tf_w4a8::WM;
    const int groups = (NB + tf_w4a8::WN - 1) / tf_w4a8::WN;
    const int it = blockIdx.x / groups, cg = blockIdx.x - it * groups;
    if (it >= __ldg(counts)) return;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) return;
    const int cb = cg * tf_w4a8::WN + wn;
    const bool col_ok = cb < NB;
    const size_t row_code_bytes = static_cast<size_t>(KG) * 32;
    const size_t row_scale_bytes = static_cast<size_t>(KG);
    const uint4* wsrc[tf_w4a8::WN];
#pragma unroll
    for (int w = 0; w < tf_w4a8::WN; ++w)
        wsrc[w] = W + (static_cast<size_t>(e) * NB + min(cg * tf_w4a8::WN + w, NB - 1)) * static_cast<size_t>(KG) * tf_w4a8::BLK4;
    const int arow = tid >> 1, half = tid & 1;

    for (int r0 = 0; r0 < cnt; r0 += tf_w4a8::BM) {
        const int left = cnt - r0;
        const uint8_t* a_src = nullptr;
        const uint8_t* s_src = nullptr;
        if (arow < left) {
            const int pr = __ldg(members + first + r0 + arow);
            a_src = xc + static_cast<size_t>(slots ? pr / slots : pr) * row_code_bytes + half * 16;
        }
        if (tid < tf_w4a8::BM && tid < left) {
            const int pr = __ldg(members + first + r0 + tid);
            s_src = xs + static_cast<size_t>(slots ? pr / slots : pr) * row_scale_bytes;
        }
        auto load = [&](int stage, int kg_idx) {
            tf_w4a8::Stage& s = st[stage];
            if (a_src) tf_common::cp16(&s.a[arow * 2 + (half ^ ((arow >> 2) & 1))], a_src + kg_idx * 32);
            if (tid < tf_w4a8::BM) s.sa[tid] = s_src ? __ldg(s_src + kg_idx) : 0x7Fu;
            uint4* wd = &s.w[0][0];
            if (tid < tf_w4a8::WN * tf_w4a8::BLK4) {
                const int w = tid / tf_w4a8::BLK4;
                tf_common::cp16(wd + tid, wsrc[w] + static_cast<size_t>(kg_idx) * tf_w4a8::BLK4 + (tid - w * tf_w4a8::BLK4));
            }
        };

        float acc[1][tf_w4a8::RT][NTW][4];
#pragma unroll
        for (int i = 0; i < tf_w4a8::RT; ++i)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
                acc[0][i][j][0] = acc[0][i][j][1] = acc[0][i][j][2] = acc[0][i][j][3] = 0.0f;

#pragma unroll
        for (int s = 0; s < tf_w4a8::STAGES - 1; ++s) {
            if (s < KG) load(s, s);
            tf_common::cp_commit();
        }
        const bool live = col_ok && wm * 32 < left;
        for (int step = 0; step < KG; ++step) {
            tf_common::cp_wait<tf_w4a8::STAGES - 2>();
            __syncthreads();
            if (step + tf_w4a8::STAGES - 1 < KG)
                load((step + tf_w4a8::STAGES - 1) % tf_w4a8::STAGES, step + tf_w4a8::STAGES - 1);
            tf_common::cp_commit();
            if (!live) continue;
            const tf_w4a8::Stage& s = st[step % tf_w4a8::STAGES];

            uint32_t a[tf_w4a8::RT][4], sa[tf_w4a8::RT];
#pragma unroll
            for (int i = 0; i < tf_w4a8::RT; ++i) {
                const int row0 = wm * 32 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int swz = (gq >> 2) & 1;
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + swz]);
                const uint32_t* p0b = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + (1 ^ swz)]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + swz]);
                const uint32_t* p1b = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + (1 ^ swz)]);
                a[i][0] = v0 ? p0[t] : 0u;
                a[i][1] = v1 ? p1[t] : 0u;
                a[i][2] = v0 ? p0b[t] : 0u;
                a[i][3] = v1 ? p1b[t] : 0u;
                const int srow = wm * 32 + i * 16 + gq + ((t & 1) << 3);
                sa[i] = srow < left ? static_cast<uint32_t>(s.sa[srow]) : 0x7Fu;
            }

            const uint4 wv = s.w[wn][lane];
            const uint4 sv = s.w[wn][32 + (gq >> 1)];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                const uint32_t w = comp(wv, j);
                const int bp = (j & 1) * 2 + (gq & 1);
                const uint32_t s0_b = tf_w4a8::clean_e4m3_byte((comp(sv, j >> 1) >> (8 * bp)) & 0xFFu);
                const uint32_t s1_b = tf_w4a8::clean_e4m3_byte((comp(sv, 2 + (j >> 1)) >> (8 * bp)) & 0xFFu);
                const float sf0 = tf_w4a8::e4m3_byte_to_f32(s0_b);
                const float sf1 = tf_w4a8::e4m3_byte_to_f32(s1_b);
                const int eb = tf_w4a8::ue8m0_exp(6.0f * fmaxf(sf0, sf1));
                const float inv_eb = tf_w4a8::pow2_neg(eb);
                const __half2 f0_h2 = __float2half2_rn(sf0 * inv_eb);
                const __half2 f1_h2 = __float2half2_rn(sf1 * inv_eb);
                const uint32_t b[2] = {
                    tf_w4a8::fp4_quad_to_e4m3(w, w >> 16, f0_h2),
                    tf_w4a8::fp4_quad_to_e4m3(w >> 8, w >> 24, f1_h2),
                };
                const uint32_t sb = static_cast<uint32_t>(eb + 127);
#pragma unroll
                for (int i = 0; i < tf_w4a8::RT; ++i)
                    tf_common::mma_mx_e4m3(acc[0][i][j], a[i], b, sa[i], sb);
            }
        }
        tf_common::cp_wait<0>();
        __syncthreads();
        if (live) {
            const float gs = __ldg(scale + e);
#pragma unroll
            for (int i = 0; i < tf_w4a8::RT; ++i) {
                const int row0 = wm * 32 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int pr0 = v0 ? __ldg(members + first + r0 + row0) : 0;
                const int pr1 = v1 ? __ldg(members + first + r0 + row1) : 0;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    acc[0][i][j][0] *= gs;
                    acc[0][i][j][1] *= gs;
                    acc[0][i][j][2] *= gs;
                    acc[0][i][j][3] *= gs;
                }
                epilogue<0, 1, tf_w4a8::RT>(acc, i, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, 0.0f);
            }
        }
    }
#else
    (void)xc; (void)xs; (void)slots; (void)W; (void)scale; (void)KG; (void)NB;
    (void)items; (void)counts; (void)members; (void)out; (void)N; (void)skip;
    __trap();
#endif
}

// Wave 6e WP7-2: v2 down_f32 tile, same ABI & bits as tf_nvfp4_w4a8_down_f32_sm120. WM=2 RN=4
// (BM=128 BN=128, RT=4) amortizes each weight decode over 4 QMMA.SF and reads xc once per (cg, CTA)
// instead of per 32-col block, and swaps the per-j scalar float scale math for the fast hardware
// decode: cob-(b2, s0_b | (s1_b << 8)) with __nv_cvt_fp8x2_to_halfraw2 + two constant-cache LUTs
// (eb_sb_lut, inv_eb_lut) = e4M V1 for every (s0_b, s1_b) in 0x00..0x7E. Same result, faster decode.
namespace tf_w4a8_v2 {

constexpr int WM = 2;                  // M warps: 64 rows each
constexpr int WN = 4;                 // N warps: one 32-column block each -> BN = 128 cols
constexpr int BM = 64 * WM;           // 128 rows per pass
constexpr int THREADS = WM * WN * 32; // 256
constexpr int STAGES = 3;            // 3-stage cp.async pipeline (6,528 B / stage, 19,584 B -> 4 CTAs/SM)
constexpr int BLK4 = 36;             // uint4 per (column block, k32 group)
constexpr int RT = 4;                // m16 tiles per M-warp (64 rows)

struct Stage {
    uint4 a[BM * 2];      // 128 rows x 32 bytes = 4096 B
    uint8_t sa[BM];       // 128 UE8M0 scale bytes
    uint4 w[WN][BLK4];   // 4 column blocks x 36 uint4 = 2304 B
};

// sb byte for the s0 > s1 = max pair byte (unsigned-compare max, both 0x7F-cleared):
// eb_sb_lut[m] = ue8m0_exp(6.0f * e4m3(m)) + 127, entries 0..127 (values 1, 114..130).
__constant__ uint8_t eb_sb_lut[128] = { 1, 114, 113, 114, 114, 115, 115, 115, 115, 115, 116, 116, 116, 116, 116, 116, 116, 116, 117, 117, 117, 117, 117, 117, 117, 117, 118, 118, 118, 118, 118, 118, 118, 118, 119, 119, 119, 119, 119, 119, 119, 119, 120, 120, 120, 120, 120, 120, 120, 120, 121, 121, 121, 121, 121, 121, 121, 121, 122, 122, 122, 122, 122, 122, 122, 122, 123, 123, 123, 123, 123, 123, 123, 123, 124, 124, 124, 124, 124, 124, 124, 124, 125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126, 127, 127, 127, 127, 127, 127, 127, 127, 128, 128, 128, 128, 128, 128, 128, 128, 129, 129, 129, 129, 129, 129, 129, 129, 130, 130, 130, 130, 130, 130 };

// inv_eb_lut[m] = inv_eb_h[m] = ceil(log2(m)) = ceil(log2(6 * e4m3(m) / 448)); entry 0 (both-zero scales,
// where 6*max would overflow) reads +0x0000 so sh * 0 = +0, same as V1's e4m3 round-trip.
__constant__ unsigned short inv_eb_lut[128] = {
    0x0000, 0x7000, 0x6C00, 0x6C00, 0x6C00, 0x6C00, 0x6C00, 0x6C00, 0x6C00, 0x6C00, 0x6800, 0x6800,
    0x6800, 0x6800, 0x6800, 0x6800, 0x6800, 0x6800, 0x6400, 0x6400, 0x6400, 0x6400, 0x6400, 0x6400,
    0x6400, 0x6400, 0x6000, 0x6000, 0x6000, 0x6000, 0x6000, 0x6000, 0x6000, 0x6000, 0x5C00, 0x5C00,
    0x5C00, 0x5C00, 0x5C00, 0x5C00, 0x5C00, 0x5C00, 0x5800, 0x5800, 0x5800, 0x5800, 0x5800, 0x5800,
    0x5800, 0x5800, 0x5400, 0x5400, 0x5400, 0x5400, 0x5400, 0x5400, 0x5400, 0x5400, 0x5000, 0x5000,
    0x5000, 0x5000, 0x5000, 0x5000, 0x5000, 0x5000, 0x4C00, 0x4C00, 0x4C00, 0x4C00, 0x4C00, 0x4C00,
    0x4C00, 0x4C00, 0x4800, 0x4800, 0x4800, 0x4800, 0x4800, 0x4800, 0x4800, 0x4800, 0x4400, 0x4400,
    0x4400, 0x4400, 0x4400, 0x4400, 0x4400, 0x4400, 0x4000, 0x4000, 0x4000, 0x4000, 0x4000, 0x4000,
    0x4000, 0x4000, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3800, 0x3800,
    0x3800, 0x3800, 0x3800, 0x3800, 0x3800, 0x3800, 0x3400, 0x3400, 0x3400, 0x3400, 0x3400, 0x3400,
    0x3400, 0x3400, 0x3000, 0x3000, 0x3000, 0x3000, 0x3000, 0x3000,
};

// half(2^-eb(m)) as an __half2 (__half2_raw u16 fields: hi, lo), built per clean byte pair.
__device__ __forceinline__ __half2 invEbh2(uint8_t m) {
    const unsigned short b2[2] = {inv_eb_lut[m], inv_eb_lut[m]};
    __half2_raw r = {b2[1], b2[0]};
    return *reinterpret_cast<const __half2*>(&r);
}

}  // namespace tf_w4a8_v2

extern "C" __global__ void __launch_bounds__(tf_w4a8_v2::THREADS, 2)
    tf_nvfp4_w4a8_down_f32_v2_sm120(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, int slots,
                                     const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                     const int* __restrict__ items, const int* __restrict__ counts,
                                     const int* __restrict__ members, void* __restrict__ out, int N, int skip) {
#if TF_W4A8_NATIVE
    __shared__ __align__(16) tf_w4a8_v2::Stage st[tf_w4a8_v2::STAGES];
    const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, warp = tid >> 5;
    const int wm = warp & (tf_w4a8_v2::WM - 1), wn = warp / tf_w4a8_v2::WM;
    const int groups = (NB + tf_w4a8_v2::WN - 1) / tf_w4a8_v2::WN;
    const int it = blockIdx.x / groups, cg = blockIdx.x - it * groups;
    if (it >= __ldg(counts)) return;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) return;
    const int cb = cg * tf_w4a8_v2::WN + wn;
    const bool col_ok = cb < NB;
    const size_t row_code_bytes = static_cast<size_t>(KG) * 32;
    const size_t row_scale_bytes = static_cast<size_t>(KG);
    const uint4* wsrc[tf_w4a8_v2::WN];
#pragma unroll
    for (int w = 0; w < tf_w4a8_v2::WN; ++w)
        wsrc[w] = W + (static_cast<size_t>(e) * NB + min(cg * tf_w4a8_v2::WN + w, NB - 1)) * static_cast<size_t>(KG) * tf_w4a8_v2::BLK4;
    const int arow = tid >> 1, half = tid & 1;

    for (int r0 = 0; r0 < cnt; r0 += tf_w4a8_v2::BM) {
        const int left = cnt - r0;
        const uint8_t* a_src = nullptr;
        const uint8_t* s_src = nullptr;
        if (arow < left) {
            const int pr = __ldg(members + first + r0 + arow);
            a_src = xc + static_cast<size_t>(slots ? pr / slots : pr) * row_code_bytes + half * 16;
        }
        if (tid < tf_w4a8_v2::BM && tid < left) {
            const int pr = __ldg(members + first + r0 + tid);
            s_src = xs + static_cast<size_t>(slots ? pr / slots : pr) * row_scale_bytes;
        }
        auto load = [&](int stage, int kg_idx) {
            tf_w4a8_v2::Stage& s = st[stage];
            if (a_src) tf_common::cp16(&s.a[arow * 2 + (half ^ ((arow >> 2) & 1))], a_src + kg_idx * 32);
            if (tid < tf_w4a8_v2::BM) s.sa[tid] = s_src ? __ldg(s_src + kg_idx) : 0x7Fu;
            uint4* wd = &s.w[0][0];
            if (tid < tf_w4a8_v2::WN * tf_w4a8_v2::BLK4) {  // 144 < THREADS: one cp16 each
                const int w = tid / tf_w4a8_v2::BLK4, lane_w = tid - w * tf_w4a8_v2::BLK4;
                tf_common::cp16(wd + tid, wsrc[w] + static_cast<size_t>(kg_idx) * tf_w4a8_v2::BLK4 + lane_w);
            }
        };

        float acc[1][tf_w4a8_v2::RT][NTW][4];
#pragma unroll
        for (int i = 0; i < tf_w4a8_v2::RT; ++i)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
                acc[0][i][j][0] = acc[0][i][j][1] = acc[0][i][j][2] = acc[0][i][j][3] = 0.0f;

#pragma unroll
        for (int s = 0; s < tf_w4a8_v2::STAGES - 1; ++s) {
            if (s < KG) load(s, s);
            tf_common::cp_commit();
        }
        const bool live = col_ok && wm * 64 < left;
        for (int step = 0; step < KG; ++step) {
            tf_common::cp_wait<tf_w4a8_v2::STAGES - 2>();
            __syncthreads();
            if (step + tf_w4a8_v2::STAGES - 1 < KG)
                load((step + tf_w4a8_v2::STAGES - 1) % tf_w4a8_v2::STAGES, step + tf_w4a8_v2::STAGES - 1);
            tf_common::cp_commit();
            if (!live) continue;
            const tf_w4a8_v2::Stage& s = st[step % tf_w4a8_v2::STAGES];

            uint32_t a[tf_w4a8_v2::RT][4], sa[tf_w4a8_v2::RT];
#pragma unroll
            for (int i = 0; i < tf_w4a8_v2::RT; ++i) {
                const int row0 = wm * 64 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int swz = (gq >> 2) & 1;
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + swz]);
                const uint32_t* p0b = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + (1 ^ swz)]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + swz]);
                const uint32_t* p1b = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + (1 ^ swz)]);
                a[i][0] = v0 ? p0[t] : 0u;
                a[i][1] = v1 ? p1[t] : 0u;
                a[i][2] = v0 ? p0b[t] : 0u;
                a[i][3] = v1 ? p1b[t] : 0u;
                const int srow = wm * 64 + i * 16 + gq + ((t & 1) << 3);
                sa[i] = srow < left ? static_cast<uint32_t>(s.sa[srow]) : 0x7Fu;
            }

            const uint4 wv = s.w[wn][lane];
            const uint4 sv = s.w[wn][32 + (gq >> 1)];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                const uint32_t w = comp(wv, j);
                const int bp = (j & 1) * 2 + (gq & 1);
                const uint32_t s0_b = tf_w4a8::clean_e4m3_byte((comp(sv, j >> 1) >> (8 * bp)) & 0xFFu);
                const uint32_t s1_b = tf_w4a8::clean_e4m3_byte((comp(sv, 2 + (j >> 1)) >> (8 * bp)) & 0xFFu);
                // Fast hardware decode: one cvt for the byte pair, both scaled by one constant-cache half.
                const uint32_t m_b = s0_b > s1_b ? s0_b : s1_b;
                const __nv_fp8x2_storage_t pair = static_cast<__nv_fp8x2_storage_t>(s0_b) |
                                                  (static_cast<__nv_fp8x2_storage_t>(s1_b) << 8);
                const __half2_raw sh_raw = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
                const __half2 sh = *reinterpret_cast<const __half2*>(&sh_raw);
                const __half2 scaled = __hmul2(sh, tf_w4a8_v2::invEbh2(m_b));
                const uint32_t b[2] = {
                    tf_w4a8::fp4_quad_to_e4m3(w, w >> 16, scaled),
                    tf_w4a8::fp4_quad_to_e4m3(w >> 8, w >> 24, scaled),
                };
                const uint32_t sb = tf_w4a8_v2::eb_sb_lut[m_b];
#pragma unroll
                for (int i = 0; i < tf_w4a8_v2::RT; ++i)
                    tf_common::mma_mx_e4m3(acc[0][i][j], a[i], b, sa[i], sb);
            }
        }
        tf_common::cp_wait<0>();
        __syncthreads();
        if (live) {
            const float gs = __ldg(scale + e);
#pragma unroll
            for (int i = 0; i < tf_w4a8_v2::RT; ++i) {
                const int row0 = wm * 64 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int pr0 = v0 ? __ldg(members + first + r0 + row0) : 0;
                const int pr1 = v1 ? __ldg(members + first + r0 + row1) : 0;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    acc[0][i][j][0] *= gs;
                    acc[0][i][j][1] *= gs;
                    acc[0][i][j][2] *= gs;
                    acc[0][i][j][3] *= gs;
                }
                epilogue<0, 1, tf_w4a8_v2::RT>(acc, i, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, 0.0f);
            }
        }
    }
#else
    (void)xc; (void)xs; (void)slots; (void)W; (void)scale; (void)KG; (void)NB;
    (void)items; (void)counts; (void)members; (void)out; (void)N; (void)skip;
    __trap();
#endif
}
