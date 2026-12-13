// WP6-7: the two standalone sm_120a fused read-out kernels of the Wave-6B HC fuse.
//
// Kernel 1, fn_hc_up_mix_fused_sm120, fuses `HC up` (the [8192, 256] MXFP8
// projection of the reduced act) with fn_hc_dense_mix8 (the stream sum, the
// /SS and the XSM group sums), removing 81 of the round's launches and the
// 21.2 MB/rd s.hc_up write + read. The up weight is packed stream-interleaved
// (see cuda_hc_w6.zig): [D/32 CTAs, SS streams, 4 n8 tiles, 8 groups of 32,
// 32 lanes x 8 B], E4M3 codes with one UE8M0 group-32 scale per row, 8
// scales per (cta, stream) row. act ([M, 256] bf16) lands once in SMEM
// (8448 B at a 264-bf16 row stride, 4-bank row skew), the weight streams with
// cp.async.cg + L2::evict_first, and the HMMA.16816 column products are
// widened and folded with the dense_mix8 math in registers. 42240 B SMEM,
// 128 threads, grid (D/32, 1, 1) = (64, 1, 1).
//
// Kernel 2, fn_hc_down_bn16_sk8_mxfp8, re-tiles the HC down MXFP8 GEMM
// (N=260, K=8192) as BN=16 (17 N tiles) x SK=8 (1024 k each, 2-stage
// double-buffered 4 x 256-k pipeline) = 136 CTAs (one wave on 170 SMs),
// versus 72 at BN=32, SK=8; the FP32 partials [8, M, 260] stay L2-resident
// (~67 KiB at M=16). It is deliberately non-cluster to dodge the SM120
// cluster co-scheduling limits, and it reads the WP5-6 qmmf
// packCodes/packScales buffers unchanged. fn_hc_reduce_act_sk8_q4 then folds
// the 8 slices into ACT, INJ and XS with the fn_hc_reduce_act_sk1_q4 body
// and the exact SK=8 qmmf f32 semantics (serial fadd over 8 slices,
// rbf(fdiv(rbf(v), S)), bsilu / 2*bsig) -> 0-ULP bit-identical to baseline.
//
// Math parity: the A fragments are the a_frags() lane map of flashnext_hc.cu,
// the B bytes are the fp8pair() widening of qmmf_body.cuh's MXFP8 branch (the
// native e4m3x2 path is bit-identical for the finite codes e4m3FromF32 can
// emit), the chain is mma0 at even k16 + mma at odd k16 per group-32 with the
// E8M0 fmaf after the pair, and the reduce_act chain is the one
// flashnext_hc_pre_sm120.cu's SK=1 kernel uses. 0-ULP vs the unfused chain.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/cp_async_cta.cuh"
#include "common/fp_pairs.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "flashnext_pdl.cuh"

namespace tf_hc_w6 {
using namespace tf_common;
using namespace tf_glue;

// The Qwen4 HC shapes. D = 2048, SS = 4, wide = 8192, LOW = 256, down N = 260.
constexpr int D = 2048;
constexpr int SS = 4;
constexpr int LOW = 256;        // up's K, the down slice's row count
constexpr int DOWN_K = 8192;    // = SS * D, the down weight's K
constexpr int SK = 8;           // down's k slices (matches qmmf SK=8 for 0-ULP parity & 1-wave 136 CTAs)
constexpr int SLICE = DOWN_K / SK; // 1024
constexpr int TILE_K = 256;     // 4 tiles per slice, 2-stage double-buffered pipeline
constexpr int NDN = LOW + SS;     // partials are [SK, M, NDN]; 260 = 256 act + 4 inj

__device__ __forceinline__ float bsig(float x) { return rbf(tf_sigmoid(x)); }
__device__ __forceinline__ float bsilu(float x) { return rbf(tf_silu(x)); }

// qmmf.cu's UE8M0 byte widening (0 -> 2^-126, 255 -> NaN, else b << 23).
__device__ __forceinline__ float e8m0f(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

// Native sm_120a one-instruction E4M3x2 -> BF16x2 decode (bit-identical to fp8pair on finite codes).
__device__ __forceinline__ uint32_t e4m3_bf16x2(uint32_t h) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302)
    uint32_t r;
    asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(r) : "r"(h));
    return r;
#else
    return fp8pair(h);
#endif
}

// flashnext_hc.cu's A-fragment lane map: the m16k16 a operand at row stride
// ld, read straight from SMEM. Two k16 steps per group-32.
__device__ __forceinline__ void a_frags(const __nv_bfloat16* x, int ld, uint32_t (&a)[2][4]) {
    const int lane = (int)threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const __nv_bfloat16* p = x + 16 * s + 2 * t;
        a[s][0] = *reinterpret_cast<const uint32_t*>(p + g * ld);
        a[s][1] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld);
        a[s][2] = *reinterpret_cast<const uint32_t*>(p + g * ld + 8);
        a[s][3] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld + 8);
    }
}

// Kernel 1: fused HC up + dense_mix8. ACT [M, 256] bf16; CODES/SCALES the
// stream-interleaved up weight (cuda_hc_w6.zig packUp); NORM [M, 4, 2048]
// bf16; MIXED [M, 2048] bf16 and XSM [M, 64] f32 out. Grid (64, 1, 1), block
// 256 (8 warps = 2 warps/stream, 2 n8 tiles/warp), 42240 B SMEM.
extern "C" __global__ void __launch_bounds__(256) fn_hc_up_mix_fused_sm120(
        const __nv_bfloat16* ACT, const uint8_t* CODES, const uint8_t* SCALES,
        const __nv_bfloat16* NORM, __nv_bfloat16* MIXED, float* XSM, int M, int D_, int SS_) {
    flashnext_pdl::enter();
    if (D_ != D || SS_ != SS || M < 1 || M > 16) { __trap(); return; }
    const int cta = blockIdx.x;
    struct __align__(128) Phase1 {
        uint32_t act[16 * 132];          // [16][264] bf16, 8448 B, 4-bank row skew
        uint8_t codes[4][4][8][256];     // [s][jj][g][lane*8 + byte], 32768 B
        uint8_t scales[4][4][8][8];      // [s][jj][g][2 cols], 1024 B
    };
    struct __align__(128) Phase2 {
        float part[4][16][32];           // per-stream f32 group products
        float mixed[16][32];             // the 32 sums, XSM's source
    };
    __shared__ union { Phase1 p1; Phase2 p2; } u;
    static_assert(sizeof(u) == 42240, "fused up SMEM must stay at 42240 B");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, row0 = lane >> 2;
    const int stream = warp >> 1, jj_base = (warp & 1) * 2;
    const uint64_t policy = l2_evict_first_policy();
    const uint32_t sd_codes = smem_cta_nu(smem(u.p1.codes[0][0][0] + tid * 16));

    // Stage act (zero-filling the rows past M) and stream the weight in (8 iters/thread).
#pragma unroll
    for (int c = tid; c < 512; c += 256) {
        const int row = c >> 5, chunk = c & 31;
        cp16z(u.p1.act + row * 132 + chunk * 4,
              ACT + static_cast<long long>(row < M ? row : M - 1) * LOW + chunk * 8, row < M);
    }
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        cp16_cg_hint_sd(sd_codes + iter * 256 * 16,
                        CODES + static_cast<long long>(cta) * 32768 + (tid + iter * 256) * 16, policy);
    }
    if (tid < 64) {
        cp16_cg_hint_sd(smem_cta_nu(smem(u.p1.scales[0][0][0] + tid * 16)),
                        SCALES + static_cast<long long>(cta) * 1024 + tid * 16, policy);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    // Two warps per stream (each warp owns 2 n8 tiles): m16n8k16 over 256 k, acc[2][4].
    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t a[2][4];
        a_frags(reinterpret_cast<const __nv_bfloat16*>(u.p1.act) + g * 32, 264, a);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int jg = jj_base + jj;
            const uint8_t* w = u.p1.codes[stream][jg][g] + lane * 8;
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(w);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(w + 4);
            float d[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) d[e] = 0.0f;
            uint32_t b0 = e4m3_bf16x2(w0 & 0xFFFFu), b1 = e4m3_bf16x2(w0 >> 16);
            qmm_frag::mma0(d, a[0], b0, b1);
            b0 = e4m3_bf16x2(w1 & 0xFFFFu);
            b1 = e4m3_bf16x2(w1 >> 16);
            qmm_frag::mma(d, a[1], b0, b1);
            const uint8_t* sc = u.p1.scales[stream][jg][g];
            const float s0 = e8m0f(sc[2 * t]), s1 = e8m0f(sc[2 * t + 1]);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[jj][e] = __fmaf_rn(d[e], (e & 1) ? s1 : s0, acc[jj][e]);
        }
    }
    __syncthreads();

    // dense_mix8: per (row, col) the four streams' bf16(bsig(bf16(acc))) *
    // bf16(NORM) products, the fp32 stream sum, /SS and the bf16 round; the
    // 32-wide group sums into XSM with fn_hc_dense_mix8's serial order.
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = row0 + 8 * (e >> 1);
            const int col = (jj_base + jj) * 8 + 2 * t + (e & 1);
            const float u_val = rbf(acc[jj][e]);
            const float nv = row < M ? bf(NORM[(static_cast<long long>(row) * SS + stream) * D_ + cta * 32 + col]) : 0.0f;
            u.p2.part[stream][row][col] = rbf(__fmul_rn(bsig(u_val), nv));
        }
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < 512; idx += 256) {
        const int row = idx >> 5, col = idx & 31;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) total = __fadd_rn(total, u.p2.part[s][row][col]);
        const float mixed = rbf(__fdiv_rn(total, (float)SS));
        u.p2.mixed[row][col] = mixed;
        if (row < M) MIXED[row * D_ + cta * 32 + col] = __float2bfloat16_rn(mixed);
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, u.p2.mixed[tid][i]);
        XSM[tid * (D / 32) + cta] = sum;
    }
}

// Kernel 2: the HC down GEMM at BN=16, SK=8 (2-stage double-buffered 4 x 256 k).
// X [M, 8192] bf16; CODES/SCALES the WP5-6 qmmf packCodes/packScales buffers;
// PART [8, M, 260] f32 out. Grid (ceil(N/16), 8, 1), block 64, 25344 B SMEM.
extern "C" __global__ void __launch_bounds__(64) fn_hc_down_bn16_sk8_mxfp8(
        const __nv_bfloat16* X, const uint8_t* CODES, const uint8_t* SCALES, float* PART,
        int M, int N, int K) {
    flashnext_pdl::enter();
    if (K != DOWN_K || M < 1 || M > 16 || N < 1 || N > 384) { __trap(); return; }
    const int n0 = blockIdx.x * 16, slice = blockIdx.y;
    const int t64 = n0 / 64, a0 = (n0 & 63) >> 3, kg64 = K / 64;
    __shared__ struct __align__(128) Smem {
        uint32_t act[2][16 * 132];          // [2][16][264] bf16, 16896 B, 4-bank row skew
        uint8_t codes[2][2][4][512];        // [2][n8 tile][g64][lane*16 + byte], 8192 B
        uint8_t scales[2][16][8];           // [2][col][group in 256-k tile], 256 B
    } u;
    static_assert(sizeof(u) == 25344, "down SMEM must stay at 25344 B");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, row0 = lane >> 2;
    const uint64_t policy = l2_evict_first_policy();
    const uint32_t sd_codes0 = smem_cta_nu(smem(u.codes[0][0][0] + tid * 16));
    const uint32_t sd_codes1 = smem_cta_nu(smem(u.codes[1][0][0] + tid * 16));

    auto load_tile = [&](int st, int ktile) {
        const int k_base = slice * SLICE + ktile * TILE_K;
        const int g64_base = slice * (SLICE / 64) + ktile * (TILE_K / 64);
#pragma unroll
        for (int c = tid; c < 512; c += 64) {
            const int row = c >> 5, chunk = c & 31;
            cp16z(u.act[st] + row * 132 + chunk * 4,
                  X + static_cast<long long>(row < M ? row : M - 1) * K + k_base + chunk * 8, row < M);
        }
        const uint32_t sd_base = (st == 0) ? sd_codes0 : sd_codes1;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int c = tid + iter * 64;
            const int blk = c >> 5, off = c & 31, jj2 = blk >> 2, g64 = blk & 3;
            cp16_cg_hint_sd(sd_base + iter * 64 * 16,
                            CODES + ((static_cast<long long>(t64) * kg64 + g64_base + g64) * 8 + a0 + jj2) * 512 + off * 16,
                            policy);
        }
        const int col = tid >> 2, g64_in = tid & 3;
        const uint8_t* sp = SCALES + ((static_cast<long long>(t64) * kg64 + g64_base + g64_in) * 64 + ((n0 + col) & 63)) * 2;
        u.scales[st][col][2 * g64_in] = __ldg(sp);
        u.scales[st][col][2 * g64_in + 1] = __ldg(sp + 1);
    };

    float acc[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = 0.0f;

    load_tile(0, 0);
    cp_commit();
#pragma unroll
    for (int ktile = 0; ktile < 4; ++ktile) {
        const int st = ktile & 1;
        if (ktile + 1 < 4) {
            load_tile((ktile + 1) & 1, ktile + 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t a[2][4];
            a_frags(reinterpret_cast<const __nv_bfloat16*>(u.act[st]) + g * 32, 264, a);
            const uint8_t* w = u.codes[st][warp][g >> 1] + lane * 16 + (g & 1) * 8;
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(w);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(w + 4);
            float d[4];
            uint32_t b0 = e4m3_bf16x2(w0 & 0xFFFFu), b1 = e4m3_bf16x2(w0 >> 16);
            qmm_frag::mma0(d, a[0], b0, b1);
            b0 = e4m3_bf16x2(w1 & 0xFFFFu);
            b1 = e4m3_bf16x2(w1 >> 16);
            qmm_frag::mma(d, a[1], b0, b1);
            const float s0 = e8m0f(u.scales[st][warp * 8 + 2 * t][g]);
            const float s1 = e8m0f(u.scales[st][warp * 8 + 2 * t + 1][g]);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = __fmaf_rn(d[e], (e & 1) ? s1 : s0, acc[e]);
        }
        if (ktile + 1 < 4) __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int row = row0 + 8 * (e >> 1), col = n0 + warp * 8 + 2 * t + (e & 1);
        if (row < M && col < N) PART[(static_cast<long long>(slice) * M + row) * N + col] = acc[e];
    }
}

// Kernel 3: the SK=8 reduce_act, the fn_hc_reduce_act_sk1_q4 body with the
// exact SK=8 qmmf f32 slice sum. PART [8, M, NDN_] f32; ACT [M, LOW] bf16,
// INJ [M, SS] bf16 (HAS_INJ), XS [M, LOW/32] f32. Grid (M, 1, 1), block 288.
extern "C" __global__ void __launch_bounds__(288) fn_hc_reduce_act_sk8_q4(
        const float* PART, __nv_bfloat16* ACT, float* XS, __nv_bfloat16* INJ,
        int M, int S_, int LOW_, int HAS_INJ, int NDN_) {
    flashnext_pdl::enter();
    if (S_ != SS || LOW_ != LOW || (NDN_ != LOW && NDN_ != NDN) || M < 1 || M > 16) { __trap(); return; }
    const int r = blockIdx.x, i = threadIdx.x;
    if (i >= LOW + (HAS_INJ ? S_ : 0)) return;
    // The 8 slices in ascending order, serial __fadd_rn from PART[slice=0],
    // then the fn_hc_reduce_act_sk1_q4 body: rbf(fdiv(rbf(v), S)), bsilu or
    // 2*bsig, and the serial warp group sum for XS (0 SMEM, 0 syncthreads).
    if (i < LOW) {
        float v = PART[static_cast<long long>(r) * NDN_ + i];
#pragma unroll
        for (int s = 1; s < SK; ++s) v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * NDN_ + i]);
        v = rbf(__fdiv_rn(rbf(v), (float)S_));
        const float a = bsilu(v);
        ACT[static_cast<long long>(r) * LOW + i] = __float2bfloat16_rn(a);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, a, k));
        if ((i & 31) == 0) XS[static_cast<long long>(r) * (LOW / 32) + (i >> 5)] = sum;
    } else if (HAS_INJ && i < LOW + S_) {
        float v = PART[static_cast<long long>(r) * NDN_ + i];
#pragma unroll
        for (int s = 1; s < SK; ++s) v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * NDN_ + i]);
        v = rbf(__fdiv_rn(rbf(v), (float)S_));
        INJ[static_cast<long long>(r) * S_ + (i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v)));
    }
}
}  // namespace tf_hc_w6