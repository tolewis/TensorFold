// Inkling 2 Mini's 4-bit lazy head proxy and LoopCD (TF_INKLING2_HEAD_LAZY4, TF_INKLING2_LOOPCD_*).
//
// The proxy: the bf16 head (qmmf's packed lane) as symmetric int4 codes in blocks of 32 along K, one fp16 scale a
// block, laid out so a warp reads 512 contiguous bytes a load (a lane a vocab row). Each row keeps an error bound
// delta >= || W_v - deq(W_v) ||_2, so ops.cu's certified passes (lazy_low, lazy_pick, lazy_exact) stay exact.
//
// LoopCD: the contrast of the final state h_R against an earlier loop state h_k, on the hidden rows
// (h' = h_R + w (h_R - h_k)) or on the exact logits of a top-K candidate set (z' = z_R + w (z_R - z_k)).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "common/qmm_frag.cuh"

namespace ink2h4 {

constexpr int kChunk = 32;    // K elements a 16-byte chunk of codes: one int4 block, one scale
constexpr int kGroup = 8;     // chunks a 16-byte scale load covers (8 fp16)
constexpr int kTile = 32;     // vocab rows a tile: a lane each
constexpr int kMaxWarps = 9;  // warps a GEMV block (K split by groups of 8 chunks; 2304 = 9 groups)
constexpr int kExactWarps = 4;

__device__ __forceinline__ float bfz(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) {
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// The packed bf16 lane element of row n, input k (qmmf.zig packBf16: [npad/64][k/64][8][4][32][4]); ops.cu's packedAt.
__device__ __forceinline__ size_t packedAt(int n, int k, int K) {
    const size_t tg = static_cast<size_t>(n / 64) * (K / 64) + k / 64;
    const int jj = (n % 64) / 8, kt = (k % 64) / 16, q = k % 16, lane = (n % 8) * 4 + (q % 8) / 2, e = (q % 2) + 2 * (q / 8);
    return (((tg * 8 + jj) * 4 + kt) * 32 + lane) * 4 + e;
}

// Floats as unsigned that order as the floats do (for atomicMax); ops.cu's ord/unord.
__device__ __forceinline__ unsigned ord(float f) {
    const unsigned b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float unord(unsigned u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u); }

// A code nibble (q + 8) as the float q, exactly: 2^23 + n as a float, less 2^23 + 8.
__device__ __forceinline__ float nib(uint32_t w, int j) {
    return __uint_as_float(0x4B000000u | ((w >> (4 * j)) & 0xFu)) - 8388616.0f;
}

// The scales tried for a block: amax / m (the codes clamp to [-8, 7]); the one with the least squared error is kept.
__constant__ float kDivs[6] = {7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 10.0f};

// A block's code for x at scale s: round half to even of x / s, clamped to [-8, 7]; 0 when s is 0.
__device__ __forceinline__ float h4Code(float x, float s) {
    return s > 0.0f ? fminf(fmaxf(rintf(x / s), -8.0f), 7.0f) : 0.0f;
}

// The block's scale (an fp16 value): amax / kDivs[d] for the d with the least squared error, first on ties; 0 when
// the block is zero or its scale rounds to no positive fp16. Re-reads the block (load time only).
__device__ __forceinline__ float h4Scale(const uint16_t* __restrict__ w, int v, int k0, int K) {
    float amax = 0.0f;
#pragma unroll 8
    for (int i = 0; i < kChunk; ++i) amax = fmaxf(amax, fabsf(bfz(w[packedAt(v, k0 + i, K)])));
    float best = 0.0f, best_e = INFINITY;
    if (!(amax > 0.0f)) return 0.0f;
    for (int d = 0; d < 6; ++d) {
        const float s = __half2float(__float2half_rn(amax / kDivs[d]));
        if (!(s > 0.0f) || !isfinite(s)) continue;
        float e = 0.0f;
#pragma unroll 8
        for (int i = 0; i < kChunk; ++i) {
            const float x = bfz(w[packedAt(v, k0 + i, K)]);
            const float r = x - h4Code(x, s) * s;
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best = s;
        }
    }
    return best;
}

}  // namespace ink2h4

// The 4-bit proxy of a packed bf16 head (V rows, npad padded, K inputs): a thread a vocab row. Codes [npad/32][K/32]
// [32] uint4 (code i of a chunk at bits 4 (i % 8) of word i / 8, stored q + 8), scales [npad/32][K/256][32] uint4 of
// 8 fp16, and delta[v] >= |wscale| || W_v - deq(W_v) ||_2 (fp64 sums, rounded up as tf_ink2_lazy_delta does).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_h4_pack(const uint16_t* __restrict__ w, int K, int V, int npad,
                                                                 uint4* __restrict__ codes, uint4* __restrict__ scales,
                                                                 float* __restrict__ delta, float wabs) {
    using namespace ink2h4;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= npad) return;
    const int t = v / kTile, lane = v % kTile, CH = K / kChunk, G = CH / kGroup;
    double err = 0.0;
    for (int g = 0; g < G; ++g) {
        uint32_t sw[4] = {0u, 0u, 0u, 0u};
        for (int c = 0; c < kGroup; ++c) {
            const int j = g * kGroup + c;
            const float s = v < V ? h4Scale(w, v, j * kChunk, K) : 0.0f;
            uint32_t cw[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int i = 0; i < kChunk; ++i) {
                const float x = v < V ? bfz(w[packedAt(v, j * kChunk + i, K)]) : 0.0f;
                const float q = h4Code(x, s);
                cw[i / 8] |= static_cast<uint32_t>(static_cast<int>(q) + 8) << (4 * (i % 8));
                const double r = static_cast<double>(x) - static_cast<double>(q) * static_cast<double>(s);
                err += r * r;
            }
            codes[(static_cast<size_t>(t) * CH + j) * kTile + lane] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
            sw[c / 2] |= static_cast<uint32_t>(__half_as_ushort(__float2half_rn(s))) << (16 * (c % 2));  // s is an fp16 value
        }
        scales[(static_cast<size_t>(t) * G + g) * kTile + lane] = make_uint4(sw[0], sw[1], sw[2], sw[3]);
    }
    if (v < V) delta[v] = static_cast<float>(sqrt(err) * static_cast<double>(wabs) * 1.0001 + 1e-7);
}

// Per head row: x as fp32 (the GEMV's inputs), ||x|| rounded up, the bounds' maxima, the candidate count and (when
// `hist`) the LoopCD bins reset. ||x|| sums as tf_ink2_lazy_prep does.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_h4_prep(const uint16_t* __restrict__ x, int ldx, int K,
                                                                 float* __restrict__ xf, float* __restrict__ xn,
                                                                 unsigned* __restrict__ lg, int* __restrict__ count,
                                                                 int* __restrict__ hist, int nbins) {
    using namespace ink2h4;
    __shared__ double sh[8];
    const int m = blockIdx.x;
    double s = 0.0;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float f = bfz(x[static_cast<size_t>(m) * ldx + k]);
        xf[static_cast<size_t>(m) * K + k] = f;
        const double v = f;
        s += v * v;
    }
    if (hist != nullptr)
        for (int b = threadIdx.x; b < nbins; b += 256) hist[static_cast<size_t>(m) * nbins + b] = 0;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < 8; ++i) t += sh[i];
        xn[m] = static_cast<float>(sqrt(t) * 1.0001);
        for (int j = 0; j < 3; ++j) lg[3 * m + j] = ord(-INFINITY);
        count[m] = 0;
    }
}

namespace ink2h4 {

// zt[r][v] = wscale sum_k (q_k s_k) x_k for a tile of 32 vocab rows and up to RT head rows: lane = vocab row, warp =
// a group of 8 chunks (its scales in one load), D chunks in flight. Each row's sums run in one order whatever RT or
// rows: chunk by chunk within a warp, then the warps in order; so a row's proxy never depends on its call.
template <int RT, int D>
__device__ __forceinline__ void gemv(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                     const float* __restrict__ xf, int K, int V, int rows, float wscale,
                                     float* __restrict__ zt) {
    __shared__ float red[kMaxWarps][RT][kTile];
    const int t = blockIdx.y, r0 = blockIdx.x * RT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, W = blockDim.x >> 5;
    const int CH = K / kChunk, G = CH / kGroup;
    const int nr = min(RT, rows - r0);
    float acc[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = 0.0f;
    for (int g = warp; g < G; g += W) {
        const uint4 sv = __ldg(scales + (static_cast<size_t>(t) * G + g) * kTile + lane);
        const uint4* cp = codes + (static_cast<size_t>(t) * CH + g * kGroup) * kTile + lane;
#pragma unroll(RT >= 4 ? 1 : kGroup / D)
        for (int c0 = 0; c0 < kGroup; c0 += D) {
            uint4 cv[D];
#pragma unroll
            for (int i = 0; i < D; ++i) cv[i] = __ldg(cp + (c0 + i) * kTile);
#pragma unroll
            for (int i = 0; i < D; ++i) {
                const int c = c0 + i;
                const uint32_t sw = c < 4 ? (c < 2 ? sv.x : sv.y) : (c < 6 ? sv.z : sv.w);  // selects: no local array
                const float s = __half2float(__ushort_as_half(static_cast<unsigned short>(sw >> ((c & 1) * 16))));
                const int k0 = (g * kGroup + c) * kChunk;
#pragma unroll(RT >= 4 ? 1 : 4)
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w4 = wi < 2 ? (wi == 0 ? cv[i].x : cv[i].y) : (wi == 2 ? cv[i].z : cv[i].w);
                    float q[8];  // the dequantized weights q s: exact (a 4-bit integer times an fp16 value)
#pragma unroll
                    for (int j = 0; j < 8; ++j) q[j] = nib(w4, j) * s;
#pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        if (r < nr) {
                            const float4* xp = reinterpret_cast<const float4*>(xf + static_cast<size_t>(r0 + r) * K + k0 + wi * 8);
                            const float4 a = __ldg(xp), b = __ldg(xp + 1);
                            acc[r] = __fmaf_rn(q[0], a.x, acc[r]);
                            acc[r] = __fmaf_rn(q[1], a.y, acc[r]);
                            acc[r] = __fmaf_rn(q[2], a.z, acc[r]);
                            acc[r] = __fmaf_rn(q[3], a.w, acc[r]);
                            acc[r] = __fmaf_rn(q[4], b.x, acc[r]);
                            acc[r] = __fmaf_rn(q[5], b.y, acc[r]);
                            acc[r] = __fmaf_rn(q[6], b.z, acc[r]);
                            acc[r] = __fmaf_rn(q[7], b.w, acc[r]);
                        }
                    }
                }
            }
        }
    }
    const int v = t * kTile + lane;
    if (W == 1) {
#pragma unroll
        for (int r = 0; r < RT; ++r)
            if (r < nr && v < V) zt[static_cast<size_t>(r0 + r) * V + v] = acc[r] * wscale;
        return;
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) red[warp][r][lane] = acc[r];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        if (r < nr && v < V) {
            float z = red[0][r][lane];
            for (int i = 1; i < W; ++i) z += red[i][r][lane];
            zt[static_cast<size_t>(r0 + r) * V + v] = z * wscale;
        }
    }
}

}  // namespace ink2h4

// The proxy GEMV: grid (ceil(rows / RT), npad / 32 tiles), 32 x min(K / 256, 9) threads; RT head rows a block. The
// row groups of a tile run next to each other, so all but the first read its codes from L2.
extern "C" __global__ void __maxnreg__(64) tf_ink2_h4_gemv1(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                                       const float* __restrict__ xf, int K, int V, int rows, float wscale,
                                                       float* __restrict__ zt) {
    ink2h4::gemv<1, 4>(codes, scales, xf, K, V, rows, wscale, zt);
}
extern "C" __global__ void __maxnreg__(64) tf_ink2_h4_gemv2(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                                       const float* __restrict__ xf, int K, int V, int rows, float wscale,
                                                       float* __restrict__ zt) {
    ink2h4::gemv<2, 4>(codes, scales, xf, K, V, rows, wscale, zt);
}
extern "C" __global__ void __maxnreg__(64) tf_ink2_h4_gemv4(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                                       const float* __restrict__ xf, int K, int V, int rows, float wscale,
                                                       float* __restrict__ zt) {
    ink2h4::gemv<4, 2>(codes, scales, xf, K, V, rows, wscale, zt);
}
extern "C" __global__ void __maxnreg__(64) tf_ink2_h4_gemv8(const uint4* __restrict__ codes, const uint4* __restrict__ scales,
                                                       const float* __restrict__ xf, int K, int V, int rows, float wscale,
                                                       float* __restrict__ zt) {
    ink2h4::gemv<8, 1>(codes, scales, xf, K, V, rows, wscale, zt);
}

// ---- LoopCD

// LoopCD-Hidden: h <- bf16(h + w (h - hk)) over n elements (the final state before the output mix).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_cd_hidden(uint16_t* __restrict__ h, const uint16_t* __restrict__ hk,
                                                                   float w, long long n) {
    using namespace ink2h4;
    for (long long i = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * 256) {
        const float r = bfz(h[i]), k = bfz(hk[i]);
        h[i] = tobf(r + w * (r - k));
    }
}

namespace ink2h4 {
// A logit's certified ceiling's bin under the row's floor l0: 0 when it reaches the floor (it may be the top token),
// else 1 + floor((l0 - ceiling) / width); bins past `nb` are never kept. `exact` rows have no bound (B = 0).
__device__ __forceinline__ int cdBin(float z, float B, float l0, float inv_width, int nb) {
    const float d = l0 - (z + B);
    if (!(d > 0.0f)) return 0;
    const float b = d * inv_width;
    return b >= static_cast<float>(nb) ? nb + 1 : 1 + static_cast<int>(b);
}
__device__ __forceinline__ float cdBound(const float* delta, int v, float n, float eps, float abs_, int exact) {
    return exact ? 0.0f : (delta[v] + eps) * n + abs_;
}
}  // namespace ink2h4

// LoopCD-Logits pass 1: lg[3m] = max over v of z_v - B_v (greedy floor of the row's top logit; B = 0 when exact).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_cd_low(const float* __restrict__ zt, const float* __restrict__ delta,
                                                                const float* __restrict__ xn, int V, float eps, float abs_,
                                                                unsigned* __restrict__ lg, int exact) {
    using namespace ink2h4;
    __shared__ float sh[8];
    const int m = blockIdx.y;
    const float n = exact ? 0.0f : xn[m];
    float a = -INFINITY;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256)
        a = fmaxf(a, zt[static_cast<size_t>(m) * V + v] - cdBound(delta, v, n, eps, abs_, exact));
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) a = fmaxf(a, sh[i]);
        atomicMax(lg + 3 * m, ord(a));
    }
}

// Pass 2: each row's ceilings binned under its floor (hist [rows][nb + 1], bin nb + 1 dropped).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_cd_hist(const float* __restrict__ zt, const float* __restrict__ delta,
                                                                 const float* __restrict__ xn, int V, float eps, float abs_,
                                                                 const unsigned* __restrict__ lg, int* __restrict__ hist,
                                                                 int nb, float inv_width, int exact) {
    using namespace ink2h4;
    extern __shared__ int bins[];
    const int m = blockIdx.y;
    const float n = exact ? 0.0f : xn[m], l0 = unord(lg[3 * m]);
    for (int b = threadIdx.x; b <= nb; b += 256) bins[b] = 0;
    __syncthreads();
    for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
        const int b = cdBin(zt[static_cast<size_t>(m) * V + v], cdBound(delta, v, n, eps, abs_, exact), l0, inv_width, nb);
        if (b <= nb) atomicAdd(bins + b, 1);
    }
    __syncthreads();
    for (int b = threadIdx.x; b <= nb; b += 256)
        if (bins[b] != 0) atomicAdd(hist + static_cast<size_t>(m) * (nb + 1) + b, bins[b]);
}

// Pass 3: the row's cut, the last bin whose running count stays within C (-1 and count C + 1: the floor's own bin
// overflows, and the row takes every exact logit).
extern "C" __global__ void tf_ink2_cd_cut(const int* __restrict__ hist, int nb, int C, int* __restrict__ cut,
                                          int* __restrict__ count, int rows) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= rows) return;
    const int* h = hist + static_cast<size_t>(m) * (nb + 1);
    if (h[0] > C) {
        cut[m] = -1;
        count[m] = C + 1;
        return;
    }
    int sum = 0, b = 0;
    for (; b <= nb; ++b) {
        if (sum + h[b] > C) break;
        sum += h[b];
    }
    cut[m] = b - 1;
}

// Pass 4: the candidates, every token in a bin at or under the cut (at most C, unordered).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_cd_pick(const float* __restrict__ zt, const float* __restrict__ delta,
                                                                 const float* __restrict__ xn, int V, float eps, float abs_,
                                                                 const unsigned* __restrict__ lg, const int* __restrict__ cut,
                                                                 int nb, float inv_width, int* __restrict__ cand, int C,
                                                                 int* __restrict__ count, int exact) {
    using namespace ink2h4;
    const int m = blockIdx.y, c = cut[m];
    if (c < 0) return;
    const float n = exact ? 0.0f : xn[m], l0 = unord(lg[3 * m]);
    for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
        const int b = cdBin(zt[static_cast<size_t>(m) * V + v], cdBound(delta, v, n, eps, abs_, exact), l0, inv_width, nb);
        if (b <= c) {
            const int i = atomicAdd(count + m, 1);
            if (i < C) cand[static_cast<size_t>(m) * C + i] = v;
        }
    }
}

// Pass 5 (after the picks read zt): a row with candidates to -inf; an overflowed row exact: soft-capped in place
// (tf_ink2_softcap's form) when `exact`, else left for tf_ink2_lazy_full.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_cd_fill(float* __restrict__ logits, int V, const int* __restrict__ count,
                                                                 int C, float cap, int exact) {
    const int m = blockIdx.y;
    const bool over = count[m] > C;
    if (over && !exact) return;
    float* row = logits + static_cast<size_t>(m) * V;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) row[v] = over ? tanhf(row[v] / cap) * cap : -INFINITY;
}

// Pass 6: the candidates' contrast. One bf16 mma chain a warp gives both rows' sums for 8 candidates (A row 0: x_R,
// row 1: x_k; each output element its own chain, so z_R has tf_ink2_lazy_exact's bits); then each soft-capped
// (tanh(y / cap) cap) and z' = z_R + w (z_R - z_k).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_cd_exact(const uint16_t* __restrict__ xr, const uint16_t* __restrict__ xk,
                                                                  int ldx, const uint16_t* __restrict__ w, int K, int V, float scale,
                                                                  const int* __restrict__ cand, int C, const int* __restrict__ count,
                                                                  float* __restrict__ logits, float cap, float wcd) {
    using namespace ink2h4;
    const int m = blockIdx.y, n = count[m];
    if (n > C) return;
    const int base = (blockIdx.x * kExactWarps + (threadIdx.x >> 5)) * 8;
    if (base >= n) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int* cr = cand + static_cast<size_t>(m) * C;
    const int col = cr[min(base + g, n - 1)];
    const uint16_t* x = g == 0 ? xr + static_cast<size_t>(m) * ldx : xk + static_cast<size_t>(m) * ldx;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint2* wp = reinterpret_cast<const uint2*>(w);
    const size_t row_tg = static_cast<size_t>(col / 64) * (K / 64);
    const int jj = (col % 64) / 8, plane = (col % 8) * 4 + t;
    for (int k0 = 0; k0 < K; k0 += 16) {
        const uint32_t a0 = g < 2 ? *reinterpret_cast<const uint32_t*>(x + k0 + 2 * t) : 0u;
        const uint32_t a2 = g < 2 ? *reinterpret_cast<const uint32_t*>(x + k0 + 2 * t + 8) : 0u;
        const size_t tg = row_tg + k0 / 64;
        const uint2 b = wp[((tg * 8 + jj) * 4 + (k0 % 64) / 16) * 32 + plane];
        qmm_frag::mma(acc, a0, 0u, a2, 0u, b.x, b.y);
    }
    const float k0v = __shfl_sync(0xffffffffu, acc[0], (lane + 4) & 31);
    const float k1v = __shfl_sync(0xffffffffu, acc[1], (lane + 4) & 31);
    if (g == 0) {
        const float yk[2] = {k0v, k1v};
        for (int h = 0; h < 2; ++h) {
            const int j = base + 2 * t + h;
            if (j < n) {
                const float zr = tanhf((acc[h] * scale) / cap) * cap;
                const float zk = tanhf((yk[h] * scale) / cap) * cap;
                logits[static_cast<size_t>(m) * V + cr[j]] = zr + wcd * (zr - zk);
            }
        }
    }
}
