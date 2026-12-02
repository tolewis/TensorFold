// TF_DS_DRAFT_HEAD_Q4=1: the DSpark drafter's head (draft.zig, the local logits the Markov loop reads) as a symmetric
// 4-bit copy of the EXL3 head, made once at load. The target still scores every draft with the exact EXL3 head, so
// the target's tokens do not change; only the drafts (and so the acceptance) can.
//
// The EXL3 layer (docs/recipes/exl3.md), H the 128 x 128 Sylvester Hadamard / sqrt(128) on each block of 128:
//
//     y = ((((x * suh) @ H_K) @ W_q) @ H_N) * svh,      xh = fp16((x * suh) @ H_K)   (rot_many, the served kernel)
//
// The Q4 head keeps xh as its input (rot_many runs as before) and folds the output side into its weights:
//
//     W_eff[n, k] = svh[n] * (W_q @ H_N)[k, n]          y[r, n] = sum_k xh[r, k] * W_eff[n, k]
//
// W_eff is quantized along k in groups of 128: an fp16 scale s = amax / 7 a (row, group), q = rint(w / s) in
// [-8, 7], stored as q + 8 (4 bits). One 16-row tile's words are in mma.m16n8k16 A-fragment order: lane l's uint32
// of k16 step s holds rows g = l / 4 and g + 8, k = 16 s + 2 (l % 4) + {0, 1} and + 8 + {0, 1}; nibble jj + 4 h is
// fragment register jj's half h (jj & 1: row + 8, jj >> 1: k + 8). Four consecutive steps are one uint4 a lane:
//
//     q      uint4  [N / 16, K / 64, 32]          (N K / 2 bytes)
//     scales uint32 [N / 16, K / 128, 8]          pair p = (s[row p], s[row p + 8]) as fp16, low half first
//
// Kernels:
//   dsv41_q4_unpack_had_k<K2>  load: one 16 x 128 strip of the EXL3 trellis (strips layout, mul1 codebook) into
//                              W_eff fp32 rows [n, K] of a chunk workspace (H_N and svh folded in).
//   dsv41_q4_quantize_rows     load: a chunk's W_eff rows into scales and packed words.
//   dsv41_q4_head_gemv_r<8 RT> decode: y fp32 [R, N] (row stride ldy) = xh fp16 [R, K] (row stride ldx) @ W_eff^T,
//                              R <= 8 RT. Each block reads its 256 rows' words once for every row of the round.
//
// Every kernel: a fixed grid from the shapes alone, no host synchronization, no allocation (CUDA-graph safe); no
// stack frame or local memory (tools/dsv41-zig/build_p2b_sm121.sh fails the build on any).

#include <cstdint>
#include <cuda_fp16.h>
#include "x3gm/exl3_decode.cuh"

namespace dsv41_q4 {

constexpr int GROUP = 128;   // k values a scale
constexpr int WARPS = 8;     // gemv warps a block
constexpr int NT = 2;        // 16-row tiles a warp
constexpr int KC = 256;      // k a chunk of the staged input rows (two groups, four uint4 a lane a tile)
constexpr int XPAD = 8;      // halves of padding a staged row: B-fragment loads hit 32 distinct banks
constexpr int TILES_BLOCK = WARPS * NT;

__device__ __forceinline__ uint4 ld_nc_v4(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
    return r;
}

// A word's four A-fragment registers: half2(q + 8 + 1024) - 1032 = half2(q) exactly (|q| <= 8).
__device__ __forceinline__ void unpack_word(uint32_t w, uint32_t (&a)[4]) {
    const half2 bias = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));   // 1032
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        const uint32_t t = ((w >> (4 * jj)) & 0x000f000fu) | 0x64006400u;
        const half2 v = __hsub2(*reinterpret_cast<const half2*>(&t), bias);
        a[jj] = *reinterpret_cast<const uint32_t*>(&v);
    }
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// One warp a (k tile, 128-column block): the block's eight 16 x 16 tiles of k tile kt decoded (the glinear kernel's
// decode, mul1), each of the 16 k rows' 128 values through H_N, times svh; written as W_eff rows [n, K].
template <int K2>
__device__ __forceinline__ void unpack_had(const uint32_t* __restrict__ words, const half* __restrict__ svh,
                                           float* __restrict__ w, int K, int nb0) {
    __shared__ float S[16][129];
    const int lane = threadIdx.x;
    const int kt = blockIdx.x;
    const int nb = nb0 + blockIdx.y;   // the layer's 128-column block
    constexpr int TW = tf_exl3::tile_words<K2>();
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const uint32_t* tile = words + ((static_cast<size_t>(nb) * (K / 16) + kt) * 8 + i) * TW;
        uint32_t lw[tf_exl3::lane_words<K2>()];
        tf_exl3::ldg_lane_words<K2>(tile, lane, lw);
        uint32_t b0[2], b1[2];
        tf_exl3::decode_lane<K2, tf_exl3::CB_MUL1>(lw, lane, b0, b1);
        const uint32_t hv[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t h = hv[j >> 1];
            const half v = __ushort_as_half(static_cast<unsigned short>((j & 1) ? (h >> 16) : (h & 0xffffu)));
            S[tf_exl3::value_row(lane, j)][i * 16 + tf_exl3::value_col(lane, j)] = __half2float(v);
        }
    }
    __syncwarp();
    float sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sv[q] = __half2float(svh[nb * 128 + lane * 4 + q]);
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = S[r][lane * 4 + q];
        tf_exl3::fwht128(v, lane);   // index lane * 4 + q
#pragma unroll
        for (int q = 0; q < 4; ++q) S[r][lane * 4 + q] = v[q] * tf_exl3::HAD_SCALE * sv[q];
    }
    __syncwarp();
    // a half warp a column: its 16 k values, 64 contiguous bytes
    float* out = w + static_cast<size_t>(blockIdx.y) * 128 * K + kt * 16;
#pragma unroll 4
    for (int t = 0; t < 64; ++t) {
        const int n = 2 * t + (lane >> 4), r = lane & 15;
        out[static_cast<size_t>(n) * K + r] = S[r][n];
    }
}

// One block (256 threads) a (group, 16-row tile): the tile's 16 scales, then its 256 words of the group (two k64
// steps, 32 lanes, four words), one a thread.
__device__ __forceinline__ void quantize_rows(const float* __restrict__ w, int K, int t0, uint32_t* __restrict__ q,
                                              uint32_t* __restrict__ scales) {
    __shared__ float S[16][129];
    __shared__ float sf[16];
    __shared__ unsigned short sh[16];
    const int g = blockIdx.x, tl = blockIdx.y, tid = threadIdx.x;
    const int G = K / GROUP;
    const float* src = w + static_cast<size_t>(tl) * 16 * K + g * GROUP;
#pragma unroll
    for (int e = tid; e < 16 * GROUP; e += 256) S[e / GROUP][e % GROUP] = src[static_cast<size_t>(e / GROUP) * K + e % GROUP];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = 2 * warp + rr;
        float m = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) m = fmaxf(m, fabsf(S[r][lane * 4 + c]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            const half s = __float2half_rn(fminf(m / 7.f, 65504.f));   // fp16's largest finite: no Inf scale
            sh[r] = __half_as_ushort(s);
            sf[r] = __half2float(s);
        }
    }
    __syncthreads();
    const int t = t0 + tl;
    if (tid < 8) {
        const uint32_t pair = static_cast<uint32_t>(sh[tid]) | (static_cast<uint32_t>(sh[tid + 8]) << 16);
        scales[(static_cast<size_t>(t) * G + g) * 8 + tid] = pair;
    }
    const int s4o = tid >> 7, ln = (tid >> 2) & 31, j = tid & 3;
    const int gr = ln >> 2, c = ln & 3;
    const int kb = (s4o * 4 + j) * 16;   // the k16 step's first k in the group
    uint32_t word = 0;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = gr + 8 * (jj & 1);
            const int kk = kb + 2 * c + h + 8 * (jj >> 1);
            const float s = sf[row];
            int v = s > 0.f ? __float2int_rn(rintf(S[row][kk] / s)) : 0;
            v = v < -8 ? -8 : (v > 7 ? 7 : v);
            word |= static_cast<uint32_t>(v + 8) << (4 * (jj + 4 * h));
        }
    }
    const int S4 = K / 64;
    q[((static_cast<size_t>(t) * S4 + 2 * g + s4o) * 32 + ln) * 4 + j] = word;
}

// The decode GEMV: block b takes tiles [16 b, 16 b + 16) (warp w: 16 b + 2 w and + 1). The input rows go through
// shared memory a KC chunk at a time (rows >= R as zeros); each warp's next chunk of words, scales and input is in
// flight while it multiplies the current one. Per (tile, row tile): a group's mma partial in fp32, times the rows'
// scales into the accumulator at the group's end.
template <int RT>
__device__ __forceinline__ void head_gemv(const half* __restrict__ xh, int ldx, int R, const uint4* __restrict__ q,
                                          const uint32_t* __restrict__ scales, float* __restrict__ y, int ldy, int N,
                                          int K) {
    __shared__ __align__(16) half xs[RT * 8][KC + XPAD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int NTILES = N / 16, S4 = K / 64, G = K / GROUP, NC = K / KC;
    int tile[NT];
    bool live[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = blockIdx.x * TILES_BLOCK + warp * NT + i;
        live[i] = t < NTILES;
        tile[i] = live[i] ? t : NTILES - 1;   // a dead tile reads the last one's words and stores nothing
    }
    // the input chunk: RT * 8 rows of KC halves, uint4 (8 halves) a load, RT loads a thread
    constexpr int XV = RT * 8 * KC / 8 / 256;
    static_assert(XV == RT, "one uint4 a row tile a thread");
    uint4 wc[NT][4], wn[NT][4];
    uint32_t sc[NT][2], sn[NT][2];
    uint4 xc[XV], xn[XV];
    auto load = [&](int ch, uint4 (&wv)[NT][4], uint32_t (&sv)[NT][2], uint4 (&xv)[XV]) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
#pragma unroll
            for (int u = 0; u < 4; ++u) wv[i][u] = ld_nc_v4(q + (static_cast<size_t>(tile[i]) * S4 + ch * 4 + u) * 32 + lane);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg)
                sv[i][gg] = ld_nc_u32(scales + (static_cast<size_t>(tile[i]) * G + ch * 2 + gg) * 8 + (g & 7));
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) {
            const int e = v * 256 + tid;   // uint4 index in the chunk: row e / (KC / 8), column 8 (e % (KC / 8))
            const int r = e / (KC / 8), col = (e % (KC / 8)) * 8;
            xv[v] = r < R ? *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * ldx + ch * KC + col)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    float acc[NT][RT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][rt][e] = 0.f;
    load(0, wc, sc, xc);
#pragma unroll 1
    for (int ch = 0; ch < NC; ++ch) {
        if (ch + 1 < NC) load(ch + 1, wn, sn, xn);
        __syncthreads();   // the last chunk's fragments are read
#pragma unroll
        for (int v = 0; v < XV; ++v) {
            const int e = v * 256 + tid;
            const int r = e / (KC / 8), col = (e % (KC / 8)) * 8;
            *reinterpret_cast<uint4*>(&xs[r][col]) = xc[v];
        }
        __syncthreads();
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            float part[NT][RT][4];
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) part[i][rt][e] = 0.f;
#pragma unroll
            for (int uu = 0; uu < 2; ++uu) {
                const int u = 2 * gg + uu;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kl = u * 64 + j * 16;
                    uint32_t b[RT][2];
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        b[rt][0] = *reinterpret_cast<const uint32_t*>(&xs[rt * 8 + g][kl + 2 * c]);
                        b[rt][1] = *reinterpret_cast<const uint32_t*>(&xs[rt * 8 + g][kl + 2 * c + 8]);
                    }
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        uint32_t a[4];
                        unpack_word(word_of(wc[i][u], j), a);
#pragma unroll
                        for (int rt = 0; rt < RT; ++rt) tf_exl3::mma16816(part[i][rt], a, b[rt]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const uint32_t p = sc[i][gg];
                const float s_lo = __half2float(__ushort_as_half(static_cast<unsigned short>(p & 0xffffu)));
                const float s_hi = __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)));
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    acc[i][rt][0] = fmaf(part[i][rt][0], s_lo, acc[i][rt][0]);
                    acc[i][rt][1] = fmaf(part[i][rt][1], s_lo, acc[i][rt][1]);
                    acc[i][rt][2] = fmaf(part[i][rt][2], s_hi, acc[i][rt][2]);
                    acc[i][rt][3] = fmaf(part[i][rt][3], s_hi, acc[i][rt][3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
#pragma unroll
            for (int u = 0; u < 4; ++u) wc[i][u] = wn[i][u];
            sc[i][0] = sn[i][0];
            sc[i][1] = sn[i][1];
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) xc[v] = xn[v];
    }
    // C fragment: c0, c1 row g, columns (rows of y) 2c, 2c + 1; c2, c3 row g + 8
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (!live[i]) continue;
        const int n = tile[i] * 16 + g;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            const int r0 = rt * 8 + 2 * c;
            if (r0 < R) {
                y[static_cast<size_t>(r0) * ldy + n] = acc[i][rt][0];
                y[static_cast<size_t>(r0) * ldy + n + 8] = acc[i][rt][2];
            }
            if (r0 + 1 < R) {
                y[static_cast<size_t>(r0 + 1) * ldy + n] = acc[i][rt][1];
                y[static_cast<size_t>(r0 + 1) * ldy + n + 8] = acc[i][rt][3];
            }
        }
    }
}

}  // namespace dsv41_q4

// grid (K / 16, 128-column blocks of the chunk), 32 threads; w: the chunk's W_eff rows [blocks * 128, K]
#define DSV41_Q4_UNPACK(K2)                                                                                        \
    extern "C" __global__ void __launch_bounds__(32) dsv41_q4_unpack_had_k##K2(                                    \
        const uint32_t* __restrict__ words, const half* __restrict__ svh, float* __restrict__ w, int K, int nb0) { \
        dsv41_q4::unpack_had<K2>(words, svh, w, K, nb0);                                                           \
    }
DSV41_Q4_UNPACK(8)
DSV41_Q4_UNPACK(10)
DSV41_Q4_UNPACK(12)
DSV41_Q4_UNPACK(16)

// grid (K / 128, the chunk's 16-row tiles), 256 threads; t0: the chunk's first tile in the layer
extern "C" __global__ void __launch_bounds__(256) dsv41_q4_quantize_rows(const float* __restrict__ w, int K, int t0,
                                                                        uint32_t* __restrict__ q,
                                                                        uint32_t* __restrict__ scales) {
    dsv41_q4::quantize_rows(w, K, t0, q, scales);
}

// grid ceil(N / 256), 256 threads; R <= 8 RT, K a multiple of 256, N of 16, xh rows 16-byte aligned
#define DSV41_Q4_GEMV(RT)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) dsv41_q4_head_gemv_r##RT(                                    \
        const half* __restrict__ xh, int ldx, int R, const uint4* __restrict__ q,                                  \
        const uint32_t* __restrict__ scales, float* __restrict__ y, int ldy, int N, int K) {                       \
        dsv41_q4::head_gemv<RT>(xh, ldx, R, q, scales, y, ldy, N, K);                                              \
    }
DSV41_Q4_GEMV(1)
DSV41_Q4_GEMV(2)
DSV41_Q4_GEMV(3)
DSV41_Q4_GEMV(4)
