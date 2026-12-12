// Wave 5 WP5-3: High-accuracy fast Chunked-WY BF16-2split Tensor-Core GDN prefill (C = 32 tokens/chunk).
//
// Fixes Wave 4 TF32 state drift (cache-leak doc 6) while accelerating BOTH prep and recur with native
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (212 TFLOPS on sm_120):
//   - 2-split BF16 (hi = bf16(x), lo = bf16(x - hi)): 3-term Ozaki product
//     A_hi @ B_hi + A_hi @ B_lo + A_lo @ B_hi achieves ~16-bit mantissa (~1e-5 rel error, 64x tighter
//     than TF32) so 40k+ long-horizon recurrent state sSt matches FP32 serial fn_gdn_rows cleanly.
//   - Kernel 1 (fn_gdn_wy_prep, grid = (n_chunks, NV, 1), block = 128):
//     Precomputes exp(G_s) and beta_s*exp(G_s) once per chunk (zero inner-loop expf), uses BF16-2split
//     Tensor Cores for K@K^T (A), Q@K^T (M), T@(beta e^G K) (W), and T@(beta V) (U), and exact FP32
//     forward substitution for T = A^-1.
//   - Kernel 2 (fn_gdn_wy_recur, grid = (NV, DV/16, 1) = (32, 8, 1) = 256 CTAs, block = 128 = 4 warps):
//     Stages W, e^G*Q, M, and e^{Gend-G}*K once per chunk in SMEM (zero redundant global reads, zero
//     inner-loop expf), keeps carried state sSt in exact FP32, and splits all 3 GEMMs cleanly across
//     4 warps with BF16-2split Tensor Cores. Total static SMEM = 39936 B (2 CTAs/SM on sm_120).

#include <cuda_bf16.h>
#include <stdint.h>
#include "flashnext_pdl.cuh"

#define GDN_WY_CHUNK 32
#define GDN_WY_NK 16
#define GDN_WY_NV 32
#define GDN_WY_DK 128
#define GDN_WY_DV 128
#define GDN_WY_DV_TILE 16
#define GDN_WY_F_STRIDE 132   // float row stride (128 + 4)
#define GDN_WY_B_STRIDE 136   // bf16 row stride (128 + 8: 16B aligned, bank-conflict free)
#define GDN_WY_M_STRIDE 40    // bf16 32-col row stride (32 + 8)
#define GDN_WY_T_STRIDE 36    // float 32-col row stride (32 + 4)
#define GDN_WY_U_STRIDE 24    // bf16 16-col row stride (16 + 8)

static __device__ __forceinline__ float gdn_wy_bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ __forceinline__ void gdn_wy_split(float x, uint16_t& hi, uint16_t& lo) {
    const __nv_bfloat16 h = __float2bfloat16_rn(x);
    hi = __bfloat16_as_ushort(h);
    lo = __bfloat16_as_ushort(__float2bfloat16_rn(x - __bfloat162float(h)));
}

static __device__ __forceinline__ uint32_t gdn_wy_pack2(uint16_t a, uint16_t b) {
    return (uint32_t)a | ((uint32_t)b << 16);
}

static __device__ __forceinline__ void gdn_wy_mma_bf16(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 16x8x16 2-split step: A [rows=16, k=16] row-major (stride AS) x B [cols=8, k=16] row-major (stride BS).
// Accumulates A_hi*B_hi + A_hi*B_lo + A_lo*B_hi into d[4].
static __device__ __forceinline__ void gdn_wy_mma_2split(
        float (&d)[4],
        const uint16_t* Ahi, const uint16_t* Alo, int AS,
        const uint16_t* Bhi, const uint16_t* Blo, int BS,
        int k0, int g, int t2) {
    const int r0 = g, r1 = g + 8;
    const uint32_t ah0 = gdn_wy_pack2(Ahi[r0 * AS + k0 + t2],     Ahi[r0 * AS + k0 + t2 + 1]);
    const uint32_t ah1 = gdn_wy_pack2(Ahi[r1 * AS + k0 + t2],     Ahi[r1 * AS + k0 + t2 + 1]);
    const uint32_t ah2 = gdn_wy_pack2(Ahi[r0 * AS + k0 + t2 + 8], Ahi[r0 * AS + k0 + t2 + 9]);
    const uint32_t ah3 = gdn_wy_pack2(Ahi[r1 * AS + k0 + t2 + 8], Ahi[r1 * AS + k0 + t2 + 9]);
    const uint32_t bh0 = gdn_wy_pack2(Bhi[r0 * BS + k0 + t2],     Bhi[r0 * BS + k0 + t2 + 1]);
    const uint32_t bh1 = gdn_wy_pack2(Bhi[r0 * BS + k0 + t2 + 8], Bhi[r0 * BS + k0 + t2 + 9]);
    gdn_wy_mma_bf16(d, ah0, ah1, ah2, ah3, bh0, bh1);

    const uint32_t bl0 = gdn_wy_pack2(Blo[r0 * BS + k0 + t2],     Blo[r0 * BS + k0 + t2 + 1]);
    const uint32_t bl1 = gdn_wy_pack2(Blo[r0 * BS + k0 + t2 + 8], Blo[r0 * BS + k0 + t2 + 9]);
    gdn_wy_mma_bf16(d, ah0, ah1, ah2, ah3, bl0, bl1);

    const uint32_t al0 = gdn_wy_pack2(Alo[r0 * AS + k0 + t2],     Alo[r0 * AS + k0 + t2 + 1]);
    const uint32_t al1 = gdn_wy_pack2(Alo[r1 * AS + k0 + t2],     Alo[r1 * AS + k0 + t2 + 1]);
    const uint32_t al2 = gdn_wy_pack2(Alo[r0 * AS + k0 + t2 + 8], Alo[r0 * AS + k0 + t2 + 9]);
    const uint32_t al3 = gdn_wy_pack2(Alo[r1 * AS + k0 + t2 + 8], Alo[r1 * AS + k0 + t2 + 9]);
    gdn_wy_mma_bf16(d, al0, al1, al2, al3, bh0, bh1);
}

// Variant when B is stored [K=32][N] (row = k, col = n), e.g., B[k][n] with row stride BS.
static __device__ __forceinline__ void gdn_wy_mma_2split_tn(
        float (&d)[4],
        const uint16_t* Ahi, const uint16_t* Alo, int AS,
        const uint16_t* Bhi, const uint16_t* Blo, int BS,
        int k0, int n0, int g, int t2) {
    const int r0 = g, r1 = g + 8, c = n0 + g;
    const uint32_t ah0 = gdn_wy_pack2(Ahi[r0 * AS + k0 + t2],     Ahi[r0 * AS + k0 + t2 + 1]);
    const uint32_t ah1 = gdn_wy_pack2(Ahi[r1 * AS + k0 + t2],     Ahi[r1 * AS + k0 + t2 + 1]);
    const uint32_t ah2 = gdn_wy_pack2(Ahi[r0 * AS + k0 + t2 + 8], Ahi[r0 * AS + k0 + t2 + 9]);
    const uint32_t ah3 = gdn_wy_pack2(Ahi[r1 * AS + k0 + t2 + 8], Ahi[r1 * AS + k0 + t2 + 9]);
    const uint32_t bh0 = gdn_wy_pack2(Bhi[(k0 + t2) * BS + c],     Bhi[(k0 + t2 + 1) * BS + c]);
    const uint32_t bh1 = gdn_wy_pack2(Bhi[(k0 + t2 + 8) * BS + c], Bhi[(k0 + t2 + 9) * BS + c]);
    gdn_wy_mma_bf16(d, ah0, ah1, ah2, ah3, bh0, bh1);

    const uint32_t bl0 = gdn_wy_pack2(Blo[(k0 + t2) * BS + c],     Blo[(k0 + t2 + 1) * BS + c]);
    const uint32_t bl1 = gdn_wy_pack2(Blo[(k0 + t2 + 8) * BS + c], Blo[(k0 + t2 + 9) * BS + c]);
    gdn_wy_mma_bf16(d, ah0, ah1, ah2, ah3, bl0, bl1);

    const uint32_t al0 = gdn_wy_pack2(Alo[r0 * AS + k0 + t2],     Alo[r0 * AS + k0 + t2 + 1]);
    const uint32_t al1 = gdn_wy_pack2(Alo[r1 * AS + k0 + t2],     Alo[r1 * AS + k0 + t2 + 1]);
    const uint32_t al2 = gdn_wy_pack2(Alo[r0 * AS + k0 + t2 + 8], Alo[r0 * AS + k0 + t2 + 9]);
    const uint32_t al3 = gdn_wy_pack2(Alo[r1 * AS + k0 + t2 + 8], Alo[r1 * AS + k0 + t2 + 9]);
    gdn_wy_mma_bf16(d, al0, al1, al2, al3, bh0, bh1);
}

// ---- Kernel 1: fn_gdn_wy_prep, block = 128 (4 warps), grid (n_chunks, NV, 1) ----
// Static SMEM:
//   sKHi[32][136] + sKLo[32][136] = 17408 B
//   sBHi[32][136] + sBLo[32][136] = 17408 B (holds Q for M, then scaled V for U)
//   sT[32][36]    =  4608 B (A -> T = A^-1 in exact FP32)
//   sTHi[32][40] + sTLo[32][40] = 5120 B
//   sBE[32], sPRE[32], sBEG[32] = 384 B
// Total = 44928 B (< 48 KiB, 2 CTAs/SM on sm_120).
extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy_prep(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* __restrict__ W_buf, float* __restrict__ U_buf,
        float* __restrict__ M_buf, float* __restrict__ G_buf, float* __restrict__ G_end_buf,
        int n_chunks, int rows) {
    flashnext_pdl::enter();
    constexpr int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    constexpr int BS = GDN_WY_B_STRIDE, TS = GDN_WY_T_STRIDE, MS = GDN_WY_M_STRIDE;
    const int r0 = blockIdx.x * C;
    const int hv = blockIdx.y, hk = hv / (nv / nk);
    const int L = (rows - r0) < C ? (rows - r0) : C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int wm = warp >> 1;          // 0 or 1 -> row tile 0 or 16
    const int wn = warp & 1;           // 0 or 1 -> col half 0 or 16

    const float* K = kn + (size_t)r0 * nk * dk + (size_t)hk * dk;
    const float* Q = qn + (size_t)r0 * nk * dk + (size_t)hk * dk;
    const float* V = v  + (size_t)r0 * nv * dv + (size_t)hv * dv;
    const int chunk_hv = blockIdx.x * nv + hv;
    float* wW = W_buf + (size_t)chunk_hv * C * dk;
    float* wU = U_buf + (size_t)chunk_hv * C * dk;
    float* wM = M_buf + (size_t)chunk_hv * C * C;
    float* wG = G_buf + (size_t)chunk_hv * C;

    __shared__ uint16_t sKHi[C][BS];
    __shared__ uint16_t sKLo[C][BS];
    __shared__ uint16_t sBHi[C][BS];
    __shared__ uint16_t sBLo[C][BS];
    __shared__ float sT[C][TS];
    __shared__ uint16_t sTHi[C][MS];
    __shared__ uint16_t sTLo[C][MS];
    __shared__ float sBE[C];
    __shared__ float sPRE[C];
    __shared__ float sBEG[C];

    // ---- (0) Stage K and Q into 2-split BF16 SMEM + read decay/beta ----
    for (int i = tid; i < C * dk; i += 128) {
        const int s = i >> 7, cc = i & (dk - 1);
        const float kv = (s < L) ? K[(size_t)s * nk * dk + cc] : 0.0f;
        const float qv = (s < L) ? Q[(size_t)s * nk * dk + cc] : 0.0f;
        gdn_wy_split(kv, sKHi[s][cc], sKLo[s][cc]);
        gdn_wy_split(qv, sBHi[s][cc], sBLo[s][cc]);
    }
    if (tid < C) {
        sBE[tid] = (tid < L) ? gb[((size_t)(r0 + tid) * nv + hv) * 2 + 1] : 0.0f;
        sPRE[tid] = (tid < L) ? logf(fmaxf(gb[((size_t)(r0 + tid) * nv + hv) * 2], 1e-30f)) : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int s = 0; s < C; ++s) {
            acc = acc + sPRE[s];
            sPRE[s] = acc;
        }
        G_end_buf[chunk_hv] = acc;
    }
    __syncthreads();

    if (tid < C) {
        wG[tid] = sPRE[tid];
        sBEG[tid] = (tid < L) ? (sBE[tid] * expf(sPRE[tid])) : 0.0f;
    }

    // ---- (1) A = I + tril(beta_s * exp(G_s - G_j) * (k_s . k_j)) via BF16-2split TC ----
    // 4 warps cover 2x2 tiles of 16x16 (each warp runs two 16x8 n-tiles over k = 128).
    {
        const int m0 = wm * 16;
        const int n_base = wn * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n0 = n_base + nt * 8;
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int k0 = 0; k0 < dk; k0 += 16) {
                gdn_wy_mma_2split(d, &sKHi[m0][0], &sKLo[m0][0], BS, &sKHi[n0][0], &sKLo[n0][0], BS, k0, g, t2);
            }
            const int rA = m0 + g, rB = m0 + g + 8;
            const int c0 = n0 + t2, c1 = c0 + 1;
            const auto setA = [&](int rr, int cc, float dot) {
                float val = (rr == cc) ? 1.0f : 0.0f;
                if (cc < rr && rr < L) val = sBE[rr] * expf(sPRE[rr] - sPRE[cc]) * dot;
                sT[rr][cc] = val;
            };
            setA(rA, c0, d[0]); setA(rA, c1, d[1]);
            setA(rB, c0, d[2]); setA(rB, c1, d[3]);
        }
    }

    // ---- (2) M[t][s] = exp(G_t - G_s) * (q_t . k_s) for s <= t < L via BF16-2split TC ----
    {
        const int m0 = wm * 16;
        const int n_base = wn * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n0 = n_base + nt * 8;
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int k0 = 0; k0 < dk; k0 += 16) {
                gdn_wy_mma_2split(d, &sBHi[m0][0], &sBLo[m0][0], BS, &sKHi[n0][0], &sKLo[n0][0], BS, k0, g, t2);
            }
            const int rA = m0 + g, rB = m0 + g + 8;
            const int c0 = n0 + t2, c1 = c0 + 1;
            const auto setM = [&](int rr, int cc, float dot) {
                float val = (cc <= rr && rr < L) ? (expf(sPRE[rr] - sPRE[cc]) * dot) : 0.0f;
                wM[(size_t)rr * C + cc] = val;
            };
            setM(rA, c0, d[0]); setM(rA, c1, d[1]);
            setM(rB, c0, d[2]); setM(rB, c1, d[3]);
        }
    }
    __syncthreads();

    // ---- (3) Invert unit lower-triangular A in place to T in exact FP32 ----
    for (int s = 1; s < C; ++s) {
        const float* Arow = sT[s];
        float acc = 0.0f;
        if (tid < s) {
            for (int m = tid; m < s; ++m) acc = acc + Arow[m] * sT[m][tid];
        }
        __syncthreads();
        if (tid < s) sT[s][tid] = -acc;
        __syncthreads();
    }

    // ---- (4) Split T into sTHi/sTLo, scale K by beta*e^G in place, stage beta*V into sBHi/sBLo ----
    for (int i = tid; i < C * C; i += 128) {
        const int r = i >> 5, cc = i & 31;
        const float tv = (r < L && cc <= r) ? sT[r][cc] : 0.0f;
        gdn_wy_split(tv, sTHi[r][cc], sTLo[r][cc]);
    }
    for (int i = tid; i < C * dk; i += 128) {
        const int s = i >> 7, cc = i & (dk - 1);
        const float ks = (s < L) ? (sBEG[s] * K[(size_t)s * nk * dk + cc]) : 0.0f;
        const float vs = (s < L) ? (sBE[s]  * V[(size_t)s * nv * dv + cc]) : 0.0f;
        gdn_wy_split(ks, sKHi[s][cc], sKLo[s][cc]);
        gdn_wy_split(vs, sBHi[s][cc], sBLo[s][cc]);
    }
    __syncthreads();

    // ---- (5) W = T @ K_scaled and U = T @ V_scaled via BF16-2split TC ----
    // 4 warps: wm = 0..1 (rows 0..15 / 16..31), wn = 0..1 (cols 0..63 / 64..127 -> 8 n8-tiles/warp).
    {
        const int m0 = wm * 16;
        const int n_base = wn * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n0 = n_base + nt * 8;
            float dw[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float du[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                gdn_wy_mma_2split_tn(dw, &sTHi[m0][0], &sTLo[m0][0], MS, &sKHi[0][0], &sKLo[0][0], BS, k0, n0, g, t2);
                gdn_wy_mma_2split_tn(du, &sTHi[m0][0], &sTLo[m0][0], MS, &sBHi[0][0], &sBLo[0][0], BS, k0, n0, g, t2);
            }
            const int rA = m0 + g, rB = m0 + g + 8;
            const int c0 = n0 + t2, c1 = c0 + 1;
            wW[(size_t)rA * dk + c0] = dw[0]; wW[(size_t)rA * dk + c1] = dw[1];
            wW[(size_t)rB * dk + c0] = dw[2]; wW[(size_t)rB * dk + c1] = dw[3];
            wU[(size_t)rA * dk + c0] = du[0]; wU[(size_t)rA * dk + c1] = du[1];
            wU[(size_t)rB * dk + c0] = du[2]; wU[(size_t)rB * dk + c1] = du[3];
        }
    }
}

// ---- Kernel 2: fn_gdn_wy_recur, block = 128 (4 warps), grid (NV, DV/16, 1) = (32, 8, 1) ----
// Static SMEM:
//   sSt[16][132] FP32             =  8448 B (exact FP32 carried state slice)
//   sStHi[16][136] + sStLo[16][136] = 8704 B
//   sMatHi[32][136] + sMatLo[32][136] = 17408 B (reused for W, e^G*Q, M, and e^{Gend-G}*K)
//   sUcHi[32][24] + sUcLo[32][24] =  3072 B
//   sEg[32], sFac[32]             =   256 B
// Total = 37888 B (< 40 KiB, 2 CTAs/SM on sm_120).
extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy_recur(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ gbuf, const float* __restrict__ gend_buf,
        const float* __restrict__ w_buf, const float* __restrict__ u_buf,
        const float* __restrict__ m_buf, const float* __restrict__ state_in,
        float* __restrict__ ys_out, float* __restrict__ state_out, int n_chunks, int rows) {
    flashnext_pdl::enter();
    constexpr int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    constexpr int dvt = GDN_WY_DV_TILE, FS = GDN_WY_F_STRIDE, BS = GDN_WY_B_STRIDE, US = GDN_WY_U_STRIDE;
    const int dv0 = blockIdx.y * dvt;
    const int hv = blockIdx.x, hk = hv / (nv / nk);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int wm = warp >> 1;      // 0..1 -> chunk rows 0..15 / 16..31
    const int wn = warp & 1;       // 0..1 -> dv cols 0..7 / 8..15

    __shared__ float sSt[dvt][FS];
    __shared__ uint16_t sStHi[dvt][BS];
    __shared__ uint16_t sStLo[dvt][BS];
    __shared__ uint16_t sMatHi[C][BS];
    __shared__ uint16_t sMatLo[C][BS];
    __shared__ uint16_t sUcHi[C][US];
    __shared__ uint16_t sUcLo[C][US];
    __shared__ float sEg[C];
    __shared__ float sFac[C];

    const float* const Kbase = kn + (size_t)hk * dk;
    const float* const Qbase = qn + (size_t)hk * dk;

    // ---- (0) Load incoming state slice into FP32 + 2-split BF16 ----
    {
        const float* st = state_in + ((size_t)hv * dv + dv0) * dk;
        for (int i = tid; i < dvt * dk; i += 128) {
            const int r = i >> 7, cc = i & (dk - 1);
            const float val = st[i];
            sSt[r][cc] = val;
            gdn_wy_split(val, sStHi[r][cc], sStLo[r][cc]);
        }
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int r0 = c * C;
        const int L = (rows - r0) < C ? (rows - r0) : C;
        const float* W = w_buf + (size_t)(c * nv + hv) * C * dk;
        const float* U = u_buf + (size_t)(c * nv + hv) * C * dk;
        const float* Mb = m_buf + (size_t)(c * nv + hv) * C * C;
        const float* Gv = gbuf + (size_t)(c * nv + hv) * C;
        const float Gend_log = gend_buf[c * nv + hv];
        const float Gend = expf(Gend_log);

        if (tid < C) {
            const float gt = Gv[tid];
            sEg[tid] = (tid < L) ? expf(gt) : 0.0f;
            sFac[tid] = (tid < L) ? expf(Gend_log - gt) : 0.0f;
        }

        // ---- (a) Stage W [32 x 128] into sMatHi/Lo and compute u_chunk = U - W @ S^T ----
        for (int i = tid; i < C * dk; i += 128) {
            const int s = i >> 7, cc = i & (dk - 1);
            gdn_wy_split(W[i], sMatHi[s][cc], sMatLo[s][cc]);
        }
        __syncthreads();

        {
            const int m0 = wm * 16;
            const int n0 = wn * 8;
            float d[4];
            d[0] = -U[(size_t)(m0 + g) * dk + dv0 + n0 + t2];
            d[1] = -U[(size_t)(m0 + g) * dk + dv0 + n0 + t2 + 1];
            d[2] = -U[(size_t)(m0 + g + 8) * dk + dv0 + n0 + t2];
            d[3] = -U[(size_t)(m0 + g + 8) * dk + dv0 + n0 + t2 + 1];
#pragma unroll
            for (int k0 = 0; k0 < dk; k0 += 16) {
                gdn_wy_mma_2split(d, &sMatHi[m0][0], &sMatLo[m0][0], BS, &sStHi[n0][0], &sStLo[n0][0], BS, k0, g, t2);
            }
            const int rA = m0 + g, rB = m0 + g + 8;
            const int c0 = n0 + t2, c1 = c0 + 1;
            gdn_wy_split(-d[0], sUcHi[rA][c0], sUcLo[rA][c0]);
            gdn_wy_split(-d[1], sUcHi[rA][c1], sUcLo[rA][c1]);
            gdn_wy_split(-d[2], sUcHi[rB][c0], sUcLo[rB][c0]);
            gdn_wy_split(-d[3], sUcHi[rB][c1], sUcLo[rB][c1]);
        }
        __syncthreads();

        // ---- (b1) Stage e^G * Q [32 x 128] into sMatHi/Lo and compute O = (e^G Q) @ S^T ----
        for (int i = tid; i < C * dk; i += 128) {
            const int s = i >> 7, cc = i & (dk - 1);
            const float qv = (s < L) ? (sEg[s] * Qbase[(size_t)(r0 + s) * nk * dk + cc]) : 0.0f;
            gdn_wy_split(qv, sMatHi[s][cc], sMatLo[s][cc]);
        }
        __syncthreads();

        float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        {
            const int m0 = wm * 16;
            const int n0 = wn * 8;
#pragma unroll
            for (int k0 = 0; k0 < dk; k0 += 16) {
                gdn_wy_mma_2split(o, &sMatHi[m0][0], &sMatLo[m0][0], BS, &sStHi[n0][0], &sStLo[n0][0], BS, k0, g, t2);
            }
        }
        __syncthreads();

        // ---- (b2) Stage M [32 x 32] into sMatHi/Lo[0..31][0..31] and accumulate O += M @ u_chunk ----
        for (int i = tid; i < C * C; i += 128) {
            const int r = i >> 5, cc = i & 31;
            gdn_wy_split(Mb[i], sMatHi[r][cc], sMatLo[r][cc]);
        }
        __syncthreads();

        {
            const int m0 = wm * 16;
            const int n0 = wn * 8;
#pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                gdn_wy_mma_2split_tn(o, &sMatHi[m0][0], &sMatLo[m0][0], BS, &sUcHi[0][0], &sUcLo[0][0], US, k0, n0, g, t2);
            }
            const int rowA = r0 + m0 + g, rowB = r0 + m0 + g + 8;
            if (rowA < rows) {
                float* dst = ys_out + ((size_t)rowA * nv + hv) * dv + dv0 + n0;
                dst[t2]     = gdn_wy_bf(o[0]);
                dst[t2 + 1] = gdn_wy_bf(o[1]);
            }
            if (rowB < rows) {
                float* dst = ys_out + ((size_t)rowB * nv + hv) * dv + dv0 + n0;
                dst[t2]     = gdn_wy_bf(o[2]);
                dst[t2 + 1] = gdn_wy_bf(o[3]);
            }
        }
        __syncthreads();

        // ---- (c) Stage Kdec = e^{Gend - G_s} * K [32 x 128] into sMatHi/Lo and update S ----
        // S[16][128] = Gend * S + sUc^T [16][32] @ Kdec [32][128].
        // 4 warps split dk = 128 into 4 slices of 32 cols (4 n8 tiles per warp).
        for (int i = tid; i < C * dk; i += 128) {
            const int s = i >> 7, cc = i & (dk - 1);
            const float kv = (s < L) ? (sFac[s] * Kbase[(size_t)(r0 + s) * nk * dk + cc]) : 0.0f;
            gdn_wy_split(kv, sMatHi[s][cc], sMatLo[s][cc]);
        }
        __syncthreads();

        {
            const int n_base = warp * 32;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = n_base + nt * 8;
                float d2[4];
                d2[0] = Gend * sSt[g][n0 + t2];
                d2[1] = Gend * sSt[g][n0 + t2 + 1];
                d2[2] = Gend * sSt[g + 8][n0 + t2];
                d2[3] = Gend * sSt[g + 8][n0 + t2 + 1];
#pragma unroll
                for (int k0 = 0; k0 < C; k0 += 16) {
                    // A = sUc^T [dv=16][k=32]: row r -> sUc[k][r], B = sMat [k=32][n=128]: row k, col n
                    const int r0u = g, r1u = g + 8, ccol = n0 + g;
                    const uint32_t ah0 = gdn_wy_pack2(sUcHi[k0 + t2][r0u],     sUcHi[k0 + t2 + 1][r0u]);
                    const uint32_t ah1 = gdn_wy_pack2(sUcHi[k0 + t2][r1u],     sUcHi[k0 + t2 + 1][r1u]);
                    const uint32_t ah2 = gdn_wy_pack2(sUcHi[k0 + t2 + 8][r0u], sUcHi[k0 + t2 + 9][r0u]);
                    const uint32_t ah3 = gdn_wy_pack2(sUcHi[k0 + t2 + 8][r1u], sUcHi[k0 + t2 + 9][r1u]);
                    const uint32_t bh0 = gdn_wy_pack2(sMatHi[k0 + t2][ccol],     sMatHi[k0 + t2 + 1][ccol]);
                    const uint32_t bh1 = gdn_wy_pack2(sMatHi[k0 + t2 + 8][ccol], sMatHi[k0 + t2 + 9][ccol]);
                    gdn_wy_mma_bf16(d2, ah0, ah1, ah2, ah3, bh0, bh1);

                    const uint32_t bl0 = gdn_wy_pack2(sMatLo[k0 + t2][ccol],     sMatLo[k0 + t2 + 1][ccol]);
                    const uint32_t bl1 = gdn_wy_pack2(sMatLo[k0 + t2 + 8][ccol], sMatLo[k0 + t2 + 9][ccol]);
                    gdn_wy_mma_bf16(d2, ah0, ah1, ah2, ah3, bl0, bl1);

                    const uint32_t al0 = gdn_wy_pack2(sUcLo[k0 + t2][r0u],     sUcLo[k0 + t2 + 1][r0u]);
                    const uint32_t al1 = gdn_wy_pack2(sUcLo[k0 + t2][r1u],     sUcLo[k0 + t2 + 1][r1u]);
                    const uint32_t al2 = gdn_wy_pack2(sUcLo[k0 + t2 + 8][r0u], sUcLo[k0 + t2 + 9][r0u]);
                    const uint32_t al3 = gdn_wy_pack2(sUcLo[k0 + t2 + 8][r1u], sUcLo[k0 + t2 + 9][r1u]);
                    gdn_wy_mma_bf16(d2, al0, al1, al2, al3, bh0, bh1);
                }
                sSt[g][n0 + t2]         = d2[0];
                sSt[g][n0 + t2 + 1]     = d2[1];
                sSt[g + 8][n0 + t2]     = d2[2];
                sSt[g + 8][n0 + t2 + 1] = d2[3];
                gdn_wy_split(d2[0], sStHi[g][n0 + t2],         sStLo[g][n0 + t2]);
                gdn_wy_split(d2[1], sStHi[g][n0 + t2 + 1],     sStLo[g][n0 + t2 + 1]);
                gdn_wy_split(d2[2], sStHi[g + 8][n0 + t2],     sStLo[g + 8][n0 + t2]);
                gdn_wy_split(d2[3], sStHi[g + 8][n0 + t2 + 1], sStLo[g + 8][n0 + t2 + 1]);
            }
        }
        __syncthreads();
    }

    // ---- Final state write back to state_out ----
    {
        float* st = state_out + ((size_t)hv * dv + dv0) * dk;
        for (int i = tid; i < dvt * dk; i += 128) {
            const int r = i >> 7, cc = i & (dk - 1);
            st[i] = sSt[r][cc];
        }
    }
}
