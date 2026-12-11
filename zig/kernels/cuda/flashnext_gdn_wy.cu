// Standalone high-SM chunked-WY Tensor-Core GDN prefill kernels (WP-2A4), C = 64 tokens/chunk.
// Kernel 1 (fn_gdn_wy_prep, grid = (n_chunks, NV, 1), block = 256): per-chunk parallel dense builds of
// A = I + tril(beta_s * exp(G_s - G_j) * (k_s . k_j)), M = tril(exp(G_t - G_s) * (q_t . k_s)), the unit
// lower-triangular inverse T = A^-1, W = T @ (diag(beta e^G) K), U = T @ (diag(beta) V), G_buf(G_t log <= 0) and
// G_end[e^{G_{L-1}}], all fp32. Kernel 2 (fn_gdn_wy_recur, grid = (NV, DV/32, 1) = (32, 4, 1), block = 128)
// walks the chunks with tf32 mma.sync.aligned.m16n8k8 GEMMs per 32-value-dim slice, writes ys_out with
// the exact bf() rounding of fn_gdn_rows, and writes state_out from the carried 32 x 128 state tile.
//
// Exact contract from flashnext_batch.cu gdn_rows (value head hv, key head hk = hv / (NV / NK)):
//   per row r: S *= g[r]; kv[dv] = sum_dk S[dv][dk] k[r][dk]; delta[dv] = (v[dv] - kv[dv]) * beta;
//   S[dv][dk] += k[dk] * delta[dv]; ys_out[r][dv] = bf(sum_dk S[dv][dk] q[r][dk]).
// Chunked-WY with G_t = sum_{i<=t} log g_i: every exponential is exp(G_t) or exp(G_t - G_s) with a
// non-positive exponent (g_i in (0, 1] makes G_t <= 0 monotonically), so nothing can overflow. Padded
// rows carry exact zeros on U/W/M/G_buf, so a tail chunk L < 64 needs no special cases in Kernel 2.

#include <stdint.h>
#include "flashnext_pdl.cuh"

#define GDN_WY_CHUNK 64 // C tokens per chunk
#define GDN_WY_NK 16   // key heads
#define GDN_WY_NV 32   // value heads
#define GDN_WY_DK 128  // key dim
#define GDN_WY_DV 128  // value dim

static __device__ __forceinline__ float gdn_wy_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// tf32 cvt for mma.sync operands (round to nearest even). m16n8k8 frag layouts: A = {(g, t), (g+8, t),
// (g, t+4), (g+8, t+4)}, B = {(t, g), (t+4, g)}, acc c0..c3 = {(g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)},
// g = lane >> 2, t = lane & 3.
static __device__ __forceinline__ uint32_t gdn_wy_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void gdn_wy_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- Kernel 1: fn_gdn_wy_prep, block = 256, grid (n_chunks, NV, 1) ----
extern "C" __global__ void __launch_bounds__(256) fn_gdn_wy_prep(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* __restrict__ W_buf, float* __restrict__ U_buf,
        float* __restrict__ M_buf, float* __restrict__ G_buf, float* __restrict__ G_end_buf,
        int n_chunks, int rows) {
    flashnext_pdl::enter();
    const int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    const int r0 = blockIdx.x * C;
    const int hv = blockIdx.y, hk = hv / (nv / nk);
    const int L = (rows - r0) < C ? (rows - r0) : C; // tail guard, L >= 1
    const int t = threadIdx.x;
    const float* K = kn + (size_t)r0 * nk * dk + (size_t)hk * dk; // row stride nk * dk
    const float* Q = qn + (size_t)r0 * nk * dk + (size_t)hk * dk;
    const float* V = v + (size_t)r0 * nv * dv + (size_t)hv * dv;  // row stride nv * dv
    const int chunk_hv = blockIdx.x * nv + hv;
    float* wW = W_buf + (size_t)chunk_hv * C * dk;
    float* wU = U_buf + (size_t)chunk_hv * C * dk;
    float* wM = M_buf + (size_t)chunk_hv * C * C;
    float* wG = G_buf + (size_t)chunk_hv * C;

    __shared__ float sT[C][C]; // A, then T = A^-1 in place
    __shared__ float sBE[C];  // beta_t (exact zeros on padded rows)
    __shared__ float sPRE[C]; // prefix G_t = sum_{i<=t} log g_i (<= 0)

    // ---- (1) raw log decay and beta of the chunk's rows ----
    if (t < C) {
        sBE[t] = (t < L) ? gb[((size_t)(r0 + t) * nv + hv) * 2 + 1] : 0.0f;
        sPRE[t] = (t < L) ? logf(fmaxf(gb[((size_t)(r0 + t) * nv + hv) * 2], 1e-30f)) : 0.0f;
    }
    __syncthreads();
    if (t == 0) { // prefix: G_s = G_{s-1} + log g_s
        float acc = 0.0f;
        for (int s = 0; s < C; ++s) {
            acc = acc + sPRE[s];
            sPRE[s] = acc;
        }
        G_end_buf[chunk_hv] = acc; // e^{G_{L-1}} exponentiated once per row into G below
    }
    __syncthreads();

    // ---- (2) A[s][j] = beta_s * exp(G_s - G_j) * (k_s . k_j), j < s < L; unit diagonal, 0 above ----
    for (int e = t; e < C * C; e += blockDim.x) {
        const int s = e / C, j = e % C;
        float a = (s == j) ? 1.0f : 0.0f;
        if (j < s && s < L) {
            const float* ks = K + (size_t)s * nk * dk;
            const float* kj = K + (size_t)j * nk * dk;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) dot = dot + ks[i] * kj[i];
            a = sBE[s] * expf(sPRE[s] - sPRE[j]) * dot;
        }
        sT[s][j] = a;
    }
    __syncthreads();

    // ---- (3) invert the unit lower-triangular A in place to T ----
    // T[s][j] = -sum_{m=j}^{s-1} A[s][m] T[m][j]: each thread sums into registers first, then a barrier
    // splits each round s's reads (rows m < s and own row) from its writes (row s columns j < s). Each
    // (s, j) word is read by exactly its own writer thread, whose program order keeps the read first.
    for (int s = 1; s < C; ++s) {
        const float* Arow = sT[s];
        float acc = 0.0f;
        if (t < s) {
            const int j = t;
            for (int m = j; m < s; ++m) acc = acc + Arow[m] * sT[m][j];
        }
        __syncthreads();
        if (t < s) sT[s][t] = -acc;
        __syncthreads();
    }

    // ---- (4) M[t][s] = exp(G_t - G_s) * (q_t . k_s) for s <= t < L, zeros otherwise ----
    for (int e = t; e < C * C; e += blockDim.x) {
        const int p = e / C, q2 = e % C;
        float mm = 0.0f;
        if (q2 <= p && p < L) {
            const float* ks = K + (size_t)q2 * nk * dk;
            const float* qt = Q + (size_t)p * nk * dk;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) dot = dot + qt[i] * ks[i];
            mm = expf(sPRE[p] - sPRE[q2]) * dot;
        }
        wM[(size_t)p * C + q2] = mm;
    }

    // ---- (5) W = T @ (diag(beta e^G) K), U = T @ (diag(beta) V); rows s >= L stay exact zeros ----
    for (int e = t; e < C * dk; e += blockDim.x) {
        const int s = e >> 7, cc = e & (dk - 1); // dk = 128
        float w = 0.0f, u = 0.0f;
        if (s < L) {
            for (int j = 0; j <= s; ++j) {
                const float tj = sT[s][j];
                w = w + tj * expf(sPRE[j]) * sBE[j] * K[(size_t)j * nk * dk + cc];
                u = u + tj * sBE[j] * V[(size_t)j * nv * dv + cc];
            }
        }
        wW[(size_t)s * dk + cc] = w;
        wU[(size_t)s * dk + cc] = u;
    }

    // ---- (6) G_buf G_t (raw log <= 0; never underflows), zero log on padded rows ----
    for (int s = t; s < C; s += blockDim.x) wG[s] = sPRE[s]; // raw log G_t <= 0, exact 0 on padded rows
}

// ---- Kernel 2: fn_gdn_wy_recur — block 128 (4 warps), grid (NV, DV/32, 1), DV_TILE = 32 ----
extern "C" __global__ void __launch_bounds__(128, 4) fn_gdn_wy_recur(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ gbuf, const float* __restrict__ gend_buf,
        const float* __restrict__ w_buf, const float* __restrict__ u_buf,
        const float* __restrict__ m_buf, const float* __restrict__ state_in,
        float* __restrict__ ys_out, float* __restrict__ state_out, int n_chunks, int rows) {
    flashnext_pdl::enter();
    const int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    const int dv0 = blockIdx.y * 32;
    const int hv = blockIdx.x, hk = hv / (nv / nk);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int s0 = warp * 16;     // this warp's m16 row tile inside the 64-row chunk
    const int g = lane >> 2;     // fragment group base row/col 0..7
    const int f2 = (lane & 3) * 2; // fragment column 2t
    const int tt = lane & 3;     // A-fragment column t (t = lane & 3)

    __shared__ float sSt[32][dk]; // 16 KB: carried DV_TILE x DK state slice (rows dv0..dv0+31)
    __shared__ float sUc[C][32]; // 8 KB: u_chunk [64 rows][32 dv]
    const float* const Kbase = kn + (size_t)hk * dk;  // + (r0 + s) * nk * dk
    const float* const Qbase = qn + (size_t)hk * dk; // + (r0 + t) * nk * dk

    // ---- (0) incoming state slice: state_in ((size_t)hv * dv + (dv0 + r)) * dk + c ----
    {
        const float* st = state_in + ((size_t)hv * dv + dv0) * dk;
        float* sFlat = &sSt[0][0];
        for (int i = t; i < 32 * dk; i += 128) sFlat[i] = st[i];
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int r0 = c * C;
        const int L = (rows - r0) < C ? (rows - r0) : C; // tail guard: L = min(C, rows - r0)
        const float* W = w_buf + (size_t)(c * nv + hv) * C * dk;
        const float* U = u_buf + (size_t)(c * nv + hv) * C * dk;
        const float* Mb = m_buf + (size_t)(c * nv + hv) * C * C;
        const float* Gv = gbuf + (size_t)(c * nv + hv) * C; // raw G_t logs (<= 0), exact 0 on padded rows
        const float Gend_log = gend_buf[c * nv + hv];     // raw G_{L-1} <= 0
        const float Gend = expf(Gend_log);                 // e^{G_{L-1}} in (0, 1]
        const int row_g = r0 + s0 + g, row_g8 = r0 + s0 + g + 8;
        const bool ok_g = row_g < rows, ok_g8 = row_g8 < rows;
        const float sGg = expf(Gv[s0 + g]), sGg8 = expf(Gv[s0 + g + 8]); // e^{G_t} Qdec scales, (0, 1]
        const float* Mr = Mb + (size_t)s0 * C;
        const float* Wr = W + (size_t)s0 * dk;

        // ---- (a) u_chunk = U - W @ S^T: m16 rows s0..s0+15 per warp, four n8 tiles (32 dv), k = dk ----
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n8 = nt * 8;
            float d[4];
            d[0] = -U[(size_t)(s0 + g) * dk + dv0 + n8 + f2];
            d[1] = -U[(size_t)(s0 + g) * dk + dv0 + n8 + f2 + 1];
            d[2] = -U[(size_t)(s0 + g + 8) * dk + dv0 + n8 + f2];
            d[3] = -U[(size_t)(s0 + g + 8) * dk + dv0 + n8 + f2 + 1];
#pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                const int dg = k8 * 8;
                const uint32_t a0 = gdn_wy_tf32(Wr[g * dk + dg + tt]);
                const uint32_t a1 = gdn_wy_tf32(Wr[(g + 8) * dk + dg + tt]);
                const uint32_t a2 = gdn_wy_tf32(Wr[g * dk + dg + tt + 4]);
                const uint32_t a3 = gdn_wy_tf32(Wr[(g + 8) * dk + dg + tt + 4]);
                const uint32_t b0 = gdn_wy_tf32(sSt[n8 + g][dg + tt]);
                const uint32_t b1 = gdn_wy_tf32(sSt[n8 + g][dg + tt + 4]);
                gdn_wy_mma(d, a0, a1, a2, a3, b0, b1);
            }
            // u_chunk = U - W @ S^T: mma returns W @ S^T on top of the -U seed, so store -d.
            sUc[s0 + g][n8 + f2] = -d[0];
            sUc[s0 + g][n8 + f2 + 1] = -d[1];
            sUc[s0 + g + 8][n8 + f2] = -d[2];
            sUc[s0 + g + 8][n8 + f2 + 1] = -d[3];
        }
        __syncthreads();

        // ---- (b) O = e^G Q @ S^T + M @ u_chunk; bf() rounded ys_out stores, guarded against the tail ----
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n8 = nt * 8;
            float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const float* qr = Qbase + (size_t)row_g * nk * dk;
            const float* qr8 = Qbase + (size_t)row_g8 * nk * dk;
#pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) { // Qdec @ S^T: k = dk
                const int dg = k8 * 8;
                const uint32_t a0 = gdn_wy_tf32(ok_g ? sGg * qr[dg + tt] : 0.0f);
                const uint32_t a1 = gdn_wy_tf32(ok_g8 ? sGg8 * qr8[dg + tt] : 0.0f);
                const uint32_t a2 = gdn_wy_tf32(ok_g ? sGg * qr[dg + tt + 4] : 0.0f);
                const uint32_t a3 = gdn_wy_tf32(ok_g8 ? sGg8 * qr8[dg + tt + 4] : 0.0f);
                const uint32_t b0 = gdn_wy_tf32(sSt[n8 + g][dg + tt]);
                const uint32_t b1 = gdn_wy_tf32(sSt[n8 + g][dg + tt + 4]);
                gdn_wy_mma(o, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) { // M @ u_chunk: k = s
                const int dg = k8 * 8;
                const uint32_t m0 = gdn_wy_tf32(Mr[g * C + dg + tt]);
                const uint32_t m1 = gdn_wy_tf32(Mr[(g + 8) * C + dg + tt]);
                const uint32_t m2 = gdn_wy_tf32(Mr[g * C + dg + tt + 4]);
                const uint32_t m3 = gdn_wy_tf32(Mr[(g + 8) * C + dg + tt + 4]);
                const uint32_t b0 = gdn_wy_tf32(sUc[dg + tt][n8 + g]);
                const uint32_t b1 = gdn_wy_tf32(sUc[dg + tt + 4][n8 + g]);
                gdn_wy_mma(o, m0, m1, m2, m3, b0, b1);
            }
            if (ok_g) {
                float* dst = ys_out + ((size_t)row_g * nv + hv) * dv + dv0 + n8;
                dst[f2] = gdn_wy_bf(o[0]);
                dst[f2 + 1] = gdn_wy_bf(o[1]);
            }
            if (ok_g8) {
                float* dst = ys_out + ((size_t)row_g8 * nv + hv) * dv + dv0 + n8;
                dst[f2] = gdn_wy_bf(o[2]);
                dst[f2 + 1] = gdn_wy_bf(o[3]);
            }
        }
        __syncthreads(); // all warps must finish reading sSt in (b) before (c) updates sSt in place

        // ---- (c) S = e^{G_{L-1}} S + u^T @ Kdec; Kdec[s][dk] = e^{G_{L-1}-G_s} k_s ----
        // Per warp: m16 dv rows moff..moff+15, eight n8 tiles over noff..noff+63 dk cols, k = s (64).
        const int moff = (warp & 1) * 16;   // warps 0/2 rows 0..15, warps 1/3 rows 16..31
        const int noff = (warp >> 1) * 64; // each m16 pair covers 64 dk cols
        for (int n8 = 0; n8 < 8; ++n8) {
            const int dc = noff + n8 * 8;
            float d2[4];
            d2[0] = Gend * sSt[moff + g][dc + f2];
            d2[1] = Gend * sSt[moff + g][dc + f2 + 1];
            d2[2] = Gend * sSt[moff + g + 8][dc + f2];
            d2[3] = Gend * sSt[moff + g + 8][dc + f2 + 1];
#pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) { // k = s: rows dg..dg+7 (zeros stay beyond L)
                const int dg = k8 * 8;
                const int sA = dg + tt, sB = dg + tt + 4;
                const bool inA = sA < L, inB = sB < L;
                // Direct exp(G_{L-1} - G_s) <= 1: no division of two underflowed exponentials, so a
                // strong-decay row (g ~ 1e-4, G ~ -9.2) stays finite instead of 0/0 NaN.
                const float facA = expf(Gend_log - Gv[sA]);
                const float facB = expf(Gend_log - Gv[sB]);
                const uint32_t a0 = gdn_wy_tf32(sUc[sA][moff + g]);
                const uint32_t a1 = gdn_wy_tf32(sUc[sA][moff + g + 8]);
                const uint32_t a2 = gdn_wy_tf32(sUc[sB][moff + g]);
                const uint32_t a3 = gdn_wy_tf32(sUc[sB][moff + g + 8]);
                const uint32_t b0 = gdn_wy_tf32(inA ? facA * Kbase[(size_t)(r0 + sA) * nk * dk + dc + g] : 0.0f);
                const uint32_t b1 = gdn_wy_tf32(inB ? facB * Kbase[(size_t)(r0 + sB) * nk * dk + dc + g] : 0.0f);
                gdn_wy_mma(d2, a0, a1, a2, a3, b0, b1);
            }
            sSt[moff + g][dc + f2] = d2[0];
            sSt[moff + g][dc + f2 + 1] = d2[1];
            sSt[moff + g + 8][dc + f2] = d2[2];
            sSt[moff + g + 8][dc + f2 + 1] = d2[3];
        }
        __syncthreads(); // the next chunk's GEMM1 reads sSt and sUc; the carried state is now in SMEM
    }

    // ---- final state write: rows dv0..dv0+31, all dk, back out to state_out ----
    for (int i = t; i < 32 * dk; i += 128) {
        const float* sFlat = &sSt[0][0];
        float* st = state_out + ((size_t)hv * dv + dv0) * dk;
        st[i] = sFlat[i];
    }
}
