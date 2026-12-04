// Qwen3.8 Flash Next / Qwen4-35B chunked-WY Gated DeltaNet prefill for Intel Xe2 (XPU_GDN_CHUNK=1).
// Its own image (flashnext_gdnchunk -DFN_SHAPE=125, flashnext35_gdnchunk -DFN_SHAPE=35; -cl-mad-enable, 128 GRF).
// The kernels take NK and NV as arguments, so one image serves every TP shard of its shape.
//
// It replaces fn_gdn_rows (fn_mixers.cl) for rows >= 64. fn_mixers.cl stays the reference. In row-vector form, with
// H = S^T [128 K, 128 V] for value head hv and key head hk = hv / (NV / NK), each row t does
//   H_t = g_t H_{t-1} + k_t^T d_t,   d_t = beta_t (v_t - g_t k_t H_{t-1}),   y_t = rbf(q_t H_t).
// Chunks of C = 64 rows (the last one has m = rows - 64 c rows; the rows past m get g = 1, beta = 0, q = k = v = 0,
// which leaves every product unchanged and adds nothing):
//   D[i][j] = D[i-1][j] g_i (D[j][j] = 1), gamma_i = gamma_{i-1} g_i (gamma_0 = g_0): products only, no log or exp,
//   L[i][j] = beta_i D[i][j] (k_i . k_j) for j < i, T = (I + L)^-1 (unit lower triangular, f32 forward substitution),
//   W = T diag(beta gamma) K, U = T diag(beta) V, QKc[i][j] = D[i][j] (q_i . k_j) for j <= i,
//   Delta = U - W H, Y = rbf((gamma . Q) H + QKc Delta), H' = gamma_63 H + (D[63][.] . K)^T Delta.
// fn_gdn_chunk_prep builds W, U, QKc, gamma and D[63][.] for every (chunk, value head) at once. fn_gdn_chunk_scan
// walks the chunks in order; each work-group keeps 16 V columns of H in f32 registers across all chunks.
//
// Precision: H, Delta, Y and the decays stay f32. Every DPAS operand except H is split into bf16 hi = bf16(x) and
// lo = bf16(x - hi) (about 16 bits), and each product takes three DPAS: ah * bl, al * bh, then ah * bh (al * bl is
// below 2^-16 of the product). H goes into W H and (gamma . Q) H as 1-pass bf16(H) (two DPAS: al * bh, ah * bh):
// the host mirror (xpu_gdn_chunk_test.zig) measures it within the WP-K8b tolerance of fn_gdn_rows at R = 2048, so the
// 2-pass split H (hi = bf16(H), lo = bf16(H - hi)) is not needed. H itself stays f32 across all chunks.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE != 35 && FN_SHAPE != 125
#error "Unsupported FN_SHAPE"
#endif

#define CK 64 // chunk rows
#define DK 128 // key and value head width
#define MS 65 // row stride of the 64 x 64 SLM matrix: a column read by 16 lanes hits 16 banks

// Scratch of one (chunk c, value head hv), ch = c * NV + hv (see xpu_state.zig GdnChunkScratch):
//   WT  [ch][8 row tiles][8 k tiles][hi, lo][8 rows][16 lanes] bf16: W as DPAS A tiles
//   UT  [ch][64 rows][128] f32
//   QKT [ch][8 row tiles][4 j tiles][hi, lo][8 rows][16 lanes] bf16: QKc as DPAS A tiles (j tiles <= row tile / 2)
//   DV  [ch][gamma[64], D[63][0..63]] f32 (D[63][j] = 0 for j >= m)
#define WT_CH (8 * 8 * 256)
#define QKT_CH (8 * 4 * 256)
#define UT_CH (CK * DK)
#define DV_CH (2 * CK)

INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE ushort lo_bf(float x, ushort hi) { return to_bf(x - bf(hi)); }
// Two values as one VNNI dword of a B tile: the even K row in the low half.
INLINE uint pack2(ushort a, ushort b) { return (uint)a | ((uint)b << 16); }

#define DPAS(a, b, c) intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), as_int8(b), c)
#define DPAS3(ah, al, bh, bl, c) DPAS(ah, bh, DPAS(al, bh, DPAS(ah, bl, c)))
// A split, B = bf16(H) 1-pass
#define DPAS2(ah, al, bh, c) DPAS(ah, bh, DPAS(al, bh, c))

// Dword p of a B tile column holds K rows 2p and 2p + 1: the hi and the lo parts of two f32 values.
INLINE uint hi2(const float x0, const float x1) { return pack2(to_bf(x0), to_bf(x1)); }
INLINE uint lo2(const float x0, const float x1) { return pack2(lo_bf(x0, to_bf(x0)), lo_bf(x1, to_bf(x1))); }

// Grid: (n_chunks, NV), WG = 64 (4 sub-groups). Work-group (c, hv): chunk rows 64 c .. 64 c + m - 1 of value head hv.
// qn, kn [rows, NK, 128], v [rows, NV, 128], gb [rows, NV, 2] f32 (fn_gdn_front). SLM 17 KiB.
KERNEL(64) void fn_gdn_chunk_prep(global const float *qn, global const float *kn, global const float *v,
                                  global const float *gb, global ushort *WT, global float *UT, global ushort *QKT,
                                  global float *DV, int rows, int NK, int NV) {
  local float mat[CK * MS]; // D, then L (lower part) and T^T (upper part: T[i][j] at mat[j * MS + i])
  local float gs[CK], bs[CK], cs[CK];
  const int c = get_group_id(0), hv = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / (NV / NK);
  const int r0 = c * CK, m = min(CK, rows - r0);
  const long ch = (long)c * NV + hv;
  const long qs = (long)NK * DK, vs = (long)NV * DK;
  global const float *qh = qn + ((long)r0 * NK + hk) * DK; // chunk row i at qh + i * qs
  global const float *kh = kn + ((long)r0 * NK + hk) * DK;
  global const float *vh = v + ((long)r0 * NV + hv) * DK; // chunk row i at vh + i * vs
  global float *dv = DV + ch * DV_CH;

  // 1. Decay and beta of each row.
  gs[t] = t < m ? gb[((long)(r0 + t) * NV + hv) * 2 + 0] : 1.0f;
  bs[t] = t < m ? gb[((long)(r0 + t) * NV + hv) * 2 + 1] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  // 2. Thread t: column t of D, D[63][t], gamma_t (the same left-to-right product on every thread) and beta_t gamma_t.
  {
    float d = 1.0f;
    mat[t * MS + t] = 1.0f;
    for (int i = t + 1; i < CK; i++) {
      d = d * gs[i];
      mat[i * MS + t] = d;
    }
    dv[CK + t] = t < m ? d : 0.0f;
    float p = gs[0];
    for (int i = 1; i <= t; i++) p = p * gs[i];
    dv[t] = p;
    cs[t] = bs[t] * p;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // 3. K K^T and Q K^T on DPAS, row tiles {sg, 7 - sg}, column tiles tj <= ti / 2 (the lower triangle). Each element
  // reads D[i][j] and writes L[i][j] in its place; QKc goes out as A tiles.
  for (int w = 0; w < 2; w++) {
    const int ti = w == 0 ? sg : 7 - sg;
    for (int tj = 0; tj <= ti / 2; tj++) {
      float8 kk = 0.0f, qk = 0.0f;
      const int j = tj * 16 + lane;
      for (int kc = 0; kc < DK / 16; kc++) {
        ushort8 akh, akl, aqh, aql;
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          const int i = ti * 8 + r;
          const float kx = i < m ? kh[i * qs + kc * 16 + lane] : 0.0f;
          const float qx = i < m ? qh[i * qs + kc * 16 + lane] : 0.0f;
          akh[r] = to_bf(kx);
          akl[r] = lo_bf(kx, akh[r]);
          aqh[r] = to_bf(qx);
          aql[r] = lo_bf(qx, aqh[r]);
        }
        // B[k][j] = K[j][k]: the lane's own row j, 16 K values in pairs
        const float16 kr = j < m ? vload16(0, kh + j * qs + kc * 16) : (float16)(0.0f);
        uint8 bh, bl;
        __attribute__((opencl_unroll_hint)) for (int p = 0; p < 8; p++) {
          bh[p] = hi2(kr[2 * p], kr[2 * p + 1]);
          bl[p] = lo2(kr[2 * p], kr[2 * p + 1]);
        }
        kk = DPAS3(akh, akl, bh, bl, kk);
        qk = DPAS3(aqh, aql, bh, bl, qk);
      }
      ushort8 oh, ol;
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int i = ti * 8 + r;
        const float dij = j <= i ? mat[i * MS + j] : 0.0f;
        const float l = (j < i && i < m) ? (bs[i] * dij) * kk[r] : 0.0f;
        const float a = (j <= i && i < m) ? dij * qk[r] : 0.0f;
        mat[i * MS + j] = l;
        oh[r] = to_bf(a);
        ol[r] = lo_bf(a, oh[r]);
      }
      global ushort *qt = QKT + ch * QKT_CH + (ti * 4 + tj) * 256;
      intel_sub_group_block_write_us8(qt, oh);
      intel_sub_group_block_write_us8(qt + 128, ol);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // 4. T = (I + L)^-1, column t by thread t: T[i][t] = -sum_{p = t}^{i - 1} L[i][p] T[p][t] (T[t][t] = 1), stored
  // at mat[t * MS + i]. No thread reads another's column, so there is no barrier inside.
  {
    const int j0 = sg * 16;
    for (int i = j0 + 1; i < m; i++) {
      float x = 0.0f;
      for (int p = j0; p < i; p++) {
        const float tp = p > t ? mat[t * MS + p] : (p == t ? 1.0f : 0.0f);
        x = fma(mat[i * MS + p], tp, x);
      }
      if (i > t) mat[t * MS + i] = -x;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // 5. W = T diag(beta gamma) K and U = T diag(beta) V on DPAS, row tiles {sg, 7 - sg}: A[r][lane] = T[i][p] * scale_p
  // (i = 8 ti + r, p = 16 q + lane; rows i >= m are 0), B = K or V rows p.
  for (int w = 0; w < 2; w++) {
    const int ti = w == 0 ? sg : 7 - sg;
    for (int dt = 0; dt < DK / 16; dt++) {
      float8 wa = 0.0f, ua = 0.0f;
      for (int q = 0; q <= ti / 2; q++) {
        const int p = q * 16 + lane;
        ushort8 awh, awl, auh, aul;
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          const int i = ti * 8 + r;
          const float tv = i >= m ? 0.0f : (i == p ? 1.0f : (i > p ? mat[p * MS + i] : 0.0f));
          const float xw = tv * cs[p], xu = tv * bs[p];
          awh[r] = to_bf(xw);
          awl[r] = lo_bf(xw, awh[r]);
          auh[r] = to_bf(xu);
          aul[r] = lo_bf(xu, auh[r]);
        }
        uint8 bkh, bkl, bvh, bvl;
        __attribute__((opencl_unroll_hint)) for (int pp = 0; pp < 8; pp++) {
          const int p0 = q * 16 + 2 * pp;
          const float k0 = p0 < m ? kh[p0 * qs + dt * 16 + lane] : 0.0f;
          const float k1 = p0 + 1 < m ? kh[(p0 + 1) * qs + dt * 16 + lane] : 0.0f;
          const float v0 = p0 < m ? vh[p0 * vs + dt * 16 + lane] : 0.0f;
          const float v1 = p0 + 1 < m ? vh[(p0 + 1) * vs + dt * 16 + lane] : 0.0f;
          bkh[pp] = hi2(k0, k1);
          bkl[pp] = lo2(k0, k1);
          bvh[pp] = hi2(v0, v1);
          bvl[pp] = lo2(v0, v1);
        }
        wa = DPAS3(awh, awl, bkh, bkl, wa);
        ua = DPAS3(auh, aul, bvh, bvl, ua);
      }
      ushort8 oh, ol;
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        oh[r] = to_bf(wa[r]);
        ol[r] = lo_bf(wa[r], oh[r]);
        UT[ch * UT_CH + (long)(ti * 8 + r) * DK + dt * 16 + lane] = ua[r];
      }
      global ushort *wt = WT + ch * WT_CH + (ti * 8 + dt) * 256;
      intel_sub_group_block_write_us8(wt, oh);
      intel_sub_group_block_write_us8(wt + 128, ol);
    }
  }
}

// Sub-group sg's 16 rows of H (rows 16 sg + 8 u + r of h[u]) as the bf16 B tile of K tile sg: dword p holds
// rows 2p and 2p + 1. dst: [p * 16 + lane].
INLINE void pack_h(const float8 h0, const float8 h1, local uint *dst, const int lane) {
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
    dst[p * 16 + lane] = hi2(h0[2 * p], h0[2 * p + 1]);
    dst[(4 + p) * 16 + lane] = hi2(h1[2 * p], h1[2 * p + 1]);
  }
}

INLINE uint8 read_b(const local uint *src, const int lane) {
  uint8 b;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 8; p++) b[p] = src[p * 16 + lane];
  return b;
}

// Grid: (8, NV), WG = 128 (8 sub-groups). Work-group (vt, hv): V columns 16 vt .. 16 vt + 15 of value head hv, every
// chunk in order. Sub-group sg owns rows 16 sg .. 16 sg + 15 of H (f32 registers), rows 8 sg .. 8 sg + 7 of Delta
// and Y. H reaches the other sub-groups as bf16 B tiles and Delta as split B tiles in SLM (12 KiB; H double-buffered:
// 2 barriers a chunk). state_in and state_out are [NV, 128 V, 128 K] f32 like fn_gdn_rows and may alias. ys_out [rows, NV, 128].
KERNEL(128) void fn_gdn_chunk_scan(global const float *qn, global const float *kn, global const ushort *WT,
                                   global const float *UT, global const ushort *QKT, global const float *DV,
                                   global const float *state_in, global float *state_out, int rows,
                                   global float *ys_out, int NK, int NV) {
  local uint hb[2 * 8 * 128]; // [buffer][K tile][p * 16 + lane]
  local uint db[4 * 2 * 128]; // [j tile][hi, lo][p * 16 + lane]
  const int vt = get_group_id(0), hv = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / (NV / NK), v0 = vt * 16;
  const long qs = (long)NK * DK;
  // H[k][v] = state[hv][v][k]: the lane's V row v0 + lane, K columns 16 sg .. 16 sg + 15
  const long sat = (long)hv * DK * DK + (long)(v0 + lane) * DK + sg * 16;
  float8 h0 = vload8(0, state_in + sat), h1 = vload8(0, state_in + sat + 8);
  pack_h(h0, h1, hb + sg * 128, lane);
  barrier(CLK_LOCAL_MEM_FENCE);

  const int nc = (rows + CK - 1) / CK;
  for (int c = 0; c < nc; c++) {
    const int buf = c & 1;
    const int r0 = c * CK, m = min(CK, rows - r0);
    const long ch = (long)c * NV + hv;
    global const float *qh = qn + ((long)r0 * NK + hk) * DK;
    global const float *kh = kn + ((long)r0 * NK + hk) * DK;
    global const float *dv = DV + ch * DV_CH;
    const local uint *hcur = hb + buf * 1024;

    // 1. Delta rows 8 sg + r = U - W H.
    float8 acc = 0.0f;
    for (int kc = 0; kc < 8; kc++) {
      const global ushort *wt = WT + ch * WT_CH + (sg * 8 + kc) * 256;
      const ushort8 ah = intel_sub_group_block_read_us8(wt), al = intel_sub_group_block_read_us8(wt + 128);
      acc = DPAS2(ah, al, read_b(hcur + kc * 128, lane), acc);
    }
    float8 dl;
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) dl[r] = UT[ch * UT_CH + (long)(sg * 8 + r) * DK + v0 + lane] - acc[r];
    // rows 8 sg .. 8 sg + 7 are pairs (sg & 1) * 4 .. + 3 of j tile sg / 2
    __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
      db[(sg >> 1) * 256 + ((sg & 1) * 4 + p) * 16 + lane] = hi2(dl[2 * p], dl[2 * p + 1]);
      db[(sg >> 1) * 256 + 128 + ((sg & 1) * 4 + p) * 16 + lane] = lo2(dl[2 * p], dl[2 * p + 1]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Y rows 8 sg + r = (gamma . Q) H + QKc Delta (Delta rows j <= 8 sg + 7: j tiles 0 .. sg / 2).
    float8 y = 0.0f;
    for (int kc = 0; kc < 8; kc++) {
      ushort8 ah, al;
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int i = sg * 8 + r;
        const float x = i < m ? dv[i] * qh[i * qs + kc * 16 + lane] : 0.0f;
        ah[r] = to_bf(x);
        al[r] = lo_bf(x, ah[r]);
      }
      y = DPAS2(ah, al, read_b(hcur + kc * 128, lane), y);
    }
    for (int jj = 0; jj <= sg / 2; jj++) {
      const global ushort *qt = QKT + ch * QKT_CH + (sg * 4 + jj) * 256;
      const ushort8 ah = intel_sub_group_block_read_us8(qt), al = intel_sub_group_block_read_us8(qt + 128);
      y = DPAS3(ah, al, read_b(db + jj * 256, lane), read_b(db + jj * 256 + 128, lane), y);
    }
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int i = sg * 8 + r;
      if (i < m) ys_out[((long)(r0 + i) * NV + hv) * DK + v0 + lane] = rbf(y[r]);
    }

    // 3. H rows 16 sg + 8 u + r = gamma_63 H + (D[63][.] . K)^T Delta: A[r][lane] = D[63][j] K[j][16 sg + 8 u + r].
    const float gc = dv[CK - 1];
    float8 hn0 = h0 * gc, hn1 = h1 * gc;
    for (int jj = 0; jj < 4; jj++) {
      const int j = jj * 16 + lane;
      const float de = dv[CK + j];
      const float16 kx = j < m ? vload16(0, kh + j * qs + sg * 16) : (float16)(0.0f);
      ushort8 a0h, a0l, a1h, a1l;
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const float x0 = de * kx[r], x1 = de * kx[8 + r];
        a0h[r] = to_bf(x0);
        a0l[r] = lo_bf(x0, a0h[r]);
        a1h[r] = to_bf(x1);
        a1l[r] = lo_bf(x1, a1h[r]);
      }
      const uint8 bh = read_b(db + jj * 256, lane), bl = read_b(db + jj * 256 + 128, lane);
      hn0 = DPAS3(a0h, a0l, bh, bl, hn0);
      hn1 = DPAS3(a1h, a1l, bh, bl, hn1);
    }
    h0 = hn0;
    h1 = hn1;
    pack_h(h0, h1, hb + (buf ^ 1) * 1024 + sg * 128, lane);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  vstore8(h0, 0, state_out + sat);
  vstore8(h1, 0, state_out + sat + 8);
}
