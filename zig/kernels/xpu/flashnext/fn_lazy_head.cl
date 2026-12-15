// DCBD Stage 5 (`XPU_LAZY_HEAD=1`): Certified lossless Xe2 XMX 2-bit MSB sketch + sparse Q4-G32 rescore
// for greedy TP=1 LM-head argmax passes (1..48 rows, static grids, zero host syncs, L0-graph compatible).
// Image flashnext_lazyhead.bin: -cl-std=CL3.0 -cl-intel-128-GRF-per-thread -cl-mad-enable, SIMD16, 0 B spill.
//
// Pipeline:
//   1. fn_lazy_head_prep       : per-row L2 norm of BF16 input X, initializes ROW_LB_ORD and SURV_CNT.
//   2. fn_lazy_head_q2_scan    : 4-way split-K Xe2 XMX DPAS over 2-bit MSB sketch (half Q4 weight bytes),
//                                writes per-(row, 16-col tile) upper bound TILE_UB and atomic_max ROW_LB_ORD.
//   3. fn_lazy_head_filter     : compacts surviving 16-col tiles where TILE_UB >= ROW_LB_MAX.
//   4. fn_lazy_head_q4_rescore : exact fn_qmv1_bf16_fast (ks = 1) DPAS + BF16 rounding over surviving tiles.
//   5. fn_lazy_head_best       : reduces 256 work-group winners per row into OUT_TOK (ties -> lowest token id).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u
#define LH_SCAN_KS 4
#define LH_SCAN_QB 4
#define LH_Q4_QB 4

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }

INLINE float dpas32_1(short a0, short a1, int8 b0, int8 b1) {
  const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// Order-preserving IEEE-754 float <-> uint32 bijection for device atomic_max across positive & negative floats.
INLINE uint float_to_ord(float f) {
  const uint u = as_uint(f);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

INLINE float ord_to_float(uint o) {
  const uint u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
  return as_float(u);
}

// Two 2-bit values (K = 2p, 2p+1) -> BF16 pair (128 + q2_even, 128 + q2_odd) via Q4_MAGIC.
INLINE int q2_pair(uint w, int p) {
  const uint b = w >> (4 * p);
  return (int)(((b & 0x03u) | ((b & 0x0Cu) << 14)) | Q4_MAGIC);
}

INLINE void q2_unpack(uint2 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 8; p++) {
    lo[p] = q2_pair(w.s0, p);
    hi[p] = q2_pair(w.s1, p);
  }
  *b0 = lo;
  *b1 = hi;
}

INLINE int q4_pair(uint w, int p) {
  const uint b = w >> (8 * p);
  return (int)(((b & 0x0Fu) | ((b & 0xF0u) << 12)) | Q4_MAGIC);
}

INLINE void q4_unpack(uint4 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
    lo[p] = q4_pair(w.s0, p);
    lo[p + 4] = q4_pair(w.s1, p);
    hi[p] = q4_pair(w.s2, p);
    hi[p + 4] = q4_pair(w.s3, p);
  }
  *b0 = lo;
  *b1 = hi;
}

INLINE uint2 q2_w(global const uint *W_Q2, int tg) { return intel_sub_group_block_read2(W_Q2 + (long)tg * 32); }
INLINE uint q2_sb(global const uint *SB_Q2, int tg) { return intel_sub_group_block_read(SB_Q2 + (long)tg * 16); }
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

// Exact fn_q4_fast.cl single-row group runner so Stage 2 matches fn_qmv1_bf16_fast (ks = 1) bit for bit.
INLINE float q4_run1(float q, global const uint *W, global const ushort *S, global const ushort *B, int tgb,
                     global const ushort *xr, int g0, const int n) {
  const int lane = get_sub_group_local_id();
  uint4 wv[LH_Q4_QB];
  ushort sv[LH_Q4_QB], bv[LH_Q4_QB];
  short al[LH_Q4_QB], ah[LH_Q4_QB];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    wv[j] = q4_w(W, tgb + g);
    sv[j] = q4_s(S, tgb + g);
    bv[j] = q4_s(B, tgb + g);
    al[j] = (short)xr[g * 32 + lane];
    ah[j] = (short)xr[g * 32 + 16 + lane];
  }
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < n; j++) {
    int8 b0, b1;
    q4_unpack(wv[j], &b0, &b1);
    const float sc = bf(sv[j]);
    const float bi_adj = fma(-128.0f, sc, bf(bv[j]));
    const float xs = dpas32_1(al[j], ah[j], ONES_BF16, ONES_BF16);
    const float d = dpas32_1(al[j], ah[j], b0, b1);
    q = fma(xs, bi_adj, fma(d, sc, q));
  }
  return q;
}

INLINE float q4_runn(float q, global const uint *W, global const ushort *S, global const ushort *B, int tgb,
                     global const ushort *xr, int g0, int n) {
  int j = 0;
  for (; j + 4 <= n; j += 4) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 4);
  for (; j < n; j++) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 1);
  return q;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: Per-row L2 norm of X [R, K] + zeroing of ROW_LB_ORD and SURV_CNT. Grid: (R, 1, 1), WG = 256.

KERNEL(256) void fn_lazy_head_prep(global const ushort *X, int K, global float *X_L2,
                                   global uint *ROW_LB_ORD, global int *SURV_CNT) {
  local float red[16];
  const int r = (int)get_group_id(0);
  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  global const ushort *xr = X + (long)r * K;
  float ss = 0.0f;
  for (int k = lid; k < K; k += 256) {
    const float v = bf(xr[k]);
    ss = fma(v, v, ss);
  }
  const float sg_s = sub_group_reduce_add(ss);
  if (lane == 0) red[sg] = sg_s;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0) {
    float tot = 0.0f;
    for (int i = 0; i < 16; i++) tot += red[i];
    X_L2[r] = sqrt(tot) * 1.0005f;
    ROW_LB_ORD[r] = float_to_ord(-INFINITY);
    SURV_CNT[r] = 0;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: 4-way split-K Xe2 XMX Q2 sketch scan + Cauchy-Schwarz bounds.
// Grid: (nb_total, (R + 7) / 8, 1), WG = 64 (4 sub-groups x 16 lanes).

KERNEL(64) void fn_lazy_head_q2_scan(global const uint *W_Q2, global const uint *SB_Q2,
                                     global const float *ERR_L2, global const ushort *X,
                                     global const float *X_L2, int K, int N, int R,
                                     global float *TILE_UB, global uint *ROW_LB_ORD) {
  local float kp[LH_SCAN_KS * 8 * 16];
  const int nb = (int)get_group_id(0);
  const int r0 = (int)get_group_id(1) * 8;
  const int m = min(8, R - r0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int groups = K >> 5;
  const int nb_total = (N + 15) >> 4;
  const int gps = groups / LH_SCAN_KS;
  const int tgb = nb * groups;
  const int g0 = sg * gps;

  float8 acc = (float8)(0.0f);
  if (m == 1) {
    global const ushort *xr = X + (long)r0 * K;
    float q = 0.0f;
    for (int g = g0; g < g0 + gps; g++) {
      const uint2 wv = q2_w(W_Q2, tgb + g);
      const uint sb = q2_sb(SB_Q2, tgb + g);
      int8 b0, b1;
      q2_unpack(wv, &b0, &b1);
      const float sc = bf((ushort)(sb & 0xFFFFu));
      const float ba = fma(-128.0f, sc, bf((ushort)(sb >> 16)));
      const short al = (short)xr[g * 32 + lane];
      const short ah = (short)xr[g * 32 + 16 + lane];
      const float xs = dpas32_1(al, ah, ONES_BF16, ONES_BF16);
      const float d = dpas32_1(al, ah, b0, b1);
      q = fma(xs, ba, fma(d, sc, q));
    }
    acc.s0 = q;
  } else {
    for (int g = g0; g < g0 + gps; g++) {
      const uint2 wv = q2_w(W_Q2, tgb + g);
      const uint sb = q2_sb(SB_Q2, tgb + g);
      int8 b0, b1;
      q2_unpack(wv, &b0, &b1);
      const float sc = bf((ushort)(sb & 0xFFFFu));
      const float ba = fma(-128.0f, sc, bf((ushort)(sb >> 16)));
      short8 al, ah;
      __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) {
        global const ushort *xr = X + (long)(r0 + min(rr, m - 1)) * K + g * 32;
        al[rr] = (short)xr[lane];
        ah[rr] = (short)xr[16 + lane];
      }
      const float8 xs = dpas32_8(al, ah, ONES_BF16, ONES_BF16);
      const float8 d = dpas32_8(al, ah, b0, b1);
      __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) {
        acc[rr] = fma(xs[rr], ba, fma(d[rr], sc, acc[rr]));
      }
    }
  }

  local float *p = kp + sg * 128 + lane;
  __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) p[rr * 16] = acc[rr];
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0) {
    const int col = nb * 16 + lane;
    const float err = (col < N) ? ERR_L2[col] : 0.0f;
    for (int rr = 0; rr < m; rr++) {
      const float approx = ((kp[rr * 16 + lane] + kp[128 + rr * 16 + lane]) + kp[256 + rr * 16 + lane]) + kp[384 + rr * 16 + lane];
      const float pad = fma(X_L2[r0 + rr], err, fma(fabs(approx), 0.015625f, 2.0e-3f));
      const float ub = (col < N) ? (approx + pad) : -INFINITY;
      const float lb = (col < N) ? (approx - pad) : -INFINITY;
      const float t_ub = sub_group_reduce_max(ub);
      const float t_lb = sub_group_reduce_max(lb);
      if (lane == 0) {
        TILE_UB[(long)(r0 + rr) * nb_total + nb] = t_ub;
        atomic_max((volatile global uint *)&ROW_LB_ORD[r0 + rr], float_to_ord(t_lb));
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Prune dominated 16-col tiles per 8-row XMX block where all rows have TILE_UB < ROW_LB_MAX.
// Grid: (64, (R + 7) / 8, 1), WG = 256.

KERNEL(256) void fn_lazy_head_filter(global const float *TILE_UB, global const uint *ROW_LB_ORD,
                                     int nb_total, int R, global int *SURV_TILES, global int *SURV_CNT) {
  const int yb = (int)get_group_id(1);
  const int r0 = yb * 8;
  const int m = min(8, R - r0);
  const int lid = get_local_id(0);
  const int lane = get_sub_group_local_id();
  const int stride = (int)get_num_groups(0) * 256;
  float lb_max[8];
  for (int rr = 0; rr < m; rr++) lb_max[rr] = ord_to_float(ROW_LB_ORD[r0 + rr]);
  global int *dst = SURV_TILES + (long)yb * nb_total;

  for (int base = (int)get_group_id(0) * 256; base < nb_total; base += stride) {
    const int nb = base + lid;
    int keep = 0;
    if (nb < nb_total) {
      for (int rr = 0; rr < m; rr++) {
        if (TILE_UB[(long)(r0 + rr) * nb_total + nb] >= lb_max[rr]) keep = 1;
      }
    }
    const int sg_off = sub_group_scan_exclusive_add(keep);
    const int sg_tot = sub_group_reduce_add(keep);
    int wg_base = 0;
    if (lane == 0 && sg_tot > 0) {
      wg_base = atomic_add((volatile global int *)&SURV_CNT[yb], sg_tot);
    }
    wg_base = sub_group_broadcast(wg_base, 0);
    if (keep) dst[wg_base + sg_off] = nb;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4: Exact sparse Q4-G32 XMX DPAS8 rescore over surviving 16-col tiles per 8-row block
// (matches fn_qmv{1,16}_bf16_fast ks = 1 bit for bit while amortizing weight reads across 8 rows).
// Grid: (256, (R + 7) / 8, 1), WG = 128 (8 sub-groups x 16 lanes).

KERNEL(128) void fn_lazy_head_q4_rescore(global const uint *W, global const ushort *S, global const ushort *B,
                                         global const ushort *X, global const int *SURV_TILES,
                                         global const int *SURV_CNT, int K, int N, int nb_total, int R,
                                         global float *PART_V, global int *PART_I) {
  local float sg_v[8];
  local int sg_i[8];
  const int wg_x = (int)get_group_id(0);
  const int yb = (int)get_group_id(1);
  const int r0 = yb * 8;
  const int m = min(8, R - r0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int lid = get_local_id(0);
  const int groups = K >> 5;
  const int cnt = SURV_CNT[yb];
  const int total_sgs = (int)get_num_groups(0) * 8;
  global const int *surv = SURV_TILES + (long)yb * nb_total;

  float best_v[8];
  int best_i[8];
  __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) {
    best_v[rr] = -INFINITY;
    best_i[rr] = 0x7fffffff;
  }

  if (m == 1) {
    global const ushort *xr = X + (long)r0 * K;
    for (int idx = wg_x * 8 + sg; idx < cnt; idx += total_sgs) {
      const int nb = surv[idx];
      const int col = nb * 16 + lane;
      const float raw = q4_runn(0.0f, W, S, B, nb * groups, xr, 0, groups);
      const float bval = (col < N) ? rbf(raw) : -INFINITY;
      if (bval > best_v[0] || (bval == best_v[0] && col < best_i[0])) {
        best_v[0] = bval;
        best_i[0] = col;
      }
    }
  } else {
    for (int idx = wg_x * 8 + sg; idx < cnt; idx += total_sgs) {
      const int nb = surv[idx];
      const int col = nb * 16 + lane;
      const int tgb = nb * groups;
      float8 acc = (float8)(0.0f);
      for (int g = 0; g < groups; g++) {
        const uint4 wv = q4_w(W, tgb + g);
        const ushort sv = q4_s(S, tgb + g);
        const ushort bv = q4_s(B, tgb + g);
        int8 b0, b1;
        q4_unpack(wv, &b0, &b1);
        const float sc = bf(sv);
        const float bi_adj = fma(-128.0f, sc, bf(bv));
        short8 al, ah;
        __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) {
          global const ushort *xr = X + (long)(r0 + min(rr, m - 1)) * K + g * 32;
          al[rr] = (short)xr[lane];
          ah[rr] = (short)xr[16 + lane];
        }
        const float8 xs = dpas32_8(al, ah, ONES_BF16, ONES_BF16);
        const float8 d = dpas32_8(al, ah, b0, b1);
        __attribute__((opencl_unroll_hint)) for (int rr = 0; rr < 8; rr++) {
          acc[rr] = fma(xs[rr], bi_adj, fma(d[rr], sc, acc[rr]));
        }
      }
      for (int rr = 0; rr < m; rr++) {
        const float bval = (col < N) ? rbf(acc[rr]) : -INFINITY;
        if (bval > best_v[rr] || (bval == best_v[rr] && col < best_i[rr])) {
          best_v[rr] = bval;
          best_i[rr] = col;
        }
      }
    }
  }

  for (int rr = 0; rr < m; rr++) {
    const float bv = best_v[rr];
    const int bi = best_i[rr];
    const float win_v = sub_group_reduce_max(bv);
    const int win_i = (win_v > -INFINITY) ? sub_group_reduce_min(bv == win_v ? bi : 0x7fffffff) : -1;
    if (lane == 0) {
      sg_v[sg] = win_v;
      sg_i[sg] = win_i;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
      float fv = -INFINITY;
      int fi = -1;
      for (int i = 0; i < 8; i++) {
        const float cv = sg_v[i];
        const int ci = sg_i[i];
        if (ci >= 0 && (cv > fv || (cv == fv && (fi < 0 || ci < fi)))) {
          fv = cv;
          fi = ci;
        }
      }
      PART_V[(long)(r0 + rr) * 256 + wg_x] = fv;
      PART_I[(long)(r0 + rr) * 256 + wg_x] = fi;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 5: Final per-row argmax across the 256 work-group winners (ties -> lowest token id). Grid: (R, 1, 1), WG = 256.

KERNEL(256) void fn_lazy_head_best(global const float *PART_V, global const int *PART_I, global int *OUT_TOK) {
  local float red_v[16];
  local int red_i[16];
  const int r = (int)get_group_id(0);
  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();

  const int my_i = PART_I[(long)r * 256 + lid];
  const float my_v = (my_i >= 0) ? PART_V[(long)r * 256 + lid] : -INFINITY;
  const float sg_max = sub_group_reduce_max(my_v);
  const int sg_min_i = (sg_max > -INFINITY) ? sub_group_reduce_min((my_i >= 0 && my_v == sg_max) ? my_i : 0x7fffffff) : -1;
  if (lane == 0) {
    red_v[sg] = sg_max;
    red_i[sg] = sg_min_i;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0) {
    float fv = -INFINITY;
    int fi = 0;
    bool have = false;
    for (int i = 0; i < 16; i++) {
      const int ci = red_i[i];
      const float cv = red_v[i];
      if (ci >= 0 && (!have || cv > fv || (cv == fv && ci < fi))) {
        fv = cv;
        fi = ci;
        have = true;
      }
    }
    OUT_TOK[r] = fi;
  }
}
