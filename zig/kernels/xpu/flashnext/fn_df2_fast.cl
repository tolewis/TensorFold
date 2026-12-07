// WP-K11c: Fused DFlash-2 trunk + register-Q fast attention on Intel Xe2 (XPU_DF2_FAST=1).
// Image flashnext_df2fast.bin: -cl-std=CL3.0 -cl-intel-128-GRF-per-thread -cl-mad-enable. Every kernel SIMD16.
//
// Kernels:
//   - fn_df2_embed_norm_bf16 / fn_df2_embed_norm_q4: fused embed + layer-0 RMSNorm
//   - fn_df2_conv_res_norm: fused conv(side=1) + residual add + RMSNorm
//   - fn_df2_cproj_conv0: fused Q4-G32 dynamic conv projection [512, 2048] + conv(side=0)
//   - fn_df2_attend_fast: register-Q GQA-8 CH=32 attention with direct BF16 write when chunks == 1

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#define DF_D 2048
#define DF_HD 128
#define DF_NH 16
#define DF_KVH 2
#define DF_GQA 8
#define DF_KV 256
#define DF_DYN 512
#define DF_GROUPS 128
#define DF_CONV_G 16
#define DF_TAPS 2
#define DF_PART 136
#define DF_SCALE 0.12751743074f // log2(e) / sqrt(128)
#define DF_FAST_CH 32

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float8 bf8(ushort8 h) { return as_float8(convert_uint8(h) << 16); }
INLINE ushort8 to_bf8(float8 f) {
  return (ushort8)(to_bf(f.s0), to_bf(f.s1), to_bf(f.s2), to_bf(f.s3), to_bf(f.s4), to_bf(f.s5), to_bf(f.s6), to_bf(f.s7));
}
INLINE float8 rbf8(float8 f) { return bf8(to_bf8(f)); }

INLINE float wg_sum256(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < 16; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

INLINE void df_norm_row(float8 v, global const ushort *W, global ushort *y, float eps, local float *red) {
  const int lid = get_local_id(0);
  const float8 sq = v * v;
  const float ss = ((sq.s0 + sq.s1) + (sq.s2 + sq.s3)) + ((sq.s4 + sq.s5) + (sq.s6 + sq.s7));
  const float tot = wg_sum256(ss, red);
  const float inv = rsqrt(tot / (float)DF_D + eps);
  vstore8(to_bf8(bf8(vload8(lid, W)) * rbf8(v * inv)), lid, y);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1a/1b: Fused embed + layer-0 RMSNorm. Grid (rows), WG 256.

KERNEL(256) void fn_df2_embed_norm_bf16(global const ushort *E, global const ushort *NW, global ushort *X,
                                        global ushort *H, int anchor, int mask_id, float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const int lid = get_local_id(0);
  const long tok = r == 0 ? anchor : mask_id;
  const ushort8 raw = vload8(lid, E + tok * DF_D);
  vstore8(raw, lid, X + r * DF_D);
  df_norm_row(bf8(raw), NW, H + r * DF_D, eps, red);
}

KERNEL(256) void fn_df2_embed_norm_q4(global const uint *W, global const ushort *S, global const ushort *B,
                                      global const ushort *NW, global ushort *X, global ushort *H, int anchor,
                                      int mask_id, float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const int lid = get_local_id(0);
  const long tok = r == 0 ? anchor : mask_id;
  const uint w = W[tok * (DF_D / 8) + lid];
  const long g = tok * (DF_D / 32) + (lid >> 2);
  const float s = bf(S[g]);
  const float b = bf(B[g]);
  const float8 q = (float8)((float)(w & 15u), (float)((w >> 4) & 15u), (float)((w >> 8) & 15u),
                            (float)((w >> 12) & 15u), (float)((w >> 16) & 15u), (float)((w >> 20) & 15u),
                            (float)((w >> 24) & 15u), (float)((w >> 28) & 15u));
  const ushort8 raw = to_bf8(q * s + b);
  vstore8(raw, lid, X + r * DF_D);
  df_norm_row(bf8(raw), NW, H + r * DF_D, eps, red);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Fused conv(side=1) + residual add (X += conv_out) + RMSNorm into H. Grid (rows), WG 256.

KERNEL(256) void fn_df2_conv_res_norm(global const ushort *AO, global const ushort *DYN, global const ushort *BASE,
                                      global ushort *X, global const ushort *NW, global ushort *H, float eps) {
  local float red[16];
  const int r = get_group_id(0);
  const int lid = get_local_id(0);
  const int g = lid >> 1; // 8 channels per thread, 16 channels per conv group

  float8 o = (float8)(0.0f);
  for (int t = 0; t < DF_TAPS; t++) {
    if (r >= t) {
      const float8 v = bf8(vload8(lid, AO + (long)(r - t) * DF_D));
      const float8 k = bf8(vload8(lid, BASE + (long)(DF_TAPS + t) * DF_D));
      o = rbf8(o + rbf8(k * v));
      const float dy = bf(DYN[r * DF_DYN + (DF_TAPS * DF_GROUPS) + t * DF_GROUPS + g]);
      o = rbf8(fma((float8)(dy), v, o));
    }
  }
  const float8 xv = rbf8(bf8(vload8(lid, X + (long)r * DF_D)) + o);
  vstore8(to_bf8(xv), lid, X + (long)r * DF_D);
  df_norm_row(xv, NW, H + (long)r * DF_D, eps, red);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Fused Q4-G32 dynamic conv projection [512, 2048] + conv(side=0). Grid (8, 1, 1), WG 256.
// Work-group tg (0..7) computes 4 DPAS tiles nb = tg + st * 8 (st = 0..3) across rows <= 16, writes DYN,
// and applies conv(side=0) to channels tg * 256 .. tg * 256 + 255 into H2.

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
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

INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

KERNEL(256) void fn_df2_cproj_conv0(global const uint *W, global const ushort *S, global const ushort *B,
                                    global const ushort *H, global const ushort *BASE, global ushort *DYN,
                                    global ushort *H2, int rows) {
  local float red[4][4][16][16];
  local ushort dyn0[2][16][16];

  const int tg = get_group_id(0);
  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();

  const int st = sg >> 2;  // 0..3: (side, tap)
  const int ks = sg & 3;   // 0..3: K-split (16 groups each of 64)
  const int nb = tg + st * 8;
  const int tgb = nb * 64; // 64 K-groups per tile (K = 2048)
  const int g0 = ks * 16;

  float8 q0 = (float8)(0.0f);
  float8 q1 = (float8)(0.0f);

  for (int j = 0; j < 16; j++) {
    const int g = g0 + j;
    const uint4 wv = q4_w(W, tgb + g);
    const float sc = bf(q4_s(S, tgb + g));
    const float bi_adj = fma(-128.0f, sc, bf(q4_s(B, tgb + g)));
    int8 b0, b1;
    q4_unpack(wv, &b0, &b1);

    const int r0 = 0;
    const int r1 = min(1, rows - 1);
    const int r2 = min(2, rows - 1);
    const int r3 = min(3, rows - 1);
    const int r4 = min(4, rows - 1);
    const int r5 = min(5, rows - 1);
    const int r6 = min(6, rows - 1);
    const int r7 = min(7, rows - 1);
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short8 a0 = (short8)((short)H[r0 * DF_D + k0], (short)H[r1 * DF_D + k0], (short)H[r2 * DF_D + k0],
                               (short)H[r3 * DF_D + k0], (short)H[r4 * DF_D + k0], (short)H[r5 * DF_D + k0],
                               (short)H[r6 * DF_D + k0], (short)H[r7 * DF_D + k0]);
    const short8 a1 = (short8)((short)H[r0 * DF_D + k1], (short)H[r1 * DF_D + k1], (short)H[r2 * DF_D + k1],
                               (short)H[r3 * DF_D + k1], (short)H[r4 * DF_D + k1], (short)H[r5 * DF_D + k1],
                               (short)H[r6 * DF_D + k1], (short)H[r7 * DF_D + k1]);
    const float8 xs0 = dpas32_8(a0, a1, ONES_BF16, ONES_BF16);
    const float8 d0 = dpas32_8(a0, a1, b0, b1);
    q0 = fma(xs0, (float8)(bi_adj), fma(d0, (float8)(sc), q0));

    if (rows > 8) {
      const int s0 = min(8, rows - 1);
      const int s1 = min(9, rows - 1);
      const int s2 = min(10, rows - 1);
      const int s3 = min(11, rows - 1);
      const int s4 = min(12, rows - 1);
      const int s5 = min(13, rows - 1);
      const int s6 = min(14, rows - 1);
      const int s7 = min(15, rows - 1);
      const short8 c0 = (short8)((short)H[s0 * DF_D + k0], (short)H[s1 * DF_D + k0], (short)H[s2 * DF_D + k0],
                                 (short)H[s3 * DF_D + k0], (short)H[s4 * DF_D + k0], (short)H[s5 * DF_D + k0],
                                 (short)H[s6 * DF_D + k0], (short)H[s7 * DF_D + k0]);
      const short8 c1 = (short8)((short)H[s0 * DF_D + k1], (short)H[s1 * DF_D + k1], (short)H[s2 * DF_D + k1],
                                 (short)H[s3 * DF_D + k1], (short)H[s4 * DF_D + k1], (short)H[s5 * DF_D + k1],
                                 (short)H[s6 * DF_D + k1], (short)H[s7 * DF_D + k1]);
      const float8 xs1 = dpas32_8(c0, c1, ONES_BF16, ONES_BF16);
      const float8 d1 = dpas32_8(c0, c1, b0, b1);
      q1 = fma(xs1, (float8)(bi_adj), fma(d1, (float8)(sc), q1));
    }
  }

  red[st][ks][0][lane] = q0.s0;
  red[st][ks][1][lane] = q0.s1;
  red[st][ks][2][lane] = q0.s2;
  red[st][ks][3][lane] = q0.s3;
  red[st][ks][4][lane] = q0.s4;
  red[st][ks][5][lane] = q0.s5;
  red[st][ks][6][lane] = q0.s6;
  red[st][ks][7][lane] = q0.s7;
  if (rows > 8) {
    red[st][ks][8][lane] = q1.s0;
    red[st][ks][9][lane] = q1.s1;
    red[st][ks][10][lane] = q1.s2;
    red[st][ks][11][lane] = q1.s3;
    red[st][ks][12][lane] = q1.s4;
    red[st][ks][13][lane] = q1.s5;
    red[st][ks][14][lane] = q1.s6;
    red[st][ks][15][lane] = q1.s7;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (ks == 0) {
    const int col = nb * 16 + lane;
    for (int r = 0; r < rows; r++) {
      const float sum = ((red[st][0][r][lane] + red[st][1][r][lane]) + red[st][2][r][lane]) + red[st][3][r][lane];
      const ushort val = to_bf(sum);
      DYN[r * DF_DYN + col] = val;
      if (st < 2) dyn0[st][r][lane] = val;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Apply conv(side=0) to channels tg * 256 + lid across all rows.
  const int c = tg * 256 + lid;
  const int gl = lid >> 4; // 0..15: local conv group within this WG
  const float k0 = bf(BASE[c]);
  const float k1 = bf(BASE[DF_D + c]);
  float prev_v = 0.0f;
  for (int r = 0; r < rows; r++) {
    const float v = bf(H[(long)r * DF_D + c]);
    float o = rbf(k0 * v);
    o = rbf(fma(bf(dyn0[0][r][gl]), v, o));
    if (r > 0) {
      o = rbf(o + rbf(k1 * prev_v));
      o = rbf(fma(bf(dyn0[1][r][gl]), prev_v, o));
    }
    H2[(long)r * DF_D + c] = to_bf(o);
    prev_v = v;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4: Register-Q GQA-8 CH=32 attention with direct BF16 output when chunks == 1.
// Grid (2 KV heads, block rows, chunks), WG 128 (8 sub-groups of 16 = 1 sub-group per GQA head).

KERNEL(128) void fn_df2_attend_fast(global const ushort *QB, global const ushort *KB, global const ushort *VB,
                                    global const ushort *RK, global const ushort *RV, global ushort *OUT,
                                    global float *PART, int committed, int first, int ctx_end, int ring,
                                    int window, int block, int causal, int chunks, int span) {
  const int kv = get_group_id(0), qi = get_group_id(1), chunk = get_group_id(2);
  const int tid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int head = kv * DF_GQA + sg;

  local ushort ks[DF_FAST_CH][DF_HD];
  local ushort vs[DF_FAST_CH][DF_HD];

  // Q stays 100% in registers (8 dims per lane * 16 lanes = 128 dims).
  const float8 qreg = bf8(vload8(0, QB + (long)qi * DF_D + head * DF_HD + lane * 8)) * DF_SCALE;

  const int nctx = ctx_end > first ? ctx_end - first : 0;
  const int nk = nctx + block;
  const int start = chunk * span;
  const int len = min(span, nk - min(nk, start));
  const int qpos = committed + qi;

  float m = -INFINITY, l = 0.0f;
  float8 o = (float8)(0.0f);

  for (int base = 0; base < len; base += DF_FAST_CH) {
    // Cooperative load of 32 K and 32 V rows into SLM (4 ushort8 loads per thread).
    for (int e = 0; e < 4; e++) {
      const int idx = tid + 128 * e;
      const int u = idx >> 4, part = idx & 15;
      const int j = start + base + u;
      ushort8 kk = (ushort8)(0), vv = (ushort8)(0);
      if (base + u < len) {
        if (j < nctx) {
          const long at = (long)((first + j) % ring) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, RK + at);
          vv = vload8(0, RV + at);
        } else {
          const long at = (long)(j - nctx) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, KB + at);
          vv = vload8(0, VB + at);
        }
      }
      vstore8(kk, 0, &ks[u][part * 8]);
      vstore8(vv, 0, &vs[u][part * 8]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Score 32 keys in two 16-key halves: sc0 for [0..15], sc1 for [16..31].
    float sc0 = -INFINITY;
    float sc1 = -INFINITY;
    for (int u = 0; u < 16; u++) {
      const int j = start + base + u;
      const bool live = (base + u < len) &&
                        (j < nctx ? (qpos - (first + j)) < window : (causal == 0 || (j - nctx) <= qi));
      if (live) {
        const float8 kv8 = bf8(vload8(0, &ks[u][lane * 8]));
        const float8 prod = qreg * kv8;
        const float part_sum = ((prod.s0 + prod.s1) + (prod.s2 + prod.s3)) + ((prod.s4 + prod.s5) + (prod.s6 + prod.s7));
        const float s = sub_group_reduce_add(part_sum);
        if (lane == u) sc0 = s;
      }
    }
    for (int u = 0; u < 16; u++) {
      const int j = start + base + 16 + u;
      const bool live = (base + 16 + u < len) &&
                        (j < nctx ? (qpos - (first + j)) < window : (causal == 0 || (j - nctx) <= qi));
      if (live) {
        const float8 kv8 = bf8(vload8(0, &ks[16 + u][lane * 8]));
        const float8 prod = qreg * kv8;
        const float part_sum = ((prod.s0 + prod.s1) + (prod.s2 + prod.s3)) + ((prod.s4 + prod.s5) + (prod.s6 + prod.s7));
        const float s = sub_group_reduce_add(part_sum);
        if (lane == u) sc1 = s;
      }
    }

    const float tmax = fmax(sub_group_reduce_max(sc0), sub_group_reduce_max(sc1));
    if (tmax != -INFINITY) {
      const float nm = fmax(m, tmax);
      const float alpha = m == -INFINITY ? 0.0f : native_exp2(m - nm);
      const float p0 = sc0 == -INFINITY ? 0.0f : native_exp2(sc0 - nm);
      const float p1 = sc1 == -INFINITY ? 0.0f : native_exp2(sc1 - nm);
      l = l * alpha + sub_group_reduce_add(p0) + sub_group_reduce_add(p1);
      o *= alpha;
      m = nm;
      for (int u = 0; u < 16; u++) {
        o = fma((float8)(sub_group_broadcast(p0, u)), bf8(vload8(0, &vs[u][lane * 8])), o);
      }
      for (int u = 0; u < 16; u++) {
        o = fma((float8)(sub_group_broadcast(p1, u)), bf8(vload8(0, &vs[16 + u][lane * 8])), o);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (chunks == 1) {
    const float8 v = l > 0.0f ? o / l : (float8)(0.0f);
    vstore8(to_bf8(v), 0, OUT + (long)qi * DF_D + head * DF_HD + lane * 8);
  } else {
    global float *out = PART + ((long)(qi * DF_NH + head) * chunks + chunk) * DF_PART;
    if (lane == 0) {
      out[0] = m;
      out[1] = l;
    }
    vstore8(o, 0, out + 8 + lane * 8);
  }
}
