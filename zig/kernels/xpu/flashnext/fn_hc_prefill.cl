// Qwen3.8 Flash Next HC prefill kernels for Intel Xe2 (WP-K14c, XPU_PF_HC4). Both kernels build at 128 GRF a
// thread with 0 B spill on bmg. Shape constants match fn_prefill_fast.cl; packed layouts match fn_prefill_fast.cl
// and fn_dpas.cl: tile group tg of weight tensor tile nb sits at W + tg * 64 (uint4 per lane), with per-lane
// scale and bias at S + tg * 16 and B + tg * 16 (ushort); Q8_XB(row, gt, ms) = (gt * 4 * ms + row) * 16 is the
// split-sum XB tile. ACT is BF16 [R][FN_LOW], NORM is BF16 [R][FN_WIDE], MIXED is BF16 [R][FN_D].

#ifndef FN_HC_PREFILL_CL
#define FN_HC_PREFILL_CL

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif

#if FN_SHAPE == 35
#define FN_D 2048
#define FN_WIDE 8192
#define FN_LOW 256
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_WIDE_GROUPS 256
#define FN_LOW_GROUPS 8
#define FN_HCD_TILES 17
#define FN_HCD_SGS 9
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_WIDE_GROUPS 320
#define FN_LOW_GROUPS 10
#define FN_HCD_TILES 21
#define FN_HCD_SGS 11
#else
#error "Unsupported FN_SHAPE"
#endif

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#define INLINE static inline __attribute__((always_inline))

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsig(float x) { return rbf(1.0f / (1.0f + exp(-x))); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
// The fn_hc_upmix_w4a8 per-element term at the exact left-to-right rounding: rbf( sigma(rbf(acc)) x bf(norm) ).
INLINE float hcu_term(float acc, ushort norm) { return rbf(bsig(rbf(acc)) * bf(norm)) * 1.0f + 0.0f * bf(norm); }

// The 32-K BF16 DPAS pair (K 0..15 and 16..31), f32 sum per lane.
#define ONES_BF16 ((int8)(0x3f803f80))
INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// unpack_q4_dpas (fn_dpas.cl): nibble pairs (K 8j + i, 8j + i + 4) as BF16 128 + q slots.
INLINE void unpack_q4_dpas(uint w0, uint w1, uint w2, uint w3, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
    const int sh = p * 8;
    lo[p] = (int)((uint)to_bf((float)((w0 >> sh) & 15u)) | ((uint)to_bf((float)((w0 >> (sh + 4)) & 15u)) << 16));
    lo[p + 4] = (int)((uint)to_bf((float)((w1 >> sh) & 15u)) | ((uint)to_bf((float)((w1 >> (sh + 4)) & 15u)) << 16));
    hi[p] = (int)((uint)to_bf((float)((w2 >> sh) & 15u)) | ((uint)to_bf((float)((w2 >> (sh + 4)) & 15u)) << 16));
    hi[p + 4] = (int)((uint)to_bf((float)((w3 >> sh) & 15u)) | ((uint)to_bf((float)((w3 >> (sh + 4)) & 15u)) << 16));
  }
  *b0 = lo;
  *b1 = hi;
}

// fn_act_q8_g32 slot words and round.
INLINE uint q8_word(const int *q, int j, int h) {
  return (uint)(q[8 * j + h] & 0xFF) | ((uint)(q[8 * j + h + 2] & 0xFF) << 8) |
         ((uint)(q[8 * j + h + 4] & 0xFF) << 16) | ((uint)(q[8 * j + h + 6] & 0xFF) << 24);
}
INLINE int q8_round(float x, float inv) { return clamp(convert_int_rte(x * inv), -127, 127); }

#define Q8_XB(row, gt, MS) (((long)(gt) * 4 * (MS) + (row)) * 16)

// ---------------------------------------------------------------------------------------------------------------
// fn_hc_upmix_pre128: the W4A16 Hyper-Connection up-mix on the raw BF16 ACT. Grid: (FN_D / 64, ceil(R / 32)),
// WG = 256 (16 SGs). Sg sg: stream s = sg >> 2, locator n_loc = sg & 3; tile nb = s * FN_D_TILES + nb_h with
// nb_h = gx * 4 + n_loc; band rows m0 = gy * 32, its own 8-row slice r_base = s * 8. Phase 0 prefetches the
// band's four NORM strips (8 rows x FN_WIDE per stream) ahead of the GEMM. Phase 1 (per group g of FN_LOW):
// one 32r16x2c ACT 2D read (rows m0..m0+31, cols g*32..+31), one packed tile read plus scale and bias, then
// four 8-row DPAS blocks: c_k = fma(xs, bi, fma(d, sc, c_k)) with xs the ones-sum. Phase 2 (after one barrier):
// each SG sums its four staged SIG terms against the norm columns in ascending s order and writes the
// 8 x 16 BF16 MIXED tile. Per element the sum is to_bf(total * 0.25f), the fn_hc_upmix_w4a8 contract.
KERNEL(256) void fn_hc_upmix_pre128(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                    global const ushort *S, global const ushort *B, global ushort *MIXED, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int s = sg >> 2, n_loc = sg & 3;
  const int m0 = (int)get_group_id(1) * 32;
  const int nb_h = (int)get_group_id(0) * 4 + n_loc;
  const int nb = s * FN_D_TILES + nb_h;
  const int r_base = s * 8;
  const int hnb = FN_WIDE * 2;
  local float sig_slm[4][4][4][128] __attribute__((aligned(64)));

  // Phase 0: prefetch the band of NORM (four streams x this tile's 8 rows).
  __attribute__((opencl_unroll_hint)) for (int st = 0; st < 4; st++) {
    intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void *)NORM, hnb, R, hnb,
                                                 (int2)(st * FN_D + nb_h * 16, m0 + r_base));
  }

  // Phase 1: the GEMM strip of tile nb (32 rows x 16 columns), per-group DPAS.
  float8 c0 = (float8)(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), c1 = c0, c2 = c0, c3 = c0;
  __attribute__((opencl_unroll_hint)) for (int g = 0; g < FN_LOW_GROUPS; g++) {
    ushort ab[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((global void *)ACT, FN_LOW * 2, R, FN_LOW * 2, (int2)(g * 32, m0), ab);
    const long tg = (long)nb * FN_LOW_GROUPS + g;
    const uint4 w = intel_sub_group_block_read4(W + tg * 64);
    const float sc = bf(intel_sub_group_block_read_us(S + tg * 16));
    const float bi = bf(intel_sub_group_block_read_us(B + tg * 16));
    int8 b0, b1;
    unpack_q4_dpas(w.s0, w.s1, w.s2, w.s3, &b0, &b1);
    for (int k = 0; k < 4; k++) {
      const short8 a_lo = as_short8(vload8(0, ab + k * 8));
      const short8 a_hi = as_short8(vload8(0, ab + 32 + k * 8));
      const float8 xs = dpas32_8(a_lo, a_hi, ONES_BF16, ONES_BF16);
      const float8 d = dpas32_8(a_lo, a_hi, b0, b1);
      const float8 f = fma(xs, (float8)(bi), fma(d, (float8)(sc), (k == 0 ? c0 : (k == 1 ? c1 : (k == 2 ? c2 : c3)))));
      if (k == 0) c0 = f;
      else if (k == 1) c1 = f;
      else if (k == 2) c2 = f;
      else c3 = f;
    }
  }

  // SIG stage: per k, the eight-row sig vector block (fn_hc_upmix_w4a8 rounding) staged into SLM.
  float8 cv[4] = {c0, c1, c2, c3};
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    const float8 g = (float8)(bsig(rbf(cv[k].s0)), bsig(rbf(cv[k].s1)), bsig(rbf(cv[k].s2)), bsig(rbf(cv[k].s3)),
                             bsig(rbf(cv[k].s4)), bsig(rbf(cv[k].s5)), bsig(rbf(cv[k].s6)), bsig(rbf(cv[k].s7)));
    intel_sub_group_block_write8((local uint *)&sig_slm[s][n_loc][k][0], as_uint8(g));
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  // Phase 2: SG remaps to 8-row slice s (rows m0 + s*8 .. +7), reads all 4 streams of NORM (prefetched in Phase 0),
  // sums rbf(g_st * bf(h_st)) in exact s=0..3 order (NO second sigmoid — Phase 1 already applied bsig) and writes MIXED.
  ushort h0[8], h1[8], h2[8], h3[8];
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)NORM, hnb, R, hnb, (int2)(0 * FN_D + nb_h * 16, m0 + r_base), h0);
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)NORM, hnb, R, hnb, (int2)(1 * FN_D + nb_h * 16, m0 + r_base), h1);
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)NORM, hnb, R, hnb, (int2)(2 * FN_D + nb_h * 16, m0 + r_base), h2);
  intel_sub_group_2d_block_read_16b_8r16x1c((global void *)NORM, hnb, R, hnb, (int2)(3 * FN_D + nb_h * 16, m0 + r_base), h3);
  const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint *)&sig_slm[0][n_loc][s][0]));
  const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint *)&sig_slm[1][n_loc][s][0]));
  const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint *)&sig_slm[2][n_loc][s][0]));
  const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint *)&sig_slm[3][n_loc][s][0]));
  ushort ob[8];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; j++) {
    float total = rbf(g0[j] * bf(h0[j]));
    total += rbf(g1[j] * bf(h1[j]));
    total += rbf(g2[j] * bf(h2[j]));
    total += rbf(g3[j] * bf(h3[j]));
    ob[j] = to_bf(total * 0.25f);
  }
  const int mb = FN_D * 2;
  if (m0 + r_base + 8 <= R) {
    intel_sub_group_2d_block_write_16b_8r16x1c((global void *)MIXED, mb, R, mb, (int2)(nb_h * 16, m0 + r_base), ob);
  } else {
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; j++) {
      const int row = m0 + r_base + j;
      if (row < R) MIXED[(long)row * FN_D + nb_h * 16 + lane] = ob[j];
    }
  }
}

KERNEL(128) void fn_act_q8_g32_v2(global const ushort *X, global uchar *XQ, global float *XS, global ushort *XB,
                                  int M, int K, int ms) {
  const int lane = get_sub_group_local_id(), sg = (int)get_sub_group_id();
  const int gt = (int)get_group_id(0), rb = (int)get_group_id(1) * 8 + sg;
  if (rb * 8 >= M) return;
  const int G = K >> 5, g = gt * 16 + lane;
  ushort8 th = (ushort8)(0), tl = (ushort8)(0), t8h = (ushort8)(0), t8l = (ushort8)(0);
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
    const int row = rb * 8 + r;
    if (row < M && g < G) {
      const uint16 v = vload16(0, (global const uint *)(X + (long)row * K + g * 32));
      float x[32];
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
        x[2 * i] = as_float(v[i] << 16);
        x[2 * i + 1] = as_float(v[i] & 0xFFFF0000u);
      }
      float amax = 0.0f, xsum = 0.0f;
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 32; k++) {
        amax = fmax(amax, fabs(x[k]));
        xsum += x[k];
      }
      const float sx = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
      int q[32];
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 32; k++) q[k] = q8_round(x[k], inv);
      uint8 w;
      __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) {
        w[2 * j] = q8_word(q, j, 0);
        w[2 * j + 1] = q8_word(q, j, 1);
      }
      vstore8(w, 0, (global uint *)(XQ + (long)row * K + g * 32));
      XS[(long)g * ms + row] = sx;
      const float x8 = 8.0f * xsum;
      th[r] = to_bf(xsum);
      tl[r] = to_bf(xsum - bf(th[r]));
      t8h[r] = to_bf(x8);
      t8l[r] = to_bf(x8 - bf(t8h[r]));
    }
  }
  global ushort *xb = XB + Q8_XB(rb * 8, gt, ms);
  const long ps = (long)ms * 16;
  intel_sub_group_block_write_us8(xb, th);
  intel_sub_group_block_write_us8(xb + ps, tl);
  intel_sub_group_block_write_us8(xb + 2 * ps, t8h);
  intel_sub_group_block_write_us8(xb + 3 * ps, t8l);
}

// Copy of fn_prefill_fast.cl q4 quad helpers (needed by fn_hc_down_pre128, this file builds standalone).
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }
INLINE int8 q4_m8(uint4 w) {
  const uint M = 0x0F0F0F0Fu, A = 0x78787878u, X = 0x80808080u;
  int8 b;
  b.s0 = as_int(((w.s0 & M) + A) ^ X);
  b.s1 = as_int((((w.s0 >> 4) & M) + A) ^ X);
  b.s2 = as_int(((w.s1 & M) + A) ^ X);
  b.s3 = as_int((((w.s1 >> 4) & M) + A) ^ X);
  b.s4 = as_int(((w.s2 & M) + A) ^ X);
  b.s5 = as_int((((w.s2 >> 4) & M) + A) ^ X);
  b.s6 = as_int(((w.s3 & M) + A) ^ X);
  b.s7 = as_int((((w.s3 >> 4) & M) + A) ^ X);
  return b;
}
INLINE int8 q4_g16(global const ushort *V, int tg0, int g0, int ng) {
  if (g0 + 16 <= ng) {
    const int4 lo = as_int4(intel_sub_group_block_read_us8(V + (long)tg0 * 16));
    const int4 hi = as_int4(intel_sub_group_block_read_us8(V + (long)(tg0 + 8) * 16));
    return (int8)(lo, hi);
  }
  const int n = ng - g0;
  uint8 v = (uint8)(0);
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
    const uint e = 2 * i < n ? (uint)intel_sub_group_block_read_us(V + (long)(tg0 + 2 * i) * 16) : 0u;
    const uint o = 2 * i + 1 < n ? (uint)intel_sub_group_block_read_us(V + (long)(tg0 + 2 * i + 1) * 16) : 0u;
    v[i] = e | (o << 16);
  }
  return as_int8(v);
}
INLINE void q8_rows(global const uchar *XQ, int K, int MS, int g, int y, private ushort *ab) {
  intel_sub_group_2d_block_read_16b_32r16x1c((global void *)XQ, K, MS, K, (int2)(g * 16, y), ab);
}
INLINE void hcd_store(float sum, int r, int col, global ushort *ACT, global ushort *INJ, int has_inj) {
  const float y = rbf(rbf(sum) * 0.25f);
  if (col < FN_LOW) ACT[(long)r * FN_LOW + col] = to_bf(bsilu(y));
  else if (has_inj) INJ[(long)r * 4 + (col - FN_LOW)] = to_bf(2.0f * bsig(y));
}

#define FP_W8_ACC(CT, NB) float8 acc[CT][NB]; \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < (CT); c++) \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < (NB); k++) acc[c][k] = (float8)(0.0f);

// fn_hc_down_pre128 bias pass: adds the group-constant scale+bias terms (xb × bracket) from split xsum. CT=1.
#define FP_SPL__ a0_, a1_, a2_, a3_ are the split-xsum tiles of the XB row-block k_

// fn_hc_down_pre128: the W4A8 hyper-connection down on quantized NORM (K = FN_WIDE, one 16-col tile per sub-group).
// Grid: (ceil(ceil(N / 16) / 8), ceil(R / 32)), WG = 128 (8 SGs). Each SG owns one tile nb = get_group_id(0) * 8 +
// sg (TGB = nb * FN_WIDE_GROUPS), 4 float8 accumulators -> 16 GRFs, 128-GRF 0 B spill.
KERNEL(128) void fn_hc_down_pre128(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                   global const uint *W, global const ushort *S, global const ushort *B,
                                   global ushort *ACT, global ushort *INJ, int R, int N, int has_inj) {
  const int sg = (int)get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 32, vrows = min(32, R - m0);
  const int groups = FN_WIDE_GROUPS, nbt = (N + 15) >> 4, nb = (int)get_group_id(0) * 8 + sg;
  if (nb >= nbt || vrows <= 0) return;

  FP_W8_ACC(1, 4)

  // W8_BIAS (NB = 4 blocks, CT = 1): xsum scale s + bias b per group (bf16 DPAS on the split xsum tiles of XB).
  {
    const int gtn_ = (groups + 15) >> 4;
    const long q_ = (long)ms * 16;
    for (int gt_ = 0; gt_ < gtn_; gt_++) {
      const int g0_ = gt_ * 16;
      const short8 ok_ = (short8)(g0_ + lane < groups ? -1 : 0);
      const int8 bb_ = q4_g16(B, (long)nb * groups + g0_, g0_, groups);
      const int8 bs_ = q4_g16(S, (long)nb * groups + g0_, g0_, groups);
      global const ushort *xg_ = XB + Q8_XB((m0), gt_, (ms));
      for (int k_ = 0; k_ < 4; k_++) {
        if (m0 + k_ * 8 < ms) {
          const global ushort *x_ = xg_ + k_ * 128;
          const short8 a0_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_)), ok_);
          const short8 a1_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + q_)), ok_);
          const short8 a2_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 2 * q_)), ok_);
          const short8 a3_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 3 * q_)), ok_);
          float8 t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_, bb_, (float8)(0.0f));
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_, bb_, t_);
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a2_, bs_, t_);
          acc[0][k_] += intel_sub_group_bf16_bf16_matrix_mad_k16(a3_, bs_, t_);
        }
      }
    }
  }

  // W8_KLOOP (NB = 4 blocks, CT = 1): per-group int8 DPAS of the quantized XQ against the q4_i8-packed W, then acc
  // = fma(d, sx s, acc). groups = FN_WIDE_GROUPS (256 or 320).
  for (int g_ = 0; g_ < groups; g_++) {
    const uint4 wn_ = intel_sub_group_block_read4(W + (long)(nb * groups + g_) * 64);
    const int8 bq_ = q4_m8(wn_);
    const ushort q4kv_ = intel_sub_group_block_read_us(S + (long)(nb * groups + g_) * 16);
    const float8 ws_ = (float8)(bf(q4kv_));
    ushort ab_[32];
    q8_rows(XQ, FN_WIDE, ms, g_, m0, ab_);
    __attribute__((opencl_unroll_hint)) for (int u_ = 0; u_ < 4; u_++) {
      const int k_ = u_;
      const short8 a_ = as_short8(vload8(0, ab_ + 8 * u_));
      const float8 sx_ = (m0 + 8 * k_ < ms) ? vload8(0, XS + (long)g_ * ms + m0 + 8 * k_) : (float8)(0.0f);
      const int8 d_ = intel_sub_group_i8_i8_matrix_mad_k32(a_, bq_, (int8)(0));
      acc[0][k_] = fma(convert_float8(d_), sx_ * ws_, acc[0][k_]);
    }
  }

  const int col = nb * 16 + lane;
  if (col < N && col < FN_LOW + 4) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++)
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) hcd_store(acc[0][k][r], m0 + j, col, ACT, INJ, has_inj);
      }
  }
}

#if FN_D > 2048
#define HC8_TAIL 1
#else
#define HC8_TAIL 0
#endif

// fn_hc_writeback_norm_pre8: 8-row HC writeback + norm. Grid: (ceil(R / 8), 1), WG = 256 (16 SGs, lid 0..255).
// Each WG handles 8 rows, reads BR[r] once per row, updates H[r, 0..3], combined reduction red[2][4][16], writes
// NORM[r, 0..3] with vstore4. 128-GRF, 0 B spill.
KERNEL(256) void fn_hc_writeback_norm_pre8(global ushort *restrict H, global const float *restrict BR,
                                           global const ushort *restrict INJ, global const float *restrict SCALE,
                                           global ushort *restrict NORM, float eps, int has_br, int R) {
  local float red[2][4][16];
  const int lid = (int)get_local_id(0), sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  const int r0 = (int)get_group_id(0) * 8, r_end = min(R, r0 + 8);
  for (int r = r0; r < r_end; r++) {
    const int buf = r & 1;
    float4 b0 = (float4)(0.0f), b1 = (float4)(0.0f);
#if HC8_TAIL
    float2 b2 = (float2)(0.0f);
#endif
    if (has_br) {
      global const float *brow = BR + (long)r * FN_D;
      const float4 rb0 = vload4(lid, brow), rb1 = vload4(256 + lid, brow);
      b0 = (float4)(rbf(rb0.s0), rbf(rb0.s1), rbf(rb0.s2), rbf(rb0.s3));
      b1 = (float4)(rbf(rb1.s0), rbf(rb1.s1), rbf(rb1.s2), rbf(rb1.s3));
#if HC8_TAIL
      const float2 rb2 = vload2(lid, brow + 2048);
      b2 = (float2)(rbf(rb2.s0), rbf(rb2.s1));
#endif
    }
    float4 hv0[4], hv1[4];
#if HC8_TAIL
    float2 hv2[4];
#endif
    __attribute__((opencl_unroll_hint)) for (int s = 0; s < 4; s++) {
      global ushort *hrow = H + (long)r * FN_WIDE + (long)s * FN_D;
      const ushort4 h0 = vload4(lid, hrow), h1 = vload4(256 + lid, hrow);
      hv0[s] = (float4)(bf(h0.s0), bf(h0.s1), bf(h0.s2), bf(h0.s3));
      hv1[s] = (float4)(bf(h1.s0), bf(h1.s1), bf(h1.s2), bf(h1.s3));
#if HC8_TAIL
      const ushort2 h2b = vload2(lid, H + (long)r * FN_WIDE + (long)s * FN_D + 2048); hv2[s] = (float2)(bf(h2b.s0), bf(h2b.s1));
#endif
      if (has_br) {
        const float inj_v = bf(INJ[(long)r * 4 + s]);
        const float4 v0 = fma(b0, (float4)(inj_v), hv0[s]);
        const float4 v1 = fma(b1, (float4)(inj_v), hv1[s]);
        hv0[s] = (float4)(rbf(v0.s0), rbf(v0.s1), rbf(v0.s2), rbf(v0.s3));
        hv1[s] = (float4)(rbf(v1.s0), rbf(v1.s1), rbf(v1.s2), rbf(v1.s3));
        vstore4((ushort4)(to_bf(hv0[s].s0), to_bf(hv0[s].s1), to_bf(hv0[s].s2), to_bf(hv0[s].s3)), lid, hrow);
        vstore4((ushort4)(to_bf(hv1[s].s0), to_bf(hv1[s].s1), to_bf(hv1[s].s2), to_bf(hv1[s].s3)), 256 + lid, hrow);
#if HC8_TAIL
        const float2 v2 = fma(b2, (float2)(inj_v), hv2[s]);
        hv2[s] = (float2)(rbf(v2.s0), rbf(v2.s1));
        vstore2((ushort2)(to_bf(hv2[s].s0), to_bf(hv2[s].s1)), lid, hrow + 2048);
#endif
      }
      float ss = 0.0f;
      ss = fma(hv0[s].s0, hv0[s].s0, ss); ss = fma(hv0[s].s1, hv0[s].s1, ss);
      ss = fma(hv0[s].s2, hv0[s].s2, ss); ss = fma(hv0[s].s3, hv0[s].s3, ss);
      ss = fma(hv1[s].s0, hv1[s].s0, ss); ss = fma(hv1[s].s1, hv1[s].s1, ss);
      ss = fma(hv1[s].s2, hv1[s].s2, ss); ss = fma(hv1[s].s3, hv1[s].s3, ss);
#if HC8_TAIL
      ss = fma(hv2[s].s0, hv2[s].s0, ss); ss = fma(hv2[s].s1, hv2[s].s1, ss);
#endif
      const float ssum = sub_group_reduce_add(ss);
      if (lane == 0) red[buf][s][sg] = ssum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < 4; s++) {
      float tot = 0.0f;
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) tot += red[buf][s][i];
      const float rinv = rsqrt(tot / (float)FN_D + eps);
      global const float *srow = SCALE + (long)s * FN_D;
      global ushort *nrow = NORM + (long)r * FN_WIDE + (long)s * FN_D;
      const float4 n0 = (hv0[s] * rinv) * vload4(lid, srow);
      const float4 n1 = (hv1[s] * rinv) * vload4(256 + lid, srow);
      vstore4((ushort4)(to_bf(n0.s0), to_bf(n0.s1), to_bf(n0.s2), to_bf(n0.s3)), lid, nrow);
      vstore4((ushort4)(to_bf(n1.s0), to_bf(n1.s1), to_bf(n1.s2), to_bf(n1.s3)), 256 + lid, nrow);
#if HC8_TAIL
      const float2 n2 = (hv2[s] * rinv) * vload2(lid, srow + 2048);
      vstore2((ushort2)(to_bf(n2.s0), to_bf(n2.s1)), lid, nrow + 2048);
#endif
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// XPU_TP_SP_HC=1|2 (WP-K15c): TP=2 sequence-parallel HC sublayers. Each rank owns a row slice of the chunk; the
// posted-write ReduceScatter (tp.zig reduceScatterPush*) leaves this rank's own FP32 partial of its rows at BR_MINE
// and the peer's partial of the same rows at BR_PEER, both in local VRAM. H, INJ, NORM and BR_* point at the
// slice's first row; R is the slice's row count; XQ / XS / XB are a scratch of ms rows indexed by slice row.
//
// fn_hc_rs_wbn_q8_{f32,bf16}: the branch is the rank-ordered sum (rank 0: mine + peer, rank 1: peer + mine; the
// bits of tp2_allreduce_f32 p0 + p1 for the f32 peer), then exactly fn_hc_writeback_norm_pre4_q8 of fn_ctrl_fast.cl
// (fn_hc_writeback_norm_fast per row: same thread mapping, sums and order) with NORM also quantized like
// fn_act_q8_g32 (K = FN_WIDE). Grid: (4, ceil(R / 4)), WG = 256. The bf16 variant reads the peer half as BF16
// (tp2_push_f32_to_bf16 rounded it on the peer before the push).
// fn_hc_rs_writeback_only_{f32,bf16}: the same branch sum, then exactly fn_hc_writeback_only (flashnext.cl).
// Grid: (R, FN_D / 256), WG = 256.

INLINE float hcrs_wg_sum(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  const int sg = get_sub_group_id();
  if (get_sub_group_local_id() == 0) red[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < 16; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

// One group's XS and XB entries (hq8_meta of fn_ctrl_fast.cl): lanes p < 4 write split-xsum part p, p = 4 writes XS.
INLINE void hcrs_meta(int p, float amax, float xsum, int row, int g, global float *XS, global ushort *XB, int ms) {
  const float x8 = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort v = p == 0 ? hi : (p == 1 ? to_bf(xsum - bf(hi)) : (p == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (p < 4) XB[Q8_XB(row, g >> 4, ms) + (long)p * ms * 16 + (g & 15)] = v;
  if (p == 4) XS[(long)g * ms + row] = amax / 127.0f;
}

// hq8_group4 of fn_ctrl_fast.cl: a group held by 8 lanes with 4 values each (lane m = lane & 7 holds K 4m .. 4m + 3).
INLINE void hcrs_group4(float4 v, int row, int g, global uchar *XQ, global float *XS, global ushort *XB, int ms) {
  const int lane = get_sub_group_local_id(), base = lane & 8, m = lane & 7;
  float amax = fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 2));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 4));
  float xsum = 0.0f;
  for (int j = 0; j < 8; j++) {
    xsum += intel_sub_group_shuffle(v.s0, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s1, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s2, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s3, (uint)(base + j));
  }
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint q0 = (uint)(q8_round(v.s0, inv) & 0xFF), q1 = (uint)(q8_round(v.s1, inv) & 0xFF);
  const uint q2 = (uint)(q8_round(v.s2, inv) & 0xFF), q3 = (uint)(q8_round(v.s3, inv) & 0xFF);
  const uint pe = q0 | (q2 << 8), po = q1 | (q3 << 8);
  const uint src = (uint)(base + (m & 6));
  const uint e0 = intel_sub_group_shuffle(pe, src), e1 = intel_sub_group_shuffle(pe, src + 1);
  const uint o0 = intel_sub_group_shuffle(po, src), o1 = intel_sub_group_shuffle(po, src + 1);
  const uint w = (m & 1) ? (o0 | (o1 << 16)) : (e0 | (e1 << 16));
  ((global uint *)(XQ + (long)row * FN_WIDE + g * 32))[m] = w;
  hcrs_meta(m, amax, xsum, row, g, XS, XB, ms);
}

#if FN_D > 2048
// hq8_group2 of fn_ctrl_fast.cl: a group held by the 16 lanes of a sub-group with 2 values each.
INLINE void hcrs_group2(float2 v, int row, int g, global uchar *XQ, global float *XS, global ushort *XB, int ms) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(v.s0), fabs(v.s1)));
  float xsum = 0.0f;
  for (int j = 0; j < 16; j++) {
    xsum += sub_group_broadcast(v.s0, j);
    xsum += sub_group_broadcast(v.s1, j);
  }
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint q0 = (uint)(q8_round(v.s0, inv) & 0xFF), q1 = (uint)(q8_round(v.s1, inv) & 0xFF);
  const uint src = (uint)(4 * ((lane & 7) >> 1));
  uint w = 0;
  for (int b = 0; b < 4; b++) {
    const uint e = intel_sub_group_shuffle(q0, src + b), o = intel_sub_group_shuffle(q1, src + b);
    w |= ((lane & 1) ? o : e) << (8 * b);
  }
  if (lane < 8) ((global uint *)(XQ + (long)row * FN_WIDE + g * 32))[lane] = w;
  hcrs_meta(lane, amax, xsum, row, g, XS, XB, ms);
}
#endif

// The rank-ordered TP=2 branch sum.
INLINE float4 hcrs_sum4(float4 mine, float4 peer, int rank) { return rank == 0 ? mine + peer : peer + mine; }
INLINE float2 hcrs_sum2(float2 mine, float2 peer, int rank) { return rank == 0 ? mine + peer : peer + mine; }
INLINE float hcrs_sum1(float mine, float peer, int rank) { return rank == 0 ? mine + peer : peer + mine; }
INLINE float4 hcrs_bf4(ushort4 h) { return (float4)(bf(h.s0), bf(h.s1), bf(h.s2), bf(h.s3)); }
INLINE float4 hcrs_rbf4(float4 v) { return (float4)(rbf(v.s0), rbf(v.s1), rbf(v.s2), rbf(v.s3)); }
INLINE ushort4 hcrs_tobf4(float4 v) { return (ushort4)(to_bf(v.s0), to_bf(v.s1), to_bf(v.s2), to_bf(v.s3)); }

// The body of fn_hc_rs_wbn_q8_*: PBF selects the BF16 peer (BRPH) over the FP32 peer (BRPF), a compile-time constant
// at each call so only one load survives.
INLINE void hcrs_wbn_q8(global ushort *H, global const float *BRM, global const float *BRPF, global const ushort *BRPH,
                        const int PBF, global const ushort *INJ, global const float *SCALE, global ushort *NORM,
                        float eps, int rank, int R, global uchar *XQ, global float *XS, global ushort *XB, int ms,
                        local float *red) {
  const int s = get_group_id(0), lid = get_local_id(0);
  const int D = FN_D;
  global const float *srow = SCALE + (long)s * D;
  const float4 sc0 = vload4(lid, srow), sc1 = vload4(256 + lid, srow);
#if FN_D > 2048
  const float2 sc2 = vload2(lid, srow + 2048);
#endif
  for (int rr = 0; rr < 4; rr++) {
    const int r = (int)get_group_id(1) * 4 + rr;
    if (r >= R) break;
    global ushort *hrow = H + (long)r * FN_WIDE + (long)s * D;
    global ushort *nrow = NORM + (long)r * FN_WIDE + (long)s * D;
    const long bo = (long)r * D;
    const ushort4 h0 = vload4(lid, hrow), h1 = vload4(256 + lid, hrow);
    const float inj_v = bf(INJ[(long)r * 4 + s]);
    const float4 m0 = vload4(lid, BRM + bo), m1 = vload4(256 + lid, BRM + bo);
    const float4 p0 = PBF ? hcrs_bf4(vload4(lid, BRPH + bo)) : vload4(lid, BRPF + bo);
    const float4 p1 = PBF ? hcrs_bf4(vload4(256 + lid, BRPH + bo)) : vload4(256 + lid, BRPF + bo);
#if FN_D > 2048
    const ushort2 h2 = vload2(lid, hrow + 2048);
    const float2 m2 = vload2(lid, BRM + bo + 2048);
    const float2 p2 = PBF ? (float2)(bf(BRPH[bo + 2048 + 2 * lid]), bf(BRPH[bo + 2048 + 2 * lid + 1]))
                          : vload2(lid, BRPF + bo + 2048);
#endif
    float4 hv0 = hcrs_bf4(h0), hv1 = hcrs_bf4(h1);
    const float4 b0 = hcrs_rbf4(hcrs_sum4(m0, p0, rank)), b1 = hcrs_rbf4(hcrs_sum4(m1, p1, rank));
    hv0 = hcrs_rbf4(fma(b0, (float4)(inj_v), hv0));
    hv1 = hcrs_rbf4(fma(b1, (float4)(inj_v), hv1));
    vstore4(hcrs_tobf4(hv0), lid, hrow);
    vstore4(hcrs_tobf4(hv1), 256 + lid, hrow);
#if FN_D > 2048
    float2 hv2 = (float2)(bf(h2.s0), bf(h2.s1));
    const float2 sum2 = hcrs_sum2(m2, p2, rank);
    const float2 v2 = fma((float2)(rbf(sum2.s0), rbf(sum2.s1)), (float2)(inj_v), hv2);
    hv2 = (float2)(rbf(v2.s0), rbf(v2.s1));
    vstore2((ushort2)(to_bf(hv2.s0), to_bf(hv2.s1)), lid, hrow + 2048);
#endif
    float ss = 0.0f;
    ss = fma(hv0.s0, hv0.s0, ss);
    ss = fma(hv0.s1, hv0.s1, ss);
    ss = fma(hv0.s2, hv0.s2, ss);
    ss = fma(hv0.s3, hv0.s3, ss);
    ss = fma(hv1.s0, hv1.s0, ss);
    ss = fma(hv1.s1, hv1.s1, ss);
    ss = fma(hv1.s2, hv1.s2, ss);
    ss = fma(hv1.s3, hv1.s3, ss);
#if FN_D > 2048
    ss = fma(hv2.s0, hv2.s0, ss);
    ss = fma(hv2.s1, hv2.s1, ss);
#endif
    const float tot = hcrs_wg_sum(ss, red);
    const float rinv = rsqrt(tot / (float)D + eps);
    const ushort4 o0 = hcrs_tobf4((hv0 * rinv) * sc0), o1 = hcrs_tobf4((hv1 * rinv) * sc1);
    vstore4(o0, lid, nrow);
    vstore4(o1, 256 + lid, nrow);
    const int g0 = (s * D) >> 5;
    hcrs_group4(hcrs_bf4(o0), r, g0 + (lid >> 3), XQ, XS, XB, ms);
    hcrs_group4(hcrs_bf4(o1), r, g0 + 32 + (lid >> 3), XQ, XS, XB, ms);
#if FN_D > 2048
    const float2 n2 = (hv2 * rinv) * sc2;
    const ushort2 o2 = (ushort2)(to_bf(n2.s0), to_bf(n2.s1));
    vstore2(o2, lid, nrow + 2048);
    hcrs_group2((float2)(bf(o2.s0), bf(o2.s1)), r, g0 + 64 + (lid >> 4), XQ, XS, XB, ms);
#endif
  }
}

KERNEL(256) void fn_hc_rs_wbn_q8_f32(global ushort *restrict H, global const float *restrict BR_MINE,
                                     global const float *restrict BR_PEER, global const ushort *restrict INJ,
                                     global const float *restrict SCALE, global ushort *restrict NORM, float eps,
                                     int rank, int R, global uchar *restrict XQ, global float *restrict XS,
                                     global ushort *restrict XB, int ms) {
  local float red[16];
  hcrs_wbn_q8(H, BR_MINE, BR_PEER, (global const ushort *)0, 0, INJ, SCALE, NORM, eps, rank, R, XQ, XS, XB, ms, red);
}

KERNEL(256) void fn_hc_rs_wbn_q8_bf16(global ushort *restrict H, global const float *restrict BR_MINE,
                                      global const ushort *restrict BR_PEER, global const ushort *restrict INJ,
                                      global const float *restrict SCALE, global ushort *restrict NORM, float eps,
                                      int rank, int R, global uchar *restrict XQ, global float *restrict XS,
                                      global ushort *restrict XB, int ms) {
  local float red[16];
  hcrs_wbn_q8(H, BR_MINE, (global const float *)0, BR_PEER, 1, INJ, SCALE, NORM, eps, rank, R, XQ, XS, XB, ms, red);
}

KERNEL(256) void fn_hc_rs_writeback_only_f32(global ushort *restrict H, global const float *restrict BR_MINE,
                                             global const float *restrict BR_PEER, global const ushort *restrict INJ,
                                             int rank, int R) {
  const int r = get_group_id(0), d = (int)get_group_id(1) * 256 + (int)get_local_id(0);
  if (r >= R) return;
  const long bo = (long)r * FN_D + d;
  const float branch = rbf(hcrs_sum1(BR_MINE[bo], BR_PEER[bo], rank));
  for (int s = 0; s < 4; s++) {
    const long at = (long)r * FN_WIDE + (long)s * FN_D + d;
    H[at] = to_bf(rbf(fma(branch, bf(INJ[(long)r * 4 + s]), bf(H[at]))));
  }
}

KERNEL(256) void fn_hc_rs_writeback_only_bf16(global ushort *restrict H, global const float *restrict BR_MINE,
                                              global const ushort *restrict BR_PEER, global const ushort *restrict INJ,
                                              int rank, int R) {
  const int r = get_group_id(0), d = (int)get_group_id(1) * 256 + (int)get_local_id(0);
  if (r >= R) return;
  const long bo = (long)r * FN_D + d;
  const float branch = rbf(hcrs_sum1(BR_MINE[bo], bf(BR_PEER[bo]), rank));
  for (int s = 0; s < 4; s++) {
    const long at = (long)r * FN_WIDE + (long)s * FN_D + d;
    H[at] = to_bf(rbf(fma(branch, bf(INJ[(long)r * 4 + s]), bf(H[at]))));
  }
}

// XPU_TP_SP_HC + DFlash2 stream-mean tap on rank 1's slice: OUT[g * FN_D + d] = to_bf(0.25f * sum_s H[(row0+g)*4*FN_D + s*FN_D + d]).
// Bit-identical to fn_df2_tap_hc_mean; grid (count, FN_D / 256), WG = 256.
KERNEL(256) void fn_hc_stream_mean(global const ushort *restrict H, global ushort *restrict OUT, int row0) {
  const long g = get_group_id(0);
  const long r = g + row0;
  const int d = (int)get_group_id(1) * 256 + (int)get_local_id(0);
  global const ushort *h = H + r * FN_WIDE + d;
  const float s = ((bf(h[0]) + bf(h[FN_D])) + bf(h[2 * FN_D])) + bf(h[3 * FN_D]);
  OUT[g * FN_D + d] = to_bf(0.25f * s);
}

#endif
