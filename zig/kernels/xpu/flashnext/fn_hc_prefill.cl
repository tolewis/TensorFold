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

  // Phase 2: sum the four staged SIG terms against the NORM columns in ascending s order and write the tile.
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; j++) {
    const int row = m0 + r_base + j;
    if (row >= R) break;
    const float g0 = sig_slm[0][n_loc][0][j];
    const float g1 = sig_slm[1][n_loc][1][j];
    const float g2 = sig_slm[2][n_loc][2][j];
    const float g3 = sig_slm[3][n_loc][3][j];
    float total = 0.0f;
    for (int st = 0; st < 4; st++) {
      const float gs = st == 0 ? g0 : (st == 1 ? g1 : (st == 2 ? g2 : g3));
      const float hg = bf(NORM[(long)row * FN_WIDE + st * FN_D + nb_h * 16 + lane]);
      total = total + hcu_term(gs, hg);
    }
    MIXED[(long)row * FN_D + nb_h * 16 + lane] = to_bf(total * 0.25f);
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

#endif
