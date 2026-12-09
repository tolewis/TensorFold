// fn_qmm_v3.cl — WP-K14d V3 direct-build W4A8 dense QMM kernels (256 GRF, 0 B spill) + zero-SLM zero-barrier
// fn_router_dpas_v2 (BF16 DPAS router). Built by zig/build/xpu.zig as `flashnext_qmmv3` (FN_SHAPE=125) and
// `flashnext35_qmmv3` (FN_SHAPE=35) with -cl-mad-enable at 256 GRF.
//
// Three tile shapes (all with 8-panel L2 swizzle, W8_BIAS split-xsum BF16 DPAS, 1-group preload + 2-group L1
// prefetch, 2-deep DPAS pipelining, and 2D block writes for aligned BF16 outputs):
//   256x128 (WG=256, 4 M-SGs x 4 N-SGs, NB=8, CT=2): grid ((N+127)/128, (R+255)/256)
//   128x256 (WG=256, 4 M-SGs x 4 N-SGs, NB=4, CT=4): grid ((N+255)/256, (R+127)/128)
//   128x128 (WG=128, 2 M-SGs x 4 N-SGs, NB=8, CT=2): grid ((N+127)/128, (R+127)/128)

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#define FN_EXPERTS 256
#define FN_D_TILES 128
#define FN_ROUTER_NB 17
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_EXPERTS 512
#define FN_D_TILES 160
#define FN_ROUTER_NB 33
#else
#error "Unsupported FN_SHAPE"
#endif

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }

#define Q8_XB(row, gt, MS) (((long)(gt) * 4 * (MS) + (row)) * 16)

// 8-panel L2 swizzle (bijection over get_num_groups(0) x get_num_groups(1)): walks row tiles inside 8-col panels.
INLINE int2 qmm3_tile(void) {
  const int gx = (int)get_num_groups(0), gy = (int)get_num_groups(1);
  const int lin = (int)get_group_id(1) * gx + (int)get_group_id(0);
  const int per = 8 * gy;
  const int panel = lin / per;
  const int rem = lin - panel * per;
  const int first = panel * 8;
  const int pw = min(8, gx - first);
  const int y = rem / pw;
  return (int2)(first + (rem - y * pw), y);
}

INLINE void q8_rows(global const uchar *XQ, int K, int MS, int g, int y, private ushort *ab) {
  intel_sub_group_2d_block_read_16b_32r16x1c((global void *)XQ, K, MS, K, (int2)(g * 16, y), ab);
}

INLINE int8 q4_i8(uint4 w) {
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

INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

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

#define FN_QMM_V3_ARGS \
  global const uint *W, global const ushort *S, global const ushort *B, \
  global const uchar *XQ, global const float *XS, global const ushort *XB, \
  int ms, int K, int N, int R

#define W8_ACC(CT, NB) \
  float8 acc[CT][NB]; \
  __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) \
    __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) acc[c_][k_] = (float8)(0.0f);

#define W8_BIAS(acc, NB, CT, ng, SP, BP, TGB, XB, MS, m0) \
  { \
    const int gtn_ = ((ng) + 15) >> 4; \
    const long q_ = (long)(MS) * 16; \
    __attribute__((opencl_unroll_hint(1))) for (int gt_ = 0; gt_ < gtn_; gt_++) { \
      const int g0_ = gt_ * 16; \
      const short8 ok_ = (short8)(g0_ + lane < (ng) ? -1 : 0); \
      global const ushort *xg_ = (XB) + Q8_XB((m0), gt_, (MS)); \
      int8 bb_[CT], bs_[CT]; \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
        bb_[c_] = q4_g16((BP), TGB(c_) + g0_, g0_, (ng)); \
        bs_[c_] = q4_g16((SP), TGB(c_) + g0_, g0_, (ng)); \
      } \
      __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) { \
        global const ushort *x_ = xg_ + k_ * 128; \
        const short8 a0_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_)), ok_); \
        const short8 a1_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + q_)), ok_); \
        const short8 a2_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 2 * q_)), ok_); \
        const short8 a3_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 3 * q_)), ok_); \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
          float8 t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_, bb_[c_], (float8)(0.0f)); \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_, bb_[c_], t_); \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a2_, bs_[c_], t_); \
          acc[c_][k_] += intel_sub_group_bf16_bf16_matrix_mad_k16(a3_, bs_[c_], t_); \
        } \
      } \
    } \
  }

#define W8_KLOOP_PIPE(acc, NB, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  { \
    uint4 wn_[CT]; \
    ushort sn_[CT]; \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
      wn_[c_] = q4_w((WP), TGB(c_)); \
      sn_[c_] = q4_s((SP), TGB(c_)); \
    } \
    __attribute__((opencl_unroll_hint(1))) for (int g_ = 0; g_ < (ng); g_++) { \
      int8 bq_[CT]; \
      float ws_[CT]; \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
        bq_[c_] = q4_i8(wn_[c_]); \
        ws_[c_] = bf(sn_[c_]); \
      } \
      if (g_ + 1 < (ng)) { \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
          wn_[c_] = q4_w((WP), TGB(c_) + g_ + 1); \
          sn_[c_] = q4_s((SP), TGB(c_) + g_ + 1); \
        } \
      } \
      if (g_ + 2 < (ng)) { \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
          intel_sub_group_block_prefetch_ui4((WP) + (long)(TGB(c_) + g_ + 2) * 64); \
          intel_sub_group_block_prefetch_us((SP) + (long)(TGB(c_) + g_ + 2) * 16); \
        } \
      } \
      __attribute__((opencl_unroll_hint)) for (int h_ = 0; h_ < ((NB) + 3) / 4; h_++) { \
        const int n_u_ = ((NB) - 4 * h_) < 4 ? ((NB) - 4 * h_) : 4; \
        ushort ab_[32]; \
        q8_rows((XQ), (K), (MS), g_, (m0) + 32 * h_, ab_); \
        int8 d_cur_[CT]; \
        { \
          const short8 a0_ = as_short8(vload8(0, ab_)); \
          __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) \
            d_cur_[c_] = intel_sub_group_i8_i8_matrix_mad_k32(a0_, bq_[c_], (int8)(0)); \
        } \
        __attribute__((opencl_unroll_hint)) for (int u_ = 0; u_ < n_u_; u_++) { \
          const int k_ = 4 * h_ + u_; \
          int8 d_nxt_[CT]; \
          if (u_ + 1 < n_u_) { \
            const short8 an_ = as_short8(vload8(0, ab_ + 8 * (u_ + 1))); \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) \
              d_nxt_[c_] = intel_sub_group_i8_i8_matrix_mad_k32(an_, bq_[c_], (int8)(0)); \
          } \
          const float8 sx_ = vload8(0, (XS) + (long)g_ * (MS) + (m0) + 8 * k_); \
          __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) \
            acc[c_][k_] = fma(convert_float8(d_cur_[c_]), sx_ * ws_[c_], acc[c_][k_]); \
          if (u_ + 1 < n_u_) { \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) d_cur_[c_] = d_nxt_[c_]; \
          } \
        } \
      } \
    } \
  }

#define W8_TILE(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0) \
  if (nblk > 4) { \
    W8_BIAS(acc, 8, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_PIPE(acc, 8, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  } else if (nblk > 2) { \
    W8_BIAS(acc, 4, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_PIPE(acc, 4, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  } else { \
    W8_BIAS(acc, 2, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_PIPE(acc, 2, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  }

#define W8_KLOOP_CT4(acc, NB, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  { \
    uint4 wn_[4]; \
    ushort sn_[4]; \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < 4; c_++) { \
      wn_[c_] = q4_w((WP), TGB(c_)); \
      sn_[c_] = q4_s((SP), TGB(c_)); \
    } \
    __attribute__((opencl_unroll_hint(1))) for (int g_ = 0; g_ < (ng); g_++) { \
      int8 bq_[4]; \
      float ws_[4]; \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < 4; c_++) { \
        bq_[c_] = q4_i8(wn_[c_]); \
        ws_[c_] = bf(sn_[c_]); \
      } \
      if (g_ + 1 < (ng)) { \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < 4; c_++) { \
          wn_[c_] = q4_w((WP), TGB(c_) + g_ + 1); \
          sn_[c_] = q4_s((SP), TGB(c_) + g_ + 1); \
        } \
      } \
      if (g_ + 2 < (ng)) { \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < 4; c_++) { \
          intel_sub_group_block_prefetch_ui4((WP) + (long)(TGB(c_) + g_ + 2) * 64); \
          intel_sub_group_block_prefetch_us((SP) + (long)(TGB(c_) + g_ + 2) * 16); \
        } \
      } \
      ushort ab_[32]; \
      q8_rows((XQ), (K), (MS), g_, (m0), ab_); \
      __attribute__((opencl_unroll_hint)) for (int u_ = 0; u_ < (NB); u_++) { \
        const short8 a_ = as_short8(vload8(0, ab_ + 8 * u_)); \
        const float8 sx_ = vload8(0, (XS) + (long)g_ * (MS) + (m0) + 8 * u_); \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < 4; c_++) { \
          const int8 d_ = intel_sub_group_i8_i8_matrix_mad_k32(a_, bq_[c_], (int8)(0)); \
          acc[c_][u_] = fma(convert_float8(d_), sx_ * ws_[c_], acc[c_][u_]); \
        } \
      } \
    } \
  }

#define W8_TILE32(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0) \
  if (nblk > 2) { \
    W8_BIAS(acc, 4, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_CT4(acc, 4, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  } else { \
    W8_BIAS(acc, 2, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_CT4(acc, 2, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  }

#define QMM3_STORE_BF16(acc, CT, NB) \
  __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
    const int col0_ = (nb0 + c_) * 16; \
    if (nb0 + c_ < nbt) { \
      __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) { \
        const int row0_ = m0 + k_ * 8; \
        if (row0_ >= R) break; \
        ushort ob_[8]; \
        ob_[0] = to_bf(acc[c_][k_].s0); ob_[1] = to_bf(acc[c_][k_].s1); \
        ob_[2] = to_bf(acc[c_][k_].s2); ob_[3] = to_bf(acc[c_][k_].s3); \
        ob_[4] = to_bf(acc[c_][k_].s4); ob_[5] = to_bf(acc[c_][k_].s5); \
        ob_[6] = to_bf(acc[c_][k_].s6); ob_[7] = to_bf(acc[c_][k_].s7); \
        if (row0_ + 8 <= R && col0_ + 16 <= N && ((N & 31) == 0)) { \
          intel_sub_group_2d_block_write_16b_8r16x1c((global void *)Y, N * 2, R, N * 2, (int2)(col0_, row0_), ob_); \
        } else if (col0_ + lane < N) { \
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) \
            if (row0_ + r_ < R) Y[(long)(row0_ + r_) * N + col0_ + lane] = ob_[r_]; \
        } \
      } \
    } \
  }

#define QMM3_STORE_F32(acc, CT, NB) \
  __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) { \
    const int col_ = (nb0 + c_) * 16 + lane; \
    if (nb0 + c_ < nbt && col_ < N) { \
      __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) { \
        const int row0_ = m0 + k_ * 8; \
        if (row0_ >= R) break; \
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) \
          if (row0_ + r_ < R) Y[(long)(row0_ + r_) * N + col_] = acc[c_][k_][r_]; \
      } \
    } \
  }

#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)

// =================================================================================================================
// 256x128: WG=256 (4 M-SGs x 4 N-SGs), NB=8 (64 rows/SG), CT=2 (32 cols/SG). Grid: ((N+127)/128, (R+255)/256).
// =================================================================================================================
KERNEL(256) void fn_qmm_bf16_w4a8_v3_256x128(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 64, vrows = min(64, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 2, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_BF16(acc, 2, 8)
}

KERNEL(256) void fn_qmm_f32_w4a8_v3_256x128(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 64, vrows = min(64, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 2, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_F32(acc, 2, 8)
}

// =================================================================================================================
// 128x256: WG=256 (4 M-SGs x 4 N-SGs), NB=4 (32 rows/SG), CT=4 (64 cols/SG). Grid: ((N+255)/256, (R+127)/128).
// =================================================================================================================
KERNEL(256) void fn_qmm_bf16_w4a8_v3_128x256(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 32, vrows = min(32, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 4, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_BF16(acc, 4, 4)
}

KERNEL(256) void fn_qmm_f32_w4a8_v3_128x256(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 32, vrows = min(32, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 4, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_F32(acc, 4, 4)
}

// =================================================================================================================
// 128x128: WG=128 (2 M-SGs x 4 N-SGs), NB=8 (64 rows/SG), CT=2 (32 cols/SG). Grid: ((N+127)/128, (R+127)/128).
// =================================================================================================================
KERNEL(128) void fn_qmm_bf16_w4a8_v3_128x128(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 1, sg_n = sg >> 1;
  const int m0 = (tile.y * 2 + sg_m) * 64, vrows = min(64, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 2, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_BF16(acc, 2, 8)
}

KERNEL(128) void fn_qmm_f32_w4a8_v3_128x128(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 1, sg_n = sg >> 1;
  const int m0 = (tile.y * 2 + sg_m) * 64, vrows = min(64, R - m0);
  const int nb0 = (tile.x * 4 + sg_n) * 2, nbt = (N + 15) >> 4;
  if (vrows <= 0 || nb0 >= nbt) return;
  const int nblk = (vrows + 7) >> 3, groups = K >> 5;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, groups, W, S, B, TGBQ, XQ, XS, XB, K, ms, m0)
  QMM3_STORE_F32(acc, 2, 8)
}

#undef TGBQ

// =================================================================================================================
// fn_router_dpas_v2: zero-SLM zero-barrier BF16 DPAS router. Grid: ((FN_ROUTER_NB + 3) / 4, (R + 127) / 128).
// WG=256 (4 M-SGs of 32 rows x 4 N-SGs of 16 cols). 4-quarter K reduction matches fn_router_dpas_mm bits.
// =================================================================================================================
KERNEL(256) void fn_router_dpas_v2(global const ushort *X, global const int *W, global float *OUT, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 128 + sg_m * 32;
  const int nb = (int)get_group_id(0) * 4 + sg_n;
  if (m0 >= R || nb >= FN_ROUTER_NB) return;
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
  for (int q = 0; q < 4; q++) {
    float8 q0 = (float8)(0.0f), q1 = (float8)(0.0f), q2 = (float8)(0.0f), q3 = (float8)(0.0f);
    for (int kb = q * (FN_D_TILES / 4); kb < (q + 1) * (FN_D_TILES / 4); kb += 2) {
      ushort ab[64];
      intel_sub_group_2d_block_read_16b_32r16x2c((global void *)X, FN_D * 2, R, FN_D * 2, (int2)(kb * 16, m0), ab);
      global const uint *wp0 = (global const uint *)(W + ((long)nb * FN_D_TILES + kb) * 128);
      const int8 b0 = as_int8(intel_sub_group_block_read8(wp0));
      const int8 b1 = as_int8(intel_sub_group_block_read8(wp0 + 128));
      if (kb + 2 < FN_D_TILES) intel_sub_group_block_prefetch_ui8(wp0 + 256);
      q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 0)), b0, q0);
      q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 32)), b1, q0);
      q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 8)), b0, q1);
      q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 40)), b1, q1);
      q2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 16)), b0, q2);
      q2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 48)), b1, q2);
      q3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 24)), b0, q3);
      q3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 56)), b1, q3);
    }
    acc0 = (q == 0) ? q0 : (acc0 + q0);
    acc1 = (q == 0) ? q1 : (acc1 + q1);
    acc2 = (q == 0) ? q2 : (acc2 + q2);
    acc3 = (q == 0) ? q3 : (acc3 + q3);
  }
  const int col = nb * 16 + lane;
  if (col < FN_EXPERTS + 1) {
    const float8 av[4] = {acc0, acc1, acc2, acc3};
    for (int blk = 0; blk < 4; blk++) {
      for (int r = 0; r < 8; r++) {
        const int row = m0 + blk * 8 + r;
        if (row < R) OUT[(long)row * (FN_EXPERTS + 1) + col] = av[blk][r];
      }
    }
  }
}
