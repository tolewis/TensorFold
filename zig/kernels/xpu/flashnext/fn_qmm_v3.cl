// fn_qmm_v3.cl — WP-K14d V3 direct build of the Flash Next W4A8 QMM kernels (256 GRF, 0 B spill) plus the
// zero-SLM zero-barrier fn_router_dpas_v2 (BF16 DPAS router). Built by zig/build/xpu.zig as `flashnext_qmmv3`
// (FN_SHAPE=125) and `flashnext35_qmmv3` (FN_SHAPE=35) with -cl-mad-enable and -cl-intel-256-GRF-per-thread.
//
// The two 256x128 kernels (NB=8, CT=2), the 128x256 kernels (NB=4, CT=4) and the paired 128x128 kernels share one
// k-loop (W8_KLOOP_PIPE): a sub-group owns `NB` DPAS row blocks of 8 rows x (CT * 16) columns. Each 32-row half
// reads its A once and steps `u_` = K 16-8 slots with a two-deep DPAS pair; the two row-tile per cent feed the same
// DPAS chain. W8_KLOOP_V3 adds the same 1-group-ahead / 2-group-ahead loads as W8_KLOOP.
//
// Three tile shapes:
//   256x128: sg_m = sg & 3 (4 row tiles of 64), sg_n = sg >> 2 (4 qmm panels of 2 tiles); m0 = (ty*4+sg_m)*64,
//            nb0 = (tx*4+sg_n)*2; CT=2, NB=8; GROUP 256 threads.
//   128x256: sg_m = sg & 3 (4 row tiles of 64), sg_n = sg >> 2 (4 column tiles); m0 = (ty*2+sg_m)*64, nb0 =
//            (tx*4+sg_n)*4; CT=4, NB=4; GROUP 256 threads.
//   128x128: sg_m = sg & 1 (2 tiles of 64), sg_n = sg >> 1 (1 panel of 2); m0 = (ty*2+sg_m)*64, nb0 =
//            (tx*4+sg_n)*2; CT=2, NB=8; GROUP 128 threads.

#pragma OPENCL FP_CONTRACT OFF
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

// 8-panel L2 swizzle of the work-group grid (bijection): per = 8 * gy memberships, panel walks column tiles.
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

// The A rows of a 32x16 lane group of XQ (K bytes a row, MS rows) at row y, column tile g.
INLINE void q8_rows(global const uchar *XQ, int K, int MS, int g, int y, private ushort *ab) {
  intel_sub_group_2d_block_read_16b_32r16x1c((global void *)XQ, K, MS, K, (int2)(g * 16, y), ab);
}

// nibble i (+ i+4) of a packed word -> DPAS B pair for K slot 8j+i (+ 8j+i+4).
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

// The shared DPAS argument triple: W (uint4 words), S (ushort scale), tile-group base tg0 (g adds tg0 + g).
#define FN_QMM_V3_ARGS \
  global const uint *W, global const ushort *S, global const ushort *B, \
  global const uchar *XQ, global const float *XS, global const ushort *XB, \
  int ms, int K, int N, int R

// Kernel k-loop: per column tile, the tiles of group g are at tg0 + g; W8_KLOOP_V3 loads group 0 first, then
// preloads group g+1 and prefetches group g+2.
#define W8_BIAS(acc, NB, CT, ng, SP, BP, TGB, XB, MS, m0)                                                    \
  {                                                                                                          \
    const int gtn_ = ((ng) + 15) >> 4;                                                                       \
    const long q_ = (long)(MS) * 16;                                                                         \
    __attribute__((opencl_unroll_hint(1))) for (int gt_ = 0; gt_ < gtn_; gt_++) {                            \
      const int g0_ = gt_ * 16;                                                                              \
      const short8 ok_ = (short8)(g0_ + lane < (ng) ? -1 : 0);                                               \
      global const ushort *xg_ = (XB) + Q8_XB((m0), gt_, (MS));                                              \
      int8 bb_[CT], bs_[CT];                                                                                 \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                \
        bb_[c_] = q4_g16(BP(c_), TGB(c_) + g0_, g0_, (ng));                                                  \
        bs_[c_] = q4_g16(SP(c_), TGB(c_) + g0_, g0_, (ng));                                                  \
      }                                                                                                      \
      __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) {                                \
        global const ushort *x_ = xg_ + k_ * 128;                                                            \
        const short8 a0_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_)), ok_);          \
        const short8 a1_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + q_)), ok_);     \
        const short8 a2_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 2 * q_)), ok_); \
        const short8 a3_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 3 * q_)), ok_); \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                              \
          float8 t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_, bb_[c_], (float8)(0.0f));                \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_, bb_[c_], t_);                                   \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a2_, bs_[c_], t_);                                   \
          acc[c_][k_] += intel_sub_group_bf16_bf16_matrix_mad_k16(a3_, bs_[c_], t_);                         \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

// The whole W4A8 tile (K loop + bias) for NB = 8, 4 or 2 row blocks, whichever covers nblk (a sub-group constant).

#define W8_KLOOP_PIPE(acc, NB, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                            \
  {                                                                                                                 \
    uint4 wn_[CT];                                                                                                  \
    ushort sn_[CT];                                                                                                 \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                        \
      wn_[c_] = q4_w((WP) + (TGB)(c_) * 64, (TGB)(c_));                                                                                 \
      sn_[c_] = q4_s((SP) + (TGB)(c_) * 16, (TGB)(c_));                                                                                 \
    }                                                                                                                 \
    __attribute__((opencl_unroll_hint(1))) for (int g_ = 0; g_ < (ng); g_++) {                                     \
      int8 bq_[CT];                                                                                                    \
      float ws_[CT];                                                                                                    \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                      \
        bq_[c_] = q4_i8(wn_[c_]);                                                                                         \
        ws_[c_] = bf(sn_[c_]);                                                                                             \
      }                                                                                                                   \
      if (g_ + 1 < (ng)) {                                                                                              \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                      \
          wn_[c_] = q4_w((WP) + (TGB)(c_) * 64, (TGB)(c_) + (g_) + 1);                                                                          \
          sn_[c_] = q4_s((SP) + (TGB)(c_) * 16, (TGB)(c_) + (g_) + 1);                                                                          \
        }                                                                                                                     \
      }                                                                                                                   \
      if (g_ + 2 < (ng)) {                                                                                              \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                      \
          intel_sub_group_block_prefetch_ui4((WP) + ((TGB)(c_) * 64) + ((long)(g_) + 2) * 64);                                   \
          intel_sub_group_block_prefetch_us((SP) + ((TGB)(c_) * 16) + ((long)(g_) + 2) * 16);                                      \
        }                                                                                                                     \
      }                                                                                                                   \
      __attribute__((opencl_unroll_hint)) for (int h_ = 0; h_ < (((NB) + 3) / 4); h_++) {                          \
        ushort ab_[32];                                                                                            \
        q8_rows((XQ), (K), (MS), g_, (m0) + 32 * h_, ab_);                                                             \
        const int n_u_ = min(4, (NB) - 4 * h_);                                                                            \
        int8 d_cur_[CT], d_nxt_[CT];                                                                                   \
        {                                                                                                              \
          const short8 a0_ = as_short8(vload8(0, ab_));                                                                   \
          __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                     \
            d_cur_[c_] = intel_sub_group_i8_i8_matrix_mad_k32(a0_, bq_[c_], (int8)(0));                                  \
          }                                                                                                              \
        }                                                                                                              \
        __attribute__((opencl_unroll_hint)) for (int u_ = 0; u_ < n_u_; u_++) {                                        \
          const int k_ = 4 * h_ + u_;                                                                                     \
          if (u_ + 1 < n_u_) {                                                                                          \
            const short8 an_ = as_short8(vload8(0, ab_ + 8 * (u_ + 1)));                                                 \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                    \
              d_nxt_[c_] = intel_sub_group_i8_i8_matrix_mad_k32(an_, bq_[c_], (int8)(0));                               \
            }                                                                                                            \
          }                                                                                                              \
          const float8 sx_ = vload8(0, (XS) + (long)g_ * (MS) + (m0) + 8 * k_);                                       \
          __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                     \
            acc[c_][k_] = fma(convert_float8(d_cur_[c_]), sx_ * ws_[c_], acc[c_][k_]);                                    \
          }                                                                                                              \
          if (u_ + 1 < n_u_) {                                                                                          \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                    \
              d_cur_[c_] = d_nxt_[c_];                                                                                      \
            }                                                                                                            \
          }                                                                                                              \
        }                                                                                                               \
      }                                                                                                                 \
    }                                                                                                                   \
  }

#define W8_ACC_V(CT, NB) \
  float8 acc[CT][NB]; \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < (CT); c++) \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < (NB); k++) acc[c][k] = (float8)(0.0f);

// Extract the 8 rows of one DPAS block acc[c][k] (float8) into ob_[r] as BF16 or f32. Needs a name in caller.
#define QMM3_BF16_8(acc8) ob_[0] = to_bf(acc8.s0); ob_[1] = to_bf(acc8.s1); ob_[2] = to_bf(acc8.s2); ob_[3] = to_bf(acc8.s3); ob_[4] = to_bf(acc8.s4); ob_[5] = to_bf(acc8.s5); ob_[6] = to_bf(acc8.s6); ob_[7] = to_bf(acc8.s7);

// =================================================================================================================
// 256x128: GROUP 256, 16 sub-groups. 4 row tiles (sg_m) x 4 qmm panels (sg_n); NB=8, CT=2.
// =================================================================================================================

KERNEL(256) void fn_qmm_bf16_w4a8_v3_256x128(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 64;
  if (m0 >= R) return;
  const int nb0 = (tile.x * 4 + sg_n) * 2;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt) return;
  const int groups = K >> 5;
#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)
  W8_ACC_V(2, 8)
  W8_BIAS(acc, 8, 2, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 8, 2, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt) {
      for (int k = 0; k < 8; k++) {
        const int row0 = m0 + k * 8;
        if (row0 + 8 <= R && col + 16 <= N) {
          ushort ob_[8];
          ob_[0] = to_bf(acc[c][k].s0); ob_[1] = to_bf(acc[c][k].s1);
          ob_[2] = to_bf(acc[c][k].s2); ob_[3] = to_bf(acc[c][k].s3);
          ob_[4] = to_bf(acc[c][k].s4); ob_[5] = to_bf(acc[c][k].s5);
          ob_[6] = to_bf(acc[c][k].s6); ob_[7] = to_bf(acc[c][k].s7);
          intel_sub_group_2d_block_write_16b_8r16x1c((global void *)Y, N * 2, R, N * 2, (int2)(col, row0), ob_);
        } else if (col + lane < N) {
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
            if (row0 + r_ < R)
              Y[(long)(row0 + r_) * N + col + lane] = to_bf(acc[c][k].s0); // fall: use scalar per elem
        }
      }
    }
  }
}

KERNEL(256) void fn_qmm_f32_w4a8_v3_256x128(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 4 + sg_m) * 64;
  if (m0 >= R) return;
  const int nb0 = (tile.x * 4 + sg_n) * 2;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt) return;
  const int groups = K >> 5;
#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)
  W8_ACC_V(2, 8)
  W8_BIAS(acc, 8, 2, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 8, 2, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt)
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++)
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
          if (m0 + k * 8 + r_ < R && col + lane < N)
            Y[(long)(m0 + k * 8 + r_) * N + col + lane] = pick_fslot(acc[c][k], r_);
  }
}

// =================================================================================================================
// 128x256: GROUP 256, 16 sub-groups. 8 row tiles (sg_m) x 2 panels (sg_n); NB=4, CT=4.
// =================================================================================================================

KERNEL(256) void fn_qmm_bf16_w4a8_v3_128x256(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 2 + sg_m) * 64;
  if (m0 >= R) return;
  const int nb0 = (tile.x * 4 + sg_n) * 4;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt) return;
  const int groups = K >> 5;
  W8_ACC_V(4, 4)
  W8_BIAS(acc, 4, 4, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 4, 4, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 4; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt)
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++)
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
          if (m0 + k * 8 + r_ < R && col + lane < N)
            Y[(long)(m0 + k * 8 + r_) * N + col + lane] = to_bf(pick_fslot(acc[c][k], r_));
  }
}

KERNEL(256) void fn_qmm_f32_w4a8_v3_128x256(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 3, sg_n = sg >> 2;
  const int m0 = (tile.y * 2 + sg_m) * 64;
  const int nb0 = (tile.x * 4 + sg_n) * 4;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt) return;
  if (m0 >= R) return;
  const int groups = K >> 5;
#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)
  W8_ACC_V(4, 4)
  W8_BIAS(acc, 4, 4, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 4, 4, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 4; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt)
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++)
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
          if (m0 + k * 8 + r_ < R && col + lane < N)
            Y[(long)(m0 + k * 8 + r_) * N + col + lane] = pick_fslot(acc[c][k], r_);
  }
}

// =================================================================================================================
// 128x128: GROUP 128, 8 sub-groups. 2 row tiles (sg_m) x 2 panels (sg_n); NB=8, CT=2.
// =================================================================================================================

KERNEL(128) void fn_qmm_bf16_w4a8_v3_128x128(FN_QMM_V3_ARGS, global ushort *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 1, sg_n = sg >> 1;
  const int m0 = (tile.y * 2 + sg_m) * 64;
  const int nb0 = (tile.x * 4 + sg_n) * 2;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt || m0 >= R) return;
  const int groups = K >> 5;
#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)
  W8_ACC_V(2, 8)
  W8_BIAS(acc, 8, 2, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 8, 2, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt)
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++)
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
          if (m0 + k * 8 + r_ < R && col + lane < N)
            Y[(long)(m0 + k * 8 + r_) * N + col + lane] = to_bf(pick_fslot(acc[c][k], r_));
  }
}

KERNEL(128) void fn_qmm_f32_w4a8_v3_128x128(FN_QMM_V3_ARGS, global float *Y) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int2 tile = qmm3_tile();
  const int sg_m = sg & 1, sg_n = sg >> 1;
  const int m0 = (tile.y * 2 + sg_m) * 64;
  const int nb0 = (tile.x * 4 + sg_n) * 2;
  const int nbt = (N + 15) >> 4;
  if (nb0 >= nbt || m0 >= R) return;
  const int groups = K >> 5;
#define TGBQ(c_) (min(nb0 + (c_), nbt - 1) * groups)
  W8_ACC_V(2, 8)
  W8_BIAS(acc, 8, 2, groups, S, B, TGBQ, XB, ms, m0)
  W8_KLOOP_PIPE(acc, 8, 2, groups, W, S, TGBQ, XQ, XS, K, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16;
    if (nb0 + c < nbt)
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++)
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++)
          if (m0 + k * 8 + r_ < R && col + lane < N)
            Y[(long)(m0 + k * 8 + r_) * N + col + lane] = pick_fslot(acc[c][k], r_);
  }
}

// =================================================================================================================
// fn_router_dpas_v2: zero-SLM zero-barrier BF16 DPAS router (not int8 DPAS). Grid: (ceil(FN_ROUTER_NB/4), ceil(R/128)).
// 256 threads = 16 sub-groups: sg_m (rows) and sg_n (column tiles). m0 = bg_y*128 + sg_m*32; nb = bg_x*4 + sg_n.
// Each sub-group owns 4 8-row blocks (32 rows of X) x one 16-column tile of W. The chain over KB (router tiles)
// pairs each half with two g16 A-operand columns: q_ reads ab + blk*16 + 8*col for col in {0,1}. No SLM, no
// barrier, no rank pheromon: one DPAS chain per (q_, kb). __attribute__((opencl_unroll_hint(1))) over q (q=0..3).
// WP(nb) = W + (nb * FN_D_TILES + kb) * 128 (packed uint4 words, qmm_layout).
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