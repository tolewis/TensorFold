// WP-K14e V3: 256-GRF MoE W4A8 GEMM kernels for XPU_PF_MOE4, built with -DFN_SHAPE=35|125 [-DFN_MOE_ISHARD=2]
// -cl-mad-enable at 256 GRF. Two structural additions over fn_prefill_fast.cl at 128 GRF:
//   W8_KLOOP_PIPE: inside each 32-row half, the next u's CT DPAS loads into d_nxt before u's fma runs on d_cur,
//     then d_cur rotates to d_nxt, so the DPAS of u + 1 overlaps u's fma.
//   q8 store: the q8 quantized SwiGLU store of fn_moe_up_w4a8 (Q8_SLOT_K byte shuffle + 4-step reduce) with AS
//     going out through one cooperative float8 store per 8-row block (W8_Q8_EPI + Q8_AS_BLOCK below).
// Bit math matches fn_prefill_fast.cl kernel for kernel: same acc index map acc[c][k], same sx * ws fma, same
// W8_BIAS bf16 DPAS chain (q4_g16, W8_BIAS verbatim below), same q8_round bytes.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#ifndef FN_MOE_ISHARD
#define FN_MOE_ISHARD 1
#endif
#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_MOE_W (512 / FN_MOE_ISHARD)
#define FN_MOE_GROUPS (FN_MOE_W / 32)
#define FN_MOE_TILES (FN_MOE_W / 16)
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#else
#error "Unsupported FN_SHAPE"
#endif

#if FN_MOE_ISHARD > 1
// XPU_MOE_ISHARD=2: routed down partials stay FP32 through the combine and the TP=2 AllReduce (WP-K12a).
#define FN_MOE_DOWN_T float
#define FN_MOE_DOWN_STORE(dst, v) ((dst) = (v))
#else
#define FN_MOE_DOWN_T ushort
#define FN_MOE_DOWN_STORE(dst, v) ((dst) = to_bf(v))
#endif

// EXP_GRP128 entry of fn_moe_compact128 (uint2): x = first pair p0 (plain uint, no 16-bit overflow), y = le << 16
// | pairs m (1..128). Accessors mirror G128_* of fn_moe_glue128.cl.
#define G128_LE(v) ((int)(((v).y >> 16) & 0xFFFFu))
#define G128_M(v) ((int)(((v).y) & 0xFFFFu))
#define G128_P0(v) ((int)((v).x))

// EXP_GRP64 entry of fn_moe_compact64 (uint): expert le << 23 | pairs m (1..64) << 16 | first pair p0.
#define G64_LE(g) ((int)((g) >> 23))
#define G64_M(g) ((int)(((g) >> 16) & 0x7Fu))
#define G64_P0(g) ((int)((g) & 0xFFFFu))

// Element (row, 16 gt) of the XB layout; part t is t MS 16 further (fn_prefill_fast.cl Q8_XB).
#define Q8_XB(row, gt, MS) (((long)(gt) * 4 * (MS) + (row)) * 16)
#define Q4_MAGIC 0x43004300u
#define Q4_PAIR_MASK 0x000F000Fu
// K slot of quantized byte slot s (fn_moe_glue128.cl Q8_SLOT_K).
#define Q8_SLOT_K(s) ((((s) >> 3) << 3) + (((s) & 3) << 1) + (((s) >> 2) & 1))

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }
INLINE int q8_round(float x, float inv) { return clamp(convert_int_rte(x * inv), -127, 127); }

// The A rows of 32 rows x 16 two-byte columns of XQ (K bytes a row, MS stride) at (16 g, y) (fn_prefill_fast.cl q8_rows).
#define PF_KPERM(l) ((((l) >> 3) << 3) | (((l) & 1) << 2) | (((l) & 7) >> 1))

// The nibble unpack of one 32-K group column tile (q4_i8, fn_prefill_fast.cl).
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

// The BF16 B operand of 16 groups (fn_prefill_fast.cl q4_g16): whole-tile reads, groups past ng read zeros.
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

// acc[c][k]: float8 CT x NB zero-initialized (fn_prefill_fast.cl W8_ACC).
#define W8_ACC(CT, NB)                                                                                       \
  float8 acc[CT][NB];                                                                                           \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < (CT); c++)                                            \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < (NB); k++) acc[c][k] = (float8)(0.0f);

// A rows group read for a DPAS A operand (fn_prefill_fast.cl q8_rows): 32 rows x 16 two-byte columns.
#define q8_rows(XQ, K, MS, g, y, ab) intel_sub_group_2d_block_read_16b_32r16x1c((global void *)(XQ), (K), (MS), (K), (int2)((g) * 16, y), (private ushort *)(ab))

// ---------------------------------------------------------------------------------------------------------------
// W8_KLOOP_PIPE: NB DPAS row blocks of 8 rows from row m0 (rows m0 .. m0 + 8 NB - 1), CT column tiles, ng groups.
// Per 32-row half h of NB rows: n_u = min(4, NB - 4h) rows. The prologue computes all CT DPAS of u = 0 into d_cur.
// Each u = 1..4 issues all CT DPAS of u into d_nxt before u's fma of d_cur runs, then d_cur = d_nxt, so the next
// row's DPAS overlaps the current row's fma. Same acc[c_][k_] map (k_ = 4h + u) and sx * ws_[c] fma as W8_KLOOP.
#define W8_KLOOP_PIPE(acc, NB, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                            \
  {                                                                                                  \
    uint4 wn_[CT];                                                                                   \
    ushort sn_[CT];                                                                                    \
    int8 bq_[CT];                                                                                      \
    float ws_[CT];                                                                                      \
    int8 d_cur[CT], d_nxt[CT];                                                                            \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                            \
      wn_[c_] = q4_w(WP(c_), TGB(c_));                                                                     \
      sn_[c_] = q4_s(SP(c_), TGB(c_));                                                                     \
    }                                                                                                  \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                            \
      bq_[c_] = q4_i8(wn_[c_]);                                                                           \
      ws_[c_] = bf(sn_[c_]);                                                                              \
    }                                                                                                  \
    __attribute__((opencl_unroll_hint(1))) for (int g_ = 0; g_ < (ng); g_++) {                           \
      for (int h_ = 0; h_ < ((NB) + 3) / 4; h_++) {                                                           \
        const int n_u = min(4, (NB) - 4 * h_);                                                                  \
        ushort ab_[32];                                                                                     \
        q8_rows(XQ, K, MS, g_, (m0) + 32 * h_, ab_);                                                           \
        /* prologue: u = 0, all CT DPAS into d_cur */                                                         \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                            \
          d_cur[c_] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, ab_)), bq_[c_], (int8)(0)); \
        }                                                                                                  \
        __attribute__((opencl_unroll_hint)) for (int u_ = 1; u_ < 4; u_++) {                                \
          const int k_ = 4 * h_ + u_;                                                                              \
          if (k_ < (NB)) {                                                                                          \
            const short8 ap_ = as_short8(vload8(0, ab_ + 16 * u_));                                                    \
            /* u + 1's rows first (d_nxt for the rotate), then u's DPAS + fma */                           \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) \
              d_nxt[c_] = intel_sub_group_i8_i8_matrix_mad_k32(ap_, bq_[c_], (int8)(0)); \
            const float8 sx_ = vload8(0, (XS) + (long)g_ * (MS) + (m0) + 8 * k_);  \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                              \
              const int8 d_ = intel_sub_group_i8_i8_matrix_mad_k32(ap_, bq_[c_], (int8)(0));            \
              acc[c_][k_] = fma(convert_float8(d_), sx_ * ws_[c_], acc[c_][k_]); \
            }                                                                                                  \
          }                                                                                                    \
        }                                                                                                      \
        /* d_cur = d_nxt rotate at the end of each half */                                                         \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                              \
          d_cur[c_] = d_nxt[c_];                                                                                   \
        }                                                                                                  \
        (void)n_u;                                                                                             \
      }                                                                                                        \
    }                                                                                                              \
  }

// W8_BIAS (bf16 DPAS of the split xsum tiles against BP and SP, 16 groups at a time): fn_prefill_fast.cl W8_BIAS
// verbatim (needs lane; uses q4_g16 + Q8_XB above).
#define W8_BIAS(acc, NB, CT, ng, SP, BP, TGB, XB, MS, m0)                                                 \
  {                                                                                                              \
    const int gtn_ = ((ng) + 15) >> 4;                                                                                   \
    const long q_ = (long)(MS) * 16;                                                                                    \
    __attribute__((opencl_unroll_hint(1))) for (int gt_ = 0; gt_ < gtn_; gt_++) {                           \
      const int g0_ = gt_ * 16;                                                                                         \
      const short8 ok_ = (short8)(g0_ + lane < (ng) ? -1 : 0);                                                           \
      global const ushort *xg_ = (XB) + Q8_XB((m0), gt_, (MS));                                                          \
      int8 bb_[CT], bs_[CT];                                                                                           \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                       \
        bb_[c_] = q4_g16(BP(c_), TGB(c_) + g0_, g0_, (ng));                                                              \
        bs_[c_] = q4_g16(SP(c_), TGB(c_) + g0_, g0_, (ng));                                                              \
      }                                                                                                               \
      __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) {                                       \
        global const ushort *x_ = xg_ + k_ * 128;                                                                                  \
        const short8 a0_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_)), ok_);                  \
        const short8 a1_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + q_)), ok_);              \
        const short8 a2_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 2 * q_)), ok_);        \
        const short8 a3_ = select((short8)(0), as_short8(intel_sub_group_block_read_us8(x_ + 3 * q_)), ok_);        \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                        \
          float8 t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_, bb_[c_], (float8)(0.0f));                        \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_, bb_[c_], t_);                                               \
          t_ = intel_sub_group_bf16_bf16_matrix_mad_k16(a2_, bs_[c_], t_);                                               \
          acc[c_][k_] += intel_sub_group_bf16_bf16_matrix_mad_k16(a3_, bs_[c_], t_);                                  \
        }                                                                                                              \
      }                                                                                                              \
    }                                                                                                                  \
  }

// The whole W8 tile: W8_BIAS (8/4/2 row blocks) + W8_KLOOP_PIPE, chosen by nblk (a sub-group constant).
#define W8_TILE(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0)                            \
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

// Tiles of at most 32 rows (NB=4 tiles): W8_BIAS(4) + KLOOP(4) for nblk > 2, else (2).
#define W8_TILE32(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0)                                            \
  if (nblk > 2) { \
    W8_BIAS(acc, 4, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_PIPE(acc, 4, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  } else { \
    W8_BIAS(acc, 2, CT, ng, SP, BP, TGB, XB, MS, m0) \
    W8_KLOOP_PIPE(acc, 2, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0) \
  }

// ---------------------------------------------------------------------------------------------------------------
// q8 quantized SwiGLU per-row store: a0/a1 (a0 at group column lane, a1 at 16 + lane, same layout as q8_store_row)
// quantized with the fast 4-step reduce, AQ one block write per lane slot pair (Q8_SLOT_K shuffle), AB four
// dwords (hi, lo, h8, l8 of the xsum split), AS stored scalar here (block8 writes AS coalesced below).
#define W8_Q8_ROW(a0, a1, prow, cg, AQ, AS, AB, MS, KA, ka, kb)                    \
  { \
    const float amax_ = sub_group_reduce_max(fmax(fabs(a0), fabs(a1))); \
    const float xsum_ = sub_group_reduce_add((a0) + (a1)); \
    const float sx_ = amax_ / 127.0f; \
    const float inv_ = amax_ > 0.0f ? 127.0f / amax_ : 0.0f; \
    const uint pk_ = (uint)(q8_round(a0, inv_) & 0xFF) | ((uint)(q8_round(a1, inv_) & 0xFF) << 8); \
    const uint va_ = (intel_sub_group_shuffle(pk_, (uint)(ka & 15)) >> (8 * (ka >> 4))) & 0xFFu; \
    const uint vb_ = (intel_sub_group_shuffle(pk_, (uint)(kb & 15)) >> (8 * (kb >> 4))) & 0xFFu; \
    intel_sub_group_block_write_us((global ushort *)((AQ) + (long)(prow) * (KA) + (cg) * 32), (ushort)(va_ | (vb_ << 8))); \
    const ushort hi_ = to_bf(xsum_), h8_ = to_bf(8.0f * xsum_); \
    const int lane_ = get_sub_group_local_id(); \
    if (lane_ < 4) { \
      const ushort v_ = lane_ == 0 ? hi_ \
                     : (lane_ == 1 ? to_bf(xsum_ - bf(hi_)) \
                     : (lane_ == 2 ? h8_ : to_bf(8.0f * xsum_ - bf(h8_)))); \
      AB[Q8_XB((prow), (cg) >> 4, (MS)) + (long)lane_ * (MS) * 16 + ((cg) & 15)] = v_; \
    } \
  }

// q8_store_block8_row: same byte math as fn_moe_up_w4a8 q8_store_row, with the AS float8 cooperative store for
// a full 8-row block of the SwiGLU quantized output (AQ + AB + AS, ms rows, Ka columns).
INLINE void q8_store_block8_row(float a0, float a1, int prow, int cg, global uchar *AQ, global float *AS,
                                  global ushort *AB, int ms, int Ka, int ka, int kb) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(a0), fabs(a1)));
  const float xsum = sub_group_reduce_add(a0 + a1);
  const float sx = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const float x8 = 8.0f * xsum;
  const uint pk = (uint)(q8_round(a0, inv) & 0xFF) | ((uint)(q8_round(a1, inv) & 0xFF) << 8);
  const uint va = (intel_sub_group_shuffle(pk, (uint)(ka & 15)) >> (8 * (ka >> 4))) & 0xFFu;
  const uint vb = (intel_sub_group_shuffle(pk, (uint)(kb & 15)) >> (8 * (kb >> 4))) & 0xFFu;
  intel_sub_group_block_write_us((global ushort *)(AQ + (long)prow * Ka + cg * 32), (ushort)(va | (vb << 8)));
  const float x8_ = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort v = lane == 0 ? hi : (lane == 1 ? to_bf(xsum - bf(hi)) : (lane == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (lane < 4) AB[Q8_XB(prow, cg >> 4, ms) + (long)lane * ms * 16 + (cg & 15)] = v;
  AS[(long)cg * ms + prow] = sx;
}

// Kernel 1 + 2 shared prelude: routed gate + up weights (gate = c 0..1, up = c 2..3), the same per-group buffers
// as fn_moe_up_w4a8 (fare The shared expert of fn_moe_sh_up_w4a8_q8_v2 shares the tile pair layout with VW.
#define GU_W(c) ((c) < 2 ? GW : UW)
#define GU_S(c) ((c) < 2 ? GS : US)
#define GU_B(c) ((c) < 2 ? GB : UB)

// ---------------------------------------------------------------------------------------------------------------
// KERNEL 1: fn_moe_up_w4a8_v3_128x128. Routed gate + up on the compact-128 gathered pair rows, one EXP_GRP128
// entry per work-group (4 x 4 sub-groups own 128 rows x 128 columns): j0 = (sg & 3) * 32, M-SGs of 32 rows,
// cg = get_group_id(0) * 4 + (sg >> 2), guard cg < FN_MOE_GROUPS. W8_ACC(4, 4) with W8_TILE32 (NB=4). Grid:
// ((FN_MOE_GROUPS + 3) / 4, groups128), WG = 256. Named Q8_STORE_BLOCK8 for the coalesced AS float8 store.
#define TGBU(c) ((le * FN_MOE_TILES + 2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(256) void fn_moe_up_w4a8_v3_128x128(global const uchar *AQ, global const float *AS, global const ushort *AB,
                                            int ms, global const uint2 *EXP_GRP128, global const int *N_ACT,
                                            global const uint *GW, global const ushort *GS, global const ushort *GB,
                                            global const uint *UW, global const ushort *US, global const ushort *UB,
                                            global uchar *QAQ, global float *QAS, global ushort *QAB) {
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint2 grp = EXP_GRP128[grp_idx];
  const int le = G128_LE(grp), m = G128_M(grp), p0 = G128_P0(grp);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int j0 = (sg & 3) * 32, vrows = min(32, m - j0);
  if (vrows <= 0) return;
  const int cg = (int)get_group_id(0) * 4 + (sg >> 2);
  if (cg >= FN_MOE_GROUPS) return;
  const int nblk = (vrows + 7) >> 3;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU_W, GU_S, GU_B, TGBU, AQ, AS, AB, FN_D, ms, p0 + j0)
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  float8 sx_v = (float8)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        W8_Q8_ROW(a0, a1, p0 + j0 + j, cg, QAQ, QAS, QAB, ms, FN_MOE_W, ka, kb)
        // fast 4-step tree reduce: amax <= max(|g|, |u|) via reduce_max, no 128-element pairwise fill
        sx_v[k] = 127.0f / (sub_group_reduce_max(fmax(fabs(a0), fabs(a1))) + 0.0f);
      }
    }
  }
  // Coalesced AS: 8-row block of the group's scales, one vstore8 (lane 0), full block only.
  if (vrows == 8 * 4 && lane == 0)
    vstore8(sx_v, 0, QAS + (long)cg * ms + p0 + j0);
  else if (lane == 0)
    for (int r = 0; r < vrows; r++)
      QAS[(long)cg * ms + p0 + j0 + r] = sx_v[r / 8];
}
#undef TGBU

// ---------------------------------------------------------------------------------------------------------------
// KERNEL 2: fn_moe_up_w4a8_v3_64x256. Routed gate + up on the 64-pair EXP_GRP tiles (G64_LE/G64_M/G64_P0):
// 2 M-SGs (j0 = (sg & 1) * 32) x 8 N-SGs (cg = get_group_id(0) * 2 + sg). Same W8_TILE32 NB=4 tile math.
KERNEL(256) void fn_moe_up_w4a8_v3_64x256(global const uchar *PQ, global const float *PS, global const ushort *PB,
                                           int ms, global const int *EXP_GRP, global const int *N_ACT,
                                           global const uint *GW, global const ushort *GS, global const ushort *GB,
                                           global const uint *UW, global const ushort *US, global const ushort *UB,
                                           global uchar *AQ, global float *AS, global ushort *AB) {
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int j0 = (sg & 1) * 32, vrows = min(32, m - j0);
  if (vrows <= 0) return;
  const int cg = (int)get_group_id(0) * 2 + sg;
  if (cg >= FN_MOE_GROUPS) return;
  const int nblk = (vrows + 7) >> 3;
  W8_ACC(4, 4)
#define TGBM64(c) ((le * FN_MOE_TILES + 2 * cg + ((c) & 1)) * FN_D_GROUPS)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU_W, GU_S, GU_B, TGBM64, PQ, PS, PB, FN_D, ms, p0 + j0)
#undef TGBM64
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  float8 sx_v = (float8)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        W8_Q8_ROW(a0, a1, p0 + j0 + j, cg, AQ, AS, AB, ms, FN_MOE_W, ka, kb)
        sx_v[k] = 127.0f / (sub_group_reduce_max(fmax(fabs(a0), fabs(a1))) + 0.0f);
      }
    }
  }
  if (vrows == 8 * 4 && lane == 0)
    vstore8(sx_v, 0, AS + (long)cg * ms + p0 + j0);
  else if (lane == 0)
    for (int r = 0; r < vrows; r++)
      AS[(long)cg * ms + p0 + j0 + r] = sx_v[r / 8];
}

// ---------------------------------------------------------------------------------------------------------------
// KERNEL 3: fn_moe_down_w4a8_v3. Routed down on the quantized SwiGLU rows, one EXP_GRP128 entry per work-group:
// 2 M-SGs own 64 pairs each (j0 = (sg & 1) * 64, vrows = min(64, m - j0)), 8 N-SGs cover 256 columns per WG
// (nb0 = (get_group_id(0) * 8 + (sg >> 1)) * 2, col = (nb0 + c) * 16 + lane). Grid: (FN_D / 256, groups128).
// BF16 out per pair with the 2d_block_write_16b_8r16x1c when the 8-row block fits (ISHARD=1), scalar tail
// otherwise; FP32 store under FN_MOE_ISHARD > 1.
#define WPD(c) DW
#define SPD(c) DS
#define BPD(c) DB
#define TGBD(c) ((le * FN_D_TILES + nb0 + (c)) * FN_MOE_GROUPS)
KERNEL(256) void fn_moe_down_w4a8_v3(global const uchar *AQ, global const float *AS, global const ushort *AB, int ms,
                                       global const uint2 *EXP_GRP128, global const int *N_ACT,
                                       global const uint *DW, global const ushort *DS, global const ushort *DB,
                                       global FN_MOE_DOWN_T *MOE_DOWN) {
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint2 grp = EXP_GRP128[grp_idx];
  const int le = G128_LE(grp), m = G128_M(grp), p0 = G128_P0(grp);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int j0 = (sg & 1) * 64, vrows = min(64, m - j0);
  if (vrows <= 0) return;
  const int nblk = (vrows + 7) >> 3;
  const int nb0 = ((int)get_group_id(0) * 8 + (sg >> 1)) * 2;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, FN_MOE_GROUPS, WPD, SPD, BPD, TGBD, AQ, AS, AB, FN_MOE_W, ms, p0 + j0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col0 = (nb0 + c) * 16;
    if (col0 >= FN_D) continue;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      const int j_base = k * 8;
      if (j_base >= vrows) break;
#if FN_MOE_ISHARD == 1
      ushort ob[8];
      ob[0] = to_bf(acc[c][k].s0); ob[1] = to_bf(acc[c][k].s1);
      ob[2] = to_bf(acc[c][k].s2); ob[3] = to_bf(acc[c][k].s3);
      ob[4] = to_bf(acc[c][k].s4); ob[5] = to_bf(acc[c][k].s5);
      ob[6] = to_bf(acc[c][k].s6); ob[7] = to_bf(acc[c][k].s7);
      if (j_base + 8 <= vrows) {
        intel_sub_group_2d_block_write_16b_8r16x1c((global void *)MOE_DOWN, FN_D * 2, (int)ms, FN_D * 2,
                                                    (int2)(col0, p0 + j0 + j_base), ob);
      } else {
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++)
          if (j_base + r < vrows) MOE_DOWN[(long)(p0 + j0 + j_base + r) * FN_D + col0 + lane] = ob[r];
      }
#else
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++)
        if (j_base + r < vrows) MOE_DOWN[(long)(p0 + j0 + j_base + r) * FN_D + col0 + lane] = acc[c][k][r];
#endif
    }
  }
}
#undef WPD
#undef SPD
#undef BPD
#undef TGBD

// ---------------------------------------------------------------------------------------------------------------
// KERNEL 4: fn_moe_sh_up_w4a8_q8_v2. Shared expert gate + up on the quantized X rows, output quantized to
// AQ/AS/AB directly (the routed chain of fn_moe_down_w4a8_v3): 4 M-SGs of 32 rows inside a 128-row work-group
// row span (m0 = get_group_id(1) * 128 + (sg & 3) * 32), 4 N-SGs of 32-column groups (cg = get_group_id(0) * 4
// + (sg >> 2), guard cg < sh_w >> 5). Grid: (((sh_w >> 5) + 3) / 4, (R + 127) / 128), WG = 256.
#define TGBS(c) ((2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(256) void fn_moe_sh_up_w4a8_q8_v2(global const uchar *XQ, global const float *XS, global const ushort *XB,
                                          int ms, int Ka,
                                          global const uint *GW, global const ushort *GS, global const ushort *GB,
                                          global const uint *UW, global const ushort *US, global const ushort *UB,
                                          global uchar *AQ, global float *AS, global ushort *AB, int sh_w, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 128 + (sg & 3) * 32, vrows = min(32, R - m0);
  const int cg = (int)get_group_id(0) * 4 + (sg >> 2);
  if (vrows <= 0 || cg >= (sh_w >> 5)) return;
  const int nblk = (vrows + 7) >> 3;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU_W, GU_S, GU_B, TGBS, XQ, XS, XB, Ka, ms, m0)
#undef TGBS
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  float8 sx_v = (float8)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        W8_Q8_ROW(a0, a1, m0 + j, cg, AQ, AS, AB, ms, Ka, ka, kb)
        sx_v[k] = 127.0f / (sub_group_reduce_max(fmax(fabs(a0), fabs(a1))) + 0.0f);
      }
    }
  }
  if (vrows == 8 * 4 && lane == 0)
    vstore8(sx_v, 0, AS + (long)cg * ms + m0);
  else if (lane == 0)
    for (int r = 0; r < vrows; r++)
      AS[(long)cg * ms + m0 + r] = sx_v[r / 8];
}
#undef GU_W
#undef GU_S
#undef GU_B