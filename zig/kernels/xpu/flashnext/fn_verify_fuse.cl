// Qwen3.8 Flash Next / Qwen4-35B verify critical-path fusion for Intel Xe2 (XPU_VERIFY_FUSE=1), 1..16 rows.
// Its own image, built like fn_fuse_fast.cl: no FP_CONTRACT OFF, -cl-mad-enable, 128 GRF, SIMD16, 0 B spill.
// Every multiply-add is an explicit fma and every other operation is the one of the kernel it replaces, so the
// outputs equal the unfused fast path (XPU_FAST_Q4=1 + XPU_FAST_CTRL=1) bit for bit:
//   fn_vf_router_route_mr          = fn_router_{1,mr} + fn_route_topk_compact_{1,mr}_fast   (2 launches -> 1, R = 1..16)
//   fn_vf_moe_down_combine_mr      = fn_moe_down_mr + shared down (fn_qmv16_f32_fast)
//                                    + fn_moe_combine_fast                                  (3 launches -> 1, R = 2..16)
//   fn_vf_hc_upmix_mr_dpas         = fn_hc_upmix_mr                                         (R = 2..16)
// Row invariance of fn_q4_fast.cl holds: each projection keeps its K partition (MD_KS routed down, qmvPlan shared
// down, RT_KS router, HCU_KS up-mix), the same per-partition fma chain, and the same left fold over the partitions.
// The folds run in registers (down, up-mix) or in SLM (router), so the outputs match the stock kernels bit for bit.
//
// fn_vf_moe_down_combine_mr: one work-group owns 16 output columns and all R rows, so it needs no pair buffers in
// GDDR6. Sub-group s takes the expert groups s, s + 16, ... of EXP_GRP. A group is one expert and its m <= 16 pairs:
// the expert's down weights of these 16 columns load once and feed one DPAS pass for every pair of the group
// (Q4_RUN_MR). The shared down is one more group (all R rows, sh_ks partials). The routed down partials fold in
// registers and wait in 10 KiB of SLM; one barrier later 16 x R threads run fn_moe_combine_fast's fma chain.
//
// fn_vf_router_route_mr: the logits of fn_router_mr, then a device-scope completion counter in N_ACT[2]. The last
// work-group to finish routes the rows (top-k in one sub-group a row, then the compaction of fn_route_topk_compact_*)
// and writes the counter back to 0, so a recorded pass (XPU_L0_GRAPH=1) replays without a host reset.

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
#define FN_WIDE 8192
#define FN_LOW 256
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_LOW_GROUPS 8
#define FN_MOE_W (512 / FN_MOE_ISHARD)
#define FN_MOE_GROUPS (FN_MOE_W / 32)
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_LOW_GROUPS 10
#define FN_MOE_W 640
#define FN_MOE_GROUPS 20
#else
#error "Unsupported FN_SHAPE"
#endif

// Load batch and K partitions of fn_q4_fast.cl.
#define QB (FN_D_GROUPS / 16)
#define QB_MAX 5
#define HCU_KS 2                  // hc_upmix: 2 x QB of FN_LOW_GROUPS per stream
#define RT_KS 32                  // router: 32 x QB of FN_D_TILES 16-wide K blocks
#define MD_KS (4 / FN_MOE_ISHARD) // routed down: (4 | 2) x QB of FN_MOE_GROUPS
#if (FN_LOW_GROUPS != HCU_KS * QB) || (FN_D_TILES != RT_KS * QB) || (FN_MOE_GROUPS != MD_KS * QB) || (QB > QB_MAX)
#error "fn_verify_fuse.cl partition does not divide the shape"
#endif

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsig(float x) { return rbf(1.0f / (1.0f + exp(-x))); }
INLINE float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

INLINE float dpas32_1(short a0, short a1, int8 b0, int8 b1) {
  const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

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

// Copy of Q4_RUN_MR (fn_q4_fast.cl): NG groups from group G0 of the tile at group base TGB for rows XROW(0..M-1);
// rows 0-7 in q0, rows 8-15 in q1. Expects `lane` in scope.
#define Q4_RUN_MR(q0, q1, W, S, B, TGB, G0, NG, XROW, M)                                                     \
  do {                                                                                                       \
    uint4 wv_[QB_MAX];                                                                                       \
    ushort sv_[QB_MAX], bv_[QB_MAX];                                                                         \
    __attribute__((opencl_unroll_hint)) for (int j_ = 0; j_ < (NG); j_++) {                                  \
      const int tg_ = (TGB) + (G0) + j_;                                                                     \
      wv_[j_] = q4_w((W), tg_);                                                                              \
      sv_[j_] = q4_s((S), tg_);                                                                              \
      bv_[j_] = q4_s((B), tg_);                                                                              \
    }                                                                                                        \
    __attribute__((opencl_unroll_hint)) for (int j_ = 0; j_ < (NG); j_++) {                                  \
      const int k_ = ((G0) + j_) * 32;                                                                       \
      int8 b0_, b1_;                                                                                         \
      q4_unpack(wv_[j_], &b0_, &b1_);                                                                        \
      const float sc_ = bf(sv_[j_]);                                                                         \
      const float ba_ = fma(-128.0f, sc_, bf(bv_[j_]));                                                      \
      if ((M) == 1) {                                                                                        \
        global const ushort *x_ = XROW(0) + k_;                                                              \
        const short al_ = (short)x_[lane], ah_ = (short)x_[16 + lane];                                       \
        const float xs_ = dpas32_1(al_, ah_, ONES_BF16, ONES_BF16);                                          \
        const float d_ = dpas32_1(al_, ah_, b0_, b1_);                                                       \
        q0.s0 = fma(xs_, ba_, fma(d_, sc_, q0.s0));                                                          \
      } else {                                                                                               \
        short8 al_, ah_;                                                                                     \
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                                 \
          global const ushort *x_ = XROW(min(r_, (M) - 1)) + k_;                                             \
          al_[r_] = (short)x_[lane];                                                                         \
          ah_[r_] = (short)x_[16 + lane];                                                                    \
        }                                                                                                    \
        const float8 xs_ = dpas32_8(al_, ah_, ONES_BF16, ONES_BF16);                                         \
        const float8 d_ = dpas32_8(al_, ah_, b0_, b1_);                                                      \
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) q0[r_] = fma(xs_[r_], ba_, fma(d_[r_], sc_, q0[r_])); \
        if ((M) > 8) {                                                                                       \
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                               \
            global const ushort *x_ = XROW(min(8 + r_, (M) - 1)) + k_;                                       \
            al_[r_] = (short)x_[lane];                                                                       \
            ah_[r_] = (short)x_[16 + lane];                                                                  \
          }                                                                                                  \
          const float8 xs1_ = dpas32_8(al_, ah_, ONES_BF16, ONES_BF16);                                      \
          const float8 d1_ = dpas32_8(al_, ah_, b0_, b1_);                                                   \
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) q1[r_] = fma(xs1_[r_], ba_, fma(d1_[r_], sc_, q1[r_])); \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  } while (0)

// Left fold over n partials: ((p0 + p1) + p2) + ...
INLINE float fold(local const float *p, const int n, const int stride) {
  float s = p[0];
  for (int k = 1; k < n; k++) s += p[k * stride];
  return s;
}

// Multi-row partials: kp[sg][row][lane] (256 floats per sub-group).
INLINE void mr_put(local float *kp, int sg, int lane, float8 q0, float8 q1, int m) {
  local float *p = kp + sg * 256 + lane;
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) p[r * 16] = q0[r];
  if (m > 8) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) p[(8 + r) * 16] = q1[r];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed down + shared down + combine for 2..16 rows, ExpPar = 1: no pair buffers in GDDR6, no partial buffers.
// Grid: (FN_D / 16), WG = 256 (16 sub-groups). SLM: 10 KiB of pair rows + 1 KiB of shared rows.

// Load batch of the routed down: at most 4 groups in flight (125B: QB = 5 runs 4 + 1) keeps 128 GRF without a retry.
#define VF_B1 (QB > 4 ? 4 : QB)
#define VFD_SGS 16
#define VFD_WG (16 * VFD_SGS)
#define VFD_MAX_PAIRS (16 * FN_TOPK)

KERNEL(VFD_WG) void fn_vf_moe_down_combine_mr(global const ushort *MOE_ACT, global const int *ACTIVE,
                                              global const int *EXP_GRP, global const int *N_ACT,
                                              global const int *ROW_LIST, global const float *WTS,
                                              global const uint *DW, global const ushort *DS, global const ushort *DB,
                                              global const ushort *SH_ACT,
                                              global const uint *SW, global const ushort *SS, global const ushort *SB,
                                              global float *OUT, int sh_k, int sh_ks, int has_sh, int R) {
  local float md[VFD_MAX_PAIRS * 16];
  local float shl[16 * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0), m_rows = min(R, 16);
  const int ng = N_ACT[0];
  const int tasks = ng + (has_sh ? 1 : 0);
  for (int gi = sg; gi < tasks; gi += VFD_SGS) {
    if (gi < ng) {
      // One expert and its m pairs: MD_KS partials of QB groups, folded left in registers as fn_moe_down_mr does.
      const uint grp = (uint)EXP_GRP[gi];
      const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
      const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;
      local float *p = md + p0 * 16 + lane;
#define XROW(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
#pragma nounroll
      for (int ks = 0; ks < MD_KS; ks++) {
        float8 q0 = 0.0f, q1 = 0.0f;
        Q4_RUN_MR(q0, q1, DW, DS, DB, tgb, ks * QB, VF_B1, XROW, m);
        if (QB > VF_B1) Q4_RUN_MR(q0, q1, DW, DS, DB, tgb, ks * QB + VF_B1, QB - VF_B1, XROW, m);
        // the left fold lives in SLM (each pair row and lane belongs to this sub-group alone)
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          if (r < m) p[r * 16] = ks == 0 ? q0[r] : p[r * 16] + q0[r];
        }
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          if (8 + r < m) p[(8 + r) * 16] = ks == 0 ? q1[r] : p[(8 + r) * 16] + q1[r];
        }
      }
#undef XROW
    } else {
      // The shared down of all rows: sh_ks partials of gps groups (the qmvPlan split-K), folded left.
      const int groups = sh_k >> 5, gps = groups / sh_ks;
      const int tgb = nb_col * groups;
      local float *p = shl + lane;
#define XROW(j) (SH_ACT + (long)(j) * sh_k)
      for (int pp = 0; pp < sh_ks; pp++) {
        float8 q0 = 0.0f, q1 = 0.0f;
        const int g0 = pp * gps;
        int j = 0;
        for (; j + 4 <= gps; j += 4) Q4_RUN_MR(q0, q1, SW, SS, SB, tgb, g0 + j, 4, XROW, m_rows);
        for (; j < gps; j++) Q4_RUN_MR(q0, q1, SW, SS, SB, tgb, g0 + j, 1, XROW, m_rows);
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          if (r < m_rows) p[r * 16] = pp == 0 ? q0[r] : p[r * 16] + q0[r];
        }
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
          if (8 + r < m_rows) p[(8 + r) * 16] = pp == 0 ? q1[r] : p[(8 + r) * 16] + q1[r];
        }
      }
#undef XROW
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < m_rows * 16) {
    // fn_moe_combine_fast: the routed experts in ascending slot order (ROW_LIST), then the shared expert.
    const int r = lid >> 4, l = lid & 15;
    float total = 0.0f;
    for (int c = 0; c < FN_TOPK; c++) {
      const int pair = ROW_LIST[(long)r * FN_SLOTS + c];
      if (pair < 0) break;
      const int slot = (ACTIVE[pair] >> 10) & 0xF;
      total = fma(md[pair * 16 + l], WTS[(long)r * FN_SLOTS + slot], total);
    }
    if (has_sh) total = fma(shl[r * 16 + l], WTS[(long)r * FN_SLOTS + FN_TOPK], total);
    OUT[(long)r * FN_D + nb_col * 16 + l] = total;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-Connection up-mix for 2..16 rows (K = FN_LOW, 4 streams x FN_D). Grid: (FN_D_TILES), WG = 64: sub-group s
// is stream s. The Q4 weights unpack straight into the DPAS B operands (Q4_RUN_MR: rows 0-7 one pass, rows 8-15 a
// second), the two K halves fold in registers (HCU_KS = 2), and the stream term of fn_hc_upmix_mr's hcu_mix is
// formed there too. Only the four BF16-rounded terms of a row cross sub-groups (4 KiB of SLM, one barrier); they
// add in stream order, then * 0.25 into BF16.

INLINE float hcu_term(float acc, global const ushort *nr, int s, int col) {
  return rbf(bsig(rbf(acc)) * bf(nr[(long)s * FN_D + col]));
}

KERNEL(64) void fn_vf_hc_upmix_mr_dpas(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                       global const ushort *S, global const ushort *B, global ushort *MIXED, int R) {
  local float tm[4 * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb0 = (int)get_group_id(0), m = min(R, 16);
  const int tgb = (sg * FN_D_TILES + nb0) * FN_LOW_GROUPS;
  const int col = nb0 * 16 + lane;
  float8 h0 = 0.0f, h1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
#define XROW(j) (ACT + (long)(j) * FN_LOW)
  Q4_RUN_MR(h0, h1, W, S, B, tgb, 0, QB, XROW, m);
  Q4_RUN_MR(k0, k1, W, S, B, tgb, QB, QB, XROW, m);
#undef XROW
  h0 += k0;
  h1 += k1;
  local float *t = tm + sg * 256 + lane;
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
    if (r < m) t[r * 16] = hcu_term(h0[r], NORM + (long)r * FN_WIDE, sg, col);
  }
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
    if (8 + r < m) t[(8 + r) * 16] = hcu_term(h1[r], NORM + (long)(8 + r) * FN_WIDE, sg, col);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += 64) {
    const int r = it >> 4, l = it & 15;
    float total = 0.0f;
    for (int s = 0; s < 4; s++) total += tm[s * 256 + r * 16 + l];
    MIXED[(long)r * FN_D + nb0 * 16 + l] = to_bf(total * 0.25f);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Router logits + top-k + compaction in one launch, R = 1..16. Grid: (FN_ROUTER_NB), WG = 512 (32-way split-K).

INLINE int8 rt_b(global const int *W, int nb, int kb) {
  return as_int8(intel_sub_group_block_read8((global const uint *)(W + ((long)nb * FN_D_TILES + kb) * 128)));
}

// fn_route_topk_fast for row r in one sub-group: PICK/WTS row r (slots 0..FN_TOPK-1, then the shared expert).
// Returns lane k's pick (k < FN_TOPK).
INLINE int topk_row(global const float *L, int r, int lane, global int *PICK, global float *WTS) {
  global const float *row = L + (long)r * (FN_EXPERTS + 1);
  float v[FN_EXPERTS / 16];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) v[j] = row[j * 16 + lane];
  const float shared_logit = row[FN_EXPERTS];
  float top = 0.0f, total = 0.0f, mine = 0.0f;
  int my_pick = 0;
  for (int k = 0; k < FN_TOPK; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      const int idx = j * 16 + lane;
      if (v[j] > bv || (v[j] == bv && idx < bi)) {
        bv = v[j];
        bi = idx;
      }
    }
    const float win_v = sub_group_reduce_max(bv);
    const int win_i = sub_group_reduce_min(bv == win_v ? bi : 0x7fffffff);
    if (k == 0) top = win_v;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      if (j * 16 + lane == win_i) v[j] = -INFINITY;
    }
    const float ex = exp(win_v - top);
    total += ex;
    if (lane == k) {
      mine = ex;
      my_pick = win_i;
    }
  }
  if (lane < FN_TOPK) {
    PICK[(long)r * FN_SLOTS + lane] = my_pick;
    WTS[(long)r * FN_SLOTS + lane] = rbf(mine / total);
  }
  if (lane == 0) {
    PICK[(long)r * FN_SLOTS + FN_TOPK] = FN_EXPERTS;
    WTS[(long)r * FN_SLOTS + FN_TOPK] = rbf(tf_sigmoid(rbf(shared_logit)));
  }
  return my_pick;
}

#define VFR_WG 512
#define VFR_SGS (VFR_WG / 16)
#define FN_E_PER ((FN_EXPERTS + VFR_WG - 1) / VFR_WG)

// L: the logits [R][FN_EXPERTS + 1] (fn_router_mr's output, read back by the last work-group). N_ACT[0..1] are the
// route's group and pair counts as in fn_route_topk_compact_*, N_ACT[2] is the completion counter (zero between
// launches: the last work-group writes it back to 0).
KERNEL(VFR_WG) void fn_vf_router_route_mr(global const ushort *X, global const int *W, global float *L,
                                          global int *PICK, global float *WTS, global int *ACTIVE,
                                          global int *EXP_GRP, global int *N_ACT, global int *ROW_LIST,
                                          int R, int first_e, int local_e) {
  local float kp[RT_KS * 256];
  local int sg_c[VFR_SGS], sg_g[VFR_SGS];
  local int is_last;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0), kb0 = sg * QB, m = min(R, 16);

  // Logits of tile nb: fn_router_mr, bit for bit.
  {
    int8 b[QB_MAX];
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) b[j] = rt_b(W, nb, kb0 + j);
    float8 q0 = 0.0f, q1 = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) {
      const int k = (kb0 + j) * 16 + lane;
      if (m == 1) {
        q0.s0 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)X[k], b[j], q0.s0);
      } else {
        short8 a;
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) a[r] = (short)X[(long)min(r, m - 1) * FN_D + k];
        q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b[j], q0);
        if (m > 8) {
          __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) a[r] = (short)X[(long)min(8 + r, m - 1) * FN_D + k];
          q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b[j], q1);
        }
      }
    }
    mr_put(kp, sg, lane, q0, q1, m);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += VFR_WG) {
    const int r = it >> 4, l = it & 15, col = nb * 16 + l;
    if (col < FN_EXPERTS + 1) L[(long)r * (FN_EXPERTS + 1) + col] = fold(kp + r * 16 + l, RT_KS, 256);
  }

  // Completion counter. Every thread releases its logits, thread 0 counts the work-group in.
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    volatile global atomic_uint *cnt = (volatile global atomic_uint *)(N_ACT + 2);
    const uint prev = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
    const int last = prev == (uint)get_num_groups(0) - 1u;
    if (last) atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
    is_last = last;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!is_last) return;
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

  if (R == 1) {
    // fn_route_topk_compact_1_fast: the compaction scans lane k's pick.
    if (sg == 0) {
      const int pick = topk_row(L, 0, lane, PICK, WTS);
      const int le = lane < FN_TOPK ? pick - first_e : -1;
      const int ok = (lane < FN_TOPK && le >= 0 && le < local_e) ? 1 : 0;
      const int rc = sub_group_scan_exclusive_add(ok);
      const int n = sub_group_reduce_add(ok);
      if (ok) {
        ACTIVE[rc] = (lane << 10) | le;
        EXP_GRP[rc] = (le << 22) | (1 << 16) | rc;
        ROW_LIST[rc] = rc;
      }
      if (lane == 0) {
        ROW_LIST[n] = -1;
        N_ACT[0] = n;
        N_ACT[1] = n;
      }
    }
    return;
  }

  // fn_route_topk_compact_mr_fast with 32 sub-groups: sub-group r runs the top-k of row r, the work-group then runs
  // the R = 2..16 compaction from the picks in SLM. The SLM of the logit partials is dead here and holds the masks.
  local int *spick = (local int *)kp;                                      // [16 * FN_TOPK]
  local uint *emask = (local uint *)(kp + 16 * FN_TOPK);                   // [FN_EXPERTS]
  local int *estart = (local int *)(kp + 16 * FN_TOPK + FN_EXPERTS);       // [FN_EXPERTS]
  local uint *rmask = (local uint *)(kp + 16 * FN_TOPK + 2 * FN_EXPERTS);  // [16]
  for (int e = lid; e < FN_EXPERTS; e += VFR_WG) emask[e] = 0u;
  if (lid < 16) rmask[lid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < R) {
    const int pick = topk_row(L, sg, lane, PICK, WTS);
    if (lane < FN_TOPK) spick[sg * FN_TOPK + lane] = pick;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int picks = R * FN_TOPK;
  const int pr = lid / FN_TOPK, ps = lid - pr * FN_TOPK;
  int ple = -1;
  if (lid < picks) {
    ple = spick[pr * FN_TOPK + ps] - first_e;
    if (ple >= 0 && ple < local_e) {
      atomic_or(&emask[ple], 1u << pr);
      atomic_or(&rmask[pr], 1u << ps);
    } else {
      ple = -1;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = lid * FN_E_PER + i;
    c[i] = e < local_e ? popcount(emask[e]) : 0;
    cs += c[i];
    gs += c[i] > 0 ? 1 : 0;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < VFR_SGS; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = lid * FN_E_PER + i;
    if (c[i] > 0) {
      EXP_GRP[g0] = (e << 22) | (c[i] << 16) | p0;
      estart[e] = p0;
      p0 += c[i];
      g0 += 1;
    }
  }
  if (lid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ple >= 0) {
    const int pair = estart[ple] + popcount(emask[ple] & ((1u << pr) - 1u));
    ACTIVE[pair] = (pr << 14) | (ps << 10) | ple;
    ROW_LIST[(long)pr * FN_SLOTS + popcount(rmask[pr] & ((1u << ps) - 1u))] = pair;
  }
  if (lid < R) ROW_LIST[(long)lid * FN_SLOTS + popcount(rmask[lid])] = -1;
}
