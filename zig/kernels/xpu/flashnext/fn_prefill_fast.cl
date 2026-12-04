// Qwen3.8 Flash Next / Qwen4-35B fast Q4-G32 prefill GEMM kernels for Intel Xe2 (XPU_FAST_PREFILL=1), rows > 16.
// Its own image, built like fn_q4_fast.cl: no FP_CONTRACT OFF, -cl-mad-enable, 128 GRF. Every multiply-add is an
// explicit fma. The seven kernels replace the stock rows > 16 kernels of fn_dpas.cl and fn_moe_head.cl:
//   fn_qmm_bf16_fast, fn_qmm_f32_fast   <- fn_qmm_tile_dpas_bf16, fn_qmm_tile_dpas_f32
//   fn_hc_down_wide_fast                <- fn_hc_down_wide
//   fn_hc_upmix_dpas_fast               <- fn_hc_upmix_dpas
//   fn_moe_up_dpas_fast                 <- fn_moe_up_dpas      (same EXP_GRP entries: one expert, m <= 32 pairs)
//   fn_moe_down_dpas_fast               <- fn_moe_down_dpas
//   fn_moe_sh_up_dpas_fast              <- fn_moe_sh_up_dpas
//
// Tile: a sub-group owns RB DPAS blocks of 8 rows x 16 columns of one packed weight tile, so one weight unpack feeds
// RB blocks. RB is 8 (64 rows) for the row-tiled kernels and 4 (32 rows) for the routed MoE, whose EXP_GRP entries
// hold at most 32 pairs. The sums stay in registers (float8 q[RB]) over the whole K loop.
//
// A tile: each K chunk (PF_KC groups) is staged once per work-group in SLM, one (group, block) slot of 8 rows at a
// time in [half][row][lane] order, so a sub-group block read (one message, no bank conflicts) gives the DPAS A
// operand directly. The row sums xs = A x ONES are computed once per slot with DPAS and shared by every column tile.
// Chunks are double-buffered, so a chunk costs one work-group barrier; the rows of the next chunk are prefetched.
// Every chunk has PF_KC groups: past the last group (odd K / 32) a step stages zero rows and adds exactly 0.
//
// Weights: one block read of the 256 B of words and one each of scale and bias per group, loaded one group ahead
// and prefetched to L1 two groups ahead. The unpack pairs nibbles i and i + 4 of each word (K 8j + i, 8j + i + 4) as
// BF16 128 + q with one mask-or per pair, so lane l of the A operand holds K slot PF_KPERM(l) of each 16-K half (the
// same permutation in both operands). Per group, in ascending groups: q = fma(d, sc, fma(xs, fma(-128, sc, bi), q)).
//
// Rows: DPAS rows are independent and every row runs the same chain, so a row gets the same bits in a prompt chunk
// of any size. There is no K partition: against fn_q4_fast.cl (1..16 rows) and the stock prefill kernels (BF16 q,
// a 4-way partition) the results differ by f32 rounding only.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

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
#define FN_MOE_W 512
#define FN_MOE_TILES 32
#define FN_MOE_GROUPS 16
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_WIDE_GROUPS 320
#define FN_LOW_GROUPS 10
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#else
#error "Unsupported FN_SHAPE"
#endif

// Work-group shapes: column tiles (sub-groups) per work-group and DPAS row blocks per tile.
#define RB_WIDE 8                         // row-tiled kernels: 64-row tiles
#define RB_MOE 4                          // routed MoE: 32-pair EXP_GRP entries
#define QMM_T 8                           // qmm: 8 column tiles (128 columns)
#define QMM_SWZ 8                         // qmm: row tiles per band of the L2 swizzle
#define HCD_T ((FN_LOW / 16 + 1 + 2) / 3) // hc_down: 6 (35B) or 7 (125B), so 3 work-groups cover N = FN_LOW + 4
#define HCU_CT 2                          // hc_upmix: 2 column tiles x 4 streams
#define MU_CT 4                           // routed gate/up: 4 column tiles x {gate, up}
#define MD_T 8                            // routed down: 8 column tiles
#define SH_CT 4                           // shared gate/up: 4 column tiles x {gate, up}
#if (FN_MOE_TILES % MU_CT) || (FN_D_TILES % MD_T) || (FN_D_TILES % HCU_CT) || (3 * HCD_T < FN_LOW / 16 + 1)
#error "fn_prefill_fast.cl work-group shape does not divide the shape"
#endif

// A chunk: PF_KC groups x RB slots x 2 halves x (8 rows x 16 lanes) ushorts; xs: PF_KC groups x 64 rows floats.
#define PF_KC 2
#define PF_CHUNK(RB) (PF_KC * (RB) * 256)
#define PF_XS (PF_KC * 64)
#define XL_IDX(gl, blk, h, RB) ((((gl) * (RB) + (blk)) * 2 + (h)) * 128)
// K slot of A lane l in a 16-K half: the unpack below puts (K 8j + i, K 8j + i + 4) in DPAS pair 4j + i.
#define PF_KPERM(l) ((((l) >> 3) << 3) | (((l) & 1) << 2) | (((l) & 7) >> 1))

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u
#define Q4_PAIR_MASK 0x000F000Fu

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE float bsig(float x) { return rbf(1.0f / (1.0f + exp(-x))); }
INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// Nibbles i and i + 4 of a word (K 8j + i, 8j + i + 4) -> BF16 pair (128 + q) via the exponent-2^7 magic bias.
INLINE int q4_pair(uint w, int i) { return (int)(((w >> (4 * i)) & Q4_PAIR_MASK) | Q4_MAGIC); }

// One 32-K group of a 16-column tile (words K 0-7, 8-15, 16-23, 24-31) -> DPAS B operands for K 0-15 and 16-31.
INLINE void q4_unpack(uint4 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) {
    lo[i] = q4_pair(w.s0, i);
    lo[i + 4] = q4_pair(w.s1, i);
    hi[i] = q4_pair(w.s2, i);
    hi[i + 4] = q4_pair(w.s3, i);
  }
  *b0 = lo;
  *b1 = hi;
}

// Packed tile group tg (= tile * groups + g): 256 B of words, then one BF16 scale and bias per lane.
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }
// The same three reads as an L1 prefetch, into no registers.
INLINE void q4_prefetch(global const uint *W, global const ushort *S, global const ushort *B, int tg) {
  intel_sub_group_block_prefetch_ui4(W + (long)tg * 64);
  intel_sub_group_block_prefetch_us(S + (long)tg * 16);
  intel_sub_group_block_prefetch_us(B + (long)tg * 16);
}

// fn_q4_fast.cl hcd_store: the hyper-connection down epilogue of one (row, column).
INLINE void hcd_store(float sum, int r, int col, global ushort *ACT, global ushort *INJ, int has_inj) {
  const float y = rbf(rbf(sum) * 0.25f);
  if (col < FN_LOW) ACT[(long)r * FN_LOW + col] = to_bf(bsilu(y));
  else if (has_inj) INJ[(long)r * 4 + (col - FN_LOW)] = to_bf(2.0f * bsig(y));
}

// fn_q4_fast.cl hc_upmix: the term of one stream, a BF16 value.
INLINE float hcu_term(float acc, ushort norm) { return rbf(bsig(rbf(acc)) * bf(norm)); }

INLINE ushort8 to_bf8(float8 v) {
  return (ushort8)(to_bf(v.s0), to_bf(v.s1), to_bf(v.s2), to_bf(v.s3), to_bf(v.s4), to_bf(v.s5), to_bf(v.s6),
                   to_bf(v.s7));
}

// qmm L2 swizzle: work-groups launch in x-major order; bands of QMM_SWZ row tiles walk the column tiles, so the
// work-groups in flight share weight tiles and A rows in L2. A bijection of the (x, y) grid.
INLINE int2 qmm_tile(void) {
  const int nx = (int)get_num_groups(0), ny = (int)get_num_groups(1);
  const int id = (int)get_group_id(1) * nx + (int)get_group_id(0);
  const int band = id / (QMM_SWZ * nx), rows = min(QMM_SWZ, ny - band * QMM_SWZ);
  const int in = id - band * QMM_SWZ * nx;
  return (int2)(in / rows, band * QMM_SWZ + in % rows);
}

// Stage rows blk * 8 .. blk * 8 + 7 of group g (K g * 32 .. g * 32 + 31) into chunk slot (gl, blk) of (xb, xsb), with
// their row sums. One block read per row (lane l gets K l and 16 + l), then lane l takes K slot kl = PF_KPERM(l) of
// each half from its neighbours. ROWP(j): base pointer of tile row j, read only when ROWOK(j) and gok (the group
// exists); other rows stage as zeros. Needs lane, kl.
#define PF_STAGE(xb, xsb, gl, blk, g, gok, RB, ROWP, ROWOK)                                                  \
  do {                                                                                                       \
    short8 sa0_ = (short8)(0), sa1_ = (short8)(0);                                                           \
    __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                                     \
      const int j_ = (blk) * 8 + r_;                                                                         \
      if ((gok) && ROWOK(j_)) {                                                                              \
        const ushort2 v_ = intel_sub_group_block_read_us2(ROWP(j_) + (long)(g) * 32);                        \
        sa0_[r_] = (short)intel_sub_group_shuffle(v_.s0, (uint)kl);                                          \
        sa1_[r_] = (short)intel_sub_group_shuffle(v_.s1, (uint)kl);                                          \
      }                                                                                                      \
    }                                                                                                        \
    intel_sub_group_block_write_us8((xb) + XL_IDX(gl, blk, 0, RB), as_ushort8(sa0_));                        \
    intel_sub_group_block_write_us8((xb) + XL_IDX(gl, blk, 1, RB), as_ushort8(sa1_));                        \
    const float8 sxs_ = dpas32_8(sa0_, sa1_, ONES_BF16, ONES_BF16);                                          \
    if (lane == 0) vstore8(sxs_, 0, (xsb) + (gl) * 64 + (blk) * 8);                                          \
  } while (0)

// q[k] += A block k of chunk slot gl times one unpacked weight group, for the blocks k < NB (a constant). The xs of
// a block are one uniform read of 8 floats.
#define PF_GROUP(q, xb, xsb, gl, wv, sv, bv, NB, RB)                                                         \
  do {                                                                                                       \
    int8 b0_, b1_;                                                                                           \
    q4_unpack((wv), &b0_, &b1_);                                                                             \
    const float sc_ = bf(sv);                                                                                \
    const float ba_ = fma(-128.0f, sc_, bf(bv));                                                             \
    __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) {                                  \
      const short8 a0_ = as_short8(intel_sub_group_block_read_us8((xb) + XL_IDX(gl, k_, 0, RB)));            \
      const short8 a1_ = as_short8(intel_sub_group_block_read_us8((xb) + XL_IDX(gl, k_, 1, RB)));            \
      q[k_] = fma(vload8(0, (xsb) + (gl) * 64 + k_ * 8), (float8)(ba_), q[k_]);                              \
      q[k_] = fma(dpas32_8(a0_, a1_, b0_, b1_), (float8)(sc_), q[k_]);                                       \
    }                                                                                                        \
  } while (0)

// Group gb + gl of a chunk: take the loaded weights, load group + 1 and prefetch group + 2, then PF_GROUP. Needs
// the PF_KLOOP weight registers wn_, sn_, bn_.
#define PF_STEP(q, W, S, B, tgb, ng, xb, xsb, gb, gl, NB, RB)                                                \
  do {                                                                                                       \
    const uint4 wv_ = wn_;                                                                                   \
    const ushort sv_ = sn_, bv_ = bn_;                                                                       \
    const int g_ = (gb) + (gl);                                                                              \
    if (g_ + 1 < (ng)) {                                                                                     \
      wn_ = q4_w((W), (tgb) + g_ + 1);                                                                       \
      sn_ = q4_s((S), (tgb) + g_ + 1);                                                                       \
      bn_ = q4_s((B), (tgb) + g_ + 1);                                                                       \
    }                                                                                                        \
    if (g_ + 2 < (ng)) q4_prefetch((W), (S), (B), (tgb) + g_ + 2);                                           \
    PF_GROUP(q, xb, xsb, gl, wv_, sv_, bv_, NB, RB);                                                         \
  } while (0)

// The K loop of a work-group of NSG sub-groups over ng groups, in chunks of PF_KC groups and NB row blocks. Every
// sub-group stages its share of the chunk's (group, block) slots and prefetches the rows of its next-chunk slots;
// after the barrier an active sub-group runs its weight tile (tile-group base tgb of W, S, B) over the chunk. Every
// chunk has PF_KC groups (a constant trip count keeps the sums in registers): a group past ng stages zero rows and
// zero row sums and runs the weights of group ng - 1, which adds exactly 0 to each sum. Weights: group g + 1 is
// loaded and group g + 2 prefetched to L1 while group g computes. Needs sg, lane, kl, xl, xsl.
#define PF_KLOOP(q, W, S, B, tgb, active, ng, NB, NSG, RB, ROWP, ROWOK)                                      \
  {                                                                                                          \
    uint4 wn_ = (uint4)(0);                                                                                  \
    ushort sn_ = 0, bn_ = 0;                                                                                 \
    if (active) {                                                                                            \
      wn_ = q4_w((W), (tgb));                                                                                \
      sn_ = q4_s((S), (tgb));                                                                                \
      bn_ = q4_s((B), (tgb));                                                                                \
      if ((ng) > 1) q4_prefetch((W), (S), (B), (tgb) + 1);                                                   \
    }                                                                                                        \
    const int nch_ = ((ng) + PF_KC - 1) / PF_KC;                                                             \
    for (int c_ = 0; c_ < nch_; c_++) {                                                                      \
      local ushort *xb_ = xl + (c_ & 1) * PF_CHUNK(RB);                                                      \
      local float *xsb_ = xsl + (c_ & 1) * PF_XS;                                                            \
      const int gb_ = c_ * PF_KC;                                                                            \
      for (int t_ = sg; t_ < PF_KC * (NB); t_ += (NSG)) {                                                    \
        const int tg_ = t_ / (NB), tb_ = t_ % (NB);                                                          \
        PF_STAGE(xb_, xsb_, tg_, tb_, gb_ + tg_, gb_ + tg_ < (ng), RB, ROWP, ROWOK);                         \
      }                                                                                                      \
      if (c_ + 1 < nch_) {                                                                                   \
        for (int t_ = sg; t_ < PF_KC * (NB); t_ += (NSG)) {                                                  \
          const int gn_ = gb_ + PF_KC + t_ / (NB), j_ = (t_ % (NB)) * 8 + lane;                              \
          if (lane < 8 && gn_ < (ng) && ROWOK(j_)) prefetch(ROWP(j_) + (long)gn_ * 32, 32);                  \
        }                                                                                                    \
      }                                                                                                      \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
      if (active) {                                                                                          \
        __attribute__((opencl_unroll_hint)) for (int gl_ = 0; gl_ < PF_KC; gl_++)                            \
          PF_STEP(q, W, S, B, tgb, ng, xb_, xsb_, gb_, gl_, NB, RB);                                         \
      }                                                                                                      \
    }                                                                                                        \
  }

// The K loop of a 64-row tile: 8, 4 or 2 row blocks, whichever covers nblk (a work-group constant).
#define PF_KLOOP_WIDE(q, W, S, B, tgb, active, ng, NSG, ROWP, ROWOK)                                         \
  if (nblk > 4) {                                                                                            \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 8, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  } else if (nblk > 2) {                                                                                     \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 4, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  } else {                                                                                                   \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 2, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  }

// The K loop of a 32-pair MoE tile: exactly nblk row blocks.
#define PF_KLOOP_MOE(q, W, S, B, tgb, ng, NSG, ROWP, ROWOK)                                                  \
  switch (nblk) {                                                                                            \
  case 4:                                                                                                    \
    PF_KLOOP(q, W, S, B, tgb, true, ng, 4, NSG, RB_MOE, ROWP, ROWOK)                                         \
    break;                                                                                                   \
  case 3:                                                                                                    \
    PF_KLOOP(q, W, S, B, tgb, true, ng, 3, NSG, RB_MOE, ROWP, ROWOK)                                         \
    break;                                                                                                   \
  case 2:                                                                                                    \
    PF_KLOOP(q, W, S, B, tgb, true, ng, 2, NSG, RB_MOE, ROWP, ROWOK)                                         \
    break;                                                                                                   \
  default:                                                                                                   \
    PF_KLOOP(q, W, S, B, tgb, true, ng, 1, NSG, RB_MOE, ROWP, ROWOK)                                         \
    break;                                                                                                   \
  }

// SLM of every kernel: two A chunk buffers and two xs buffers. The epilogues reuse the A buffers.
#define PF_SLM(RB)                                                                                           \
  local ushort xl[2 * PF_CHUNK(RB)] __attribute__((aligned(64)));                                            \
  local float xsl[2 * PF_XS] __attribute__((aligned(64)));

#define PF_IDS                                                                                               \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                        \
  const int kl = PF_KPERM(lane);

// Sums of a tile, zero before the K loop.
#define PF_SUMS(RB)                                                                                          \
  float8 q[RB];                                                                                              \
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < (RB); k++) q[k] = (float8)(0.0f);

// ---------------------------------------------------------------------------------------------------------------
// Generic Q4 linear for rows > 16 (any K multiple of 32, any N): grid (ceil(ceil(N / 16) / 8), ceil(R / 64)),
// WG = 128 (8 column tiles x 64 rows), tiles visited in the qmm_tile swizzle order.

#define FN_QMM_FAST_BODY(STORE)                                                                              \
  PF_SLM(RB_WIDE)                                                                                            \
  PF_IDS                                                                                                     \
  const int2 tile = qmm_tile();                                                                              \
  const int m0 = tile.y * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;                              \
  const int groups = K >> 5, nbt = (N + 15) >> 4;                                                            \
  const int nb = tile.x * QMM_T + sg;                                                                        \
  const bool active = nb < nbt;                                                                              \
  PF_SUMS(RB_WIDE)                                                                                           \
  PF_KLOOP_WIDE(q, W, S, B, nb * groups, active, groups, QMM_T, ROWP, ROWOK)                                 \
  const int col = nb * 16 + lane;                                                                            \
  if (active && col < N) {                                                                                   \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {                                  \
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {                                      \
        const int j = k * 8 + r;                                                                             \
        if (j < vrows) {                                                                                     \
          const long idx = (long)(m0 + j) * N + col;                                                         \
          const float val = q[k][r];                                                                         \
          STORE;                                                                                             \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

#define ROWP(j) (X + (long)(m0 + (j)) * K)
#define ROWOK(j) ((j) < vrows)
KERNEL(16 * QMM_T) void fn_qmm_bf16_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                         global const ushort *X, global ushort *Y, int K, int N, int R) {
  FN_QMM_FAST_BODY(Y[idx] = to_bf(val))
}

KERNEL(16 * QMM_T) void fn_qmm_f32_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                        global const ushort *X, global float *Y, int K, int N, int R) {
  FN_QMM_FAST_BODY(Y[idx] = val)
}
#undef ROWP
#undef ROWOK

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection down (K = FN_WIDE, N = FN_LOW or FN_LOW + 4) for rows > 16: grid (ceil(ceil(N / 16) / HCD_T),
// ceil(R / 64)), WG = 16 * HCD_T. Same ACT / INJ writes as fn_hc_down_wide.

KERNEL(16 * HCD_T) void fn_hc_down_wide_fast(global const ushort *X, global const uint *W, global const ushort *S,
                                             global const ushort *B, global ushort *ACT, global ushort *INJ,
                                             int R, int N, int has_inj) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nb = (int)get_group_id(0) * HCD_T + sg;
  const bool active = nb < ((N + 15) >> 4);
  PF_SUMS(RB_WIDE)
#define ROWP(j) (X + (long)(m0 + (j)) * FN_WIDE)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, nb * FN_WIDE_GROUPS, active, FN_WIDE_GROUPS, HCD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb * 16 + lane;
  if (active && col < N) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) hcd_store(q[k][r], m0 + j, col, ACT, INJ, has_inj);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection up-mix (K = FN_LOW, 4 streams x FN_D) for rows > 16: grid (FN_D_TILES / 2, ceil(R / 64)),
// WG = 128: sub-group (column tile ct, stream s) = ct * 4 + s. Streams 1..3 turn their sums into the stream terms
// rbf(bsig(rbf(acc)) * norm) (BF16 values) and hand them to stream 0 through SLM, which adds the 4 terms of each
// output in stream order 0..3, as fn_q4_fast.cl does.

KERNEL(64 * HCU_CT) void fn_hc_upmix_dpas_fast(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                               global const ushort *S, global const ushort *B, global ushort *MIXED,
                                               int R) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int s = sg & 3, ct = sg >> 2;
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nb0 = (int)get_group_id(0) * HCU_CT + ct;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (ACT + (long)(m0 + (j)) * FN_LOW)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, (s * FN_D_TILES + nb0) * FN_LOW_GROUPS, true, FN_LOW_GROUPS, 4 * HCU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  global const ushort *nrm = NORM + (long)m0 * FN_WIDE + s * FN_D + nb0 * 16 + lane;
  // Over both A buffers once every sub-group is done: [column tile][stream 1..3][block][row][lane] BF16 terms,
  // written one block at a time.
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s > 0) {
    local ushort *ex = xl + (ct * 3 + s - 1) * RB_WIDE * 128;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      ushort8 t = (ushort8)(0);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) t[r] = to_bf(hcu_term(q[k][r], nrm[(long)j * FN_WIDE]));
      }
      intel_sub_group_block_write_us8(ex + k * 128, t);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s == 0) {
    local const ushort *ex = xl + ct * 3 * RB_WIDE * 128;
    global ushort *out = MIXED + (long)m0 * FN_D + nb0 * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 t1 = intel_sub_group_block_read_us8(ex + (0 * RB_WIDE + k) * 128);
      const ushort8 t2 = intel_sub_group_block_read_us8(ex + (1 * RB_WIDE + k) * 128);
      const ushort8 t3 = intel_sub_group_block_read_us8(ex + (2 * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) {
          float total = 0.0f;
          total += hcu_term(q[k][r], nrm[(long)j * FN_WIDE]);
          total += bf(t1[r]);
          total += bf(t2[r]);
          total += bf(t3[r]);
          out[(long)j * FN_D] = to_bf(total * 0.25f);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed gate + up, expert-grouped, for rows > 16: grid (FN_MOE_TILES / 4, groups), WG = 128 (sub-groups 0-3 gate,
// 4-7 up of 4 column tiles). One EXP_GRP entry (expert le, m <= 32 pairs from p0) per work-group, as fn_moe_up_dpas.
// The up sub-groups hand rbf(up) to their gate sub-group through the A buffer the last chunk did not use.

KERNEL(32 * MU_CT) void fn_moe_up_dpas_fast(global const ushort *X, global const int *ACTIVE, global const int *EXP_GRP,
                                            global const int *N_ACT,
                                            global const uint *GW, global const ushort *GS, global const ushort *GB,
                                            global const uint *UW, global const ushort *US, global const ushort *UB,
                                            global ushort *MOE_ACT) {
  PF_SLM(RB_MOE)
  local int rows_s[32];
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  PF_IDS
  const int lid = get_local_id(0);
  if (lid < m) rows_s[lid] = (ACTIVE[p0 + lid] >> 14) & 0x3FFF;
  barrier(CLK_LOCAL_MEM_FENCE);
  const bool up = sg >= MU_CT;
  const int ct = sg & (MU_CT - 1), nb_col = (int)get_group_id(0) * MU_CT + ct, nblk = (m + 7) >> 3;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  PF_SUMS(RB_MOE)
#define ROWP(j) (X + (long)rows_s[(j)] * FN_D)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_MOE(q, W, S, B, (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, FN_D_GROUPS, 2 * MU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  local ushort *ex = xl + (((FN_D_GROUPS + PF_KC - 1) / PF_KC) & 1) * PF_CHUNK(RB_MOE);
  if (up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_MOE; k++)
      intel_sub_group_block_write_us8(ex + (ct * RB_MOE + k) * 128, to_bf8(q[k]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_MOE; k++) {
      const ushort8 u = intel_sub_group_block_read_us8(ex + (ct * RB_MOE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < m) MOE_ACT[(long)(p0 + j) * FN_MOE_W + nb_col * 16 + lane] = swiglu(q[k][r], bf(u[r]));
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed down, expert-grouped, for rows > 16 (K = FN_MOE_W, N = FN_D): grid (FN_D_TILES / 8, groups), WG = 128.
// f32 out per pair, as fn_moe_down_dpas.

KERNEL(16 * MD_T) void fn_moe_down_dpas_fast(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                                             global const uint *DW, global const ushort *DS, global const ushort *DB,
                                             global float *MOE_DOWN) {
  PF_SLM(RB_MOE)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  PF_IDS
  const int nb_col = (int)get_group_id(0) * MD_T + sg, nblk = (m + 7) >> 3;
  PF_SUMS(RB_MOE)
#define ROWP(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_MOE(q, DW, DS, DB, (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS, FN_MOE_GROUPS, MD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb_col * 16 + lane;
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_MOE; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < m) MOE_DOWN[(long)(p0 + j) * FN_D + col] = q[k][r];
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Shared expert gate + up (K = FN_D, N = sh_w) for rows > 16: grid (ceil(sh_w / 16 / 4), ceil(R / 64)), WG = 128
// (sub-groups 0-3 gate, 4-7 up of 4 column tiles). SH_ACT as fn_moe_sh_up_dpas. The up sub-groups hand rbf(up) to
// their gate sub-group through the A buffer the last chunk did not use.

KERNEL(32 * SH_CT) void fn_moe_sh_up_dpas_fast(global const ushort *X,
                                               global const uint *GW, global const ushort *GS, global const ushort *GB,
                                               global const uint *UW, global const ushort *US, global const ushort *UB,
                                               global ushort *SH_ACT, int sh_w, int R) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const bool up = sg >= SH_CT;
  const int ct = sg & (SH_CT - 1), nb = (int)get_group_id(0) * SH_CT + ct;
  const bool active = nb < (sh_w >> 4);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (X + (long)(m0 + (j)) * FN_D)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, nb * FN_D_GROUPS, active, FN_D_GROUPS, 2 * SH_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  local ushort *ex = xl + (((FN_D_GROUPS + PF_KC - 1) / PF_KC) & 1) * PF_CHUNK(RB_WIDE);
  if (up && active) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++)
      intel_sub_group_block_write_us8(ex + (ct * RB_WIDE + k) * 128, to_bf8(q[k]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up && active) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 u = intel_sub_group_block_read_us8(ex + (ct * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) SH_ACT[(long)(m0 + j) * sh_w + nb * 16 + lane] = swiglu(q[k][r], bf(u[r]));
      }
    }
  }
}
