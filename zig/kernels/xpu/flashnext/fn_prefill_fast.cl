// Qwen3.8 Flash Next / Qwen4-35B fast Q4-G32 prefill GEMM kernels for Intel Xe2 (XPU_FAST_PREFILL=1 BF16,
// XPU_FAST_PREFILL=2 W4A8), rows > 16. Its own image, built like fn_q4_fast.cl (no FP_CONTRACT OFF, -cl-mad-enable)
// but at 256 GRF. Every multiply-add is an explicit fma. The seven BF16 kernels replace the stock rows > 16 kernels
// of fn_dpas.cl and fn_moe_head.cl:
//   fn_qmm_bf16_fast, fn_qmm_f32_fast   <- fn_qmm_tile_dpas_bf16, fn_qmm_tile_dpas_f32
//   fn_hc_down_wide_fast                <- fn_hc_down_wide
//   fn_hc_upmix_dpas_fast               <- fn_hc_upmix_dpas
//   fn_moe_up_dpas_fast                 <- fn_moe_up_dpas      (EXP_GRP64 entries: one expert, m <= 64 pairs)
//   fn_moe_down_dpas_fast               <- fn_moe_down_dpas    (BF16 MOE_DOWN, FP32 under FN_MOE_ISHARD > 1)
//   fn_moe_sh_up_dpas_fast              <- fn_moe_sh_up_dpas
// The routed MoE of both modes runs on fn_moe_compact64 (64-pair tiles), one gather of the pair rows per layer
// (fn_moe_gather_bf16 or fn_moe_gather_q8) and fn_moe_combine_bf16 (fn_moe_combine_f32 under FN_MOE_ISHARD > 1).
// The W4A8 kernels follow the BF16 ones.
//
// Tile: a sub-group owns RB = 8 DPAS blocks of 8 rows x 16 columns (64 rows or pairs) of one packed weight tile, so
// one weight unpack feeds 8 blocks. The sums stay in registers (float8 q[RB]) over the whole K loop.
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
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_WIDE_GROUPS 256
#define FN_LOW_GROUPS 8
#define FN_MOE_W (512 / FN_MOE_ISHARD)
#define FN_MOE_TILES (FN_MOE_W / 16)
#define FN_MOE_GROUPS (FN_MOE_W / 32)
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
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
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#else
#error "Unsupported FN_SHAPE"
#endif

// XPU_MOE_ISHARD=2: each rank computes only half of K = FN_MOE_W, so a routed down partial is a HALF sum. Rounding
// it to BF16 before fn_moe_combine and the TP=2 AllReduce drifts every layer (WP-K12a: toolcall 10/10 -> 8/10).
// With I-sharding the routed down kernels write FP32 into the rank's f32 moe_down buffer and fn_moe_combine_f32
// adds the pairs in FP32, so the partials stay FP32 through the combine and the AllReduce.
#if FN_MOE_ISHARD > 1
#define FN_MOE_DOWN_T float
#define FN_MOE_DOWN_STORE(dst, v) ((dst) = (v))
#else
#define FN_MOE_DOWN_T ushort
#define FN_MOE_DOWN_STORE(dst, v) ((dst) = to_bf(v))
#endif

// Work-group shapes: column tiles (sub-groups) per work-group and DPAS row blocks per tile.
#define RB_WIDE 8                         // row-tiled kernels: 64-row tiles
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

// EXP_GRP64 entry of fn_moe_compact64 (uint): expert le << 23 | pairs m (1..64) << 16 | first pair p0.
#define G64_LE(g) ((int)((g) >> 23))
#define G64_M(g) ((int)(((g) >> 16) & 0x7Fu))
#define G64_P0(g) ((int)((g) & 0xFFFFu))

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
// 4-7 up of 4 column tiles). One EXP_GRP64 entry (expert le, m <= 64 pairs from p0, fn_moe_compact64) per
// work-group. The rows are the gathered pair rows XG[p0 .. p0 + m - 1] (fn_moe_gather_bf16), so the A rows stage like
// the row-tiled kernels. The up sub-groups hand rbf(up) to their gate sub-group through the A buffer the last chunk
// did not use.

KERNEL(32 * MU_CT) void fn_moe_up_dpas_fast(global const ushort *XG, global const int *EXP_GRP, global const int *N_ACT,
                                            global const uint *GW, global const ushort *GS, global const ushort *GB,
                                            global const uint *UW, global const ushort *US, global const ushort *UB,
                                            global ushort *MOE_ACT) {
  PF_SLM(RB_WIDE)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  PF_IDS
  const bool up = sg >= MU_CT;
  const int ct = sg & (MU_CT - 1), nb_col = (int)get_group_id(0) * MU_CT + ct, nblk = (m + 7) >> 3;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (XG + (long)(p0 + (j)) * FN_D)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_WIDE(q, W, S, B, (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, true, FN_D_GROUPS, 2 * MU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  local ushort *ex = xl + (((FN_D_GROUPS + PF_KC - 1) / PF_KC) & 1) * PF_CHUNK(RB_WIDE);
  if (up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++)
      intel_sub_group_block_write_us8(ex + (ct * RB_WIDE + k) * 128, to_bf8(q[k]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 u = intel_sub_group_block_read_us8(ex + (ct * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < m) MOE_ACT[(long)(p0 + j) * FN_MOE_W + nb_col * 16 + lane] = swiglu(q[k][r], bf(u[r]));
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed down, expert-grouped, for rows > 16 (K = FN_MOE_W, N = FN_D): grid (FN_D_TILES / 8, groups), WG = 128.
// One EXP_GRP64 entry per work-group, BF16 out per pair (fn_moe_combine_bf16 adds the pairs in f32), or FP32 out per
// pair under FN_MOE_ISHARD > 1 (fn_moe_combine_f32 adds the half-width partials in f32).

KERNEL(16 * MD_T) void fn_moe_down_dpas_fast(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                                             global const uint *DW, global const ushort *DS, global const ushort *DB,
                                             global FN_MOE_DOWN_T *MOE_DOWN) {
  PF_SLM(RB_WIDE)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  PF_IDS
  const int nb_col = (int)get_group_id(0) * MD_T + sg, nblk = (m + 7) >> 3;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_WIDE(q, DW, DS, DB, (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS, true, FN_MOE_GROUPS, MD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb_col * 16 + lane;
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < m) FN_MOE_DOWN_STORE(MOE_DOWN[(long)(p0 + j) * FN_D + col], q[k][r]);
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

// ===============================================================================================================
// MoE plumbing of both modes (XPU_FAST_PREFILL=1 and 2): 64-pair expert tiles, one gather of the pair rows, BF16
// routed down outputs and their f32 combine.

// Expert compaction for R = 17..2048 into 64-pair tiles. Grid: (1), WG = 256. Pairs count per expert with SLM
// atomics; one sub-group scan plus a scan of the 16 sub-group totals gives every expert its first pair and its first
// tile (experts in ascending order, FN_E_PER per thread); then each row takes its pair indices in ascending slot
// order. ACTIVE[pair] = r << 14 | slot << 10 | le, ROW_LIST[r][c] = pair of the c-th local slot of row r (-1 ends),
// EXP_GRP[t] = EXP_GRP64 entry of tile t, N_ACT = (tiles, pairs). The pair order inside an expert is the atomic
// order; every pair row is computed on its own, so the outputs do not depend on it.
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_moe_compact64(global const int *PICK, global int *ACTIVE, global int *EXP_GRP, global int *N_ACT,
                                  global int *ROW_LIST, int R, int first_e, int local_e) {
  local int e_cnt[FN_EXPERTS];
  local int e_cur[FN_EXPERTS];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (int e = tid; e < FN_EXPERTS; e += 256) e_cnt[e] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) atomic_inc(&e_cnt[le]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    c[i] = e < local_e ? e_cnt[e] : 0;
    cs += c[i];
    gs += (c[i] + 63) >> 6;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < 16; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    if (c[i] > 0) {
      e_cur[e] = p0;
      for (int t = 0; t * 64 < c[i]; t++) {
        const uint mt = (uint)min(64, c[i] - t * 64);
        EXP_GRP[g0 + t] = as_int(((uint)e << 23) | (mt << 16) | (uint)(p0 + t * 64));
      }
      g0 += (c[i] + 63) >> 6;
      p0 += c[i];
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    int rc = 0;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) {
        const int pair = atomic_inc(&e_cur[le]);
        ACTIVE[pair] = (r << 14) | (s << 10) | le;
        ROW_LIST[(long)r * FN_SLOTS + rc++] = pair;
      }
    }
    ROW_LIST[(long)r * FN_SLOTS + rc] = -1;
  }
}

// XG[p] = X[row of pair p] for the N_ACT[1] pairs: one contiguous BF16 row per pair, so the expert tiles stage their
// A rows without an index list. Grid: (pairs bound), WG = 64.
KERNEL(64) void fn_moe_gather_bf16(global const ushort *X, global const int *ACTIVE, global const int *N_ACT,
                                   global ushort *XG) {
  const int p = (int)get_group_id(0);
  if (p >= N_ACT[1]) return;
  const int row = (ACTIVE[p] >> 14) & 0x3FFF;
  global const uint4 *src = (global const uint4 *)(X + (long)row * FN_D);
  global uint4 *dst = (global uint4 *)(XG + (long)p * FN_D);
  for (int i = (int)get_local_id(0); i < FN_D / 8; i += 64) dst[i] = src[i];
}

// MoE combine in exact ascending slot order from BF16 routed outputs (4 columns a thread): the fma chain of
// fn_moe_combine_fast with each pair's value bf(MOE_DOWN). Grid: (FN_D / 256, R), WG = 64.
KERNEL(64) void fn_moe_combine_bf16(global const ushort *MOE_DOWN, global const float *SH_OUT,
                                    global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                    global float *OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  ushort4 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    md[c] = vload4(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  }
  float4 total = (float4)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const float4 v = (float4)(bf(md[c].s0), bf(md[c].s1), bf(md[c].s2), bf(md[c].s3));
    if (live[c]) total = fma(v, (float4)(w[c]), total);
  }
  if (has_sh) {
    const float4 sh = vload4(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float4)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore4(total, 0, OUT + (long)r * FN_D + col);
}

// MoE combine in exact ascending slot order from FP32 routed partials (FN_MOE_ISHARD > 1): the same fma chain and the
// same ACTIVE / ROW_LIST / WTS / SH_OUT indexing as fn_moe_combine_bf16, reading the rank's f32 moe_down half-width
// partials with no BF16 round. Grid: (FN_D / 256, R), WG = 64.
KERNEL(64) void fn_moe_combine_f32(global const float *MOE_DOWN, global const float *SH_OUT,
                                   global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                   global float *OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float4 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    md[c] = vload4(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  }
  float4 total = (float4)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    if (live[c]) total = fma(md[c], (float4)(w[c]), total);
  }
  if (has_sh) {
    const float4 sh = vload4(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float4)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore4(total, 0, OUT + (long)r * FN_D + col);
}

// ===============================================================================================================
// XPU_FAST_PREFILL=2: per-group-32 W4A8 GEMMs on the int8 DPAS (intel_sub_group_i8_i8_matrix_mad_k32), straight on
// the MLX Q4-G32 tiles (no weight repack).
//
// For a 32-K group with weights w_k = s u_k + b (u_k in 0..15) and activations x_k, the activation is quantized per
// row and group: sx = max|x| / 127, q_k = rte(x_k / sx) in -127..127, xsum = sum x_k (f32, k ascending). Then
//   sum_k x_k w_k  ~  sx s sum_k q_k (u_k - 8)  +  b xsum  +  s (8 xsum)
// where only the int8 rounding of x is approximate. The weights enter centered (u - 8 in -8..7), so the rounding
// error of q meets zero-mean weights; the two group-constant terms run as BF16 DPAS on split xsum (hi + lo) against
// the BF16 bias and scale tiles, once per 16 groups.
//
// Activation layout (fn_act_q8_g32 writes it, every W4A8 GEMM reads it), for a scratch of MS rows (a multiple of 64,
// at least the rows any tile reads) and K columns, G = K / 32 groups, GT = ceil(G / 16) group tiles:
//   XQ [MS][K]  int8: each group of 8 bytes in the order K 0, 2, 4, 6, 1, 3, 5, 7 (q8_pack), so that the B operand
//               of a group is the nibbles of the packed words with one mask (and the shift of the odd nibbles):
//               dword 2j = nibbles 0, 2, 4, 6 of word j, dword 2j + 1 = nibbles 1, 3, 5, 7.
//   XS [G][MS]  f32 sx: the 8 rows of a DPAS block are one uniform 32-byte load.
//   XB [GT][4][MS][16] bf16: per 16-group tile, bf16(xsum), the rest bf16(xsum - hi), and the same two of 8 xsum,
//               row by row (element [row][l] = group 16 gt + l): 8 rows from any row are one DPAS A tile (MoE tiles
//               start at any pair).
// A tile reads its rows of XQ with 2D block reads (no SLM, no barrier), up to 32 rows by 16 two-byte columns (one
// group); rows of a tile past the valid ones read other rows of the scratch (or zeros past MS) and are never stored.

// Element (row, 16 gt) of part 0 of XB; part t is t MS 16 further.
#define Q8_XB(row, gt, MS) (((long)(gt) * 4 * (MS) + (row)) * 16)
// K of activation byte slot s of a group (s = 8 j + 4 h + b holds K 8 j + 2 b + h).
#define Q8_SLOT_K(s) ((((s) >> 3) << 3) + (((s) & 3) << 1) + (((s) >> 2) & 1))

// Bytes of two quantized values, in group slot order: K 8 j + 0, 2, 4, 6 (h = 0) or 1, 3, 5, 7 (h = 1).
INLINE uint q8_word(const int *q, int j, int h) {
  return (uint)(q[8 * j + h] & 0xFF) | ((uint)(q[8 * j + h + 2] & 0xFF) << 8) |
         ((uint)(q[8 * j + h + 4] & 0xFF) << 16) | ((uint)(q[8 * j + h + 6] & 0xFF) << 24);
}

INLINE int q8_round(float x, float inv) { return clamp(convert_int_rte(x * inv), -127, 127); }

// fn_act_q8_g32: X [M][K] BF16 -> XQ, XS, XB of a scratch of ms rows. Grid: (GT, ceil(M / 8)), WG = 16: lane l
// quantizes group 16 gx + l of rows 8 gy .. 8 gy + 7 and the sub-group writes their XB tiles (zeros for missing rows
// and groups).
KERNEL(16) void fn_act_q8_g32(global const ushort *X, global uchar *XQ, global float *XS, global ushort *XB, int M, int K,
                              int ms) {
  const int lane = get_sub_group_local_id(), gt = (int)get_group_id(0), rb = (int)get_group_id(1);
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

// GQ, GS, GB (scratch of ms_out rows) row p = XQ, XS, XB row of pair p's token, for the N_ACT[1] pairs, K = FN_D.
// Grid: (pairs bound), WG = 128: thread g < FN_D_GROUPS copies group g.
KERNEL(128) void fn_moe_gather_q8(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms_in,
                                  global const int *ACTIVE, global const int *N_ACT, global uchar *GQ,
                                  global float *GS, global ushort *GB, int ms_out) {
  const int p = (int)get_group_id(0), g = (int)get_local_id(0);
  if (p >= N_ACT[1] || g >= FN_D_GROUPS) return;
  const int row = (ACTIVE[p] >> 14) & 0x3FFF;
  vstore8(vload8(0, (global const uint *)(XQ + (long)row * FN_D + g * 32)), 0, (global uint *)(GQ + (long)p * FN_D + g * 32));
  GS[(long)g * ms_out + p] = XS[(long)g * ms_in + row];
  global const ushort *src = XB + Q8_XB(row, g >> 4, ms_in) + (g & 15);
  global ushort *dst = GB + Q8_XB(p, g >> 4, ms_out) + (g & 15);
  __attribute__((opencl_unroll_hint)) for (int t = 0; t < 4; t++) dst[(long)t * ms_out * 16] = src[(long)t * ms_in * 16];
}

// The int8 B operand of one group of a 16-column tile: centered nibbles u - 8 (((u + 0x78) ^ 0x80) per byte, no
// carry) in the activation byte order, dword 2 j = nibbles 0, 2, 4, 6 of word j, dword 2 j + 1 = nibbles 1, 3, 5, 7.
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

// The BF16 B operand of 16 groups of a tile's per-group values (scale or bias, 16 per group): dword i = groups
// g0 + 2 i, g0 + 2 i + 1 of the lane's column; groups at or past ng are 0 (uniform block reads, no read past ng).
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

// The A rows of a group: 32 rows x 16 two-byte columns of XQ (K bytes a row, MS rows) from row y, column 16 g.
INLINE void q8_rows(global const uchar *XQ, int K, int MS, int g, int y, private ushort *ab) {
  intel_sub_group_2d_block_read_16b_32r16x1c((global void *)XQ, K, MS, K, (int2)(g * 16, y), ab);
}

// The K loop of a W4A8 tile: NB DPAS row blocks of 8 rows from row m0 of the scratch, CT column tiles; column tile c
// reads packed words WP(c), scales SP(c) from tile group TGB(c). Per group: the int8 DPAS of each (block, column
// tile) from 0, then acc = fma(d, sx s, acc). The weights of group g + 1 load while group g computes; group g + 2 is
// prefetched. W8_BIAS runs first (while acc is still small) and adds the group-constant terms. Needs lane.
#define W8_KLOOP(acc, NB, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                            \
  {                                                                                                          \
    uint4 wn_[CT];                                                                                           \
    ushort sn_[CT];                                                                                          \
    __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                  \
      wn_[c_] = q4_w(WP(c_), TGB(c_));                                                                       \
      sn_[c_] = q4_s(SP(c_), TGB(c_));                                                                       \
    }                                                                                                        \
    __attribute__((opencl_unroll_hint(1))) for (int g_ = 0; g_ < (ng); g_++) {                               \
      int8 bq_[CT];                                                                                          \
      float ws_[CT];                                                                                         \
      __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                                \
        bq_[c_] = q4_i8(wn_[c_]);                                                                            \
        ws_[c_] = bf(sn_[c_]);                                                                               \
      }                                                                                                      \
      if (g_ + 1 < (ng)) {                                                                                   \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                              \
          wn_[c_] = q4_w(WP(c_), TGB(c_) + g_ + 1);                                                          \
          sn_[c_] = q4_s(SP(c_), TGB(c_) + g_ + 1);                                                          \
        }                                                                                                    \
      }                                                                                                      \
      if (g_ + 2 < (ng)) {                                                                                   \
        __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                              \
          intel_sub_group_block_prefetch_ui4(WP(c_) + (long)(TGB(c_) + g_ + 2) * 64);                        \
          intel_sub_group_block_prefetch_us(SP(c_) + (long)(TGB(c_) + g_ + 2) * 16);                         \
        }                                                                                                    \
      }                                                                                                      \
      __attribute__((opencl_unroll_hint)) for (int h_ = 0; h_ < ((NB) + 3) / 4; h_++) {                      \
        ushort ab_[32];                                                                                      \
        q8_rows((XQ), (K), (MS), g_, (m0) + 32 * h_, ab_);                                                   \
        __attribute__((opencl_unroll_hint)) for (int u_ = 0; u_ < 4; u_++) {                                 \
          const int k_ = 4 * h_ + u_;                                                                        \
          if (k_ < (NB)) {                                                                                   \
            const short8 a_ = as_short8(vload8(0, ab_ + 8 * u_));                                            \
            const float8 sx_ = vload8(0, (XS) + (long)g_ * (MS) + (m0) + 8 * k_);                            \
            __attribute__((opencl_unroll_hint)) for (int c_ = 0; c_ < (CT); c_++) {                          \
              const int8 d_ = intel_sub_group_i8_i8_matrix_mad_k32(a_, bq_[c_], (int8)(0));                  \
              acc[c_][k_] = fma(convert_float8(d_), sx_ * ws_[c_], acc[c_][k_]);                             \
            }                                                                                                \
          }                                                                                                  \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

// acc += bf16 DPAS of the split xsum tiles of XB (rows m0 .. m0 + 8 NB - 1) against the bias BP(c) and the scale
// SP(c) tiles, 16 groups at a time: b xsum + s (8 xsum). Lanes of groups past ng are 0 on both sides. The DPAS
// chain starts from 0 and adds to acc (acc as a DPAS operand pins the whole array to DPAS register blocks); the
// 4 A tiles of a row block load once for all column tiles.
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
#define W8_TILE(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0)                                         \
  if (nblk > 4) {                                                                                            \
    W8_BIAS(acc, 8, CT, ng, SP, BP, TGB, XB, MS, m0)                                                         \
    W8_KLOOP(acc, 8, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                                 \
  } else if (nblk > 2) {                                                                                     \
    W8_BIAS(acc, 4, CT, ng, SP, BP, TGB, XB, MS, m0)                                                         \
    W8_KLOOP(acc, 4, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                                 \
  } else {                                                                                                   \
    W8_BIAS(acc, 2, CT, ng, SP, BP, TGB, XB, MS, m0)                                                         \
    W8_KLOOP(acc, 2, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                                 \
  }

// Like W8_TILE for tiles of at most 32 rows: 4 or 2 row blocks.
#define W8_TILE32(acc, CT, ng, WP, SP, BP, TGB, XQ, XS, XB, K, MS, m0)                                       \
  if (nblk > 2) {                                                                                            \
    W8_BIAS(acc, 4, CT, ng, SP, BP, TGB, XB, MS, m0)                                                         \
    W8_KLOOP(acc, 4, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                                 \
  } else {                                                                                                   \
    W8_BIAS(acc, 2, CT, ng, SP, BP, TGB, XB, MS, m0)                                                         \
    W8_KLOOP(acc, 2, CT, ng, WP, SP, TGB, XQ, XS, K, MS, m0)                                                 \
  }

#define W8_ACC(CT, NB)                                                                                       \
  float8 acc[CT][NB];                                                                                        \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < (CT); c++)                                         \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < (NB); k++) acc[c][k] = (float8)(0.0f);

// ---------------------------------------------------------------------------------------------------------------
// Generic Q4 linear for rows > 16 on the quantized X (any K multiple of 32 with K >= 64, any N). A sub-group owns
// 64 rows x 32 columns (2 column tiles); WG_M x 4 sub-groups per work-group: 128 x 128 (WG_M = 2, rows > 64) or
// 64 x 128 (WG_M = 1). Grid: (ceil(N / 128), ceil(R / (64 WG_M))) in the qmm_tile swizzle order.

#define FN_QMM_W8_BODY(WG_M, STORE)                                                                          \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                        \
  const int2 tile = qmm_tile();                                                                              \
  const int m0 = (tile.y * (WG_M) + sg % (WG_M)) * 64, vrows = min(64, R - m0);                              \
  if (vrows <= 0) return;                                                                                    \
  const int nblk = (vrows + 7) >> 3, groups = K >> 5, nbt = (N + 15) >> 4;                                   \
  const int nb0 = (tile.x * 4 + sg / (WG_M)) * 2;                                                            \
  if (nb0 >= nbt) return;                                                                                    \
  W8_ACC(2, 8)                                                                                               \
  W8_TILE(acc, 2, groups, WPQ, SPQ, BPQ, TGBQ, XQ, XS, XB, K, ms, m0)                                        \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {                                          \
    const int col = (nb0 + c) * 16 + lane;                                                                   \
    if (nb0 + c < nbt && col < N) {                                                                          \
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {                                      \
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {                                    \
          const int j = k * 8 + r;                                                                           \
          if (j < vrows) {                                                                                   \
            const long idx = (long)(m0 + j) * N + col;                                                       \
            const float val = acc[c][k][r];                                                                  \
            STORE;                                                                                           \
          }                                                                                                  \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

#define WPQ(c) W
#define SPQ(c) S
#define BPQ(c) B
#define TGBQ(c) (min(nb0 + (c), nbt - 1) * groups)
#define FN_QMM_W8_ARGS                                                                                       \
  global const uint *W, global const ushort *S, global const ushort *B, global const uchar *XQ,              \
      global const float *XS, global const ushort *XB, int ms, int K, int N, int R
KERNEL(128) void fn_qmm_bf16_w4a8(FN_QMM_W8_ARGS, global ushort *Y) { FN_QMM_W8_BODY(2, Y[idx] = to_bf(val)) }
KERNEL(128) void fn_qmm_f32_w4a8(FN_QMM_W8_ARGS, global float *Y) { FN_QMM_W8_BODY(2, Y[idx] = val) }
KERNEL(64) void fn_qmm_bf16_w4a8_64(FN_QMM_W8_ARGS, global ushort *Y) { FN_QMM_W8_BODY(1, Y[idx] = to_bf(val)) }
KERNEL(64) void fn_qmm_f32_w4a8_64(FN_QMM_W8_ARGS, global float *Y) { FN_QMM_W8_BODY(1, Y[idx] = val) }
#undef WPQ
#undef SPQ
#undef BPQ
#undef TGBQ

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection down (K = FN_WIDE, N = FN_LOW or FN_LOW + 4) on the quantized norm: a sub-group owns 64 rows x 16
// columns. Grid: (ceil(ceil(N / 16) / HCD_T), ceil(R / 64)), WG = 16 * HCD_T. ACT / INJ as fn_hc_down_wide_fast.

#define WPH(c) W
#define SPH(c) S
#define BPH(c) B
#define TGBH(c) (nb * FN_WIDE_GROUPS)
KERNEL(16 * HCD_T) void fn_hc_down_w4a8(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                        global const uint *W, global const ushort *S, global const ushort *B,
                                        global ushort *ACT, global ushort *INJ, int R, int N, int has_inj) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nb = (int)get_group_id(0) * HCD_T + sg;
  if (nb >= ((N + 15) >> 4)) return;
  W8_ACC(1, 8)
  W8_TILE(acc, 1, FN_WIDE_GROUPS, WPH, SPH, BPH, TGBH, XQ, XS, XB, FN_WIDE, ms, m0)
  const int col = nb * 16 + lane;
  if (col < N) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) hcd_store(acc[0][k][r], m0 + j, col, ACT, INJ, has_inj);
      }
    }
  }
}
#undef WPH
#undef SPH
#undef BPH
#undef TGBH

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection up-mix (K = FN_LOW, 4 streams x FN_D) on the quantized ACT: a sub-group owns 32 rows x 16 columns
// of all 4 streams (column tile c of the tile = stream c), so it adds the stream terms in registers in stream order
// 0..3, as fn_hc_upmix_dpas_fast. 2 x 4 sub-groups: 64 rows x 64 columns. Grid: (FN_D / 64, ceil(R / 64)), WG = 128.

#define WPU(c) W
#define SPU(c) S
#define BPU(c) B
#define TGBU(c) (((c) * FN_D_TILES + nb) * FN_LOW_GROUPS)
KERNEL(128) void fn_hc_upmix_w4a8(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                  global const ushort *NORM, global const uint *W, global const ushort *S,
                                  global const ushort *B, global ushort *MIXED, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 64 + (sg & 1) * 32, vrows = min(32, R - m0);
  if (vrows <= 0) return;
  const int nblk = (vrows + 7) >> 3, nb = (int)get_group_id(0) * 4 + (sg >> 1);
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_LOW_GROUPS, WPU, SPU, BPU, TGBU, XQ, XS, XB, FN_LOW, ms, m0)
  global const ushort *nrm = NORM + (long)m0 * FN_WIDE + nb * 16 + lane;
  global ushort *out = MIXED + (long)m0 * FN_D + nb * 16 + lane;
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        float total = 0.0f;
        __attribute__((opencl_unroll_hint)) for (int s = 0; s < 4; s++)
          total += hcu_term(acc[s][k][r], nrm[(long)j * FN_WIDE + s * FN_D]);
        out[(long)j * FN_D] = to_bf(total * 0.25f);
      }
    }
  }
}
#undef WPU
#undef SPU
#undef BPU
#undef TGBU

// ---------------------------------------------------------------------------------------------------------------
// Gate + up + SwiGLU tiles: a sub-group owns 32 rows x one 32-column group of gate and up (column tiles 0, 1 gate,
// 2, 3 up), so a row's 32 SwiGLU values of the group sit in two registers of the sub-group.

// Gate/up column tile c of the sub-group's column group cg: gate tiles 2 cg, 2 cg + 1, then the same of up.
#define GU_W(c) ((c) < 2 ? GW : UW)
#define GU_S(c) ((c) < 2 ? GS : US)
#define GU_B(c) ((c) < 2 ? GB : UB)

// The quantized SwiGLU output of a 32-row tile: row j of the group (values a0 at column lane, a1 at 16 + lane) to
// AQ / AS / AB (scratch of ms rows, Ka columns) at scratch row prow, group cg. The bytes of slots
// 2 l and 2 l + 1 come from the lanes that hold their K (Q8_SLOT_K) and go out as one block write.
INLINE void q8_store_row(float a0, float a1, int prow, int cg, global uchar *AQ, global float *AS, global ushort *AB,
                         int ms, int Ka, int ka, int kb) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(a0), fabs(a1)));
  const float xsum = sub_group_reduce_add(a0 + a1);
  const float sx = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint pk = (uint)(q8_round(a0, inv) & 0xFF) | ((uint)(q8_round(a1, inv) & 0xFF) << 8);
  const uint va = (intel_sub_group_shuffle(pk, (uint)(ka & 15)) >> (8 * (ka >> 4))) & 0xFFu;
  const uint vb = (intel_sub_group_shuffle(pk, (uint)(kb & 15)) >> (8 * (kb >> 4))) & 0xFFu;
  intel_sub_group_block_write_us((global ushort *)(AQ + (long)prow * Ka + cg * 32), (ushort)(va | (vb << 8)));
  const float x8 = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort v = lane == 0 ? hi : (lane == 1 ? to_bf(xsum - bf(hi)) : (lane == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (lane < 4) AB[Q8_XB(prow, cg >> 4, ms) + (long)lane * ms * 16 + (cg & 15)] = v;
  if (lane == 4) AS[(long)cg * ms + prow] = sx;
}

// Routed gate + up on the gathered quantized pair rows (PQ / PS / PB, ms rows, K = FN_D), one EXP_GRP64 entry per
// work-group: 2 x 4 sub-groups own 64 pairs x 128 columns. SwiGLU and its quantization for fn_moe_down_w4a8 in
// registers: AQ / AS / AB (ms rows, K = FN_MOE_W). Grid: (FN_MOE_W / 128, groups), WG = 128.
#define TGBM(c) ((le * FN_MOE_TILES + 2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(128) void fn_moe_up_w4a8(global const uchar *PQ, global const float *PS, global const ushort *PB, int ms,
                                global const int *EXP_GRP, global const int *N_ACT,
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
  const int nblk = (vrows + 7) >> 3, cg = (int)get_group_id(0) * 4 + (sg >> 1);
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU_W, GU_S, GU_B, TGBM, PQ, PS, PB, FN_D, ms, p0 + j0)
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        q8_store_row(a0, a1, p0 + j0 + j, cg, AQ, AS, AB, ms, FN_MOE_W, ka, kb);
      }
    }
  }
}
#undef TGBM

// Routed down (K = FN_MOE_W, N = FN_D) on the quantized SwiGLU rows, one EXP_GRP64 entry per work-group: a sub-group
// owns 64 pairs x 32 columns, 8 sub-groups 256 columns. BF16 out per pair, or FP32 under FN_MOE_ISHARD > 1.
// Grid: (FN_D / 256, groups), WG = 128.
#define WPD(c) DW
#define SPD(c) DS
#define BPD(c) DB
#define TGBD(c) ((le * FN_D_TILES + nb0 + (c)) * FN_MOE_GROUPS)
KERNEL(128) void fn_moe_down_w4a8(global const uchar *AQ, global const float *AS, global const ushort *AB, int ms,
                                  global const int *EXP_GRP, global const int *N_ACT,
                                  global const uint *DW, global const ushort *DS, global const ushort *DB,
                                  global FN_MOE_DOWN_T *MOE_DOWN) {
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int nblk = (m + 7) >> 3, nb0 = ((int)get_group_id(0) * 8 + sg) * 2;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, FN_MOE_GROUPS, WPD, SPD, BPD, TGBD, AQ, AS, AB, FN_MOE_W, ms, p0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < m) FN_MOE_DOWN_STORE(MOE_DOWN[(long)(p0 + j) * FN_D + col], acc[c][k][r]);
      }
    }
  }
}
#undef WPD
#undef SPD
#undef BPD
#undef TGBD

// Shared expert gate + up (K = FN_D, N = sh_w) on the quantized X rows: 2 x 4 sub-groups own 64 rows x 128 columns
// (a 32-column group of gate and up each). SH_ACT as fn_moe_sh_up_dpas_fast. Grid: (ceil(sh_w / 128),
// ceil(R / 64)), WG = 128.
#define TGBS(c) ((2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(128) void fn_moe_sh_up_w4a8(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                   global const uint *GW, global const ushort *GS, global const ushort *GB,
                                   global const uint *UW, global const ushort *US, global const ushort *UB,
                                   global ushort *SH_ACT, int sh_w, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 64 + (sg & 1) * 32, vrows = min(32, R - m0);
  const int cg = (int)get_group_id(0) * 4 + (sg >> 1);
  if (vrows <= 0 || cg >= (sh_w >> 5)) return;
  const int nblk = (vrows + 7) >> 3;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU_W, GU_S, GU_B, TGBS, XQ, XS, XB, FN_D, ms, m0)
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        global ushort *o = SH_ACT + (long)(m0 + j) * sh_w + cg * 32 + lane;
        o[0] = swiglu(acc[0][k][r], acc[2][k][r]);
        o[16] = swiglu(acc[1][k][r], acc[3][k][r]);
      }
    }
  }
}
#undef TGBS
#undef GU_W
#undef GU_S
#undef GU_B

// ===============================================================================================================
// XPU_PREFILL_V2=1 (with XPU_FAST_PREFILL=2): wider W4A8 tiles and quantizing epilogues. Every kernel below runs the
// per-element math of its v1 kernel above (W8_BIAS, then W8_KLOOP in ascending groups), so each output has the same
// bits. Only the tile shape, the work-group shape and the order of the work-groups change.
//
// The fused epilogues write the int8 activation of the next GEMM like fn_act_q8_g32: q8_store_row_exact adds the
// 32 values of a group in ascending K order (one uniform chain), so XQ, XS and XB equal fn_act_q8_g32 of the BF16
// output.

// q8_store_row with the xsum of fn_act_q8_g32: a0 at group column lane, a1 at 16 + lane, both BF16 values.
INLINE void q8_store_row_exact(float a0, float a1, int prow, int cg, global uchar *AQ, global float *AS,
                               global ushort *AB, int ms, int Ka, int ka, int kb) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(a0), fabs(a1)));
  float xsum = 0.0f;
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++) xsum += sub_group_broadcast(a0, k);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 16; k++) xsum += sub_group_broadcast(a1, k);
  const float sx = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint pk = (uint)(q8_round(a0, inv) & 0xFF) | ((uint)(q8_round(a1, inv) & 0xFF) << 8);
  const uint va = (intel_sub_group_shuffle(pk, (uint)(ka & 15)) >> (8 * (ka >> 4))) & 0xFFu;
  const uint vb = (intel_sub_group_shuffle(pk, (uint)(kb & 15)) >> (8 * (kb >> 4))) & 0xFFu;
  intel_sub_group_block_write_us((global ushort *)(AQ + (long)prow * Ka + cg * 32), (ushort)(va | (vb << 8)));
  const float x8 = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort v = lane == 0 ? hi : (lane == 1 ? to_bf(xsum - bf(hi)) : (lane == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (lane < 4) AB[Q8_XB(prow, cg >> 4, ms) + (long)lane * ms * 16 + (cg & 15)] = v;
  if (lane == 4) AS[(long)cg * ms + prow] = sx;
}

// ---------------------------------------------------------------------------------------------------------------
// Generic Q4 linear, 256 x 256 work-group tiles: 4 M x 8 N sub-groups, each 64 rows x 32 columns (2 column tiles) as
// in fn_qmm_*_w4a8, so 4 sub-groups share every weight tile in L1. No SLM, no barrier. Grid: (ceil(N / 256),
// ceil(R / 256)) in the QMM2_PANEL swizzle: panels of 8 column work-groups walk the row tiles, so the weights of 8
// column work-groups and the XQ rows of a row tile stay in L2. The host runs it for R >= 256 and N >= 256.
#define QMM2_PANEL 8
INLINE int2 qmm2_tile(void) {
  const int gx = (int)get_num_groups(0), gy = (int)get_num_groups(1);
  const int lin = (int)get_group_id(1) * gx + (int)get_group_id(0);
  const int per = QMM2_PANEL * gy;
  const int panel = lin / per, rem = lin - panel * per;
  const int first = panel * QMM2_PANEL, pw = min(QMM2_PANEL, gx - first);
  const int y = rem / pw;
  return (int2)(first + (rem - y * pw), y);
}

#define FN_QMM_W8_V2_BODY(STORE)                                                                             \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                        \
  const int2 tile = qmm2_tile();                                                                             \
  const int m0 = tile.y * 256 + (sg >> 3) * 64, vrows = min(64, R - m0);                                     \
  if (vrows <= 0) return;                                                                                    \
  const int nblk = (vrows + 7) >> 3, groups = K >> 5, nbt = (N + 15) >> 4;                                   \
  const int nb0 = (tile.x * 8 + (sg & 7)) * 2;                                                               \
  if (nb0 >= nbt) return;                                                                                    \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {                                          \
    intel_sub_group_block_prefetch_ui4(W + (long)TGBQ(c) * 64);                                              \
    intel_sub_group_block_prefetch_us(S + (long)TGBQ(c) * 16);                                               \
    if (groups > 1) {                                                                                        \
      intel_sub_group_block_prefetch_ui4(W + (long)(TGBQ(c) + 1) * 64);                                      \
      intel_sub_group_block_prefetch_us(S + (long)(TGBQ(c) + 1) * 16);                                       \
    }                                                                                                        \
  }                                                                                                          \
  W8_ACC(2, 8)                                                                                               \
  W8_TILE(acc, 2, groups, WPQ, SPQ, BPQ, TGBQ, XQ, XS, XB, K, ms, m0)                                        \
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {                                          \
    const int col = (nb0 + c) * 16 + lane;                                                                   \
    if (nb0 + c < nbt && col < N) {                                                                          \
      __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {                                      \
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {                                    \
          const int j = k * 8 + r;                                                                           \
          if (j < vrows) {                                                                                   \
            const long idx = (long)(m0 + j) * N + col;                                                       \
            const float val = acc[c][k][r];                                                                  \
            STORE;                                                                                           \
          }                                                                                                  \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

#define WPQ(c) W
#define SPQ(c) S
#define BPQ(c) B
#define TGBQ(c) (min(nb0 + (c), nbt - 1) * groups)
KERNEL(512) void fn_qmm_bf16_w4a8_v2(FN_QMM_W8_ARGS, global ushort *Y) { FN_QMM_W8_V2_BODY(Y[idx] = to_bf(val)) }
KERNEL(512) void fn_qmm_f32_w4a8_v2(FN_QMM_W8_ARGS, global float *Y) { FN_QMM_W8_V2_BODY(Y[idx] = val) }
#undef WPQ
#undef SPQ
#undef BPQ
#undef TGBQ

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection down with the quantized ACT: a sub-group owns 64 rows x 2 column tiles (32 columns, one group of
// ACT), HCD2_T sub-groups cover N = FN_LOW + 4: the last one owns the INJ tile. ACT / INJ as fn_hc_down_w4a8, and
// the ACT rows quantized like fn_act_q8_g32 to AQ / AS / AB (ms rows, K = FN_LOW). Grid: (1, ceil(R / 64)).
#define HCD2_T (FN_LOW / 32 + 1)
#define WPH(c) W
#define SPH(c) S
#define BPH(c) B
#define TGBH(c) (min(nb0 + (c), nbt - 1) * FN_WIDE_GROUPS)
KERNEL(16 * HCD2_T) void fn_hc_down_w4a8_v2(global const uchar *XQ, global const float *XS, global const ushort *XB,
                                            int ms, global const uint *W, global const ushort *S,
                                            global const ushort *B, global ushort *ACT, global ushort *INJ, int R,
                                            int N, int has_inj, global uchar *AQ, global float *AS, global ushort *AB,
                                            int ms_a) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nbt = (N + 15) >> 4, nb0 = 2 * sg;
  if (nb0 >= nbt) return;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, FN_WIDE_GROUPS, WPH, SPH, BPH, TGBH, XQ, XS, XB, FN_WIDE, ms, m0)
  if (nb0 * 16 < FN_LOW) {
    const int cg = sg, ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) {
          const ushort h0 = to_bf(bsilu(rbf(rbf(acc[0][k][r]) * 0.25f)));
          const ushort h1 = to_bf(bsilu(rbf(rbf(acc[1][k][r]) * 0.25f)));
          global ushort *o = ACT + (long)(m0 + j) * FN_LOW + cg * 32 + lane;
          o[0] = h0;
          o[16] = h1;
          q8_store_row_exact(bf(h0), bf(h1), m0 + j, cg, AQ, AS, AB, ms_a, FN_LOW, ka, kb);
        }
      }
    }
  } else if (has_inj && lane < 4) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) hcd_store(acc[0][k][r], m0 + j, FN_LOW + lane, ACT, INJ, has_inj);
      }
    }
  }
}
#undef WPH
#undef SPH
#undef BPH
#undef TGBH

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection up-mix with the quantized MIXED: the tiles of fn_hc_upmix_w4a8 (32 rows x 16 columns of all 4
// streams a sub-group), then the two sub-groups of a 32-column group swap their BF16 rows through SLM and each
// quantizes 16 of the 32 rows like fn_act_q8_g32 (MQ / MS / MB, ms_m rows, K = FN_D). Grid: (FN_D / 64,
// ceil(R / 64)), WG = 128.
#define WPU(c) W
#define SPU(c) S
#define BPU(c) B
#define TGBU(c) (((c) * FN_D_TILES + nb) * FN_LOW_GROUPS)
KERNEL(128) void fn_hc_upmix_w4a8_v2(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                     global const ushort *NORM, global const uint *W, global const ushort *S,
                                     global const ushort *B, global ushort *MIXED, int R, global uchar *MQ,
                                     global float *MSC, global ushort *MB, int ms_m) {
  local ushort ex[8 * 32 * 16] __attribute__((aligned(64))); // [sub-group][row][lane]
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hh = sg & 1, t = sg >> 1;
  const int m0 = (int)get_group_id(1) * 64 + hh * 32, vrows = min(32, R - m0);
  const int nblk = (vrows + 7) >> 3, nb = (int)get_group_id(0) * 4 + t;
  if (vrows > 0) {
    W8_ACC(4, 4)
    W8_TILE32(acc, 4, FN_LOW_GROUPS, WPU, SPU, BPU, TGBU, XQ, XS, XB, FN_LOW, ms, m0)
    global const ushort *nrm = NORM + (long)m0 * FN_WIDE + nb * 16 + lane;
    global ushort *out = MIXED + (long)m0 * FN_D + nb * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
      ushort8 tv = (ushort8)(0);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) {
          float total = 0.0f;
          __attribute__((opencl_unroll_hint)) for (int s = 0; s < 4; s++)
            total += hcu_term(acc[s][k][r], nrm[(long)j * FN_WIDE + s * FN_D]);
          const ushort o = to_bf(total * 0.25f);
          out[(long)j * FN_D] = o;
          tv[r] = o;
        }
      }
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) ex[(sg * 32 + k * 8 + r) * 16 + lane] = tv[r];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // group c = t / 2 of this work-group: column tiles 2 c (sub-groups 4 c + hh) and 2 c + 1 (4 c + 2 + hh); the
  // sub-group of tile 2 c + e quantizes rows 16 e .. 16 e + 15 of its hh
  const int c = t >> 1, e = t & 1;
  const int sa = 4 * c + hh, sb = 4 * c + 2 + hh;
  const int cg = (int)get_group_id(0) * 2 + c, ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  for (int j = 16 * e; j < min(16 * e + 16, vrows); j++) {
    const float a0 = bf(ex[(sa * 32 + j) * 16 + lane]), a1 = bf(ex[(sb * 32 + j) * 16 + lane]);
    q8_store_row_exact(a0, a1, m0 + j, cg, MQ, MSC, MB, ms_m, FN_D, ka, kb);
  }
}
#undef WPU
#undef SPU
#undef BPU
#undef TGBU

// ---------------------------------------------------------------------------------------------------------------
// Gate/up column tiles of the v2 gate + up kernels (as GU_W ... above, which are undefined by now).
#define GU2_W(c) ((c) < 2 ? GW : UW)
#define GU2_S(c) ((c) < 2 ? GS : US)
#define GU2_B(c) ((c) < 2 ? GB : UB)

// Routed gate + up, one EXP_GRP64 entry per work-group: 2 x MU2_CG sub-groups own 64 pairs x MU2_CG 32-column groups
// (all FN_MOE_W columns for 35B, both shardings; half of them for 125B), so the pair rows of a tile load once (35B)
// instead of FN_MOE_W / 128 times. Sub-group tiles and epilogue as fn_moe_up_w4a8. Grid: (FN_MOE_GROUPS / MU2_CG,
// groups), WG = 32 MU2_CG.
#define MU2_CG (FN_MOE_GROUPS <= 16 ? FN_MOE_GROUPS : FN_MOE_GROUPS / 2)
#if FN_MOE_GROUPS % MU2_CG
#error "MU2_CG does not divide FN_MOE_GROUPS"
#endif
#define TGBM(c) ((le * FN_MOE_TILES + 2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(32 * MU2_CG) void fn_moe_up_w4a8_v2(global const uchar *PQ, global const float *PS, global const ushort *PB,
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
  const int nblk = (vrows + 7) >> 3, cg = (int)get_group_id(0) * MU2_CG + (sg >> 1);
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU2_W, GU2_S, GU2_B, TGBM, PQ, PS, PB, FN_D, ms, p0 + j0)
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        q8_store_row(a0, a1, p0 + j0 + j, cg, AQ, AS, AB, ms, FN_MOE_W, ka, kb);
      }
    }
  }
}
#undef TGBM

// Routed down, two EXP_GRP64 entries per work-group (2 x 8 sub-groups: up to 128 pairs x 256 columns; consecutive
// entries of one expert share the weight tiles in L1). Sub-group tiles as fn_moe_down_w4a8. Grid: (FN_D / 256,
// ceil(groups / 2)), WG = 256.
#define WPD(c) DW
#define SPD(c) DS
#define BPD(c) DB
#define TGBD(c) ((le * FN_D_TILES + nb0 + (c)) * FN_MOE_GROUPS)
KERNEL(256) void fn_moe_down_w4a8_v2(global const uchar *AQ, global const float *AS, global const ushort *AB, int ms,
                                     global const int *EXP_GRP, global const int *N_ACT,
                                     global const uint *DW, global const ushort *DS, global const ushort *DB,
#if FN_MOE_ISHARD > 1
                                     global float *MOE_DOWN
#else
                                     global ushort *MOE_DOWN
#endif
) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int grp_idx = (int)get_group_id(1) * 2 + (sg >> 3);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  const int nblk = (m + 7) >> 3, nb0 = ((int)get_group_id(0) * 8 + (sg & 7)) * 2;
  W8_ACC(2, 8)
  W8_TILE(acc, 2, FN_MOE_GROUPS, WPD, SPD, BPD, TGBD, AQ, AS, AB, FN_MOE_W, ms, p0)
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
    const int col = (nb0 + c) * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < 8; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
#if FN_MOE_ISHARD > 1
        if (j < m) MOE_DOWN[(long)(p0 + j) * FN_D + col] = acc[c][k][r];
#else
        if (j < m) MOE_DOWN[(long)(p0 + j) * FN_D + col] = to_bf(acc[c][k][r]);
#endif
      }
    }
  }
}
#undef WPD
#undef SPD
#undef BPD
#undef TGBD

// Shared expert gate + up with the quantized SwiGLU: the tiles of fn_moe_sh_up_w4a8; each SwiGLU row of a group goes
// out like fn_act_q8_g32 of SH_ACT (AQ / AS / AB, ms_a rows, K = sh_w) instead of BF16. Grid: (ceil(sh_w / 128),
// ceil(R / 64)), WG = 128.
#define TGBS(c) ((2 * cg + ((c) & 1)) * FN_D_GROUPS)
KERNEL(128) void fn_moe_sh_up_w4a8_q8(global const uchar *XQ, global const float *XS, global const ushort *XB, int ms,
                                      global const uint *GW, global const ushort *GS, global const ushort *GB,
                                      global const uint *UW, global const ushort *US, global const ushort *UB,
                                      int sh_w, int R, global uchar *AQ, global float *AS, global ushort *AB,
                                      int ms_a) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int m0 = (int)get_group_id(1) * 64 + (sg & 1) * 32, vrows = min(32, R - m0);
  const int cg = (int)get_group_id(0) * 4 + (sg >> 1);
  if (vrows <= 0 || cg >= (sh_w >> 5)) return;
  const int nblk = (vrows + 7) >> 3;
  W8_ACC(4, 4)
  W8_TILE32(acc, 4, FN_D_GROUPS, GU2_W, GU2_S, GU2_B, TGBS, XQ, XS, XB, FN_D, ms, m0)
  const int ka = Q8_SLOT_K(2 * lane), kb = Q8_SLOT_K(2 * lane + 1);
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < 4; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < vrows) {
        const float a0 = bf(swiglu(acc[0][k][r], acc[2][k][r])), a1 = bf(swiglu(acc[1][k][r], acc[3][k][r]));
        q8_store_row_exact(a0, a1, m0 + j, cg, AQ, AS, AB, ms_a, sh_w, ka, kb);
      }
    }
  }
}
#undef TGBS
#undef GU2_W
#undef GU2_S
#undef GU2_B

// MoE combine from BF16 routed outputs through the row's pair list (ROW_LIST, the inverse of the pair permutation):
// 8 columns a thread, all FN_TOPK pair rows loaded (one 16-byte load each) before the fma chain of
// fn_moe_combine_bf16 (ascending slot order, then the shared expert). Grid: (FN_D / 512, R), WG = 64.
KERNEL(64) void fn_moe_combine_inv_bf16(global const ushort *MOE_DOWN, global const float *SH_OUT,
                                        global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                        global float *OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 8;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  ushort8 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) md[c] = vload8(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float8 total = (float8)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const float8 v = (float8)(bf(md[c].s0), bf(md[c].s1), bf(md[c].s2), bf(md[c].s3), bf(md[c].s4), bf(md[c].s5),
                              bf(md[c].s6), bf(md[c].s7));
    if (live[c]) total = fma(v, (float8)(w[c]), total);
  }
  if (has_sh) {
    const float8 sh = vload8(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float8)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore8(total, 0, OUT + (long)r * FN_D + col);
}

// MoE combine from FP32 routed outputs (FN_MOE_ISHARD > 1) through ROW_LIST: 8 columns a thread, identical FMA chain
// to fn_moe_combine_f32 (ascending slot order, then shared expert) without BF16 truncation of half-width partials.
KERNEL(64) void fn_moe_combine_inv_f32(global const float *MOE_DOWN, global const float *SH_OUT,
                                       global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                       global float *OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 8;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float8 total = (float8)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const float8 v = vload8(0, MOE_DOWN + (long)pair[c] * FN_D + col);
    if (live[c]) total = fma(v, (float8)(w[c]), total);
  }
  if (has_sh) {
    const float8 sh = vload8(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float8)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore8(total, 0, OUT + (long)r * FN_D + col);
}
