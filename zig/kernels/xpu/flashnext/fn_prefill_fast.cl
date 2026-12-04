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
// Tile: a sub-group owns 32 rows (4 DPAS blocks of 8 rows) x 16 columns of one packed weight tile, so one weight
// unpack feeds 4 DPAS blocks. The sub-groups of a work-group share one 32-row A tile. Each K chunk (PF_KC groups)
// is staged once in SLM in DPAS order ([group][half][block][lane][row]), and its row sums xs = A x ONES are computed
// once per (group, block) with DPAS and shared by every column tile. Weights: one block read of the 256 B of words
// and one each of scale and bias per group, the BF16 magic-bias unpack of fn_q4_fast.cl, and a fetch one group
// ahead. Chunks are double-buffered, so a chunk costs one work-group barrier. The folded sums live in SLM (2 KB a
// sub-group), which keeps every kernel in 128 registers without spills.
//
// Row invariance: each projection uses the K partition, the per-group fma chain (ascending groups) and the left
// fold over partitions of its fn_q4_fast.cl 1..16-row kernel: qmm the host's qmvPlan ks, hc_down 32 x 2 QB,
// hc_upmix 2 x QB per stream, shared gate/up 16 x QB, routed gate/up 8 x 2 QB, routed down 4 x QB. A sub-group runs
// the partitions one after the other: the partial q restarts at 0 for each one and folds into its sum left to
// right (p0, then + p1, ...), the order of fn_q4_fast.cl fold(). DPAS rows are independent, so with
// XPU_FAST_Q4=1 a row gets the same bits in a prompt chunk of any size as in a 1..16-row verify window. Against the
// stock prefill kernels (unpack to BF16 q, a 4-way partition) the results differ by rounding only.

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

// K partitions of fn_q4_fast.cl (QB = its load batch): partition lengths in groups.
#define QB (FN_D_GROUPS / 16)
#define HCD_GPS (2 * QB) // hc_down: 32 partitions of FN_WIDE_GROUPS
#define HCU_GPS QB       // hc_upmix: 2 partitions of FN_LOW_GROUPS per stream
#define SH_GPS QB        // shared gate/up: 16 partitions of FN_D_GROUPS
#define MU_GPS (2 * QB)  // routed gate/up: 8 partitions of FN_D_GROUPS
#define MD_GPS QB        // routed down: 4 partitions of FN_MOE_GROUPS
#if (FN_WIDE_GROUPS != 32 * HCD_GPS) || (FN_LOW_GROUPS != 2 * HCU_GPS) || (FN_D_GROUPS != 16 * SH_GPS) || \
    (FN_D_GROUPS != 8 * MU_GPS) || (FN_MOE_GROUPS != 4 * MD_GPS)
#error "fn_prefill_fast.cl partition does not match fn_q4_fast.cl"
#endif

// Work-group shapes: column tiles (sub-groups) per work-group; every tile covers 32 rows.
#define PF_ROWS 32
#define QMM_T 8                                // qmm: 8 column tiles (128 columns)
#define HCD_T ((FN_LOW / 16 + 1 + 2) / 3)      // hc_down: 6 (35B) or 7 (125B), so 3 work-groups cover N = FN_LOW + 4
#define HCU_CT 2                               // hc_upmix: 2 column tiles x 4 streams
#define MU_CT 4                                // routed gate/up: 4 column tiles x {gate, up}
#define MD_T 8                                 // routed down: 8 column tiles
#define SH_CT 4                                // shared gate/up: 4 column tiles x {gate, up}
#if (FN_MOE_TILES % MU_CT) || (FN_D_TILES % MD_T) || (FN_D_TILES % HCU_CT) || (3 * HCD_T < FN_LOW / 16 + 1)
#error "fn_prefill_fast.cl work-group shape does not divide the shape"
#endif

// A chunk: PF_KC groups x 2 halves x 4 blocks x (16 lanes x 8 rows) ushorts; xs: PF_KC groups x 32 rows floats.
#define PF_KC 2
#define PF_CHUNK (PF_KC * 1024)
#define PF_XS (PF_KC * PF_ROWS)
#define XL_IDX(gl, h, blk) ((((gl) * 2 + (h)) * 4 + (blk)) * 128)

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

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

// Two nibbles (K 2p, 2p+1) -> BF16 pair (128 + q) via the exponent-2^7 magic bias, no int->float convert.
INLINE int q4_pair(uint w, int p) {
  const uint b = w >> (8 * p);
  return (int)(((b & 0x0Fu) | ((b & 0xF0u) << 12)) | Q4_MAGIC);
}

// One 32-K group of a 16-column tile (words K 0-7, 8-15, 16-23, 24-31) -> DPAS B operands for K 0-15 and 16-31.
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

// Packed tile group tg (= tile * groups + g): 256 B of words, then one BF16 scale and bias per lane.
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

// fn_q4_fast.cl hcd_store: the hyper-connection down epilogue of one (row, column).
INLINE void hcd_store(float sum, int r, int col, global ushort *ACT, global ushort *INJ, int has_inj) {
  const float y = rbf(rbf(sum) * 0.25f);
  if (col < FN_LOW) ACT[(long)r * FN_LOW + col] = to_bf(bsilu(y));
  else if (has_inj) INJ[(long)r * 4 + (col - FN_LOW)] = to_bf(2.0f * bsig(y));
}

// Stage rows blk * 8 .. blk * 8 + 7 of group g (K g * 32 .. g * 32 + 31) into chunk slot gl of (xb, xsb), with their
// row sums. Lane l loads K l and 16 + l of each row, which is the DPAS A layout, so the stores are contiguous and the
// sub-group needs no fence to compute xs. ROWP(j): base pointer of tile row j, read only when ROWOK(j).
#define PF_STAGE(xb, xsb, gl, blk, g, ROWP, ROWOK)                                                           \
  do {                                                                                                       \
    short8 sa0_ = (short8)(0), sa1_ = (short8)(0);                                                           \
    __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                                     \
      const int j_ = (blk) * 8 + r_;                                                                         \
      if (ROWOK(j_)) {                                                                                       \
        global const ushort *x_ = ROWP(j_) + (long)(g) * 32;                                                 \
        sa0_[r_] = (short)x_[lane];                                                                          \
        sa1_[r_] = (short)x_[16 + lane];                                                                     \
      }                                                                                                      \
    }                                                                                                        \
    vstore8(as_ushort8(sa0_), lane, (xb) + XL_IDX(gl, 0, blk));                                              \
    vstore8(as_ushort8(sa1_), lane, (xb) + XL_IDX(gl, 1, blk));                                              \
    const float8 sxs_ = dpas32_8(sa0_, sa1_, ONES_BF16, ONES_BF16);                                          \
    if (lane == 0) vstore8(sxs_, 0, (xsb) + (gl) * PF_ROWS + (blk) * 8);                                     \
  } while (0)

// q[k] += A block k of chunk slot gl times one unpacked weight group, for the blocks k < nblk. The per-row
// update is fn_q4_fast.cl's: q = fma(xs, fma(-128, sc, bi), fma(d, sc, q)).
#define PF_GROUP(q, xb, xsb, gl, wv, sv, bv, nblk)                                                           \
  do {                                                                                                       \
    int8 b0_, b1_;                                                                                           \
    q4_unpack((wv), &b0_, &b1_);                                                                             \
    const float sc_ = bf(sv);                                                                                \
    const float ba_ = fma(-128.0f, sc_, bf(bv));                                                             \
    __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < 4; k_++) {                                     \
      if (k_ < (nblk)) {                                                                                     \
        const short8 a0_ = as_short8(vload8(lane, (xb) + XL_IDX(gl, 0, k_)));                                \
        const short8 a1_ = as_short8(vload8(lane, (xb) + XL_IDX(gl, 1, k_)));                                \
        const float8 d_ = dpas32_8(a0_, a1_, b0_, b1_);                                                      \
        const float8 xs_ = vload8(0, (xsb) + (gl) * PF_ROWS + k_ * 8);                                       \
        q[k_] = fma(xs_, (float8)(ba_), fma(d_, (float8)(sc_), q[k_]));                                      \
      }                                                                                                      \
    }                                                                                                        \
  } while (0)

// The K loop of a work-group of NSG sub-groups over ng groups (chunks of PF_KC). Every sub-group stages its share
// of the chunk's (group, block) slots; after the barrier an active sub-group runs its weight tile (tile-group base
// tgb of W, S, B) over the chunk. The partial q restarts every gps groups and folds into the sub-group's SLM sum
// ap = accl + sg * 512 ([block][lane][row]) left to right: ap = p0, then ap + p1, ... Needs sg, lane, xl, xsl, ap.
#define PF_KLOOP(W, S, B, tgb, active, ng, gps, nblk, NSG, ROWP, ROWOK)                                      \
  {                                                                                                          \
    float8 q_[4];                                                                                            \
    __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < 4; k_++) q_[k_] = (float8)(0.0f);              \
    int pg_ = 0;                                                                                             \
    bool first_ = true;                                                                                      \
    uint4 wn_ = (uint4)(0);                                                                                  \
    ushort sn_ = 0, bn_ = 0;                                                                                 \
    if (active) {                                                                                            \
      wn_ = q4_w((W), (tgb));                                                                                \
      sn_ = q4_s((S), (tgb));                                                                                \
      bn_ = q4_s((B), (tgb));                                                                                \
    }                                                                                                        \
    const int nch_ = ((ng) + PF_KC - 1) / PF_KC;                                                             \
    for (int c_ = 0; c_ < nch_; c_++) {                                                                      \
      local ushort *xb_ = xl + (c_ & 1) * PF_CHUNK;                                                          \
      local float *xsb_ = xsl + (c_ & 1) * PF_XS;                                                            \
      const int gb_ = c_ * PF_KC, kc_ = min(PF_KC, (ng) - gb_);                                              \
      for (int t_ = sg; t_ < kc_ * 4; t_ += (NSG)) {                                                         \
        const int tg_ = t_ >> 2, tb_ = t_ & 3;                                                               \
        if (tb_ < (nblk)) PF_STAGE(xb_, xsb_, tg_, tb_, gb_ + tg_, ROWP, ROWOK);                             \
      }                                                                                                      \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
      if (active) {                                                                                          \
        for (int gl_ = 0; gl_ < kc_; gl_++) {                                                                \
          const uint4 wv_ = wn_;                                                                             \
          const ushort sv_ = sn_, bv_ = bn_;                                                                 \
          const int g_ = gb_ + gl_;                                                                          \
          if (g_ + 1 < (ng)) {                                                                               \
            wn_ = q4_w((W), (tgb) + g_ + 1);                                                                 \
            sn_ = q4_s((S), (tgb) + g_ + 1);                                                                 \
            bn_ = q4_s((B), (tgb) + g_ + 1);                                                                 \
          }                                                                                                  \
          PF_GROUP(q_, xb_, xsb_, gl_, wv_, sv_, bv_, (nblk));                                               \
          if (++pg_ == (gps)) {                                                                              \
            __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < 4; k_++) {                             \
              const float8 f_ = first_ ? q_[k_] : (vload8(lane, ap + k_ * 128) + q_[k_]);                    \
              vstore8(f_, lane, ap + k_ * 128);                                                              \
              q_[k_] = (float8)(0.0f);                                                                       \
            }                                                                                                \
            pg_ = 0;                                                                                         \
            first_ = false;                                                                                  \
          }                                                                                                  \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

// SLM of every kernel: two A chunk buffers, two xs buffers and the folded sums of its NSG sub-groups (2 KB each).
#define PF_SLM(NSG)                                                                                          \
  local ushort xl[2 * PF_CHUNK];                                                                             \
  local float xsl[2 * PF_XS];                                                                                \
  local float accl[(NSG) * 512];

// Value of tile row j (0..31), this lane's column, in a sub-group sum ([block][lane][row]) at a.
#define PF_AT(a, j) ((a)[((j) >> 3) * 128 + lane * 8 + ((j) & 7)])

// ---------------------------------------------------------------------------------------------------------------
// Generic Q4 linear for rows > 16 (any K multiple of 32, any N): grid (ceil(ceil(N / 16) / 8), ceil(R / 32)),
// WG = 128 (8 column tiles x 32 rows). ks: the split-K of fn_qmv16_*_fast for this (K, N) (host qmvPlan).

#define FN_QMM_FAST_BODY(STORE)                                                                              \
  PF_SLM(QMM_T)                                                                                              \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                        \
  local float *ap = accl + sg * 512;                                                                         \
  const int m0 = (int)get_group_id(1) * PF_ROWS, vrows = min(PF_ROWS, R - m0), nblk = (vrows + 7) >> 3;      \
  const int groups = K >> 5, nbt = (N + 15) >> 4, gps = groups / ks;                                         \
  const int nb = (int)get_group_id(0) * QMM_T + sg;                                                          \
  const bool active = nb < nbt;                                                                              \
  PF_KLOOP(W, S, B, nb * groups, active, groups, gps, nblk, QMM_T, ROWP, ROWOK)                              \
  const int col = nb * 16 + lane;                                                                            \
  if (active && col < N) {                                                                                   \
    for (int j = 0; j < vrows; j++) {                                                                        \
      const long idx = (long)(m0 + j) * N + col;                                                             \
      const float val = PF_AT(ap, j);                                                                        \
      STORE;                                                                                                 \
    }                                                                                                        \
  }

#define ROWP(j) (X + (long)(m0 + (j)) * K)
#define ROWOK(j) ((j) < vrows)
KERNEL(16 * QMM_T) void fn_qmm_bf16_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                         global const ushort *X, global ushort *Y, int K, int N, int R, int ks) {
  FN_QMM_FAST_BODY(Y[idx] = to_bf(val))
}

KERNEL(16 * QMM_T) void fn_qmm_f32_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                        global const ushort *X, global float *Y, int K, int N, int R, int ks) {
  FN_QMM_FAST_BODY(Y[idx] = val)
}
#undef ROWP
#undef ROWOK

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection down (K = FN_WIDE, N = FN_LOW or FN_LOW + 4) for rows > 16: grid (ceil(ceil(N / 16) / HCD_T),
// ceil(R / 32)), WG = 16 * HCD_T. Same ACT / INJ writes as fn_hc_down_wide.

KERNEL(16 * HCD_T) void fn_hc_down_wide_fast(global const ushort *X, global const uint *W, global const ushort *S,
                                             global const ushort *B, global ushort *ACT, global ushort *INJ,
                                             int R, int N, int has_inj) {
  PF_SLM(HCD_T)
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  local float *ap = accl + sg * 512;
  const int m0 = (int)get_group_id(1) * PF_ROWS, vrows = min(PF_ROWS, R - m0), nblk = (vrows + 7) >> 3;
  const int nb = (int)get_group_id(0) * HCD_T + sg;
  const bool active = nb < ((N + 15) >> 4);
#define ROWP(j) (X + (long)(m0 + (j)) * FN_WIDE)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP(W, S, B, nb * FN_WIDE_GROUPS, active, FN_WIDE_GROUPS, HCD_GPS, nblk, HCD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb * 16 + lane;
  if (active && col < N) {
    for (int j = 0; j < vrows; j++) hcd_store(PF_AT(ap, j), m0 + j, col, ACT, INJ, has_inj);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connection up-mix (K = FN_LOW, 4 streams x FN_D) for rows > 16: grid (FN_D_TILES / 2, ceil(R / 32)),
// WG = 128: sub-group (column tile ct, stream s) = ct * 4 + s. Each sub-group turns its sums into the stream terms
// rbf(bsig(rbf(acc)) * norm) in place; after a barrier the work-group adds the 4 terms of each output in stream
// order 0..3, as fn_q4_fast.cl does.

KERNEL(64 * HCU_CT) void fn_hc_upmix_dpas_fast(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                               global const ushort *S, global const ushort *B, global ushort *MIXED,
                                               int R) {
  PF_SLM(4 * HCU_CT)
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  local float *ap = accl + sg * 512;
  const int s = sg & 3, ct = sg >> 2;
  const int m0 = (int)get_group_id(1) * PF_ROWS, vrows = min(PF_ROWS, R - m0), nblk = (vrows + 7) >> 3;
  const int nb0 = (int)get_group_id(0) * HCU_CT + ct;
#define ROWP(j) (ACT + (long)(m0 + (j)) * FN_LOW)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP(W, S, B, (s * FN_D_TILES + nb0) * FN_LOW_GROUPS, true, FN_LOW_GROUPS, HCU_GPS, nblk, 4 * HCU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb0 * 16 + lane;
  for (int j = 0; j < vrows; j++) {
    const float nv = bf(NORM[(long)(m0 + j) * FN_WIDE + (long)s * FN_D + col]);
    PF_AT(ap, j) = rbf(bsig(rbf(PF_AT(ap, j))) * nv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < HCU_CT * PF_ROWS * 16; it += 64 * HCU_CT) {
    const int c = it / (PF_ROWS * 16), j = (it >> 4) & (PF_ROWS - 1), l = it & 15;
    if (j < vrows) {
      const int e = (j >> 3) * 128 + l * 8 + (j & 7);
      float total = 0.0f;
      for (int t = 0; t < 4; t++) total += accl[(c * 4 + t) * 512 + e];
      MIXED[(long)(m0 + j) * FN_D + ((int)get_group_id(0) * HCU_CT + c) * 16 + l] = to_bf(total * 0.25f);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed gate + up, expert-grouped, for rows > 16: grid (FN_MOE_TILES / 4, groups), WG = 128 (sub-groups 0-3 gate,
// 4-7 up of 4 column tiles). One EXP_GRP entry (expert le, m <= 32 pairs from p0) per work-group, as fn_moe_up_dpas.

KERNEL(32 * MU_CT) void fn_moe_up_dpas_fast(global const ushort *X, global const int *ACTIVE, global const int *EXP_GRP,
                                            global const int *N_ACT,
                                            global const uint *GW, global const ushort *GS, global const ushort *GB,
                                            global const uint *UW, global const ushort *US, global const ushort *UB,
                                            global ushort *MOE_ACT) {
  PF_SLM(2 * MU_CT)
  local int rows_s[PF_ROWS];
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  local float *ap = accl + sg * 512;
  if (lid < m) rows_s[lid] = (ACTIVE[p0 + lid] >> 14) & 0x3FFF;
  barrier(CLK_LOCAL_MEM_FENCE);
  const bool up = sg >= MU_CT;
  const int ct = sg & (MU_CT - 1), nb_col = (int)get_group_id(0) * MU_CT + ct, nblk = (m + 7) >> 3;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
#define ROWP(j) (X + (long)rows_s[(j)] * FN_D)
#define ROWOK(j) ((j) < m)
  PF_KLOOP(W, S, B, (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, true, FN_D_GROUPS, MU_GPS, nblk, 2 * MU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up) {
    local const float *uq = accl + (sg + MU_CT) * 512;
    for (int j = 0; j < m; j++)
      MOE_ACT[(long)(p0 + j) * FN_MOE_W + nb_col * 16 + lane] = swiglu(PF_AT(ap, j), PF_AT(uq, j));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Routed down, expert-grouped, for rows > 16 (K = FN_MOE_W, N = FN_D): grid (FN_D_TILES / 8, groups), WG = 128.
// f32 out per pair, as fn_moe_down_dpas.

KERNEL(16 * MD_T) void fn_moe_down_dpas_fast(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                                             global const uint *DW, global const ushort *DS, global const ushort *DB,
                                             global float *MOE_DOWN) {
  PF_SLM(MD_T)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  local float *ap = accl + sg * 512;
  const int nb_col = (int)get_group_id(0) * MD_T + sg, nblk = (m + 7) >> 3;
#define ROWP(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
#define ROWOK(j) ((j) < m)
  PF_KLOOP(DW, DS, DB, (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS, true, FN_MOE_GROUPS, MD_GPS, nblk, MD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb_col * 16 + lane;
  for (int j = 0; j < m; j++) MOE_DOWN[(long)(p0 + j) * FN_D + col] = PF_AT(ap, j);
}

// ---------------------------------------------------------------------------------------------------------------
// Shared expert gate + up (K = FN_D, N = sh_w) for rows > 16: grid (ceil(sh_w / 16 / 4), ceil(R / 32)), WG = 128
// (sub-groups 0-3 gate, 4-7 up of 4 column tiles). SH_ACT as fn_moe_sh_up_dpas.

KERNEL(32 * SH_CT) void fn_moe_sh_up_dpas_fast(global const ushort *X,
                                               global const uint *GW, global const ushort *GS, global const ushort *GB,
                                               global const uint *UW, global const ushort *US, global const ushort *UB,
                                               global ushort *SH_ACT, int sh_w, int R) {
  PF_SLM(2 * SH_CT)
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  local float *ap = accl + sg * 512;
  const int m0 = (int)get_group_id(1) * PF_ROWS, vrows = min(PF_ROWS, R - m0), nblk = (vrows + 7) >> 3;
  const bool up = sg >= SH_CT;
  const int ct = sg & (SH_CT - 1), nb = (int)get_group_id(0) * SH_CT + ct;
  const bool active = nb < (sh_w >> 4);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
#define ROWP(j) (X + (long)(m0 + (j)) * FN_D)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP(W, S, B, nb * FN_D_GROUPS, active, FN_D_GROUPS, SH_GPS, nblk, 2 * SH_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up && active) {
    local const float *uq = accl + (sg + SH_CT) * 512;
    for (int j = 0; j < vrows; j++)
      SH_ACT[(long)(m0 + j) * sh_w + nb * 16 + lane] = swiglu(PF_AT(ap, j), PF_AT(uq, j));
  }
}
