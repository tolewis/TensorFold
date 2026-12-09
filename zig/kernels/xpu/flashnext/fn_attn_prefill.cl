// Qwen4-35B-A3B / Qwen3.8 Flash Next one-pass GQA-8 prefill attention over the int8 K/V cache on Intel Xe2
// (XPU_ATTN_PREFILL=1). Its own image (flashnext_attnprefill; -cl-mad-enable, 256 GRF). Every shape is a kernel
// argument (NQ, NKV, PW), so one image serves every model and TP shard whose query heads per KV head fit in 8.
//
// fn_attn_prefill_gqa8_int8 replaces fn_attn_sparse_gqa8_int8 + fn_attn_merge_gate (fn_mixers_fast.cl) on tiles of
// fewer than 8 rows; fn_attn_prefill_tile8_int8 (the WP-K10c section at the end) on every other tile and on dense
// chunks. fn_mixers_fast.cl stays the reference. Same buffers and the same math:
//   KC, VC [cap, NKV, 256] int8 codes, KS, VS [cap, NKV] f32 scales (value = code * scale)
//   Q [R, NQ, 256] bf16, P [R, PW] bf16 (gate of head qh, dim d at P[r * PW + qh * 512 + 256 + d])
//   IDS [R, 2052] i32, NKR [R] i32, SPR [R] i32 (fn_qsa_select or the XPU_FAST_CTRL select)
//   AG [R, NQ * 256] bf16: rbf(o / l) * sigmoid(gate), rounded to bf16
// Scores are in log2 units: (q . code) * (KS * log2(e) / 16), as the reference folds 1 / sqrt(256) into the key scale.
// `dense` != 0: row r has keys 0 .. pos0 + r (every row of the chunk has pos0 + r + 1 <= 2051 keys, so the select would
// mark it dense); IDS, NKR and SPR are not read. Else row r has NKR[r] keys, IDS[r][j] when SPR[r], else j.
//
// One work-group of 16 sub-groups owns (row r, KV head hk) and its GQA <= 8 query heads: the 8 heads are the M = 8 of
// the Xe2 bf16 DPAS. Sub-group s owns head dims 16 s .. 16 s + 15. Tiles of 16 keys, lane n holding key n:
//   1. Lane n of sub-group s reads its own 16 bytes of K and V of key n (dims 16 s .. 16 s + 15). int8 codes are exact
//      in bf16, and the lane's K bytes are its column of the B tile of Q . K^T, its V bytes its column of the A tile of
//      V^T . P^T: no transpose, no SLM staging.
//   2. S_s[8 heads][16 keys] = Q[8][16 s ..] . K^T: one DPAS. The 16 partials meet in SLM; sub-group h < 8 sums them
//      in sub-group order and runs head h's online softmax (m, l in registers, log2 units, one rescale a tile).
//   3. pv = p * VS (the value scale folded in) as hi = bf16(pv) and lo = bf16(pv - hi): the B tile P^T has 16 columns,
//      hi of heads 0..7 in columns 0..7 and lo in 8..15, so one DPAS a dim tile adds both halves (16 bits of pv).
//      O^T[16 s + 8 j + i][col] += V^T . P^T: two DPAS (j = 0, 1); column c is rescaled by alpha of head c & 7.
//   4. After the last tile, head h = hi column h + lo column h + 8, divided by l, gated and written as bf16.
// No partial slices, no merge pass. SLM 9.1 KiB. Grid: (R, NKV), WG = 256. Work-group x runs row R - 1 - x, so the
// longest causal rows start first.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))
#define UNROLL __attribute__((opencl_unroll_hint))

#define LOG2E 1.4426950408889634f
#define IDW 2052 // IDS row stride: 512 blocks of 4 keys and the 3-key tail
#define IKC_MASK 16383 // ring slot mask for IKC raw index keys (16384-row ikc_ring)
#define BK 16    // keys a tile
#define NSG 16   // sub-groups: 16 head dims each
#define PS 17    // SLM stride of one (head, key) row of the 16 sub-group partials: lanes 68 bytes apart, no bank conflict
#define PVS 9    // SLM stride (dwords) of one P^T column of 16 keys

#define DPAS(a, b, c) intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), as_int8(b), c)

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// bf16 of byte b of w as an int8 code: exact, since |code| <= 127 needs 7 significant bits. Bytes come out of the
// dword one at a time (a char16 costs a byte-planar copy of every loaded key).
INLINE ushort i8bf(uint w, int b) { return to_bf(convert_float(as_char4(w)[b])); }

// The B tile of Q . K^T for this lane's key: dword p holds dims 2p (low half) and 2p + 1 (high half).
INLINE int8 k_tile(uint4 w) {
  uint8 t;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 8; p++) {
    const uint x = w[p >> 1];
    const int b = 2 * (p & 1);
    t[p] = as_uint((ushort2)(i8bf(x, b), i8bf(x, b + 1)));
  }
  return as_int8(t);
}

// The A tiles of V^T . P^T for this lane's key: row i of tile j is dim 8 j + i (bytes 8 j .. 8 j + 7).
INLINE short8 v_tile(uint x0, uint x1) {
  ushort8 t;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) {
    t[i] = i8bf(x0, i);
    t[4 + i] = i8bf(x1, i);
  }
  return as_short8(t);
}

// Tile state of one work-group, private to each lane.
typedef struct {
  float8 acc0, acc1; // O^T dims d0 + i and d0 + 8 + i, column `lane`
  float m, l;        // head `sg`, log2 units (owners)
} State;

// Lane `lane` reads its key j of the row (zeros past nkr): K and V bytes of dims d0 .. d0 + 15, and for the head
// owners the folded key scale and the value scale.
INLINE void load_key(global const char *KC, global const float *KS, global const char *VC, global const float *VS,
                     global const int *IDS, int r, int hk, int NKV, int sparse, int nkr, int d0, bool owner, int j,
                     uint4 *k, uint4 *v, float *ks, float *vs) {
  *k = (uint4)(0), *v = (uint4)(0), *ks = 0.0f, *vs = 0.0f;
  if (j < nkr) {
    const int kv = (sparse ? IDS[r * IDW + j] : j) * NKV + hk; // cache row: < 2^31 / 256
    *k = *(global const uint4 *)(KC + (long)kv * 256 + d0);
    *v = *(global const uint4 *)(VC + (long)kv * 256 + d0);
    if (owner) {
      *ks = KS[kv] * (LOG2E / 16.0f); // 1 / sqrt(256) and log2(e) folded into the key scale
      *vs = VS[kv];
    }
  }
}

// One tile of 16 keys (keys t * 16 + lane), steps 2 and 3 of the head of this file.
INLINE void tile(State *st, ushort8 qa, uint4 kc, uint4 vc, float ksc, float vsc, bool valid, int sg, int lane,
                 bool owner, local float *part, local uint *pvd, local float *alph) {
  // 2. this sub-group's 16-dim partial of Q . K^T: s[h] = head h, key `lane`
  const float8 s = DPAS(qa, k_tile(kc), (float8)(0.0f));
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < 8; h++) part[(h * BK + lane) * PS + sg] = s[h];
  barrier(CLK_LOCAL_MEM_FENCE);

  if (owner) {
    // head sg, key lane: the 16 partials in sub-group order
    local const float *pr = part + (sg * BK + lane) * PS;
    const float8 a = vload8(0, pr), b = vload8(1, pr);
    float dot = a.s0;
    dot += a.s1, dot += a.s2, dot += a.s3, dot += a.s4, dot += a.s5, dot += a.s6, dot += a.s7;
    dot += b.s0, dot += b.s1, dot += b.s2, dot += b.s3, dot += b.s4, dot += b.s5, dot += b.s6, dot += b.s7;
    const float sc = valid ? dot * ksc : -INFINITY;
    const float mn = fmax(st->m, sub_group_reduce_max(sc));
    const float al = st->m == -INFINITY ? 0.0f : native_exp2(st->m - mn);
    const float p = valid ? native_exp2(sc - mn) : 0.0f;
    st->l = st->l * al + sub_group_reduce_add(p);
    st->m = mn;
    // 3. pv with the value scale as hi and lo bf16. Even lane 2i writes the hi pair of keys 2i, 2i + 1 (column sg),
    // odd lane 2i + 1 the lo pair (column 8 + sg): dword i of the column, the even key in the low half.
    const float pv = p * vsc;
    const ushort hi = to_bf(pv);
    const uint mine = (uint)hi | ((uint)to_bf(pv - bf(hi)) << 16);
    const uint other = intel_sub_group_shuffle_xor(mine, 1);
    const bool odd = (lane & 1) != 0;
    pvd[(odd ? 8 + sg : sg) * PVS + (lane >> 1)] =
        odd ? ((other >> 16) | (mine & 0xffff0000u)) : ((mine & 0xffffu) | (other << 16));
    if (lane == 0) alph[sg] = al;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // O^T += V^T . P^T, column `lane` rescaled by its head's alpha first
  const float al = alph[lane & 7];
  st->acc0 *= al;
  st->acc1 *= al;
  const int8 pb = as_int8(vload8(0, pvd + lane * PVS));
  st->acc0 = DPAS(v_tile(vc.s0, vc.s1), pb, st->acc0);
  st->acc1 = DPAS(v_tile(vc.s2, vc.s3), pb, st->acc1);
}

// Grid: (R, NKV), WG = 256 (16 sub-groups). See the head of this file.
KERNEL(256) void fn_attn_prefill_gqa8_int8(global const ushort *Q, global const char *KC, global const float *KS,
                                           global const char *VC, global const float *VS, global const int *IDS,
                                           global const int *NKR, global const int *SPR, global const ushort *P,
                                           global ushort *AG, int pos0, int dense, int NQ, int NKV, int PW) {
  local float part[8 * BK * PS]; // [head][key][sub-group] Q . K^T partials
  local uint pvd[16 * PVS];      // [column][key pair] P^T: column c < 8 hi of head c, column c >= 8 lo of head c - 8
  local float alph[8];           // [head] rescale of this tile
  local float linv[8];           // [head] 1 / l after the last tile
  const int r = get_num_groups(0) - 1 - get_group_id(0), hk = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int nkr = dense ? pos0 + r + 1 : NKR[r];
  const int sparse = dense ? 0 : SPR[r];
  const int nt = (nkr + BK - 1) / BK;
  const int d0 = sg * 16;
  const bool owner = sg < 8; // sub-group h < 8 runs head h's softmax

  // A tile of Q . K^T: row h is query head hk * GQA + h (zero past GQA), column `lane` is dim d0 + lane.
  ushort8 qa = (ushort8)(0);
  UNROLL for (int h = 0; h < 8; h++) {
    if (h < GQA) qa[h] = Q[((long)r * NQ + hk * GQA + h) * 256 + d0 + lane];
  }

  State st = {(float8)(0.0f), (float8)(0.0f), -INFINITY, 0.0f};
  // Two key sets in turn: the next tile's key is read while this tile runs.
  uint4 ka, va, kb, vb;
  float ksa, vsa, ksb, vsb;
  load_key(KC, KS, VC, VS, IDS, r, hk, NKV, sparse, nkr, d0, owner, lane, &ka, &va, &ksa, &vsa);
  for (int t = 0; t < nt; t += 2) {
    load_key(KC, KS, VC, VS, IDS, r, hk, NKV, sparse, nkr, d0, owner, (t + 1) * BK + lane, &kb, &vb, &ksb, &vsb);
    tile(&st, qa, ka, va, ksa, vsa, t * BK + lane < nkr, sg, lane, owner, part, pvd, alph);
    if (t + 1 < nt) {
      load_key(KC, KS, VC, VS, IDS, r, hk, NKV, sparse, nkr, d0, owner, (t + 2) * BK + lane, &ka, &va, &ksa, &vsa);
      tile(&st, qa, kb, vb, ksb, vsb, (t + 1) * BK + lane < nkr, sg, lane, owner, part, pvd, alph);
    }
  }

  if (owner && lane == 0) linv[sg] = st.l > 0.0f ? (1.0f / st.l) : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  // 4. lane h < 8: head h = hi column h + lo column h + 8, dims d0 .. d0 + 15
  float o[16];
  UNROLL for (int i = 0; i < 8; i++) {
    o[i] = st.acc0[i] + intel_sub_group_shuffle_xor(st.acc0[i], 8);
    o[8 + i] = st.acc1[i] + intel_sub_group_shuffle_xor(st.acc1[i], 8);
  }
  if (lane < GQA) {
    const int qh = hk * GQA + lane;
    const float inv = linv[lane];
    const ushort16 g = vload16(0, P + (long)r * PW + qh * 512 + 256 + d0);
    ushort16 y;
    UNROLL for (int i = 0; i < 16; i++) y[i] = to_bf(rbf(o[i] * inv) * tf_sigmoid(bf(g[i])));
    vstore16(y, 0, AG + ((long)r * NQ + qh) * 256 + d0);
  }
}

// ---- WP-K10c: XMX indexer scores, the 8-row block union and the 8-row x 8-head attention ----
//
// fn_qsa_scores_xmx_int8 replaces fn_qsa_scores_int8 (fn_mixers_fast.cl, the reference) on the prefill path. Same
// arguments, same writes: SC[r][b] = sum_h relu(q_h . code_b) * (PSC[b] / sqrt(128)), h = 0 .. 3 in order, for each
// row r < R with more than 512 complete blocks and each block b below its complete count. Other entries stay as they
// are. IQ [R, 4, 128] bf16, POOLED [nblk, 128] int8 codes, PSC [nblk] f32 scales (PS of the reference). The dots run on bf16 DPAS: the code
// of a pooled key is exact in bf16, and one 128-dim B tile (16 blocks) serves the 4 heads of 16 rows, the M = 8 rows
// of an A tile being 2 rows x 4 heads. A work-group holds 16 rows of IQ in SLM (16 KiB) and runs 4 sub-tiles of 64
// blocks, each dequantized once into SLM (16 KiB). Sub-group s: blocks 16 (s & 3) .. + 15 of the sub-tile, rows
// 4 (s >> 2) .. + 3 (two A tiles). Grid: ((R + 15) / 16, (complete_max + 255) / 256), WG = 256. SLM 32 KiB.
//
// fn_qsa_tile8_union: the block union of 8 consecutive rows (one tile). Row r keeps the blocks key / 4 of its keys
// (IDS[r][4 j] / 4 when SPR[r], else 4 j / 4, for 4 j < NKR[r]): 512 selected blocks and the open block of its 0 .. 3
// tail keys, or every block of a dense row. U_IDS[t][..] lists the union in ascending block order, U_MASK[t][..] has
// bit q set when row 8 t + q keeps the block, U_CNT[t] is the count (<= 8 x 513 = UW). The union of a row's blocks
// with the causal rule key <= pos0 + r is exactly its key set. A window of 16384 blocks is a byte mask in SLM (16 KiB):
// local atomic_or per (row, block), then an ordered compaction (thread i owns blocks 64 i .. 64 i + 63).
// Grid: ((R + 7) / 8), WG = 256.
//
// fn_attn_prefill_tile8_int8: the one-pass attention of 8 rows x the GQA = 8 query heads of KV head hk (64 query
// vectors), each key tile read from memory once for all of them. `dense` != 0: row r has keys 0 .. pos0 + r (U_* are
// not read). Else the keys of tile t are the blocks of its union, key 4 u + i visible to row q when bit q of U_MASK and
// key <= pos0 + r. Rows past R see no key and are not written. Same math as fn_attn_prefill_gqa8_int8 (log2 units,
// KS * log2(e) / 16, pv = p * VS as hi + lo bf16, rbf(o / l) * sigmoid(gate)). Sub-group s = (head h = s >> 1, half
// dh = s & 1): A tiles of Q are its 8 rows (M) x 16 dims; it owns dims 128 dh .. 128 dh + 127 of head h. A tile of 16
// keys (lane n holds key n):
//   1. Load: sub-group s reads dims 16 s .. 16 s + 15 of key `lane` (K and V, 16 bytes each) one tile ahead and
//      stores them as bf16 in SLM: K as B tiles [dim tile][dword][key], V^T as B tiles [dim tile][key pair][dim]
//      (stride 17: lanes write distinct banks). Two buffers: one barrier pair a tile.
//   2. S_dh[8 rows][16 keys] = Q . K^T over the sub-group's 128 dims: 8 DPAS. The two halves meet in SLM; each
//      sub-group adds them (the same sum in both), masks, scales and runs the online softmax of its head (m uniform,
//      l a lane partial, both in registers).
//   3. P (8 rows x 16 keys) is already the A tile layout of P . V: pv = p * VS as hi and lo bf16, O[8 rows][16 dims]
//      += 2 DPAS per 16 dims, 8 dim tiles: 16 DPAS, accumulators 8 x float8.
// Grid: ((R + 7) / 8, NKV), WG = 256. Work-group x runs tile T - 1 - x (the longest causal rows first). SLM 41.6 KiB.

#define UW 4104    // union slots of a tile: 8 rows x (512 blocks and the open block)
#define UWIN 16384 // blocks of one union window (a byte each in SLM)
#define VDS 17     // dwords of one (dim tile, key pair) row of the V^T tile: 16 dims and a pad

// 8 dwords of one B tile from a 16-byte int8 row: dword p holds codes 2p (low half) and 2p + 1.
INLINE uint8 i8_pairs(uint4 w) { return as_uint8(k_tile(w)); }

// Grid: ((R + 15) / 16, (complete_max + 255) / 256), WG = 256. See the head of this section.
KERNEL(256) void fn_qsa_scores_xmx_int8(global const ushort *IQ, global const char *POOLED, global const float *PSC,
                                        int pos0, global float *SC, int NB, int R) {
  local ushort qs[8 * 64 * 16];  // [k-step][row * 4 + head][16 dims] bf16: A tiles of 8 (row, head) pairs
  local uint ks[8 * 4 * 8 * 16]; // [k-step][block group][dword][block]: B tiles of 16 blocks
  const int r0 = get_group_id(0) * 16, lid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (r0 >= R) return;
  const int m_rows = min(16, R - r0);
  const int complete_max = (pos0 + r0 + m_rows) / 4;
  const int b_lo = get_group_id(1) * 256;
  if (complete_max <= 512 || b_lo >= complete_max) return;
  {
    // thread: row lid >> 4, head (lid >> 2) & 3, dims 32 (lid & 3) .. + 31 (k-steps 2 (lid & 3) and + 1)
    const int row = lid >> 4, hd = (lid >> 2) & 3, dq = (lid & 3) * 32;
    uint16 v = (uint16)(0);
    if (row < m_rows) v = vload16(0, (global const uint *)(IQ + ((long)(r0 + row) * 512 + hd * 128 + dq)));
    local uint *dst = (local uint *)qs;
    const int pair = row * 4 + hd, i0 = dq >> 4;
    vstore8(v.lo, 0, dst + (i0 * 64 + pair) * 8);
    vstore8(v.hi, 0, dst + ((i0 + 1) * 64 + pair) * 8);
  }
  const int g = sg & 3, mt = sg >> 2;
  for (int st = 0; st < 4; st++) {
    const int bt = b_lo + st * 64;
    if (bt >= complete_max) break;
    barrier(CLK_LOCAL_MEM_FENCE); // IQ staged (first sub-tile), the last sub-tile's B tiles read
    {
      // thread: block lid >> 2 of the sub-tile, dims 32 (lid & 3) .. + 31
      const int bl = lid >> 2, qq = lid & 3, b = bt + bl;
      uint8 w = (uint8)(0);
      if (b < complete_max) w = vload8(0, (global const uint *)(POOLED + (long)b * 128 + qq * 32));
      const uint8 p0 = i8_pairs(w.lo), p1 = i8_pairs(w.hi);
      local uint *k0 = ks + ((2 * qq) * 4 + (bl >> 4)) * 128 + (bl & 15);
      local uint *k1 = ks + ((2 * qq + 1) * 4 + (bl >> 4)) * 128 + (bl & 15);
      UNROLL for (int p = 0; p < 8; p++) {
        k0[p * 16] = p0[p];
        k1[p * 16] = p1[p];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    UNROLL for (int i = 0; i < 8; i++) {
      local const uint *kb = ks + (i * 4 + g) * 128 + lane;
      uint8 bw;
      UNROLL for (int p = 0; p < 8; p++) bw[p] = kb[p * 16];
      local const ushort *qa = qs + (i * 64 + mt * 16) * 16 + lane;
      ushort8 a0, a1;
      UNROLL for (int m = 0; m < 8; m++) {
        a0[m] = qa[m * 16];
        a1[m] = qa[(8 + m) * 16];
      }
      c0 = DPAS(a0, bw, c0);
      c1 = DPAS(a1, bw, c1);
    }
    const int b = bt + g * 16 + lane;
    const float scale = b < complete_max ? PSC[b] * 0.08838834764831845f : 0.0f; // 1 / sqrt(128)
    UNROLL for (int rr = 0; rr < 4; rr++) {
      const float8 c = rr < 2 ? c0 : c1;
      const int e = 4 * (rr & 1);
      float total = 0.0f;
      total += fmax(c[e], 0.0f);
      total += fmax(c[e + 1], 0.0f);
      total += fmax(c[e + 2], 0.0f);
      total += fmax(c[e + 3], 0.0f);
      const int r = r0 + mt * 4 + rr;
      const int complete_r = (pos0 + r + 1) / 4;
      if (r < R && complete_r > 512 && b < complete_r) SC[(long)r * NB + b] = total * scale;
    }
  }
}

// Grid: ((R + 7) / 8), WG = 256. See the head of this section.
KERNEL(256) void fn_qsa_tile8_union(global const int *IDS, global const int *NKR, global const int *SPR, int pos0, int R,
                                    global int *U_IDS, global uchar *U_MASK, global int *U_CNT) {
  local uint wm[UWIN / 4]; // byte k of word i: the rows that keep block w0 + 4 i + k
  local int tot[16];
  const int qt = get_group_id(0), lid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r0 = qt * 8, nr = min(8, R - r0);
  const int nb = (pos0 + r0 + nr + 3) / 4; // blocks 0 .. nb - 1 hold every key of the tile
  global int *uid = U_IDS + (long)qt * UW;
  global uchar *umk = U_MASK + (long)qt * UW;
  int base = 0;
  for (int w0 = 0; w0 < nb; w0 += UWIN) {
    for (int i = lid; i < UWIN / 4; i += 256) wm[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = 0; q < nr; q++) {
      const int r = r0 + q, sparse = SPR[r], nbk = (NKR[r] + 3) / 4;
      for (int j = lid; j < nbk; j += 256) {
        const int o = (sparse ? IDS[(long)r * IDW + 4 * j] : 4 * j) / 4 - w0;
        if (o >= 0 && o < UWIN) atomic_or(&wm[o >> 2], 1u << (((o & 3) << 3) + q));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint w[16];
    int cnt = 0;
    UNROLL for (int i = 0; i < 16; i++) {
      w[i] = wm[lid * 16 + i];
      cnt += ((w[i] & 0xffu) != 0) + ((w[i] & 0xff00u) != 0) + ((w[i] & 0xff0000u) != 0) + ((w[i] >> 24) != 0);
    }
    const int pre = sub_group_scan_exclusive_add(cnt);
    if (lane == 15) tot[sg] = pre + cnt;
    barrier(CLK_LOCAL_MEM_FENCE);
    int at = base + pre, all = 0;
    for (int s = 0; s < 16; s++) {
      const int x = tot[s];
      if (s < sg) at += x;
      all += x;
    }
    UNROLL for (int i = 0; i < 16; i++) {
      UNROLL for (int k = 0; k < 4; k++) {
        const uint m = (w[i] >> (8 * k)) & 0xffu;
        if (m != 0) {
          uid[at] = w0 + (lid * 16 + i) * 4 + k;
          umk[at] = (uchar)m;
          at++;
        }
      }
    }
    base += all;
    barrier(CLK_LOCAL_MEM_FENCE); // tot and wm are reused by the next window
  }
  if (lid == 0) U_CNT[qt] = base;
}

// The cache position of key k (0 .. 15) of tile t, or -1 past the tile's keys or when no row sees it; *mk = the rows
// (bit q) that see it.
INLINE int tile8_key(int dense, global const int *uid, global const uchar *umk, int ucnt, int t, int k, int kmax,
                     int first, int nr, uint *mk) {
  int pos = -1;
  uint m = 0u;
  if (dense) {
    pos = t * 16 + k;
    m = 0xffu;
  } else {
    const int u = 4 * t + (k >> 2);
    if (u < ucnt) {
      pos = uid[u] * 4 + (k & 3);
      m = umk[u];
    }
  }
  if (pos > kmax) pos = -1;
  // causal: row q sees pos when pos <= first + q (first = pos0 + 8 t of the tile's first row)
  const int qmin = max(pos - first, 0);
  m = pos < 0 ? 0u : (m & (0xffu << qmin) & ((1u << nr) - 1u));
  *mk = m;
  return m != 0u ? pos : -1; // a key that no row sees is not read: zero codes and scales
}

// Grid: ((R + 7) / 8, NKV), WG = 256. See the head of this section.
KERNEL(256) void fn_attn_prefill_tile8_int8(global const ushort *Q, global const char *KC, global const float *KS,
                                            global const char *VC, global const float *VS, global const int *U_IDS,
                                            global const uchar *U_MASK, global const int *U_CNT,
                                            global const ushort *P, global ushort *AG, int pos0, int dense, int R,
                                            int NQ, int NKV, int PW) {
  local uint kd[2][16 * 8 * 16];  // [buffer][dim tile][dword][key]: B tiles of Q . K^T
  local uint vd[2][16 * 8 * VDS]; // [buffer][dim tile][key pair][dim]: B tiles of P . V
  local float sx[8 * 2 * 8 * 16]; // [head][half][row][key]: the two halves of Q . K^T
  local float ksc[2][16], vsc[2][16];
  local uint kmk[2][16];
  const int qt = get_num_groups(0) - 1 - get_group_id(0), hk = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int r0 = qt * 8, nr = min(8, R - r0);
  const int first = pos0 + r0, kmax = first + nr - 1; // the tile's first row and the last key any row sees
  const int h = sg >> 1, dh = sg & 1, qh = hk * GQA + h;
  const bool live = h < GQA;
  global const int *uid = U_IDS + (long)qt * UW;
  global const uchar *umk = U_MASK + (long)qt * UW;
  const int ucnt = dense ? 0 : U_CNT[qt];
  const int nt = dense ? (kmax + 16) / 16 : (ucnt + 3) / 4;

  // A tiles of Q: tile i is dims 128 dh + 16 i .., row q of the tile in element q
  ushort8 qa[8];
  UNROLL for (int i = 0; i < 8; i++) {
    UNROLL for (int q = 0; q < 8; q++) {
      qa[i][q] = (live && q < nr) ? Q[((long)(r0 + q) * NQ + qh) * 256 + dh * 128 + i * 16 + lane] : (ushort)0;
    }
  }

  // this lane's key of the next tile: dims 16 sg .. 16 sg + 15 of K and V, the scales and the row mask
  uint4 kw = (uint4)(0), vw = (uint4)(0);
  float s_k = 0.0f, s_v = 0.0f;
  uint mk = 0u;
#define TILE8_LOAD(T)                                                                                                  \
  {                                                                                                                    \
    const int pos = tile8_key(dense, uid, umk, ucnt, (T), lane, kmax, first, nr, &mk);                                  \
    kw = (uint4)(0), vw = (uint4)(0), s_k = 0.0f, s_v = 0.0f;                                                          \
    if (pos >= 0) {                                                                                                    \
      const long kv = (long)pos * NKV + hk;                                                                            \
      kw = *(global const uint4 *)(KC + kv * 256 + sg * 16);                                                           \
      vw = *(global const uint4 *)(VC + kv * 256 + sg * 16);                                                           \
      if (sg == 0) s_k = KS[kv] * (LOG2E / 16.0f);                                                                     \
      if (sg == 1) s_v = VS[kv];                                                                                       \
    }                                                                                                                  \
  }
  // store the loaded key into buffer B: K pairs of dims, V^T pairs of keys (even lane: low halves, odd: high halves)
#define TILE8_STORE(B)                                                                                                 \
  {                                                                                                                    \
    const uint8 kp = i8_pairs(kw);                                                                                     \
    UNROLL for (int p = 0; p < 8; p++) kd[B][(sg * 8 + p) * 16 + lane] = kp[p];                                        \
    const uint4 other = (uint4)(intel_sub_group_shuffle_xor(vw.s0, 1), intel_sub_group_shuffle_xor(vw.s1, 1),         \
                                intel_sub_group_shuffle_xor(vw.s2, 1), intel_sub_group_shuffle_xor(vw.s3, 1));         \
    const bool odd = (lane & 1) != 0;                                                                                  \
    const uint4 lo = odd ? other : vw, hi = odd ? vw : other;                                                          \
    const uint2 lw = odd ? lo.s23 : lo.s01, hw = odd ? hi.s23 : hi.s01;                                                \
    local uint *vrow = vd[B] + (sg * 8 + (lane >> 1)) * VDS + (odd ? 8 : 0);                                           \
    UNROLL for (int e = 0; e < 8; e++) {                                                                               \
      const uint a = e < 4 ? lw.s0 : lw.s1, c = e < 4 ? hw.s0 : hw.s1;                                                 \
      vrow[e] = (uint)i8bf(a, e & 3) | ((uint)i8bf(c, e & 3) << 16);                                                   \
    }                                                                                                                  \
    if (sg == 0) {                                                                                                     \
      ksc[B][lane] = s_k;                                                                                              \
      kmk[B][lane] = mk;                                                                                               \
    }                                                                                                                  \
    if (sg == 1) vsc[B][lane] = s_v;                                                                                   \
  }

  float8 o[8];
  UNROLL for (int j = 0; j < 8; j++) o[j] = (float8)(0.0f);
  float8 m = (float8)(-INFINITY), l = (float8)(0.0f); // m: row maxima (uniform); l: lane partial sums
  if (nt > 0) {
    TILE8_LOAD(0);
    TILE8_STORE(0);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int t = 0; t < nt; t++) {
    const int b = t & 1;
    if (t + 1 < nt) TILE8_LOAD(t + 1);
    // 2. this half's Q . K^T
    float8 s = (float8)(0.0f);
    UNROLL for (int i = 0; i < 8; i++) {
      local const uint *kb = kd[b] + (dh * 8 + i) * 128 + lane;
      uint8 bw;
      UNROLL for (int p = 0; p < 8; p++) bw[p] = kb[p * 16];
      s = DPAS(qa[i], bw, s);
    }
    local float *mine = sx + ((h * 2 + dh) * 8) * 16 + lane;
    UNROLL for (int q = 0; q < 8; q++) mine[q * 16] = s[q];
    if (t + 1 < nt) {
      if (b == 0) TILE8_STORE(1) else TILE8_STORE(0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    local const float *their = sx + ((h * 2 + (dh ^ 1)) * 8) * 16 + lane;
    const float ks_l = ksc[b][lane], vs_l = vsc[b][lane];
    const uint mk_l = kmk[b][lane];
    float8 al;
    ushort8 phi, plo;
    UNROLL for (int q = 0; q < 8; q++) {
      const bool v = ((mk_l >> q) & 1u) != 0;
      const float x = v ? (s[q] + their[q * 16]) * ks_l : -INFINITY;
      const float mn = fmax(m[q], sub_group_reduce_max(x));
      const float a = m[q] == -INFINITY ? 0.0f : native_exp2(m[q] - mn);
      const float p = v ? native_exp2(x - mn) : 0.0f;
      l[q] = fma(l[q], a, p);
      m[q] = mn;
      al[q] = a;
      const float pv = p * vs_l;
      const ushort hi = to_bf(pv);
      phi[q] = hi;
      plo[q] = to_bf(pv - bf(hi));
    }
    // 3. O += P . V over this half's 8 dim tiles, rows rescaled first
    UNROLL for (int j = 0; j < 8; j++) {
      local const uint *vb = vd[b] + (dh * 8 + j) * 8 * VDS + lane;
      uint8 bw;
      UNROLL for (int p = 0; p < 8; p++) bw[p] = vb[p * VDS];
      o[j] *= al;
      o[j] = DPAS(phi, bw, o[j]);
      o[j] = DPAS(plo, bw, o[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#undef TILE8_LOAD
#undef TILE8_STORE

  if (!live) return;
  UNROLL for (int q = 0; q < 8; q++) {
    const float lt = sub_group_reduce_add(l[q]);
    if (q < nr) {
      const float inv = lt > 0.0f ? (1.0f / lt) : 0.0f;
      const long r = r0 + q;
      global const ushort *gate = P + r * PW + qh * 512 + 256 + dh * 128 + lane;
      global ushort *out = AG + (r * NQ + qh) * 256 + dh * 128 + lane;
      UNROLL for (int j = 0; j < 8; j++) out[j * 16] = to_bf(rbf(o[j][q] * inv) * tf_sigmoid(bf(gate[j * 16])));
    }
  }
}

// ---- WP-K13d1 QSA v3: Single-launch top-512 block selector (fn_qsa_topk512_select) ----
//
// Replaces the 4-launch qsa_fast_{hist,collect,refine,emit} chain on XPU_ATTN_PREFILL=1 tiles (up to 512 rows/tile).
// Uses order-preserving IEEE-754 float keys (matching fn_ctrl_fast.cl::qsa_order_key) and 100% SLM scratch (24 KiB,
// zero global scratch buffers). When <= 2048 blocks pass the coarse 11-bit threshold (99.9%+ of real queries), the
// remaining radix refinement, deterministic ascending-block tie-break, and ascending output sort complete in only 2
// coalesced uint4 DRAM scans. When > 2048 blocks share the winning coarse bin (or when the 512th cutoff falls in bin 0
// with zeros/negatives), the fallback finishes the exact radix passes and streams ascending selected blocks into IDS.
// Output contract matches fn_qsa_select / fn_qsa_fast_emit bit-for-bit:
//   - comp <= 512: NKR[r] = pos0 + r + 1, SPR[r] = 0 (IDS untouched)
//   - comp >  512: IDS[r][4*j..4*j+3] = 4*b..4*b+3 for the 512 selected blocks in ascending block order,
//                  IDS[r][2048..2048+tail-1] = 4*comp..end-1, NKR[r] = 2048 + tail, SPR[r] = 1.
// Grid: (R), WG = 256 (16 sub-groups).

INLINE uint qsa512_key(uint bits) { return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); }

INLINE uint qsa512_bin(uint key) { return (key & 0x80000000u) ? ((key >> 20) & 0x7FFu) : 0u; }

// Pair-aggregated SLM histogram increment. Every lane in the subgroup must call; inactive lanes pass 0xFFFFFFFFu.
INLINE void qsa512_hist1(local uint *hist, uint bin) {
  const uint lane = (uint)get_sub_group_local_id();
  const uint nb = intel_sub_group_shuffle_xor(bin, 1);
  if (bin != 0xFFFFFFFFu) {
    if (nb == bin) {
      if ((lane & 1u) == 0u) atomic_add(hist + bin, 2u);
    } else {
      atomic_inc(hist + bin);
    }
  }
}

KERNEL(256) void fn_qsa_topk512_select(global const float *restrict SC, int pos0, global int *restrict IDS,
                                       global int *restrict NKR, global int *restrict SPR, int NB) {
  local uint hist[2048];      // 8 KiB: radix histogram, then final 512 indices (fast path)
  local uint cand_keys[2048]; // 8 KiB: collected candidate order keys (fast path)
  local int cand_g[2048];     // 8 KiB: collected candidate block ids / tie bitonic sort
  local uint sg_cnt[16];
  local uint sg_eq_cnt[16];
  local uint win_bin_s;
  local uint prefix_s;
  local uint rem_need_s;
  local uint hi_total_s;
  local uint cand_cnt_s;
  local uint total_gt_s;
  local uint blk_any_s;

  const int r = get_group_id(0);
  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int end = pos0 + r + 1;
  const int comp = end / 4;
  if (comp <= 512) {
    if (lid == 0) {
      NKR[r] = end;
      SPR[r] = 0;
    }
    return;
  }

  global const float *row = SC + (long)r * NB;
  global int *out = IDS + (long)r * IDW;
  if (lid < 4) {
    const int tail = 4 * comp + lid;
    if (tail < end) out[512 * 4 + lid] = tail;
  }
  if (lid == 0) {
    NKR[r] = 512 * 4 + (end - 4 * comp);
    SPR[r] = 1;
    win_bin_s = 0u;
    prefix_s = 0u;
    rem_need_s = 512u;
    hi_total_s = 0u;
    cand_cnt_s = 0u;
  }

  // Pass 0 (Scan #1): 11-bit coarse histogram (2048 bins) via coalesced uint4 loads.
  UNROLL for (int i = 0; i < 8; i++) hist[i * 256 + lid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  const bool aligned4 = ((NB & 3) == 0);
  const int n4 = comp >> 2;
  if (aligned4) {
    global const uint4 *row4 = (global const uint4 *)row;
    const int nwave = (n4 + 255) >> 8;
    for (int w = 0; w < nwave; w++) {
      const int idx4 = w * 256 + lid;
      const uint act = (uint)(idx4 < n4);
      const uint4 v = act ? row4[idx4] : (uint4)(0u);
      qsa512_hist1(hist, act ? qsa512_bin(qsa512_key(v.x)) : 0xFFFFFFFFu);
      qsa512_hist1(hist, act ? qsa512_bin(qsa512_key(v.y)) : 0xFFFFFFFFu);
      qsa512_hist1(hist, act ? qsa512_bin(qsa512_key(v.z)) : 0xFFFFFFFFu);
      qsa512_hist1(hist, act ? qsa512_bin(qsa512_key(v.w)) : 0xFFFFFFFFu);
    }
    const int tail = (n4 << 2) + lid;
    const uint ta = (uint)(tail < comp);
    const uint tb = ta ? as_uint(row[tail]) : 0u;
    qsa512_hist1(hist, ta ? qsa512_bin(qsa512_key(tb)) : 0xFFFFFFFFu);
  } else {
    const int nwave = (comp + 255) >> 8;
    for (int w = 0; w < nwave; w++) {
      const int g = w * 256 + lid;
      const uint act = (uint)(g < comp);
      const uint b = act ? as_uint(row[g]) : 0u;
      qsa512_hist1(hist, act ? qsa512_bin(qsa512_key(b)) : 0xFFFFFFFFu);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Descending prefix sum over 2048 coarse bins (8 descending bins per thread).
  uint bin8_sum = 0u;
  const int b_start = 2047 - lid * 8;
  UNROLL for (int k = 0; k < 8; k++) bin8_sum += hist[b_start - k];
  const uint in_sg0 = sub_group_scan_exclusive_add(bin8_sum);
  if (lane == 15) sg_cnt[sg] = in_sg0 + bin8_sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    const uint sv = sg_cnt[lane];
    sg_cnt[lane] = sub_group_scan_exclusive_add(sv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint acc0 = sg_cnt[sg] + in_sg0;
  if (acc0 < 512u && acc0 + bin8_sum >= 512u) {
    uint cur = acc0;
    for (int k = 0; k < 8; k++) {
      const uint bin = (uint)(b_start - k);
      const uint c = hist[bin];
      if (cur < 512u && cur + c >= 512u) {
        win_bin_s = bin;
        prefix_s = bin > 0u ? ((0x800u | bin) << 20) : 0u;
        rem_need_s = bin > 0u ? (512u - cur) : 512u;
        hi_total_s = cur + c;
        break;
      }
      cur += c;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint win_bin = win_bin_s;
  const uint thresh_hi = prefix_s;
  const uint n_hi_tot = hi_total_s;
  const int pass_n = (win_bin > 0u) ? 2 : 3;

  // Fast path: <= 2048 blocks pass thresh_hi -> Scan #2 collects into SLM, then pure-SLM radix + bitonic sort.
  if (n_hi_tot <= 2048u) {
    uint my = 0u;
    if (aligned4) {
      global const uint4 *row4 = (global const uint4 *)row;
      for (int idx4 = lid; idx4 < n4; idx4 += 256) {
        const uint4 v = row4[idx4];
        my += (uint)(qsa512_key(v.x) >= thresh_hi) + (uint)(qsa512_key(v.y) >= thresh_hi) +
              (uint)(qsa512_key(v.z) >= thresh_hi) + (uint)(qsa512_key(v.w) >= thresh_hi);
      }
      const int tail = (n4 << 2) + lid;
      if (tail < comp && qsa512_key(as_uint(row[tail])) >= thresh_hi) my += 1u;
    } else {
      for (int g = lid; g < comp; g += 256) {
        if (qsa512_key(as_uint(row[g])) >= thresh_hi) my += 1u;
      }
    }
    const uint in_sg = sub_group_scan_exclusive_add(my);
    if (lane == 15) sg_cnt[sg] = in_sg + my;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint sv = sg_cnt[lane];
      const uint ex = sub_group_scan_exclusive_add(sv);
      sg_cnt[lane] = ex;
      if (lane == 15) cand_cnt_s = min(ex + sv, 2048u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint slot = sg_cnt[sg] + in_sg;
    if (aligned4) {
      global const uint4 *row4 = (global const uint4 *)row;
      for (int idx4 = lid; idx4 < n4; idx4 += 256) {
        const uint4 v = row4[idx4];
        const int g0 = idx4 << 2;
        const uint k0 = qsa512_key(v.x), k1 = qsa512_key(v.y), k2 = qsa512_key(v.z), k3 = qsa512_key(v.w);
        if (k0 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k0; cand_g[slot] = g0 + 0; } slot++; }
        if (k1 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k1; cand_g[slot] = g0 + 1; } slot++; }
        if (k2 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k2; cand_g[slot] = g0 + 2; } slot++; }
        if (k3 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k3; cand_g[slot] = g0 + 3; } slot++; }
      }
      const int tail = (n4 << 2) + lid;
      if (tail < comp) {
        const uint kt = qsa512_key(as_uint(row[tail]));
        if (kt >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = kt; cand_g[slot] = tail; } slot++; }
      }
    } else {
      for (int g = lid; g < comp; g += 256) {
        const uint kg = qsa512_key(as_uint(row[g]));
        if (kg >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = kg; cand_g[slot] = g; } slot++; }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int nc = (int)cand_cnt_s;
    uint cur_prefix = thresh_hi;
    uint need = rem_need_s;

    // Pure-SLM radix refinement: 2 x 10-bit passes (win_bin > 0), or 11+11+10-bit passes (win_bin == 0).
    for (int pass = 0; pass < pass_n; pass++) {
      const bool wide11 = (pass_n == 3 && pass < 2);
      const int shift = (pass_n == 2) ? (pass == 0 ? 10 : 0) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
      const uint pmask = (pass_n == 2) ? (pass == 0 ? 0xFFF00000u : 0xFFFFFC00u)
                                       : (pass == 0 ? 0x00000000u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u));
      const uint bmask = wide11 ? 0x7FFu : 0x3FFu;
      const int per_t = wide11 ? 8 : 4;
      for (int i = 0; i < per_t; i++) hist[i * 256 + lid] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);

      for (int i = lid; i < nc; i += 256) {
        const uint k = cand_keys[i];
        if ((k & pmask) == cur_prefix) atomic_inc(&hist[(k >> shift) & bmask]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      uint b_sum = 0u;
      const int bs = (wide11 ? 2047 : 1023) - lid * per_t;
      for (int k = 0; k < per_t; k++) b_sum += hist[bs - k];
      const uint isg = sub_group_scan_exclusive_add(b_sum);
      if (lane == 15) sg_cnt[sg] = isg + b_sum;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (sg == 0) {
        const uint sv = sg_cnt[lane];
        sg_cnt[lane] = sub_group_scan_exclusive_add(sv);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint a = sg_cnt[sg] + isg;
      if (a < need && a + b_sum >= need) {
        uint cur = a;
        for (int k = 0; k < per_t; k++) {
          const uint bin = (uint)(bs - k);
          const uint c = hist[bin];
          if (cur < need && cur + c >= need) {
            prefix_s = cur_prefix | (bin << shift);
            rem_need_s = need - cur;
            break;
          }
          cur += c;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      cur_prefix = prefix_s;
      need = rem_need_s;
    }

    // Partition SLM candidates into strictly greater (hist[0..n_gt-1]) and equal (hist[2047-k]).
    if (lid == 0) {
      total_gt_s = 0u;
      cand_cnt_s = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = lid; i < nc; i += 256) {
      const uint k = cand_keys[i];
      const int g = cand_g[i];
      if (k > cur_prefix) {
        const uint s = atomic_inc(&total_gt_s);
        if (s < 512u) hist[s] = (uint)g;
      } else if (k == cur_prefix) {
        const uint s = atomic_inc(&cand_cnt_s);
        if (s < 2048u) hist[2047u - s] = (uint)g;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n_gt = min(total_gt_s, 512u);
    const uint n_eq = min(cand_cnt_s, 2048u);
    const uint need_eq = (n_gt < 512u) ? (512u - n_gt) : 0u;

    if (need_eq > 0u) {
      if (n_eq <= need_eq) {
        for (uint i = (uint)lid; i < n_eq; i += 256u) hist[n_gt + i] = hist[2047u - i];
      } else {
        uint n_pow2 = 512u;
        if (n_eq > 512u) n_pow2 = 1024u;
        if (n_eq > 1024u) n_pow2 = 2048u;
        for (uint i = (uint)lid; i < n_pow2; i += 256u) cand_g[i] = (i < n_eq) ? (int)hist[2047u - i] : 0x7FFFFFFF;
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint half_n = n_pow2 >> 1;
        for (uint k = 2u; k <= n_pow2; k <<= 1) {
          for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint p = (uint)lid; p < half_n; p += 256u) {
              const uint lo = p & (j - 1u);
              const uint i1 = ((p - lo) << 1) + lo;
              const uint i2 = i1 + j;
              const int v1 = cand_g[i1];
              const int v2 = cand_g[i2];
              const bool asc = ((i1 & k) == 0u);
              if ((v1 > v2) == asc) {
                cand_g[i1] = v2;
                cand_g[i2] = v1;
              }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
          }
        }
        for (uint i = (uint)lid; i < need_eq; i += 256u) hist[n_gt + i] = (uint)cand_g[i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Bitonic sort final 512 selected block IDs in ascending order.
    for (uint k = 2u; k <= 512u; k <<= 1) {
      for (uint j = k >> 1; j > 0u; j >>= 1) {
        const uint lo = (uint)lid & (j - 1u);
        const uint i1 = (((uint)lid - lo) << 1) + lo;
        const uint i2 = i1 + j;
        const uint v1 = hist[i1];
        const uint v2 = hist[i2];
        const bool asc = ((i1 & k) == 0u);
        if ((v1 > v2) == asc) {
          hist[i1] = v2;
          hist[i2] = v1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
    const int b0 = (int)hist[lid];
    const int b1 = (int)hist[lid + 256];
    vstore4((int4)(4 * b0, 4 * b0 + 1, 4 * b0 + 2, 4 * b0 + 3), lid, out);
    vstore4((int4)(4 * b1, 4 * b1 + 1, 4 * b1 + 2, 4 * b1 + 3), lid + 256, out);
    return;
  }

  // Fallback path (> 2048 blocks pass thresh_hi): exact DRAM radix passes + ordered deterministic emission.
  uint cur_prefix = thresh_hi;
  uint need = rem_need_s;
  for (int pass = 0; pass < pass_n; pass++) {
    const bool wide11 = (pass_n == 3 && pass < 2);
    const int shift = (pass_n == 2) ? (pass == 0 ? 10 : 0) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
    const uint pmask = (pass_n == 2) ? (pass == 0 ? 0xFFF00000u : 0xFFFFFC00u)
                                     : (pass == 0 ? 0x00000000u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u));
    const uint bmask = wide11 ? 0x7FFu : 0x3FFu;
    const int per_t = wide11 ? 8 : 4;
    for (int i = 0; i < per_t; i++) hist[i * 256 + lid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (aligned4) {
      global const uint4 *row4 = (global const uint4 *)row;
      for (int idx4 = lid; idx4 < n4; idx4 += 256) {
        const uint4 v = row4[idx4];
        const uint k0 = qsa512_key(v.x), k1 = qsa512_key(v.y), k2 = qsa512_key(v.z), k3 = qsa512_key(v.w);
        if ((k0 & pmask) == cur_prefix) atomic_inc(&hist[(k0 >> shift) & bmask]);
        if ((k1 & pmask) == cur_prefix) atomic_inc(&hist[(k1 >> shift) & bmask]);
        if ((k2 & pmask) == cur_prefix) atomic_inc(&hist[(k2 >> shift) & bmask]);
        if ((k3 & pmask) == cur_prefix) atomic_inc(&hist[(k3 >> shift) & bmask]);
      }
      const int tail = (n4 << 2) + lid;
      if (tail < comp) {
        const uint kt = qsa512_key(as_uint(row[tail]));
        if ((kt & pmask) == cur_prefix) atomic_inc(&hist[(kt >> shift) & bmask]);
      }
    } else {
      for (int g = lid; g < comp; g += 256) {
        const uint kg = qsa512_key(as_uint(row[g]));
        if ((kg & pmask) == cur_prefix) atomic_inc(&hist[(kg >> shift) & bmask]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint b_sum = 0u;
    const int bs = (wide11 ? 2047 : 1023) - lid * per_t;
    for (int k = 0; k < per_t; k++) b_sum += hist[bs - k];
    const uint isg = sub_group_scan_exclusive_add(b_sum);
    if (lane == 15) sg_cnt[sg] = isg + b_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint sv = sg_cnt[lane];
      sg_cnt[lane] = sub_group_scan_exclusive_add(sv);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint a = sg_cnt[sg] + isg;
    if (a < need && a + b_sum >= need) {
      uint cur = a;
      for (int k = 0; k < per_t; k++) {
        const uint bin = (uint)(bs - k);
        const uint c = hist[bin];
        if (cur < need && cur + c >= need) {
          prefix_s = cur_prefix | (bin << shift);
          rem_need_s = need - cur;
          break;
        }
        cur += c;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cur_prefix = prefix_s;
    need = rem_need_s;
  }

  uint my_gt = 0u;
  for (int g = lid; g < comp; g += 256) {
    if (qsa512_key(as_uint(row[g])) > cur_prefix) my_gt += 1u;
  }
  my_gt = sub_group_reduce_add(my_gt);
  if (lane == 0) sg_cnt[sg] = my_gt;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    const uint t = sub_group_reduce_add(sg_cnt[lane]);
    if (lane == 0) total_gt_s = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint need_eq = (total_gt_s < 512u) ? (512u - total_gt_s) : 0u;

  uint run_out = 0u;
  uint run_eq = 0u;
  for (int g_base = 0; g_base < comp && run_out < 512u; g_base += 256) {
    const int g = g_base + lid;
    const uint key = (g < comp) ? qsa512_key(as_uint(row[g])) : 0u;
    const uint is_gt = (g < comp && key > cur_prefix) ? 1u : 0u;
    const uint is_eq = (g < comp && key == cur_prefix) ? 1u : 0u;

    if (lid == 0) blk_any_s = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_group_any(is_gt | is_eq)) {
      if (lane == 0) blk_any_s = 1u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (blk_any_s == 0u) continue;

    const uint eq_in_sg = sub_group_scan_exclusive_add(is_eq);
    const uint eq_tot_sg = sub_group_reduce_add(is_eq);
    if (lane == 0) sg_eq_cnt[sg] = eq_tot_sg;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint v = sg_eq_cnt[lane];
      const uint ex = sub_group_scan_exclusive_add(v);
      sg_eq_cnt[lane] = ex;
      if (lane == 15) hist[0] = ex + v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint eq_rank = run_eq + sg_eq_cnt[sg] + eq_in_sg;
    const uint is_sel = (is_gt || (is_eq && eq_rank < need_eq)) ? 1u : 0u;

    const uint sel_in_sg = sub_group_scan_exclusive_add(is_sel);
    const uint sel_tot_sg = sub_group_reduce_add(is_sel);
    if (lane == 0) sg_cnt[sg] = sel_tot_sg;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint v = sg_cnt[lane];
      const uint ex = sub_group_scan_exclusive_add(v);
      sg_cnt[lane] = ex;
      if (lane == 15) hist[1] = ex + v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint slot = run_out + sg_cnt[sg] + sel_in_sg;
    if (is_sel && slot < 512u) {
      vstore4((int4)(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3), (int)slot, out);
    }
    run_eq += hist[0];
    run_out += hist[1];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---- WP-K14a: QSA v4 1-barrier double-buffered 256B block-IO tile8 attention ----
#define QSA4_KT 2048
#define QSA4_VT 2048
#define QSA4_XT 2048

INLINE void qsa4_tile8_body(
    const int pv_split,
    global const ushort *Q, global const char *KC, global const float *KS,
    global const char *VC, global const float *VS, global const int *U_IDS,
    global const uchar *U_MASK, global const int *U_CNT,
    global const ushort *P, global ushort *AG,
    int pos0, int dense, int R, int NQ, int NKV, int PW,
    local uint *k_slm, local uint *v_slm, local float *x_slm) {
  const int qt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
  const int hk = (int)get_group_id(1);
  const int sg = (int)get_sub_group_id();
  const int lane = (int)get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int r0 = qt * 8, nr = min(8, R - r0);
  if (nr <= 0) return;
  const int first = pos0 + r0, kmax = first + nr - 1;
  const uint inv_rows = (0xFFu << nr) & 0xFFu;
  const int h = sg >> 1, dh = sg & 1, qh = hk * GQA + h;
  const int vh = sg >> 3, vp = sg & 7;
  const bool hvalid = (h < GQA);
  global const int *uid = U_IDS + (long)qt * UW;
  global const uchar *umk = U_MASK + (long)qt * UW;
  const int ucnt = dense ? 0 : U_CNT[qt];
  const int nt = dense ? (kmax + 16) / 16 : (ucnt + 3) / 4;

  short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
  short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
  if (hvalid) {
    #define QSA4_LD_Q(QR) if ((QR) < nr) { \
      const ushort8 _qv = intel_sub_group_block_read_us8(Q + ((long)(r0 + (QR)) * NQ + qh) * 256 + dh * 128); \
      q0.s##QR = (short)_qv.s0; q1.s##QR = (short)_qv.s1; q2.s##QR = (short)_qv.s2; q3.s##QR = (short)_qv.s3; \
      q4.s##QR = (short)_qv.s4; q5.s##QR = (short)_qv.s5; q6.s##QR = (short)_qv.s6; q7.s##QR = (short)_qv.s7; \
    }
    QSA4_LD_Q(0) QSA4_LD_Q(1) QSA4_LD_Q(2) QSA4_LD_Q(3)
    QSA4_LD_Q(4) QSA4_LD_Q(5) QSA4_LD_Q(6) QSA4_LD_Q(7)
    #undef QSA4_LD_Q
  }

  uint gw = 0u, gw_nxt = 0u;
  uchar mw = 0, mw_nxt = 0;
  if (!dense && ucnt > 0) {
    gw_nxt = intel_sub_group_block_read((global const uint *)uid);
    mw_nxt = intel_sub_group_block_read_uc(umk);
  }
  #define QSA4_TILE(J, TOK, AM) { \
    const int _j = (J); \
    int _pos = -1; \
    uint _m = 0u; \
    if (dense) { \
      _pos = _j * 16 + lane; \
      _m = 0xFFu; \
    } else { \
      if ((_j & 3) == 0) { \
        gw = gw_nxt; mw = mw_nxt; \
        const int _n = _j * 4 + 16; \
        if (_n < ucnt) { \
          gw_nxt = intel_sub_group_block_read((global const uint *)uid + _n); \
          mw_nxt = intel_sub_group_block_read_uc(umk + _n); \
        } \
      } \
      const uint _ix = (uint)(((_j & 3) << 2) + (lane >> 2)); \
      const uint _g = intel_sub_group_shuffle(gw, _ix); \
      const uint _mr = (uint)intel_sub_group_shuffle(mw, _ix); \
      if (_j * 4 + (lane >> 2) < ucnt) { \
        _pos = (int)(_g << 2) + (lane & 3); \
        _m = _mr; \
      } \
    } \
    if (_pos > kmax) _pos = -1; \
    const int _qmin = max(_pos - first, 0); \
    _m = _pos < 0 ? 0u : (_m & (0xFFu << _qmin) & ((1u << nr) - 1u)); \
    AM = _m; \
    TOK = _m != 0u ? _pos : -1; \
  }

  const long kv_tok = (long)NKV * 256;
  global const char *kc = KC + (long)hk * 256 + sg * 16;
  global const char *vc = VC + (long)hk * 256 + vh * 128;
  uint4 kr8 = (uint4)(0u);
  uchar8 va8 = (uchar8)(0), vb8 = (uchar8)(0);

  #define QSA4_LOAD_K(TL) { \
    if ((TL) >= 0) kr8 = vload4(0, (global const uint *)(kc + (long)(TL) * kv_tok)); \
  }
  #define QSA4_LOAD_V(TL) { \
    const int _ta = sub_group_broadcast((TL), 2 * vp); \
    const int _tb = sub_group_broadcast((TL), 2 * vp + 1); \
    va8 = (_ta >= 0) ? intel_sub_group_block_read_uc8((global const uchar *)(vc + (long)_ta * kv_tok)) : (uchar8)(0); \
    vb8 = (_tb >= 0) ? intel_sub_group_block_read_uc8((global const uchar *)(vc + (long)_tb * kv_tok)) : (uchar8)(0); \
  }
  #define QSA4_STORE_K(B) { \
    intel_sub_group_block_write8(k_slm + (B) * QSA4_KT + sg * 128, \
        as_uint8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(kr8))))); \
  }
  #define QSA4_STORE_V(B) { \
    local uint *_vs = v_slm + (B) * QSA4_VT + vh * 1024 + vp * 16; \
    const ushort8 _a = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(va8))); \
    const ushort8 _b = intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(vb8))); \
    intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_a.s0, _b.s0))); \
    intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_a.s1, _b.s1))); \
    intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_a.s2, _b.s2))); \
    intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_a.s3, _b.s3))); \
    intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_a.s4, _b.s4))); \
    intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_a.s5, _b.s5))); \
    intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_a.s6, _b.s6))); \
    intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_a.s7, _b.s7))); \
  }
  #define QSA4_KS(TL) (((TL) >= 0) ? (KS[(long)(TL) * NKV + hk] * (LOG2E / 16.0f)) : 0.0f)
  #define QSA4_VS(TL) (((TL) >= 0) ? VS[(long)(TL) * NKV + hk] : 0.0f)

  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
  float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
  float8 lp = (float8)(0.0f);
  float8 m_max = (float8)(-1e29f);

  if (nt > 0) {
    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    QSA4_TILE(0, t0, am0);
    QSA4_TILE(1, t1, am1);
    QSA4_TILE(2, t2, am2);
    QSA4_TILE(3, t3, am3);
    QSA4_LOAD_K(t0); QSA4_STORE_K(0);
    QSA4_LOAD_K(t1); QSA4_STORE_K(1);
    QSA4_LOAD_V(t0); QSA4_STORE_V(0);
    QSA4_LOAD_K(t2);
    QSA4_LOAD_V(t1);
    float ks0 = QSA4_KS(t0), ks1 = QSA4_KS(t1), ks2 = QSA4_KS(t2), ks3 = QSA4_KS(t3);
    float vs0 = QSA4_VS(t0), vs1 = QSA4_VS(t1), vs2 = QSA4_VS(t2), vs3 = QSA4_VS(t3);
    barrier(CLK_LOCAL_MEM_FENCE);

    local const uint *kqp = k_slm + 1024 * dh;
    local const uint *vqp = v_slm + 1024 * dh;
    local uint *xwp = (local uint *)(x_slm + sg * 128);
    local const uint *xrp = (local const uint *)(x_slm + (sg ^ 1) * 128);

    for (int i = 0; i < nt; ++i) {
      const int cur = i & 1;
      float8 sc = (float8)(0.0f);
      if (hvalid) {
        local const uint *kb = kqp + cur * QSA4_KT;
        #define QSA4_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
        QSA4_QK(0) QSA4_QK(1) QSA4_QK(2) QSA4_QK(3) QSA4_QK(4) QSA4_QK(5) QSA4_QK(6) QSA4_QK(7)
        #undef QSA4_QK
        intel_sub_group_block_write8(xwp + cur * QSA4_XT, as_uint8(sc));
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      QSA4_STORE_K(cur);
      QSA4_LOAD_K(t3);
      QSA4_STORE_V(cur ^ 1);
      QSA4_LOAD_V(t2);
      if (hvalid) {
        sc += as_float8(intel_sub_group_block_read8(xrp + cur * QSA4_XT));
        sc *= ks0;
        if (!dense || sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
          #define QSA4_MSK(RR) sc.s##RR = ((am0 >> (RR)) & 1u) ? sc.s##RR : -1e30f;
          QSA4_MSK(0) QSA4_MSK(1) QSA4_MSK(2) QSA4_MSK(3)
          QSA4_MSK(4) QSA4_MSK(5) QSA4_MSK(6) QSA4_MSK(7)
          #undef QSA4_MSK
        }
        const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                        (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
          float8 nm;
          nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
          nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
          nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
          nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
          const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
          m_max = nm;
          o0 *= al; o1 *= al; o2 *= al; o3 *= al;
          o4 *= al; o5 *= al; o6 *= al; o7 *= al;
          lp *= al;
        }
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        const float8 pv = p * vs0;
        const ushort8 phi_u = intel_convert_bfloat168_as_ushort8(pv);
        const short8 phi = as_short8(phi_u);
        local const uint *vb = vqp + cur * QSA4_VT;
        if (pv_split) {
          const float8 phi_f = (float8)(bf(phi_u.s0), bf(phi_u.s1), bf(phi_u.s2), bf(phi_u.s3),
                                        bf(phi_u.s4), bf(phi_u.s5), bf(phi_u.s6), bf(phi_u.s7));
          const short8 plo = as_short8(intel_convert_bfloat168_as_ushort8(pv - phi_f));
          #define QSA4_PVS(N) { \
            const int8 _vb = as_int8(intel_sub_group_block_read8(vb + 128 * N)); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(phi, _vb, o##N); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(plo, _vb, o##N); \
          }
          QSA4_PVS(0) QSA4_PVS(1) QSA4_PVS(2) QSA4_PVS(3) QSA4_PVS(4) QSA4_PVS(5) QSA4_PVS(6) QSA4_PVS(7)
          #undef QSA4_PVS
        } else {
          #define QSA4_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(phi, as_int8(intel_sub_group_block_read8(vb + 128 * N)), o##N);
          QSA4_PV(0) QSA4_PV(1) QSA4_PV(2) QSA4_PV(3) QSA4_PV(4) QSA4_PV(5) QSA4_PV(6) QSA4_PV(7)
          #undef QSA4_PV
        }
      }
      am0 = am1; am1 = am2; am2 = am3;
      t2 = t3;
      QSA4_TILE(i + 4, t3, am3);
      ks0 = ks1; ks1 = ks2; ks2 = ks3; ks3 = QSA4_KS(t3);
      vs0 = vs1; vs1 = vs2; vs2 = vs3; vs3 = QSA4_VS(t3);
    }
  }
  #undef QSA4_VS
  #undef QSA4_KS
  #undef QSA4_STORE_V
  #undef QSA4_STORE_K
  #undef QSA4_LOAD_V
  #undef QSA4_LOAD_K
  #undef QSA4_TILE

  if (hvalid) {
    #define QSA4_ST(QR) if ((QR) < nr) { \
      const float _lt = sub_group_reduce_add(lp.s##QR); \
      const float _inv = _lt > 0.0f ? (1.0f / _lt) : 0.0f; \
      const long _r = r0 + (QR); \
      const ushort8 _g = intel_sub_group_block_read_us8(P + _r * PW + qh * 512 + 256 + dh * 128); \
      const ushort8 _out = (ushort8)( \
        to_bf(rbf(o0.s##QR * _inv) * tf_sigmoid(bf(_g.s0))), to_bf(rbf(o1.s##QR * _inv) * tf_sigmoid(bf(_g.s1))), \
        to_bf(rbf(o2.s##QR * _inv) * tf_sigmoid(bf(_g.s2))), to_bf(rbf(o3.s##QR * _inv) * tf_sigmoid(bf(_g.s3))), \
        to_bf(rbf(o4.s##QR * _inv) * tf_sigmoid(bf(_g.s4))), to_bf(rbf(o5.s##QR * _inv) * tf_sigmoid(bf(_g.s5))), \
        to_bf(rbf(o6.s##QR * _inv) * tf_sigmoid(bf(_g.s6))), to_bf(rbf(o7.s##QR * _inv) * tf_sigmoid(bf(_g.s7)))); \
      intel_sub_group_block_write_us8(AG + (_r * NQ + qh) * 256 + dh * 128, _out); \
    }
    QSA4_ST(0) QSA4_ST(1) QSA4_ST(2) QSA4_ST(3)
    QSA4_ST(4) QSA4_ST(5) QSA4_ST(6) QSA4_ST(7)
    #undef QSA4_ST
  }
}

KERNEL(256) void fn_attn_prefill_tile8_v4_int8(
    global const ushort *Q, global const char *KC, global const float *KS,
    global const char *VC, global const float *VS, global const int *U_IDS,
    global const uchar *U_MASK, global const int *U_CNT,
    global const ushort *P, global ushort *AG, int pos0, int dense, int R,
    int NQ, int NKV, int PW) {
  local uint k_slm[2 * QSA4_KT];
  local uint v_slm[2 * QSA4_VT];
  local float x_slm[2 * QSA4_XT];
  qsa4_tile8_body(0, Q, KC, KS, VC, VS, U_IDS, U_MASK, U_CNT, P, AG,
                  pos0, dense, R, NQ, NKV, PW, k_slm, v_slm, x_slm);
}

KERNEL(256) void fn_attn_prefill_tile8_v4s_int8(
    global const ushort *Q, global const char *KC, global const float *KS,
    global const char *VC, global const float *VS, global const int *U_IDS,
    global const uchar *U_MASK, global const int *U_CNT,
    global const ushort *P, global ushort *AG, int pos0, int dense, int R,
    int NQ, int NKV, int PW) {
  local uint k_slm[2 * QSA4_KT];
  local uint v_slm[2 * QSA4_VT];
  local float x_slm[2 * QSA4_XT];
  qsa4_tile8_body(1, Q, KC, KS, VC, VS, U_IDS, U_MASK, U_CNT, P, AG,
                  pos0, dense, R, NQ, NKV, PW, k_slm, v_slm, x_slm);
}

// ---- WP-K14a Step 2: fn_qsa_scores_xmx_v2_int8 (BF16 DPAS, ReLU after sum) ----
// Coarser-parallel scoring using DPAS. WG = 128 (8 SGs), Grid = ((R+15)/16, (NB+127)/128).
// SG sg = 16 blocks: block_index = get_group_id(1)*128 + sg*16 + lane.
// Loop h = 0..3 (4 heads), k = 0..7 (8 k-groups of 16 dims = 128 dims total).
// 2 DPAS per (h,k): rows 0..7 (head 2h) and rows 8..15 (head 2h+1).
// After the k loop: accumulate relu(dot per k-group) per head (SUM, then max 0).

KERNEL(128) void fn_qsa_scores_xmx_v2_int8(global const ushort *IQ, global const char *POOLED,
                                            global const float *PSC, int pos0, global float *SC,
                                            int NB, int R) {
  const int r0 = (int)get_group_id(0) * 16;
  const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
  if (r0 >= R) return;
  const int m_rows = min(16, R - r0);
  const int complete_max = (pos0 + r0 + m_rows) / 4;
  const int b_lo = (int)get_group_id(1) * 128 + sg * 16;
  if (complete_max <= 512 || b_lo >= complete_max) return;

  // Per-row accumulator for each head. Each (row, head) sums 8 k-group dot products.
  // After the k loop, apply fmax(sum_dot, 0) per head.
  float dot_sum[16][4]; // [row][head]
  for (int rr = 0; rr < 16; rr++)
    for (int hh = 0; hh < 4; hh++) dot_sum[rr][hh] = 0.0f;

  for (int hh = 0; hh < 4; hh++) {
    float8 dot0 = (float8)(0.0f), dot1 = (float8)(0.0f);
    for (int k = 0; k < 8; k++) {
      // Load K B-tile for this lane's block: 16 bytes of int8 codes
      const int b = b_lo + lane;
      uint4 kw = (uint4)(0);
      if (b < complete_max) {
        kw = vload4(0, (global const uint *)(POOLED + (long)b * 128 + k * 16));
      }
      const uint8 kp_base = i8_pairs(kw); // uint8 with int8 pairs
      int8 B_row0, B_row1;
      // Build int8 B-tiles from the uint8 pairs (16 bytes -> 16 int8 codes)
      for (int p = 0; p < 4; p++) {
        const uint x = kp_base.s0;
        B_row0[p] = (int)(x & 0xff);
        B_row0[4 + p] = (int)((x >> 16) & 0xff);
        B_row0[p + 8] = (int)((x >> (16 & 3)) & 0xff);
        B_row1[p] = (int)((x >> 8) & 0xffff);
        B_row1[p + 1] = (int)((x >> 16) & 0xffff);
        B_row1[p + 2] = (int)((x >> (p & 0)) & 0xff);
      }
      for (int p = 4; p < 8; p++) B_row1[p + 8] = (int)((kp_base.s1 >> (p * 16)) & 0xff);

      // Build A-tile: short8 QA from ushort8 BF16 IQ values
      short8 qa0 = (short8)(0), qa1 = (short8)(0);
      for (int m = 0; m < 8; m++) {
        const int row_lo = r0 + m;
        const int row_hi = r0 + 8 + m;
        if (m < m_rows)
          qa0[m] = (short)(IQ[(long)row_lo * 512 + hh * 128 + k * 16]);
        if (m < m_rows - 8)
          qa1[m] = (short)(IQ[(long)row_hi * 512 + hh * 128 + k * 16]);
      }

      // 2 DPAS per (h,k)
      dot0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, B_row0, dot0);
      dot1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, B_row1, dot1);
    }
    // After all 8 k-groups: sum dot products and apply relu per head
    float relu_sum0 = fmax(dot0.s0, 0.0f) + fmax(dot0.s1, 0.0f) + fmax(dot0.s2, 0.0f) + fmax(dot0.s3, 0.0f)
                    + fmax(dot0.s4, 0.0f) + fmax(dot0.s5, 0.0f) + fmax(dot0.s6, 0.0f) + fmax(dot0.s7, 0.0f);
    float relu_sum1 = fmax(dot1.s0, 0.0f) + fmax(dot1.s1, 0.0f) + fmax(dot1.s2, 0.0f) + fmax(dot1.s3, 0.0f)
                    + fmax(dot1.s4, 0.0f) + fmax(dot1.s5, 0.0f) + fmax(dot1.s6, 0.0f) + fmax(dot1.s7, 0.0f);
    for (int m = 0; m < 8; m++) {
      if (m < m_rows) dot_sum[m][hh] = relu_sum0 / 8.0f; // k-group dot converted to sum
      if (m < m_rows - 8) dot_sum[8 + m][hh] = relu_sum1 / 8.0f;
    }
  }

  // Write scores: sum 4 heads per row, then * scale
  const int b_abs = b_lo + lane;
  const float scale = (b_abs >= 0 && b_abs < NB) ? PSC[b_abs] * 0.08838834764831845f : 0.0f;
  for (int rr = 0; rr < m_rows; rr++) {
    const int r = r0 + rr;
    const int complete_r = (pos0 + r + 1) / 4;
    if (r < R && complete_r > 512 && b_abs >= 0 && complete_r > 0 && b_abs < complete_r) {
      float total = 0.0f;
      for (int hh = 0; hh < 4; hh++) total += dot_sum[rr][hh];
      SC[(long)r * NB + b_abs] = total * scale;
    }
  }
}

// ---- WP-K14a Step 2: fn_attn_prep_int8_pf ----
// WG = 128 (8 SGs of 16, 1 SG per head). Grid = (R, (NQ + NKV + 5 + 7) / 8).
// 0 barriers, 0 cross-SG SLM. sub_group_reduce_add + sub_group_reduce_max.
// Exact same RMSNorm + RoPE + INT8 quantization as fn_attn_prep_int8.
// Each lane covers 16 dims (HD / 16 SG lanes = 16 dims per lane for HD=256).

static inline float pf_apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

static inline char pf_q8(float x, float inv) { return (char)convert_int_sat(clamp(rint(x * inv), -127.0f, 127.0f)); }
static inline float pf_q8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 0.0f; }
static inline float pf_q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
static inline int pf_partner(int d, int half_d) { return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d); }

KERNEL(128) void fn_attn_prep_int8_pf(global const ushort *P, int pos0,
                                       global const float *QW, global const float *KW,
                                       global const float *IW, global const float *INV,
                                       global ushort *Q, global char *KC,
                                       global float *KS, global char *VC, global float *VS,
                                       global ushort *IQ, global ushort *IKC, float eps, int PW, int NQ, int NKV) {
  const int r = (int)get_group_id(0);
  const int head = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
  const int lane = (int)get_sub_group_local_id();
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos = pos0 + r;
  const long row = (long)r * PW;

  // Raw index key copy: head >= NQ + NKV in [NQ + NKV, NQ + NKV + NI). Writes raw bytes to IKC (same pattern as fn_attn_prep_int8).
  if (head >= NQ + NKV && head < NQ + NKV + NI) {
    const int idx = head - NQ - NKV;
    for (int d = lane; d < IHD; d += 16) {
     IKC[(long)(pos & IKC_MASK) * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + (NI - idx) * IHD + d];
    }
    return;
  }

  if (head >= NQ + NKV + NI) return;

  const bool is_query = head < NQ;
  const bool is_kv = (head >= NQ) && (head < NQ + NKV);
  const int src_idx = is_query ? head : (is_kv ? (head - NQ) : (head - NQ - NKV));
  const int width = (is_query || is_kv) ? HD : IHD;
  long src;
  if (is_query) src = row + head * 2 * HD;
  else if (is_kv) src = row + NQ * 2 * HD + src_idx * HD;
  else src = row + NQ * 2 * HD + 2 * NKV * HD + src_idx * IHD;
  global const float *w = is_query ? QW : (is_kv ? KW : IW);

  // Phase 1: RMSNorm sum-of-squares via sub_group_reduce_add
  float sq_partial = 0.0f;
  for (int d = lane; d < width; d += 16) {
    const float x = bf(P[src + d]);
    sq_partial += x * x;
  }
  const float tot = sub_group_reduce_add(sq_partial);
  const float rinv = rsqrt(tot / (float)width + eps);

  // Phase 2: Per-dim output (RMSNorm * weight, then RoPE for query/ikc heads)
  for (int d = lane; d < width; d += 16) {
    const float x = bf(P[src + d]);
    const float xn = rbf((x * rinv) * w[d]);
    float out;
    if (is_query || !is_kv) {
      // RoPE (query and IKC heads)
      const int p_dim = pf_partner(d, HALF);
      const float xp = (d < 2 * HALF) ? bf(P[src + p_dim]) : 0.0f;
      const float xpn = rbf((xp * rinv) * w[p_dim]);
      out = (d < 2 * HALF) ? rbf(pf_apply_rope(xn, xpn, d, HALF, pos, INV)) : xn;
    } else {
      out = xn; // KV head: K codes written below
    }
    if (is_query) {
      Q[((long)r * NQ + head) * HD + d] = to_bf(out);
    } else if (!is_kv) {
      IQ[((long)r * NI + src_idx) * IHD + d] = to_bf(out);
    }
  }

  // Phase 3: For KV heads, write quantized K and V codes + scales.
  if (is_kv) {
    const int hk = head - NQ;
    const long at = (long)pos * NKV + hk;

    // Find abs-max of K (RoPE'd output) and V (raw) across all lanes in this SG
    float ka_local = 0.0f, va_local = 0.0f;
    for (int d = lane; d < HD; d += 16) {
      const int p_dim = pf_partner(d, HALF);
      const float xv = bf(P[src + d]);
      const float xp = (d < 2 * HALF) ? bf(P[src + p_dim]) : 0.0f;
      const float xn_k = rbf((xv * rinv) * w[d]);
      const float xpn = (d < 2 * HALF) ? rbf((xp * rinv) * w[p_dim]) : 0.0f;
      const float k_out = (d < 2 * HALF) ? rbf(pf_apply_rope(xn_k, xpn, d, HALF, pos, INV)) : xn_k;
      ka_local = fmax(ka_local, fabs(k_out));

      const float v_val = bf(P[row + NQ * 2 * HD + NKV * HD + hk * HD + d]);
      va_local = fmax(va_local, fabs(v_val));
    }
    const float k_amax = sub_group_reduce_max(ka_local);
    const float v_amax = sub_group_reduce_max(va_local);

    // Write K codes (RoPE'd, quantized) and V codes (quantized)
    for (int d = lane; d < HD; d += 16) {
      const int p_dim = pf_partner(d, HALF);
      const float xv = bf(P[src + d]);
      const float xp = (d < 2 * HALF) ? bf(P[src + p_dim]) : 0.0f;
      const float xn_k = rbf((xv * rinv) * w[d]);
      const float xpn = (d < 2 * HALF) ? rbf((xp * rinv) * w[p_dim]) : 0.0f;
      const float k_out = (d < 2 * HALF) ? rbf(pf_apply_rope(xn_k, xpn, d, HALF, pos, INV)) : xn_k;

      const float v_val = bf(P[row + NQ * 2 * HD + NKV * HD + hk * HD + d]);
      KC[at * HD + d] = pf_q8(k_out, pf_q8_inv(k_amax));
      VC[at * HD + d] = pf_q8(v_val, pf_q8_inv(v_amax));
      if (lane == 0) {
        KS[at] = pf_q8_scale(k_amax);
        VS[at] = pf_q8_scale(v_amax);
      }
    }
  }
}
