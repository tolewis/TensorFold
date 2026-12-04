// Qwen4-35B-A3B / Qwen3.8 Flash Next one-pass GQA-8 prefill attention over the int8 K/V cache on Intel Xe2
// (XPU_ATTN_PREFILL=1). Its own image (flashnext_attnprefill; -cl-mad-enable, 128 GRF). Every shape is a kernel
// argument (NQ, NKV, PW), so one image serves every model and TP shard whose query heads per KV head fit in 8.
//
// fn_attn_prefill_gqa8_int8 replaces fn_attn_sparse_gqa8_int8 + fn_attn_merge_gate (fn_mixers_fast.cl) for prompt
// chunks of more than 16 rows. fn_mixers_fast.cl stays the reference. Same buffers and the same math:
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
