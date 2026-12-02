// Inkling 2 Mini's exact lazy proxy head on Intel Xe2 (OpenCL C). A block-32 symmetric 4-bit proxy of the unembedding
// head (zig/src/families/inkling2/xpu/proxy4.zig makes it from the checkpoint's bf16 at load) names 256 candidate ids,
// then the resident bf16 head rescores exactly those rows and one work-group picks the token. Two launches for greedy
// (T 0) and two for the Gumbel race (T above 0, top_k off, top_p 1), with no device-scope atomic and no barrier across
// work-groups: the pick is one work-group, so the hardware sequences it behind the rescore (WP-1C measured a
// memory_scope_device software barrier to cost more than the 1-work-group launch).
//
// A candidate is a row the proxy puts in its top two of a work-group: 128 work-groups of eight sub-groups, each
// work-group keeping its two best rows of its own contiguous slice of the vocabulary, merged to two a work-group. A
// slice is 1,563 rows, so a work-group reads about 1.8 MB of contiguous codes and 225 KB of contiguous scales and the
// rows it reads share a page range; the strided form jumped 1.18 MB a row and paid the cold TLB on every one. The proxy
// read is 259.28 MB, the rescore 256 rows of 2,304 bf16 (1.18 MB), and no 800 KB logits row is written.
//
// Build at 256 GRF a thread, the mode of every other decode image, with FMA contraction on and without
// -cl-fp32-correctly-rounded-divide-sqrt (the cap's divide is a reciprocal multiply here, as the build's options say).
//
// The proxy row layout is proxy4.zig's: plane p of a row is 128 bytes, lane l owns bytes 8l to 8l + 7, byte q of which
// holds values 2l and 2l + 1 of block 8p + q as its low and high nibble. A value is (nibble - 8) * scale, no sign
// extension. The scales are one fp16 a block, row major after the codes.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define HL_HIDDEN 2304
#define HL_PLANES 9 // 2,304 / 256
#define HL_LANES 16
#define HL_WG 128
#define HL_SG 8
#define HL_CAND 256
#define HL_ROWBYTES 1152 // a row's code bytes (2,304 / 2)
#define HL_NB 72 // blocks a row
#define HL_NONE 0xFFFFFFFFu
// WP-3A (TF_DFLASH2_PROXY4=1): the draft head's top-k, 256 work-groups of sixteen (dflash2_state's lists) and the
// entries one work-group writes.
#define HL_TOPK_WG 256
#define HL_TOPK 16

// WP-2A (TP 2): the 16-byte winner a rank's pick writes to sc.win16, so rank 0 merges the two ranks' winners over the
// exchange and reads the global token id. `global_id` is vocab_base + the local id the pick chose; HL_NONE when the
// rank chose nothing. `key` is the race's order key (0 for greedy), `pad` keeps the struct 16 bytes.
typedef struct { float score; uint key; uint global_id; uint pad; } hl_win;
static inline void hl_write_win(global hl_win *win16, float score, uint key, uint local_id, uint vocab_base) {
  win16->score = score;
  win16->key = key;
  win16->global_id = (local_id == HL_NONE) ? HL_NONE : (vocab_base + local_id);
  win16->pad = 0u;
}

#define HL_KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float hl_bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort hl_f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); } // round to nearest even
static inline float hl_cap(float x, float c) { return c * tanh(x / c); }
// Larger value, larger key: the sign bit flips for a positive float, and every bit flips for a negative one.
static inline uint hl_key(float v) {
  const uint b = as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// sample.cl's race_mix, unchanged.
static inline ulong hl_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

// The row's proxy dot over the nine planes. hs is the row of activations in local memory; the lane's eight code bytes
// of a plane are one 8-byte load (16 lanes cover the plane's 128 bytes), and the plane's eight scales are the same in
// every lane.
#define HL_PLANE(acc, codes, sc, p, lane, hs)                                                                       \
  {                                                                                                                 \
    const uint2 cw = ((global const uint2 *)((codes) + (p) * 128))[(lane)];                                          \
    const ushort8 sb = ((global const ushort8 *)((sc) + (p) * 8))[0];                                                \
    float s[8];                                                                                                     \
    s[0] = (float)as_half(sb.s0); s[1] = (float)as_half(sb.s1);                                                     \
    s[2] = (float)as_half(sb.s2); s[3] = (float)as_half(sb.s3);                                                     \
    s[4] = (float)as_half(sb.s4); s[5] = (float)as_half(sb.s5);                                                     \
    s[6] = (float)as_half(sb.s6); s[7] = (float)as_half(sb.s7);                                                     \
    _Pragma("unroll") for (uint u = 0; u < 2; ++u) {                                                                \
      const uint w = (u == 0) ? cw.x : cw.y;                                                                        \
      _Pragma("unroll") for (uint k = 0; k < 4; ++k) {                                                              \
        const uint q = u * 4 + k;                                                                                   \
        const uint byte = (w >> (8 * k)) & 0xFFu;                                                                   \
        const uint base = (8 * (p) + q) * 32 + 2 * (lane);                                                          \
        acc = fma(((float)(byte & 0xFu) - 8.0f) * s[q], (hs)[base], acc);                                           \
        acc = fma(((float)(byte >> 4) - 8.0f) * s[q], (hs)[base + 1], acc);                                         \
      }                                                                                                             \
    }                                                                                                               \
  }

// The two best of one sub-group's rows, larger value first, ties to the lower id, a NaN as -inf.
static inline void hl_take2(float v, uint id, float *b0, uint *i0, float *b1, uint *i1) {
  if (isnan(v)) v = -INFINITY;
  if (v > *b0 || (v == *b0 && id < *i0)) {
    *b1 = *b0; *i1 = *i0;
    *b0 = v; *i0 = id;
  } else if (v > *b1 || (v == *b1 && id < *i1)) {
    *b1 = v; *i1 = id;
  }
}

// The two best of one sub-group's rows by (score, key, lower id), the order of sample.cl's race.
static inline void hl_take2_race(float s, uint k, uint id, float *b0, uint *k0, uint *i0, float *b1, uint *k1, uint *i1) {
  if (isnan(s)) s = -INFINITY;
  const bool win = s > *b0 || (s == *b0 && (k > *k0 || (k == *k0 && id < *i0)));
  if (win) {
    *b1 = *b0; *k1 = *k0; *i1 = *i0;
    *b0 = s; *k0 = k; *i0 = id;
  } else if (s > *b1 || (s == *b1 && (k > *k1 || (k == *k1 && id < *i1)))) {
    *b1 = s; *k1 = k; *i1 = id;
  }
}

// The work-group's two best of its eight sub-groups' two, by value then lower id (greedy) or by score, key then lower
// id (race). Only thread 0 runs it.
static inline void hl_merge2(local const float *tv, local const uint *ti, local const uint *tk, uint n, uint race,
                             float *b0, uint *i0, float *b1, uint *i1, uint *k0, uint *k1) {
  for (uint e = 0; e < n; ++e) {
    const float v = tv[e];
    const uint id = ti[e];
    if (id == HL_NONE) continue;
    if (race) {
      const uint key = tk[e];
      if (isnan(v)) continue;
      if (v > *b0 || (v == *b0 && (key > *k0 || (key == *k0 && id < *i0)))) {
        *b1 = *b0; *k1 = *k0; *i1 = *i0;
        *b0 = v; *k0 = key; *i0 = id;
      } else if (v > *b1 || (v == *b1 && (key > *k1 || (key == *k1 && id < *i1)))) {
        *b1 = v; *k1 = key; *i1 = id;
      }
    } else {
      if (isnan(v)) continue;
      if (v > *b0 || (v == *b0 && id < *i0)) {
        *b1 = *b0; *i1 = *i0;
        *b0 = v; *i0 = id;
      } else if (v > *b1 || (v == *b1 && id < *i1)) {
        *b1 = v; *i1 = id;
      }
    }
  }
}

// Kernel 1A: the greedy proxy's 256 candidate ids, two a work-group (128 work-groups). Grid (128).
HL_KERNEL(HL_WG) void tf_ink2_head_q4_cand(global const ushort *h, global const uchar *w4, global uint *cand_ids, uint vocab) {
  local float hs[HL_HIDDEN];
  local float top_v[2 * HL_SG];
  local uint top_i[2 * HL_SG];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // One contiguous slice a work-group, one row a sub-group: 1,563 rows, no 1.18 MB jump between rows.
  const uint chunk = (vocab + HL_WG - 1u) / HL_WG;
  const uint j0 = get_group_id(0) * chunk;
  const uint j1 = min(j0 + chunk, vocab);
  const uint sg = get_sub_group_id();
  global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);
  float b0 = -INFINITY, b1 = -INFINITY;
  uint i0 = HL_NONE, i1 = HL_NONE;
  for (uint j = j0 + sg; j < j1; j += HL_SG) {
    global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;
    global const ushort *sc = scales + (ulong)j * HL_NB;
    float acc = 0.0f;
    _Pragma("unroll") for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE(acc, codes, sc, p, lane, hs)
    const float dot = sub_group_reduce_add(acc);
    if (lane == 0) hl_take2(dot, j, &b0, &i0, &b1, &i1);
  }
  const uint sl = get_sub_group_id();
  if (lane == 0) {
    top_v[2 * sl] = b0; top_i[2 * sl] = i0;
    top_v[2 * sl + 1] = b1; top_i[2 * sl + 1] = i1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    float w0 = -INFINITY, w1 = -INFINITY;
    uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;
    hl_merge2(top_v, top_i, top_i, 2 * HL_SG, 0, &w0, &wi0, &w1, &wi1, &wk0, &wk1);
    cand_ids[get_group_id(0) * 2] = wi0;
    cand_ids[get_group_id(0) * 2 + 1] = wi1;
  }
}

// Kernel 1B: the Gumbel race's 256 candidate ids, the same proxy dot and the sample.cl race's noise and order.
HL_KERNEL(HL_WG) void tf_ink2_head_q4_cand_race(global const ushort *h, global const uchar *w4, global uint *cand_ids, uint vocab,
                                                uint seed_lo, uint seed_hi, uint pos, float inv_t, uint vocab_base) {
  local float hs[HL_HIDDEN];
  local float top_v[2 * HL_SG];
  local uint top_i[2 * HL_SG];
  local uint top_k[2 * HL_SG];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong seed = ((ulong)seed_hi << 32) | seed_lo;
  const ulong base = hl_mix(hl_mix(seed + 0x9E3779B97F4A7C15UL) ^ ((ulong)pos * 0xD1B54A32D192ED03UL));
  // The same contiguous slice a work-group as tf_ink2_head_q4_cand.
  const uint chunk = (vocab + HL_WG - 1u) / HL_WG;
  const uint j0 = get_group_id(0) * chunk;
  const uint j1 = min(j0 + chunk, vocab);
  const uint sg = get_sub_group_id();
  global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);
  float b0 = -INFINITY, b1 = -INFINITY;
  uint k0 = 0, k1 = 0, i0 = HL_NONE, i1 = HL_NONE;
  for (uint j = j0 + sg; j < j1; j += HL_SG) {
    global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;
    global const ushort *sc = scales + (ulong)j * HL_NB;
    float acc = 0.0f;
    _Pragma("unroll") for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE(acc, codes, sc, p, lane, hs)
    const float dot = sub_group_reduce_add(acc);
    if (lane == 0) {
      const float v = hl_cap(dot, 30.0f) * inv_t;
      // The noise hashes the GLOBAL token id, so a split rank's candidate scores are TP 1's bits for bits.
      const ulong x = hl_mix(base ^ (ulong)(vocab_base + j));
      const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
      const float score = v - log(-log(u));
      hl_take2_race(score, hl_key(v), j, &b0, &k0, &i0, &b1, &k1, &i1);
    }
  }
  const uint sl = get_sub_group_id();
  if (lane == 0) {
    top_v[2 * sl] = b0; top_i[2 * sl] = i0; top_k[2 * sl] = k0;
    top_v[2 * sl + 1] = b1; top_i[2 * sl + 1] = i1; top_k[2 * sl + 1] = k1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    float w0 = -INFINITY, w1 = -INFINITY;
    uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;
    hl_merge2(top_v, top_i, top_k, 2 * HL_SG, 1, &w0, &wi0, &w1, &wi1, &wk0, &wk1);
    cand_ids[get_group_id(0) * 2] = wi0;
    cand_ids[get_group_id(0) * 2 + 1] = wi1;
  }
}

// The exact FP32 dot of the candidate's bf16 head row with the activations in local memory: lane l takes the eight
// values at 128 * it + 8 * l (one 16-byte load a lane, 128 values an iteration, 18 iterations), sums them in element
// order, and the sub-group adds the 16 lanes.
#define HL_RESCORE_ROW(unembed, hs, id, lane, s)                                                                    \
  {                                                                                                                 \
    global const uint4 *wr = (global const uint4 *)((unembed) + (ulong)(id) * HL_HIDDEN);                            \
    float acc = 0.0f;                                                                                               \
    _Pragma("unroll") for (uint it = 0; it < HL_HIDDEN / 128; ++it) {                                                \
      const uint4 wv = wr[it * 16 + (lane)];                                                                        \
      const uint base = it * 128 + (lane) * 8;                                                                      \
      float part = hl_bf2f((ushort)(wv.x & 0xFFFFu)) * (hs)[base];                                                  \
      part += hl_bf2f((ushort)(wv.x >> 16)) * (hs)[base + 1];                                                       \
      part += hl_bf2f((ushort)(wv.y & 0xFFFFu)) * (hs)[base + 2];                                                   \
      part += hl_bf2f((ushort)(wv.y >> 16)) * (hs)[base + 3];                                                       \
      part += hl_bf2f((ushort)(wv.z & 0xFFFFu)) * (hs)[base + 4];                                                   \
      part += hl_bf2f((ushort)(wv.z >> 16)) * (hs)[base + 5];                                                       \
      part += hl_bf2f((ushort)(wv.w & 0xFFFFu)) * (hs)[base + 6];                                                   \
      part += hl_bf2f((ushort)(wv.w >> 16)) * (hs)[base + 7];                                                       \
      acc += part;                                                                                                  \
    }                                                                                                               \
    (s) = sub_group_reduce_add(acc);                                                                                \
  }

// Kernel 2A: the exact logit of every candidate row, the head epilogue of dense_q8.cl (bf16 round, soft cap 30).
// Grid (32): 256 sub-groups, one a candidate.
HL_KERNEL(HL_WG) void tf_ink2_head_bf16_rescore(global const ushort *h, global const ushort *unembed,
                                               global const uint *cand_ids, global float *cand_val, uint n_cand, uint vocab) {
  local float hs[HL_HIDDEN];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint c = get_group_id(0) * HL_SG + get_sub_group_id();
  if (c >= n_cand) return;
  const uint id = cand_ids[c];
  float logit = -INFINITY;
  if (id < vocab) {
    float s;
    HL_RESCORE_ROW(unembed, hs, id, lane, s)
    if (lane == 0) {
      logit = hl_cap(hl_bf2f(hl_f2bf(s)), 30.0f);
      if (isnan(logit)) logit = -INFINITY;
    }
  }
  if (lane == 0) cand_val[c] = logit;
}

// Kernel 2B: the same dot, then the sample.cl race's exact score and order key of the row.
HL_KERNEL(HL_WG) void tf_ink2_head_bf16_rescore_race(global const ushort *h, global const ushort *unembed,
                                                    global const uint *cand_ids, global float *cand_val, global uint *cand_key,
                                                    uint n_cand, uint vocab, uint seed_lo, uint seed_hi, uint pos, float inv_t,
                                                    uint vocab_base) {
  local float hs[HL_HIDDEN];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong seed = ((ulong)seed_hi << 32) | seed_lo;
  const ulong base = hl_mix(hl_mix(seed + 0x9E3779B97F4A7C15UL) ^ ((ulong)pos * 0xD1B54A32D192ED03UL));
  const uint c = get_group_id(0) * HL_SG + get_sub_group_id();
  if (c >= n_cand) return;
  const uint id = cand_ids[c];
  float score = -INFINITY;
  uint key = 0;
  if (id < vocab) {
    float s;
    HL_RESCORE_ROW(unembed, hs, id, lane, s)
    if (lane == 0) {
      const float logit = hl_cap(hl_bf2f(hl_f2bf(s)), 30.0f);
      const float v = logit * inv_t;
      // The global token id, as the candidate kernel hashed it.
      const ulong x = hl_mix(base ^ (ulong)(vocab_base + id));
      const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
      score = isnan(v) ? -INFINITY : v - log(-log(u));
      key = hl_key(v);
    }
  }
  if (lane == 0) {
    cand_val[c] = score;
    cand_key[c] = key;
  }
}

// Kernel 3A: the greedy token of the 256 rescored candidates. One work-group, no atomics.
HL_KERNEL(HL_CAND) void tf_ink2_head_rescore_pick(global const float *cand_val, global const uint *cand_ids,
                                                 global uint *out_tok, global hl_win *win16, uint n_cand, uint vocab_base) {
  local float best_v[HL_CAND];
  local uint best_i[HL_CAND];
  const uint t = get_local_id(0);
  float v = (t < n_cand) ? cand_val[t] : -INFINITY;
  if (isnan(v)) v = -INFINITY;
  best_v[t] = v;
  best_i[t] = (t < n_cand) ? cand_ids[t] : HL_NONE;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint n = HL_CAND >> 1; n > 0; n >>= 1) {
    if (t < n) {
      const float ov = best_v[t + n];
      const uint oi = best_i[t + n];
      if (ov > best_v[t] || (ov == best_v[t] && oi < best_i[t])) {
        best_v[t] = ov; best_i[t] = oi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) {
    out_tok[0] = best_i[0];
    hl_write_win(win16, best_v[0], 0u, best_i[0], vocab_base);
  }
}

// Kernel 3B: the race's token of the 256 rescored candidates, by (score, key, lower id) as sample.cl's final reduce.
HL_KERNEL(HL_CAND) void tf_ink2_head_rescore_race_pick(global const float *cand_val, global const uint *cand_key,
                                                      global const uint *cand_ids, global uint *out_tok, global hl_win *win16,
                                                      uint n_cand, uint vocab_base) {
  local float best_s[HL_CAND];
  local uint best_k[HL_CAND];
  local uint best_i[HL_CAND];
  const uint t = get_local_id(0);
  float s = (t < n_cand) ? cand_val[t] : -INFINITY;
  if (isnan(s)) s = -INFINITY;
  best_s[t] = s;
  best_k[t] = (t < n_cand) ? cand_key[t] : 0u;
  best_i[t] = (t < n_cand) ? cand_ids[t] : HL_NONE;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint n = HL_CAND >> 1; n > 0; n >>= 1) {
    if (t < n) {
      const float os = best_s[t + n];
      const uint ok = best_k[t + n], oi = best_i[t + n];
      if (os > best_s[t] || (os == best_s[t] && (ok > best_k[t] || (ok == best_k[t] && oi < best_i[t])))) {
        best_s[t] = os; best_k[t] = ok; best_i[t] = oi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) {
    out_tok[0] = best_i[0];
    hl_write_win(win16, best_s[0], best_k[0], best_i[0], vocab_base);
  }
}

// WP-3A (XPU_HEAD_LAZY_MR=1): the same proxy candidate selection for a verify window's rows 2 to 8, one entry point a
// row count so the row loop is unrolled into registers. Every row's bf16 activations are in local memory (36,864 B for
// eight rows), the proxy row is read once and every row's dot accumulates against it, so one 259 MB pass names the
// candidates of all rows. `cand_ids` is [row][256] (two a work-group), as the one-row kernel's is.
#define HL_PLANE_MR(accs, codes, sc, p, lane, hs, ROWS)                                                              \
  {                                                                                                                  \
    const uint2 cw = ((global const uint2 *)((codes) + (p) * 128))[(lane)];                                           \
    const ushort8 sb = ((global const ushort8 *)((sc) + (p) * 8))[0];                                                 \
    float s[8];                                                                                                      \
    s[0] = (float)as_half(sb.s0); s[1] = (float)as_half(sb.s1);                                                      \
    s[2] = (float)as_half(sb.s2); s[3] = (float)as_half(sb.s3);                                                      \
    s[4] = (float)as_half(sb.s4); s[5] = (float)as_half(sb.s5);                                                      \
    s[6] = (float)as_half(sb.s6); s[7] = (float)as_half(sb.s7);                                                      \
    _Pragma("unroll") for (uint u = 0; u < 2; ++u) {                                                                 \
      const uint w = (u == 0) ? cw.x : cw.y;                                                                         \
      _Pragma("unroll") for (uint k = 0; k < 4; ++k) {                                                               \
        const uint q = u * 4 + k;                                                                                    \
        const uint byte = (w >> (8 * k)) & 0xFFu;                                                                    \
        const uint base = (8 * (p) + q) * 32 + 2 * (lane);                                                           \
        const float lo = ((float)(byte & 0xFu) - 8.0f) * s[q];                                                       \
        const float hi = ((float)(byte >> 4) - 8.0f) * s[q];                                                         \
        _Pragma("unroll") for (uint r = 0; r < (ROWS); ++r) {                                                        \
          (accs)[r] = fma(lo, hl_bf2f((hs)[r * HL_HIDDEN + base]), (accs)[r]);                                       \
          (accs)[r] = fma(hi, hl_bf2f((hs)[r * HL_HIDDEN + base + 1]), (accs)[r]);                                   \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
  }

// The four best of one sub-group's rows, larger value first, ties to the lower id, a NaN as -inf.
static inline void hl_take4(float v, uint id, float *b, uint *ix) {
  if (isnan(v)) v = -INFINITY;
  if (!(v > b[3] || (v == b[3] && id < ix[3]))) return;
  uint k = 3;
  while (k > 0 && (v > b[k - 1] || (v == b[k - 1] && id < ix[k - 1]))) {
    b[k] = b[k - 1];
    ix[k] = ix[k - 1];
    --k;
  }
  b[k] = v;
  ix[k] = id;
}

#define HL_CAND_MR(NAME, ROWS)                                                                                       \
  HL_KERNEL(HL_WG) void NAME(global const ushort *h, global const uchar *w4, global uint *cand_ids, uint vocab) {    \
    local ushort hs[ROWS][HL_HIDDEN];                                                                                \
    local float top_v[ROWS * 2 * HL_SG];                                                                             \
    local uint top_i[ROWS * 2 * HL_SG];                                                                              \
    const uint t = get_local_id(0), lane = get_sub_group_local_id();                                                 \
    for (uint i = t; i < ROWS * HL_HIDDEN; i += HL_WG) hs[i / HL_HIDDEN][i % HL_HIDDEN] = h[i];                      \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    const uint chunk = (vocab + HL_WG - 1u) / HL_WG;                                                                 \
    const uint j0 = get_group_id(0) * chunk, j1 = min(j0 + chunk, vocab);                                            \
    const uint sg = get_sub_group_id();                                                                              \
    global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);                          \
    float b0[ROWS], b1[ROWS];                                                                                        \
    uint i0[ROWS], i1[ROWS];                                                                                         \
    _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                              \
      b0[r] = -INFINITY; b1[r] = -INFINITY; i0[r] = HL_NONE; i1[r] = HL_NONE;                                        \
    }                                                                                                                \
    for (uint j = j0 + sg; j < j1; j += HL_SG) {                                                                     \
      global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;                                                       \
      global const ushort *sc = scales + (ulong)j * HL_NB;                                                           \
      float acc[ROWS];                                                                                               \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;                                               \
      _Pragma("unroll") for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], ROWS)   \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                            \
        const float dot = sub_group_reduce_add(acc[r]);                                                              \
        if (lane == 0) hl_take2(dot, j, &b0[r], &i0[r], &b1[r], &i1[r]);                                             \
      }                                                                                                              \
    }                                                                                                                \
    if (lane == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                               \
      top_v[r * 2 * HL_SG + 2 * sg] = b0[r]; top_i[r * 2 * HL_SG + 2 * sg] = i0[r];                                  \
      top_v[r * 2 * HL_SG + 2 * sg + 1] = b1[r]; top_i[r * 2 * HL_SG + 2 * sg + 1] = i1[r];                          \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    if (t == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                  \
      float w0 = -INFINITY, w1 = -INFINITY;                                                                          \
      uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;                                                           \
      hl_merge2(top_v + r * 2 * HL_SG, top_i + r * 2 * HL_SG, top_i + r * 2 * HL_SG, 2 * HL_SG, 0,                   \
                &w0, &wi0, &w1, &wi1, &wk0, &wk1);                                                                   \
      cand_ids[r * HL_CAND + get_group_id(0) * 2] = wi0;                                                             \
      cand_ids[r * HL_CAND + get_group_id(0) * 2 + 1] = wi1;                                                         \
    }                                                                                                                \
  }

#define HL_CAND_RACE_MR(NAME, ROWS)                                                                                  \
  HL_KERNEL(HL_WG) void NAME(global const ushort *h, global const uchar *w4, global uint *cand_ids, uint vocab,       \
                             uint seed_lo, uint seed_hi, uint pos0, float inv_t, uint vocab_base) {                   \
    local ushort hs[ROWS][HL_HIDDEN];                                                                                \
    local float top_v[ROWS * 2 * HL_SG];                                                                             \
    local uint top_i[ROWS * 2 * HL_SG];                                                                              \
    local uint top_k[ROWS * 2 * HL_SG];                                                                              \
    const uint t = get_local_id(0), lane = get_sub_group_local_id();                                                 \
    for (uint i = t; i < ROWS * HL_HIDDEN; i += HL_WG) hs[i / HL_HIDDEN][i % HL_HIDDEN] = h[i];                      \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    const ulong seed = ((ulong)seed_hi << 32) | seed_lo;                                                             \
    const uint chunk = (vocab + HL_WG - 1u) / HL_WG;                                                                 \
    const uint j0 = get_group_id(0) * chunk, j1 = min(j0 + chunk, vocab);                                            \
    const uint sg = get_sub_group_id();                                                                              \
    global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);                          \
    float b0[ROWS], b1[ROWS];                                                                                        \
    uint k0[ROWS], k1[ROWS], i0[ROWS], i1[ROWS];                                                                     \
    _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                              \
      b0[r] = -INFINITY; b1[r] = -INFINITY; k0[r] = 0; k1[r] = 0; i0[r] = HL_NONE; i1[r] = HL_NONE;                  \
    }                                                                                                                \
    for (uint j = j0 + sg; j < j1; j += HL_SG) {                                                                     \
      global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;                                                       \
      global const ushort *sc = scales + (ulong)j * HL_NB;                                                           \
      float acc[ROWS];                                                                                               \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;                                               \
      for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], ROWS)   \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                            \
        const float dot = sub_group_reduce_add(acc[r]);                                                              \
        if (lane == 0) {                                                                                             \
          const ulong base = hl_mix(hl_mix(seed + 0x9E3779B97F4A7C15UL) ^ ((ulong)(pos0 + r) * 0xD1B54A32D192ED03UL)); \
          const float v = hl_cap(dot, 30.0f) * inv_t;                                                                \
          const ulong x = hl_mix(base ^ (ulong)(vocab_base + j));                                                    \
          const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));             \
          const float score = v - log(-log(u));                                                                      \
          hl_take2_race(score, hl_key(v), j, &b0[r], &k0[r], &i0[r], &b1[r], &k1[r], &i1[r]);                        \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
    if (lane == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                               \
      top_v[r * 2 * HL_SG + 2 * sg] = b0[r]; top_i[r * 2 * HL_SG + 2 * sg] = i0[r]; top_k[r * 2 * HL_SG + 2 * sg] = k0[r]; \
      top_v[r * 2 * HL_SG + 2 * sg + 1] = b1[r]; top_i[r * 2 * HL_SG + 2 * sg + 1] = i1[r]; top_k[r * 2 * HL_SG + 2 * sg + 1] = k1[r]; \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    if (t == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                  \
      float w0 = -INFINITY, w1 = -INFINITY;                                                                          \
      uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;                                                           \
      hl_merge2(top_v + r * 2 * HL_SG, top_i + r * 2 * HL_SG, top_k + r * 2 * HL_SG, 2 * HL_SG, 1,                   \
                &w0, &wi0, &w1, &wi1, &wk0, &wk1);                                                                   \
      cand_ids[r * HL_CAND + get_group_id(0) * 2] = wi0;                                                             \
      cand_ids[r * HL_CAND + get_group_id(0) * 2 + 1] = wi1;                                                         \
    }                                                                                                                \
  }

// Per-row race config for multi-stream / mixed-sampling lazy head (`XPU_HEAD_LAZY_MR=1` with multiple windows or >8 rows).
// `base` is pre-mixed hl_mix(hl_mix(seed + 0x9E3779B97F4A7C15UL) ^ ((ulong)pos * 0xD1B54A32D192ED03UL)).
// When `greedy != 0`, row `r` runs greedy (score = logit, key = 0), matching tf_ink2_head_q4_cand_mr / rescore_mr bit-for-bit.
typedef struct { ulong base; float inv_t; uint greedy; } hl_row_race;

#define HL_CAND_RACE_GEN_MR(NAME, ROWS)                                                                              \
  HL_KERNEL(HL_WG) void NAME(global const ushort *h, global const uchar *w4, global uint *cand_ids, uint vocab,       \
                             global const hl_row_race *row_cfg, uint vocab_base) {                                   \
    local ushort hs[ROWS][HL_HIDDEN];                                                                                \
    local hl_row_race cfg[ROWS];                                                                                     \
    local float top_v[ROWS * 2 * HL_SG];                                                                             \
    local uint top_i[ROWS * 2 * HL_SG];                                                                              \
    local uint top_k[ROWS * 2 * HL_SG];                                                                              \
    const uint t = get_local_id(0), lane = get_sub_group_local_id();                                                 \
    for (uint i = t; i < ROWS * HL_HIDDEN; i += HL_WG) hs[i / HL_HIDDEN][i % HL_HIDDEN] = h[i];                      \
    if (t < ROWS) cfg[t] = row_cfg[t];                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    const uint chunk = (vocab + HL_WG - 1u) / HL_WG;                                                                 \
    const uint j0 = get_group_id(0) * chunk, j1 = min(j0 + chunk, vocab);                                            \
    const uint sg = get_sub_group_id();                                                                              \
    global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);                          \
    float b0[ROWS], b1[ROWS];                                                                                        \
    uint k0[ROWS], k1[ROWS], i0[ROWS], i1[ROWS];                                                                     \
    _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                              \
      b0[r] = -INFINITY; b1[r] = -INFINITY; k0[r] = 0; k1[r] = 0; i0[r] = HL_NONE; i1[r] = HL_NONE;                  \
    }                                                                                                                \
    for (uint j = j0 + sg; j < j1; j += HL_SG) {                                                                     \
      global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;                                                       \
      global const ushort *sc = scales + (ulong)j * HL_NB;                                                           \
      float acc[ROWS];                                                                                               \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;                                               \
      for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], ROWS)                     \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                            \
        const float dot = sub_group_reduce_add(acc[r]);                                                              \
        if (lane == 0) {                                                                                             \
          if (cfg[r].greedy) {                                                                                       \
            hl_take2_race(dot, 0u, j, &b0[r], &k0[r], &i0[r], &b1[r], &k1[r], &i1[r]);                               \
          } else {                                                                                                   \
            const float v = hl_cap(dot, 30.0f) * cfg[r].inv_t;                                                       \
            const ulong x = hl_mix(cfg[r].base ^ (ulong)(vocab_base + j));                                           \
            const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));           \
            const float score = v - log(-log(u));                                                                    \
            hl_take2_race(score, hl_key(v), j, &b0[r], &k0[r], &i0[r], &b1[r], &k1[r], &i1[r]);                      \
          }                                                                                                          \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
    if (lane == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                               \
      top_v[r * 2 * HL_SG + 2 * sg] = b0[r]; top_i[r * 2 * HL_SG + 2 * sg] = i0[r]; top_k[r * 2 * HL_SG + 2 * sg] = k0[r]; \
      top_v[r * 2 * HL_SG + 2 * sg + 1] = b1[r]; top_i[r * 2 * HL_SG + 2 * sg + 1] = i1[r]; top_k[r * 2 * HL_SG + 2 * sg + 1] = k1[r]; \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    if (t == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                  \
      float w0 = -INFINITY, w1 = -INFINITY;                                                                          \
      uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;                                                           \
      hl_merge2(top_v + r * 2 * HL_SG, top_i + r * 2 * HL_SG, top_k + r * 2 * HL_SG, 2 * HL_SG, 1,                   \
                &w0, &wi0, &w1, &wi1, &wk0, &wk1);                                                                   \
      cand_ids[r * HL_CAND + get_group_id(0) * 2] = wi0;                                                             \
      cand_ids[r * HL_CAND + get_group_id(0) * 2 + 1] = wi1;                                                         \
    }                                                                                                                \
  }

HL_CAND_MR(tf_ink2_head_q4_cand_mr2, 2)
HL_CAND_MR(tf_ink2_head_q4_cand_mr3, 3)
HL_CAND_MR(tf_ink2_head_q4_cand_mr4, 4)
HL_CAND_MR(tf_ink2_head_q4_cand_mr5, 5)
HL_CAND_MR(tf_ink2_head_q4_cand_mr6, 6)
HL_CAND_MR(tf_ink2_head_q4_cand_mr7, 7)
HL_CAND_MR(tf_ink2_head_q4_cand_mr8, 8)

HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr2, 2)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr3, 3)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr4, 4)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr5, 5)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr6, 6)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr7, 7)
HL_CAND_RACE_MR(tf_ink2_head_q4_cand_race_mr8, 8)

HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr2, 2)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr3, 3)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr4, 4)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr5, 5)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr6, 6)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr7, 7)
HL_CAND_RACE_GEN_MR(tf_ink2_head_q4_cand_race_gen_mr8, 8)

// Batched multi-stream candidate selection for >8 rows (up to 32 rows) in one launch:
// grid = (ceil(rows / 8), HL_WG=128, 1) so all row tiles for the same 1 MB vocab slice run together in L2 cache.
HL_KERNEL(HL_WG) void tf_ink2_head_q4_cand_race_gen_batch(global const ushort *h, global const uchar *w4,
                                                          global uint *cand_ids, uint vocab,
                                                          global const hl_row_race *row_cfg, uint vocab_base,
                                                          uint rows) {
  local ushort hs[8][HL_HIDDEN];
  local hl_row_race cfg[8];
  local float top_v[8 * 2 * HL_SG];
  local uint top_i[8 * 2 * HL_SG];
  local uint top_k[8 * 2 * HL_SG];
  const uint tile = get_group_id(0), slice = get_group_id(1);
  const uint r0 = tile * 8u;
  const uint t = get_local_id(0), lane = get_sub_group_local_id();
  for (uint i = t; i < 8u * HL_HIDDEN; i += HL_WG) {
    const uint lr = i / HL_HIDDEN, c = i % HL_HIDDEN;
    const uint gr = min(r0 + lr, rows - 1u);
    hs[lr][c] = h[(size_t)gr * HL_HIDDEN + c];
  }
  if (t < 8u) cfg[t] = row_cfg[min(r0 + t, rows - 1u)];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint chunk = (vocab + HL_WG - 1u) / HL_WG;
  const uint j0 = slice * chunk, j1 = min(j0 + chunk, vocab);
  const uint sg = get_sub_group_id();
  global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);
  float b0[8], b1[8];
  uint k0[8], k1[8], i0[8], i1[8];
  _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    b0[r] = -INFINITY; b1[r] = -INFINITY; k0[r] = 0; k1[r] = 0; i0[r] = HL_NONE; i1[r] = HL_NONE;
  }
  for (uint j = j0 + sg; j < j1; j += HL_SG) {
    global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;
    global const ushort *sc = scales + (ulong)j * HL_NB;
    float acc[8];
    _Pragma("unroll") for (uint r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], 8)
    _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
      const float dot = sub_group_reduce_add(acc[r]);
      if (lane == 0) {
        if (cfg[r].greedy) {
          hl_take2_race(dot, 0u, j, &b0[r], &k0[r], &i0[r], &b1[r], &k1[r], &i1[r]);
        } else {
          const float v = hl_cap(dot, 30.0f) * cfg[r].inv_t;
          const ulong x = hl_mix(cfg[r].base ^ (ulong)(vocab_base + j));
          const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
          const float score = v - log(-log(u));
          hl_take2_race(score, hl_key(v), j, &b0[r], &k0[r], &i0[r], &b1[r], &k1[r], &i1[r]);
        }
      }
    }
  }
  if (lane == 0) _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    top_v[r * 2 * HL_SG + 2 * sg] = b0[r]; top_i[r * 2 * HL_SG + 2 * sg] = i0[r]; top_k[r * 2 * HL_SG + 2 * sg] = k0[r];
    top_v[r * 2 * HL_SG + 2 * sg + 1] = b1[r]; top_i[r * 2 * HL_SG + 2 * sg + 1] = i1[r]; top_k[r * 2 * HL_SG + 2 * sg + 1] = k1[r];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    if (r0 + r >= rows) continue;
    float w0 = -INFINITY, w1 = -INFINITY;
    uint wi0 = HL_NONE, wi1 = HL_NONE, wk0 = 0, wk1 = 0;
    hl_merge2(top_v + r * 2 * HL_SG, top_i + r * 2 * HL_SG, top_k + r * 2 * HL_SG, 2 * HL_SG, 1,
              &w0, &wi0, &w1, &wi1, &wk0, &wk1);
    cand_ids[(size_t)(r0 + r) * HL_CAND + slice * 2] = wi0;
    cand_ids[(size_t)(r0 + r) * HL_CAND + slice * 2 + 1] = wi1;
  }
}

// Kernel 2A/2B for a verify window: grid (32, rows), one row a work-group row. Row `r`'s candidates are rescored
// against the resident bf16 head at `h + r * HL_HIDDEN`, the same dot and epilogue as the one-row kernels.
HL_KERNEL(HL_WG) void tf_ink2_head_bf16_rescore_mr(global const ushort *h, global const ushort *unembed,
                                                  global const uint *cand_ids, global float *cand_val,
                                                  uint n_cand, uint vocab) {
  local float hs[HL_HIDDEN];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint r = get_group_id(1);
  const size_t hb = (size_t)r * HL_HIDDEN;
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[hb + i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint c = get_group_id(0) * HL_SG + get_sub_group_id();
  if (c >= n_cand) return;
  const size_t cb = (size_t)r * HL_CAND + c;
  const uint id = cand_ids[cb];
  float logit = -INFINITY;
  if (id < vocab) {
    float s;
    HL_RESCORE_ROW(unembed, hs, id, lane, s)
    if (lane == 0) {
      logit = hl_cap(hl_bf2f(hl_f2bf(s)), 30.0f);
      if (isnan(logit)) logit = -INFINITY;
    }
  }
  if (lane == 0) cand_val[cb] = logit;
}

HL_KERNEL(HL_WG) void tf_ink2_head_bf16_rescore_race_mr(global const ushort *h, global const ushort *unembed,
                                                       global const uint *cand_ids, global float *cand_val,
                                                       global uint *cand_key, uint n_cand, uint vocab, uint seed_lo,
                                                       uint seed_hi, uint pos0, float inv_t, uint vocab_base) {
  local float hs[HL_HIDDEN];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint r = get_group_id(1);
  const size_t hb = (size_t)r * HL_HIDDEN;
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[hb + i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong seed = ((ulong)seed_hi << 32) | seed_lo;
  const ulong base = hl_mix(hl_mix(seed + 0x9E3779B97F4A7C15UL) ^ ((ulong)(pos0 + r) * 0xD1B54A32D192ED03UL));
  const uint c = get_group_id(0) * HL_SG + get_sub_group_id();
  if (c >= n_cand) return;
  const size_t cb = (size_t)r * HL_CAND + c;
  const uint id = cand_ids[cb];
  float score = -INFINITY;
  uint key = 0;
  if (id < vocab) {
    float s;
    HL_RESCORE_ROW(unembed, hs, id, lane, s)
    if (lane == 0) {
      const float logit = hl_cap(hl_bf2f(hl_f2bf(s)), 30.0f);
      const float v = logit * inv_t;
      const ulong x = hl_mix(base ^ (ulong)(vocab_base + id));
      const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
      score = isnan(v) ? -INFINITY : v - log(-log(u));
      key = hl_key(v);
    }
  }
  if (lane == 0) {
    cand_val[cb] = score;
    cand_key[cb] = key;
  }
}

// Per-row generalized BF16 rescore for multi-stream / mixed-sampling batches (greedy or per-row Gumbel race).
HL_KERNEL(HL_WG) void tf_ink2_head_bf16_rescore_race_gen_mr(global const ushort *h, global const ushort *unembed,
                                                            global const uint *cand_ids, global float *cand_val,
                                                            global uint *cand_key, uint n_cand, uint vocab,
                                                            global const hl_row_race *row_cfg, uint vocab_base) {
  local float hs[HL_HIDDEN];
  const uint t = get_local_id(0);
  const uint lane = get_sub_group_local_id();
  const uint r = get_group_id(1);
  const size_t hb = (size_t)r * HL_HIDDEN;
  for (uint i = t; i < HL_HIDDEN; i += HL_WG) hs[i] = hl_bf2f(h[hb + i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const hl_row_race rc = row_cfg[r];
  const uint c = get_group_id(0) * HL_SG + get_sub_group_id();
  if (c >= n_cand) return;
  const size_t cb = (size_t)r * HL_CAND + c;
  const uint id = cand_ids[cb];
  float score = -INFINITY;
  uint key = 0;
  if (id < vocab) {
    float s;
    HL_RESCORE_ROW(unembed, hs, id, lane, s)
    if (lane == 0) {
      const float logit = hl_cap(hl_bf2f(hl_f2bf(s)), 30.0f);
      if (rc.greedy) {
        score = isnan(logit) ? -INFINITY : logit;
        key = 0u;
      } else {
        const float v = logit * rc.inv_t;
        const ulong x = hl_mix(rc.base ^ (ulong)(vocab_base + id));
        const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
        score = isnan(v) ? -INFINITY : v - log(-log(u));
        key = hl_key(v);
      }
    }
  }
  if (lane == 0) {
    cand_val[cb] = score;
    cand_key[cb] = key;
  }
}

// Kernel 3A/3B for a verify window: grid (1, rows), one work-group a row, the same fold and 16-byte winner a row.
HL_KERNEL(HL_CAND) void tf_ink2_head_rescore_pick_mr(global const float *cand_val, global const uint *cand_ids,
                                                    global uint *out_tok, global hl_win *win16, uint n_cand,
                                                    uint vocab_base) {
  local float best_v[HL_CAND];
  local uint best_i[HL_CAND];
  const uint t = get_local_id(0);
  const uint r = get_group_id(1);
  const size_t base = (size_t)r * HL_CAND;
  float v = (t < n_cand) ? cand_val[base + t] : -INFINITY;
  if (isnan(v)) v = -INFINITY;
  best_v[t] = v;
  best_i[t] = (t < n_cand) ? cand_ids[base + t] : HL_NONE;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint n = HL_CAND >> 1; n > 0; n >>= 1) {
    if (t < n) {
      const float ov = best_v[t + n];
      const uint oi = best_i[t + n];
      if (ov > best_v[t] || (ov == best_v[t] && oi < best_i[t])) {
        best_v[t] = ov; best_i[t] = oi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) {
    out_tok[r] = best_i[0];
    hl_write_win(win16 + r, best_v[0], 0u, best_i[0], vocab_base);
  }
}

HL_KERNEL(HL_CAND) void tf_ink2_head_rescore_race_pick_mr(global const float *cand_val, global const uint *cand_key,
                                                         global const uint *cand_ids, global uint *out_tok,
                                                         global hl_win *win16, uint n_cand, uint vocab_base) {
  local float best_s[HL_CAND];
  local uint best_k[HL_CAND];
  local uint best_i[HL_CAND];
  const uint t = get_local_id(0);
  const uint r = get_group_id(1);
  const size_t base = (size_t)r * HL_CAND;
  float s = (t < n_cand) ? cand_val[base + t] : -INFINITY;
  if (isnan(s)) s = -INFINITY;
  best_s[t] = s;
  best_k[t] = (t < n_cand) ? cand_key[base + t] : 0u;
  best_i[t] = (t < n_cand) ? cand_ids[base + t] : HL_NONE;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint n = HL_CAND >> 1; n > 0; n >>= 1) {
    if (t < n) {
      const float os = best_s[t + n];
      const uint ok = best_k[t + n], oi = best_i[t + n];
      if (os > best_s[t] || (os == best_s[t] && (ok > best_k[t] || (ok == best_k[t] && oi < best_i[t])))) {
        best_s[t] = os; best_k[t] = ok; best_i[t] = oi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) {
    out_tok[r] = best_i[0];
    hl_write_win(win16 + r, best_s[0], best_k[0], best_i[0], vocab_base);
  }
}

// WP-3A (TF_DFLASH2_PROXY4=1): the drafter's draft head and its top-16 in one launch. 256 work-groups of eight
// sub-groups take one contiguous slice of the vocabulary each; a sub-group reads a row's 4-bit codes and scales once,
// accumulates the dot of each of the `ROWS` draft rows (bf16 activations in 32,256 B of local memory for seven), and
// keeps its four best rows. Thread 0 merges the eight sub-groups' four into the work-group's sixteen, which are the
// layout tf_ink2_dflash2_topk writes, so the host merge and the rest of the block are unchanged and no topKeep launch
// runs. An unused entry is INT_MAX.
#define HL_TOPK_MR(NAME, ROWS)                                                                                       \
  HL_KERNEL(HL_WG) void NAME(global const ushort *h, global const uchar *w4, global float *top_v, global int *top_i,  \
                             uint vocab) {                                                                           \
    local ushort hs[ROWS][HL_HIDDEN];                                                                                \
    local float tv[ROWS * HL_SG * 4];                                                                                \
    local uint ti[ROWS * HL_SG * 4];                                                                                 \
    const uint t = get_local_id(0), lane = get_sub_group_local_id();                                                 \
    for (uint i = t; i < ROWS * HL_HIDDEN; i += HL_WG) hs[i / HL_HIDDEN][i % HL_HIDDEN] = h[i];                      \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    const uint chunk = (vocab + HL_TOPK_WG - 1u) / HL_TOPK_WG;                                                       \
    const uint j0 = get_group_id(0) * chunk, j1 = min(j0 + chunk, vocab);                                            \
    const uint sg = get_sub_group_id();                                                                              \
    global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);                          \
    float b0[ROWS], b1[ROWS], b2[ROWS], b3[ROWS];                                                                    \
    uint i0[ROWS], i1[ROWS], i2[ROWS], i3[ROWS];                                                                     \
    _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                              \
      b0[r] = -INFINITY; b1[r] = -INFINITY; b2[r] = -INFINITY; b3[r] = -INFINITY;                                    \
      i0[r] = HL_NONE; i1[r] = HL_NONE; i2[r] = HL_NONE; i3[r] = HL_NONE;                                            \
    }                                                                                                                \
    for (uint j = j0 + sg; j < j1; j += HL_SG) {                                                                     \
      global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;                                                       \
      global const ushort *sc = scales + (ulong)j * HL_NB;                                                           \
      float acc[ROWS];                                                                                               \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;                                               \
      _Pragma("unroll") for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], ROWS)   \
      _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                            \
        const float dot = sub_group_reduce_add(acc[r]);                                                              \
        if (lane == 0) {                                                                                             \
          float bb[4];                                                                                               \
          const float v = hl_bf2f(hl_f2bf(dot));                                                                     \
          uint bi[4];                                                                                                \
          bb[0] = b0[r]; bb[1] = b1[r]; bb[2] = b2[r]; bb[3] = b3[r];                                                \
          bi[0] = i0[r]; bi[1] = i1[r]; bi[2] = i2[r]; bi[3] = i3[r];                                                \
          hl_take4(v, j, bb, bi);                                                                                    \
          b0[r] = bb[0]; b1[r] = bb[1]; b2[r] = bb[2]; b3[r] = bb[3];                                                \
          i0[r] = bi[0]; i1[r] = bi[1]; i2[r] = bi[2]; i3[r] = bi[3];                                                \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
    if (lane == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                               \
      const uint o = r * 4 * HL_SG + sg * 4;                                                                         \
      tv[o] = b0[r]; ti[o] = i0[r];                                                                                  \
      tv[o + 1] = b1[r]; ti[o + 1] = i1[r];                                                                          \
      tv[o + 2] = b2[r]; ti[o + 2] = i2[r];                                                                          \
      tv[o + 3] = b3[r]; ti[o + 3] = i3[r];                                                                          \
    }                                                                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                    \
    if (t == 0) _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {                                                  \
      const uint o = r * 4 * HL_SG;                                                                                  \
      const ulong base = ((ulong)r * HL_TOPK_WG + get_group_id(0)) * HL_TOPK;                                        \
      for (uint i = 0; i < HL_TOPK; ++i) {                                                                           \
        uint best = HL_SG * 4, bx = 0;                                                                               \
        float bv = -INFINITY;                                                                                        \
        for (uint e = 0; e < HL_SG * 4; ++e) {                                                                       \
          if (ti[o + e] == HL_NONE) continue;                                                                        \
          if (tv[o + e] > bv || (tv[o + e] == bv && ti[o + e] < bx)) { bv = tv[o + e]; bx = ti[o + e]; best = e; }  \
        }                                                                                                            \
        if (best == HL_SG * 4) {                                                                                     \
          top_v[base + i] = -INFINITY;                                                                               \
          top_i[base + i] = 0x7FFFFFFF;                                                                              \
        } else {                                                                                                     \
          top_v[base + i] = bv;                                                                                      \
          top_i[base + i] = (int)bx;                                                                                 \
          ti[o + best] = HL_NONE;                                                                                    \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
  }

HL_TOPK_MR(tf_ink2_draft_head_q4_topk1, 1)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk2, 2)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk3, 3)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk4, 4)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk5, 5)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk6, 6)
HL_TOPK_MR(tf_ink2_draft_head_q4_topk7, 7)

// Multi-stream batched draft head top-16 for arbitrary row count in one launch:
// grid = (ceil(rows / 8), HL_TOPK_WG=256, 1) so all row tiles for the same 1 MB vocab slice run together in L2 cache.
HL_KERNEL(HL_WG) void tf_ink2_draft_head_q4_topk_batch(global const ushort *h, global const uchar *w4,
                                                       global float *top_v, global int *top_i,
                                                       uint vocab, uint rows) {
  local ushort hs[8][HL_HIDDEN];
  local float tv[8 * HL_SG * 4];
  local uint ti[8 * HL_SG * 4];
  const uint tile = get_group_id(0), slice = get_group_id(1);
  const uint r0 = tile * 8u;
  const uint t = get_local_id(0), lane = get_sub_group_local_id();
  for (uint i = t; i < 8u * HL_HIDDEN; i += HL_WG) {
    const uint lr = i / HL_HIDDEN, c = i % HL_HIDDEN;
    const uint gr = min(r0 + lr, rows - 1u);
    hs[lr][c] = h[(size_t)gr * HL_HIDDEN + c];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint chunk = (vocab + HL_TOPK_WG - 1u) / HL_TOPK_WG;
  const uint j0 = slice * chunk, j1 = min(j0 + chunk, vocab);
  const uint sg = get_sub_group_id();
  global const ushort *scales = (global const ushort *)(w4 + (ulong)vocab * HL_ROWBYTES);
  float b0[8], b1[8], b2[8], b3[8];
  uint i0[8], i1[8], i2[8], i3[8];
  _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    b0[r] = -INFINITY; b1[r] = -INFINITY; b2[r] = -INFINITY; b3[r] = -INFINITY;
    i0[r] = HL_NONE; i1[r] = HL_NONE; i2[r] = HL_NONE; i3[r] = HL_NONE;
  }
  for (uint j = j0 + sg; j < j1; j += HL_SG) {
    global const uchar *codes = w4 + (ulong)j * HL_ROWBYTES;
    global const ushort *sc = scales + (ulong)j * HL_NB;
    float acc[8];
    _Pragma("unroll") for (uint r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (uint p = 0; p < HL_PLANES; ++p) HL_PLANE_MR(acc, codes, sc, p, lane, &hs[0][0], 8)
    _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
      const float dot = sub_group_reduce_add(acc[r]);
      if (lane == 0) {
        float bb[4];
        const float v = hl_bf2f(hl_f2bf(dot));
        uint bi[4];
        bb[0] = b0[r]; bb[1] = b1[r]; bb[2] = b2[r]; bb[3] = b3[r];
        bi[0] = i0[r]; bi[1] = i1[r]; bi[2] = i2[r]; bi[3] = i3[r];
        hl_take4(v, j, bb, bi);
        b0[r] = bb[0]; b1[r] = bb[1]; b2[r] = bb[2]; b3[r] = bb[3];
        i0[r] = bi[0]; i1[r] = bi[1]; i2[r] = bi[2]; i3[r] = bi[3];
      }
    }
  }
  if (lane == 0) _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    const uint o = r * 4 * HL_SG + sg * 4;
    tv[o] = b0[r]; ti[o] = i0[r];
    tv[o + 1] = b1[r]; ti[o + 1] = i1[r];
    tv[o + 2] = b2[r]; ti[o + 2] = i2[r];
    tv[o + 3] = b3[r]; ti[o + 3] = i3[r];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) _Pragma("unroll") for (uint r = 0; r < 8; ++r) {
    if (r0 + r >= rows) continue;
    const uint o = r * 4 * HL_SG;
    const ulong base = ((ulong)(r0 + r) * HL_TOPK_WG + slice) * HL_TOPK;
    for (uint i = 0; i < HL_TOPK; ++i) {
      uint best = HL_SG * 4, bx = 0;
      float bv = -INFINITY;
      for (uint e = 0; e < HL_SG * 4; ++e) {
        if (ti[o + e] == HL_NONE) continue;
        if (tv[o + e] > bv || (tv[o + e] == bv && ti[o + e] < bx)) { bv = tv[o + e]; bx = ti[o + e]; best = e; }
      }
      if (best == HL_SG * 4) {
        top_v[base + i] = -INFINITY;
        top_i[base + i] = 0x7FFFFFFF;
      } else {
        top_v[base + i] = bv;
        top_i[base + i] = (int)bx;
        ti[o + best] = HL_NONE;
      }
    }
  }
}

// XMX DPAS batched 4-bit draft head top-16: reads proxy4 DPAS tile-16 layout (16 vocab rows per sub-group, 1 row/lane),
// computes up to 16 draft rows per pass using BF16xBF16->FP32 XMX DPAS, only 4 KiB SLM, and exact parallel top-16 merge.
// Grid = (ceil(rows / 16), HL_TOPK_WG=256, 1): for <=16 rows reads the 259 MB matrix ONCE; for 17..32 rows two tiles
// run side-by-side per 1 MB vocab slice in L2 cache.
#define HL_DPAS_PAIR(dst, w, s) \
  (dst) = (int)as_uint(intel_convert_bfloat162_as_ushort2((float2)(((float)((w) & 0xFu) - 8.0f) * (s), ((float)(((w) >> 4) & 0xFu) - 8.0f) * (s))))

HL_KERNEL(HL_WG) void tf_ink2_draft_head_q4_dpas_batch(global const ushort *h, global const uchar *w4_dpas,
                                                       global float *top_v, global int *top_i,
                                                       uint vocab, uint rows) {
  local float sg_v[HL_SG][16][4];
  local uint sg_i[HL_SG][16][4];
  const uint tile_r = get_group_id(0), slice = get_group_id(1);
  const uint r0 = tile_r * 16u;
  const uint live = min(16u, rows - r0);
  const uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (lane < 4u) {
    for (uint r = 0; r < 16u; ++r) {
      sg_v[sg][r][lane] = -INFINITY;
      sg_i[sg][r][lane] = HL_NONE;
    }
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  const uint n_vtiles = (vocab + 15u) / 16u;
  const uint vt_chunk = (n_vtiles + HL_TOPK_WG - 1u) / HL_TOPK_WG;
  const uint vt0 = slice * vt_chunk, vt1 = min(vt0 + vt_chunk, n_vtiles);
  global const ushort *scales = (global const ushort *)(w4_dpas + (ulong)n_vtiles * 16u * HL_ROWBYTES);

  for (uint vt = vt0 + sg; vt < vt1; vt += HL_SG) {
    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (uint b = 0; b < HL_NB; ++b) {
      const ulong tb = (ulong)vt * HL_NB + b;
      const uint4 cw = ((global const uint4 *)(w4_dpas + tb * 256u))[lane];
      const float sc = (float)as_half(scales[tb * 16u + lane]);
      int8 b0, b1;
      HL_DPAS_PAIR(b0.s0, cw.x,       sc);
      HL_DPAS_PAIR(b0.s1, cw.x >> 8,  sc);
      HL_DPAS_PAIR(b0.s2, cw.x >> 16, sc);
      HL_DPAS_PAIR(b0.s3, cw.x >> 24, sc);
      HL_DPAS_PAIR(b0.s4, cw.y,       sc);
      HL_DPAS_PAIR(b0.s5, cw.y >> 8,  sc);
      HL_DPAS_PAIR(b0.s6, cw.y >> 16, sc);
      HL_DPAS_PAIR(b0.s7, cw.y >> 24, sc);
      HL_DPAS_PAIR(b1.s0, cw.z,       sc);
      HL_DPAS_PAIR(b1.s1, cw.z >> 8,  sc);
      HL_DPAS_PAIR(b1.s2, cw.z >> 16, sc);
      HL_DPAS_PAIR(b1.s3, cw.z >> 24, sc);
      HL_DPAS_PAIR(b1.s4, cw.w,       sc);
      HL_DPAS_PAIR(b1.s5, cw.w >> 8,  sc);
      HL_DPAS_PAIR(b1.s6, cw.w >> 16, sc);
      HL_DPAS_PAIR(b1.s7, cw.w >> 24, sc);
      short8 a0, a1;
      _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
        const uint gr = min(r0 + r, rows - 1u);
        a0[r] = (short)intel_sub_group_block_read_us(h + (size_t)gr * HL_HIDDEN + b * 32u);
        a1[r] = (short)intel_sub_group_block_read_us(h + (size_t)gr * HL_HIDDEN + b * 32u + 16u);
      }
      acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, acc0);
      acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, acc0);
      if (live > 8u) {
        _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {
          const uint gr = min(r0 + 8u + r, rows - 1u);
          a0[r] = (short)intel_sub_group_block_read_us(h + (size_t)gr * HL_HIDDEN + b * 32u);
          a1[r] = (short)intel_sub_group_block_read_us(h + (size_t)gr * HL_HIDDEN + b * 32u + 16u);
        }
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, acc1);
      }
    }
    const uint j = vt * 16u + lane;
    for (uint r = 0; r < live; ++r) {
      float v = (j < vocab) ? hl_bf2f(hl_f2bf((r < 8u) ? acc0[r] : acc1[r - 8u])) : -INFINITY;
      if (isnan(v)) v = -INFINITY;
      for (uint pass = 0; pass < 4u; ++pass) {
        const float mx = sub_group_reduce_max(v);
        const float thresh = sub_group_broadcast(sg_v[sg][r][3], 0);
        if (mx == -INFINITY || mx < thresh) break;
        const uint win_lane = sub_group_reduce_min((v == mx) ? lane : 16u);
        if (win_lane >= 16u) break;
        if (lane == 0u) {
          float bb[4];
          uint bi[4];
          _Pragma("unroll") for (uint q = 0; q < 4u; ++q) { bb[q] = sg_v[sg][r][q]; bi[q] = sg_i[sg][r][q]; }
          hl_take4(mx, vt * 16u + win_lane, bb, bi);
          _Pragma("unroll") for (uint q = 0; q < 4u; ++q) { sg_v[sg][r][q] = bb[q]; sg_i[sg][r][q] = bi[q]; }
        }
        if (lane == win_lane) v = -INFINITY;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Parallel merge: 16 work-items merge the 16 rows simultaneously (32 candidates -> top 16 each).
  if (lid < live) {
    const uint r = lid;
    const ulong base = ((ulong)(r0 + r) * HL_TOPK_WG + slice) * HL_TOPK;
    for (uint i = 0; i < HL_TOPK; ++i) {
      uint best_s = HL_SG, best_q = 0, bx = 0;
      float bv = -INFINITY;
      for (uint s = 0; s < HL_SG; ++s) {
        for (uint q = 0; q < 4u; ++q) {
          const uint id = sg_i[s][r][q];
          if (id == HL_NONE) continue;
          const float val = sg_v[s][r][q];
          if (val > bv || (val == bv && id < bx)) { bv = val; bx = id; best_s = s; best_q = q; }
        }
      }
      if (best_s == HL_SG) {
        top_v[base + i] = -INFINITY;
        top_i[base + i] = 0x7FFFFFFF;
      } else {
        top_v[base + i] = bv;
        top_i[base + i] = (int)bx;
        sg_i[best_s][r][best_q] = HL_NONE;
      }
    }
  }
}
