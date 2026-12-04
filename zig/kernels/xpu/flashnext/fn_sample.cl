// Qwen3.8 Flash Next GPU sampler (XPU_GPU_SAMPLE=1, image flashnext_sample): the keyed Gumbel race over rank 0's BF16
// logits rows, for top_k 0, top_p 1, min_p 0 and a temperature above 0. Shape-free: the vocabulary V is an argument.
//
// Row `base_row + r` draws at position POS[r]: v = l * inv_t; every v >= row_max * inv_t - 24 races with
// score = v - log(-log(u)), u the 24-bit uniform of splitmix64(keyBase(seed, POS[r]) ^ id) (lanes/sampling.zig keyBase,
// keyBits; inkling2/sample.cl tf_ink2_sample_race). The cut drops no possible winner: the noise lies in [-2.9, 16.7].
// The winner is the largest (score, order_key(v), lower id). That order is total, so the token does not depend on the
// partition or on the reduction order. fn_sample_race_part splits each row into the 256 parts of fn_logits_part for
// every row count; rows = 1 and rows = 2..16 give the same token for the same row.
// row_max is OUT_BEST[row * 4 + 0] from fn_logits_best. A nonfinite logit anywhere in a row, or a nonfinite row_max,
// gives the token 0xFFFFFFFF (the host's error.NonfiniteLogits).

#pragma OPENCL FP_CONTRACT OFF

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define SMP_W 256
#define SMP_NONE 0xFFFFFFFFu

static inline float bf(ushort v) { return as_float((uint)v << 16); }

// Larger float, larger key.
static inline uint order_key(float v) {
  const uint b = as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline ulong race_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9UL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

// (os, ok, oi) beats (bs, bk, bi): the higher score, then the higher key, then the lower id.
static inline bool race_wins(float os, uint ok, uint oi, float bs, uint bk, uint bi) {
  return os > bs || (os == bs && (ok > bk || (ok == bk && oi < bi)));
}

// The group's best (score, key, id) and the OR of its nonfinite flags into slot 0.
static inline void race_reduce(local float *s, local uint *k, local uint *i, local int *nf, int lid) {
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int n = SMP_W >> 1; n > 0; n >>= 1) {
    if (lid < n) {
      nf[lid] |= nf[lid + n];
      if (race_wins(s[lid + n], k[lid + n], i[lid + n], s[lid], k[lid], i[lid])) {
        s[lid] = s[lid + n];
        k[lid] = k[lid + n];
        i[lid] = i[lid + n];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// Grid (256, rows), WG 256: group (g, r) races part g of row base_row + r into OUT_S/K/I[r * 256 + g]. A part with a
// nonfinite logit (or a row with a nonfinite max) writes (INFINITY, SMP_NONE, SMP_NONE); a part without a candidate
// writes (-INFINITY, 0, SMP_NONE).
KERNEL(SMP_W) void fn_sample_race_part(global const ushort *L, global const float *OUT_BEST, global const ulong *POS,
                                       global float *OUT_S, global uint *OUT_K, global uint *OUT_I, int V, int base_row,
                                       uint seed_lo, uint seed_hi, float inv_t) {
  local float best_s[SMP_W];
  local uint best_k[SMP_W];
  local uint best_i[SMP_W];
  local int nonfin[SMP_W];
  const int lid = get_local_id(0), gid = get_group_id(0), r = get_group_id(1);
  const int row = base_row + r;
  const float gmax = OUT_BEST[row * 4];
  const float lo = gmax * inv_t - 24.0f;
  const ulong seed = ((ulong)seed_hi << 32) | (ulong)seed_lo;
  const ulong base_key = race_mix(race_mix(seed + 0x9E3779B97F4A7C15UL) ^ (POS[r] * 0xD1B54A32D192ED03UL));
  const int per = (V + SMP_W - 1) / SMP_W, a = gid * per, b = min(V, a + per);
  global const ushort *l = L + (long)row * V;
  float bs = -INFINITY;
  uint bk = 0, bi = SMP_NONE;
  int nf = 0;
  for (int i = a + lid; i < b; i += SMP_W) {
    const float raw = bf(l[i]);
    if (!isfinite(raw)) {
      nf = 1;
      continue;
    }
    const float v = raw * inv_t;
    if (!isfinite(v)) {
      nf = 1;
      continue;
    }
    if (!(v >= lo)) continue;
    const ulong x = race_mix(base_key ^ (ulong)(uint)i);
    const float u = fmin(((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f), as_float(0x3F7FFFFFu));
    const float score = v - log(-log(u));
    const uint k = order_key(v);
    if (race_wins(score, k, (uint)i, bs, bk, bi)) {
      bs = score;
      bk = k;
      bi = (uint)i;
    }
  }
  best_s[lid] = bs;
  best_k[lid] = bk;
  best_i[lid] = bi;
  nonfin[lid] = nf;
  race_reduce(best_s, best_k, best_i, nonfin, lid);
  if (lid == 0) {
    const int at = r * SMP_W + gid;
    if (nonfin[0] || !isfinite(gmax)) {
      OUT_S[at] = INFINITY;
      OUT_K[at] = SMP_NONE;
      OUT_I[at] = SMP_NONE;
    } else {
      OUT_S[at] = best_s[0];
      OUT_K[at] = best_k[0];
      OUT_I[at] = best_i[0];
    }
  }
}

// Grid (rows), WG 256: row r's 256 parts in the same order to OUT_TOK[r]; SMP_NONE if any part saw a nonfinite logit.
KERNEL(SMP_W) void fn_sample_race_final(global const float *IN_S, global const uint *IN_K, global const uint *IN_I,
                                        global uint *OUT_TOK) {
  local float best_s[SMP_W];
  local uint best_k[SMP_W];
  local uint best_i[SMP_W];
  local int nonfin[SMP_W];
  const int lid = get_local_id(0), r = get_group_id(0);
  const int at = r * SMP_W + lid;
  const float s = IN_S[at];
  const uint i = IN_I[at];
  best_s[lid] = s;
  best_k[lid] = IN_K[at];
  best_i[lid] = i;
  nonfin[lid] = (i == SMP_NONE && s == INFINITY) ? 1 : 0;
  race_reduce(best_s, best_k, best_i, nonfin, lid);
  if (lid == 0) OUT_TOK[r] = nonfin[0] ? SMP_NONE : best_i[0];
}
