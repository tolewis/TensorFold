// Qwen3.8 Flash Next / Qwen4 QSA attention with an int8 K/V cache (XPU_KV_INT8=1) on Intel Xe2.
//
// This image is its own .bin, built at 128 GRF with FMA contraction on (-cl-mad-enable and no contraction pragma), so the
// Q.K and P.V folds run as `mad` instructions. Every shape is a kernel argument (NQ, NKV, PW, R, NS), so one image
// serves Qwen4-35B-A3B and Qwen3.8-125B at TP 1, 2 and 4.
//
// Cache formats (head_dim 256, index_dim 128, one symmetric scale a head a position):
//   KC, VC      [cap, NKV, 256] int8 codes, KS, VS [cap, NKV] f32 scales (value = code * scale)
//   POOLED      [(cap + 3) / 4, 128] int8 codes, PS [(cap + 3) / 4] f32 scales
//   IKC         a 16384-row ring of raw bf16 indexer keys: row `pos & 16383`. The pool reads at most 8195 rows back
//               (an 8192-row chunk and the 3-row tail of the open block), so the ring never overwrites a live row.
// The code rule is attention_fast.cl's: scale = amax / 127, code = rint(x * 127 / amax) clamped to [-127, 127], and
// every code is zero when amax is zero.
//
// The sparse kernels write PM in log2 units (the 1/sqrt(256) softmax scale and log2(e) are folded into the key
// scale), and fn_attn_merge_gate reads them as such. Their PO rows hold dim d at index d.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define UNROLL __attribute__((opencl_unroll_hint))

#define LOG2E 1.4426950408889634f
#define IKC_MASK 16383
#define SPLIT 32 // keys a slice: at most 65 slices since NKR <= 2051
#define CHUNK 8  // keys a work-group stages in SLM at once

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Work-group sum and max over `nsg` sub-groups (fixed order, so the result is the same in every work-group).
static inline float wg_sum(float v, local float *red, int nsg) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < nsg; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

static inline float wg_max(float v, local float *red, int nsg) {
  const float s = sub_group_reduce_max(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float m = 0.0f;
  for (int i = 0; i < nsg; i++) m = fmax(m, red[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  return m;
}

// One int8 code: x * 127 / amax rounded to nearest even and clamped to [-127, 127]; `inv` is 0 when amax is 0.
static inline char q8(float x, float inv) { return (char)convert_int_sat(clamp(rint(x * inv), -127.0f, 127.0f)); }
static inline float q8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 0.0f; }
static inline float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }

static inline int partner_dim(int d, int half_d) { return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d); }

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

// fn_attn_prep with int8 K/V and the IKC ring. Grid: (R, NQ + NKV + 5), WG = 256 (NI = 4, IHD = 128, HD = 256, HALF = 32).
// Q and IQ stay bf16. Head NQ + hk writes the RoPE'd K row and the raw V row of KV head hk as codes and one scale each.
KERNEL(256) void fn_attn_prep_int8(global const ushort *P, int pos0, global const float *QW, global const float *KW,
                                   global const float *IW, global const float *INV, global ushort *Q, global char *KC,
                                   global float *KS, global char *VC, global float *VS, global ushort *IQ,
                                   global ushort *IKC, float eps, int PW, int NQ, int NKV) {
  local float red[16];
  local float red_v[16];
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos = pos0 + r;
  const long row = (long)r * PW;
  if (head >= NQ + NKV + NI) {
    if (d < IHD) IKC[(long)(pos & IKC_MASK) * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
    return;
  }
  const bool index = head >= NQ + NKV;
  const int width = index ? IHD : HD;
  const bool live = d < width;
  const long src = row + (head < NQ ? head * 2 * HD
                                    : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                       : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
  global const float *w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
  const float x = live ? bf(P[src + d]) : 0.0f;
  const float tot = wg_sum(x * x, red, 16);
  const float rinv = rsqrt(tot / (float)width + eps);
  if (!live) return;
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * w[d]);
  const float xpn = rbf((bf(P[src + p]) * rinv) * w[p]);
  const float out = rbf(apply_rope(xn, xpn, d, HALF, pos, INV));
  if (head < NQ) {
    Q[((long)r * NQ + head) * HD + d] = to_bf(out);
  } else if (!index) {
    // All 256 threads are live here: the two maxima share one pair of barriers.
    const int hk = head - NQ;
    const float v = bf(P[row + NQ * 2 * HD + NKV * HD + hk * HD + d]);
    const float ka = sub_group_reduce_max(fabs(out));
    const float va = sub_group_reduce_max(fabs(v));
    if (get_sub_group_local_id() == 0) {
      red[get_sub_group_id()] = ka;
      red_v[get_sub_group_id()] = va;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float k_amax = 0.0f, v_amax = 0.0f;
    for (int i = 0; i < 16; i++) {
      k_amax = fmax(k_amax, red[i]);
      v_amax = fmax(v_amax, red_v[i]);
    }
    const long at = (long)pos * NKV + hk;
    KC[at * HD + d] = q8(out, q8_inv(k_amax));
    VC[at * HD + d] = q8(v, q8_inv(v_amax));
    if (d == 0) {
      KS[at] = q8_scale(k_amax);
      VS[at] = q8_scale(v_amax);
    }
  } else {
    IQ[((long)r * NI + (head - NQ - NKV)) * IHD + d] = to_bf(out);
  }
}

// Pool completed blocks of 4 ring indexer keys into int8 codes: grid ((pos0 + R)/4 - pos0/4), WG = 128.
KERNEL(128) void fn_qsa_pool_int8(global const ushort *IKC, global char *POOLED, global float *PS, int pos0,
                                  global const float *W, global const float *INV, float eps, int R) {
  local float red[8];
  local float xs[128];
  const int DI = 128, HALF = 32, RATIO = 4;
  const int b = pos0 / RATIO + get_group_id(0), d = get_local_id(0);
  if (RATIO * b + RATIO > pos0 + R) return;
  // 4 * b is a multiple of 4 and the ring holds 4096 rows, so the 4 rows of a block are contiguous in the ring.
  const long first = (long)((RATIO * b) & IKC_MASK);
  float acc = bf(IKC[first * DI + d]);
  for (int k = 1; k < RATIO; k++) acc += bf(IKC[(first + k) * DI + d]);
  const float x = rbf(acc * 0.25f);
  xs[d] = x;
  const float tot = wg_sum(x * x, red, 8);
  const float rinv = rsqrt(tot / (float)DI + eps);
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * W[d]);
  const float xpn = rbf((xs[p] * rinv) * W[p]);
  const float out = rbf(apply_rope(xn, xpn, d, HALF, RATIO * b, INV));
  const float amax = wg_max(fabs(out), red, 8);
  POOLED[(long)b * DI + d] = q8(out, q8_inv(amax));
  if (d == 0) PS[b] = q8_scale(amax);
}

// fn_qsa_scores over int8 pooled keys: grid ((R + 15) / 16, (complete_max + 63) / 64), WG = 256 (64 blocks x 16 rows).
// ReLU is positively homogeneous and PS[b] >= 0, so sum_h relu(q_h . (code * s)) = s * sum_h relu(q_h . code).
KERNEL(256) void fn_qsa_scores_int8(global const ushort *IQ, global const char *POOLED, global const float *PS,
                                    int pos0, global float *SC, int NB, int R) {
  local ushort qs[16][512];
  const int r0 = (int)get_group_id(0) * 16, j = (int)get_group_id(1), lid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (r0 >= R) return;
  const int m_rows = min(16, R - r0);
  const int complete_max = (pos0 + r0 + m_rows) / 4;
  if (complete_max <= 512 || j * 64 >= complete_max) return;
  for (int e = lid; e < m_rows * 512; e += 256) qs[e >> 9][e & 511] = IQ[(long)r0 * 512 + e];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int bs = 0; bs < 4; bs++) {
    const int b = j * 64 + bs * 16 + sg;
    if (b >= complete_max) break;
    const float8 k8 = convert_float8(as_char8(*(global const uint2 *)(POOLED + (long)b * 128 + lane * 8)));
    const float scale = PS[b] * 0.08838834764831845f; // 1 / sqrt(128)
    for (int rr = 0; rr < m_rows; rr++) {
      const int r = r0 + rr;
      const int complete_r = (pos0 + r + 1) / 4;
      if (complete_r <= 512 || b >= complete_r) continue;
      float total = 0.0f;
      UNROLL for (int h = 0; h < 4; h++) {
        const int q0 = h * 128 + lane * 8;
        float part = k8.s0 * bf(qs[rr][q0]);
        part = fma(k8.s1, bf(qs[rr][q0 + 1]), part);
        part = fma(k8.s2, bf(qs[rr][q0 + 2]), part);
        part = fma(k8.s3, bf(qs[rr][q0 + 3]), part);
        part = fma(k8.s4, bf(qs[rr][q0 + 4]), part);
        part = fma(k8.s5, bf(qs[rr][q0 + 5]), part);
        part = fma(k8.s6, bf(qs[rr][q0 + 6]), part);
        part = fma(k8.s7, bf(qs[rr][q0 + 7]), part);
        total += fmax(sub_group_reduce_add(part), 0.0f);
      }
      if (lane == 0) SC[(long)r * NB + b] = total * scale;
    }
  }
}

// The query row of head qh as 16 floats a lane, dims lane * 16 .. lane * 16 + 15 (one 32-byte read a lane).
static inline void load_q16(global const ushort *Q, long at, int lane, float q[16]) {
  const uint8 u = *(global const uint8 *)(Q + at * 256 + lane * 16);
  q[0] = as_float(u.s0 << 16), q[1] = as_float(u.s0 & 0xffff0000u);
  q[2] = as_float(u.s1 << 16), q[3] = as_float(u.s1 & 0xffff0000u);
  q[4] = as_float(u.s2 << 16), q[5] = as_float(u.s2 & 0xffff0000u);
  q[6] = as_float(u.s3 << 16), q[7] = as_float(u.s3 & 0xffff0000u);
  q[8] = as_float(u.s4 << 16), q[9] = as_float(u.s4 & 0xffff0000u);
  q[10] = as_float(u.s5 << 16), q[11] = as_float(u.s5 & 0xffff0000u);
  q[12] = as_float(u.s6 << 16), q[13] = as_float(u.s6 & 0xffff0000u);
  q[14] = as_float(u.s7 << 16), q[15] = as_float(u.s7 & 0xffff0000u);
}

static inline float dot16_i8(const float q[16], uint4 codes) {
  const float16 k = convert_float16(as_char16(codes));
  float d = q[0] * k.s0;
  d = fma(q[1], k.s1, d), d = fma(q[2], k.s2, d), d = fma(q[3], k.s3, d);
  d = fma(q[4], k.s4, d), d = fma(q[5], k.s5, d), d = fma(q[6], k.s6, d), d = fma(q[7], k.s7, d);
  d = fma(q[8], k.s8, d), d = fma(q[9], k.s9, d), d = fma(q[10], k.sa, d), d = fma(q[11], k.sb, d);
  d = fma(q[12], k.sc, d), d = fma(q[13], k.sd, d), d = fma(q[14], k.se, d), d = fma(q[15], k.sf, d);
  return d;
}

static inline void acc16_i8(float o[16], float pv, uint4 codes) {
  const float16 v = convert_float16(as_char16(codes));
  o[0] = fma(pv, v.s0, o[0]), o[1] = fma(pv, v.s1, o[1]), o[2] = fma(pv, v.s2, o[2]), o[3] = fma(pv, v.s3, o[3]);
  o[4] = fma(pv, v.s4, o[4]), o[5] = fma(pv, v.s5, o[5]), o[6] = fma(pv, v.s6, o[6]), o[7] = fma(pv, v.s7, o[7]);
  o[8] = fma(pv, v.s8, o[8]), o[9] = fma(pv, v.s9, o[9]), o[10] = fma(pv, v.sa, o[10]), o[11] = fma(pv, v.sb, o[11]);
  o[12] = fma(pv, v.sc, o[12]), o[13] = fma(pv, v.sd, o[13]), o[14] = fma(pv, v.se, o[14]), o[15] = fma(pv, v.sf, o[15]);
}

static inline float dot16_bf(const float q[16], uint4 lo, uint4 hi) {
  const uint a[8] = {lo.s0, lo.s1, lo.s2, lo.s3, hi.s0, hi.s1, hi.s2, hi.s3};
  float d = 0.0f;
  UNROLL for (int i = 0; i < 8; i++) {
    d = fma(q[2 * i], as_float(a[i] << 16), d);
    d = fma(q[2 * i + 1], as_float(a[i] & 0xffff0000u), d);
  }
  return d;
}

static inline void acc16_bf(float o[16], float p, uint4 lo, uint4 hi) {
  const uint a[8] = {lo.s0, lo.s1, lo.s2, lo.s3, hi.s0, hi.s1, hi.s2, hi.s3};
  UNROLL for (int i = 0; i < 8; i++) {
    o[2 * i] = fma(p, as_float(a[i] << 16), o[2 * i]);
    o[2 * i + 1] = fma(p, as_float(a[i] & 0xffff0000u), o[2 * i + 1]);
  }
}

// One slice's partials: m in log2 units, l, and the 256 dims of o (dim d at index d).
static inline void store_partials(global float *PM, global float *PL, global float *PO, long base, int lane, float m,
                                  float l, const float o[16]) {
  if (lane == 0) {
    PM[base] = m;
    PL[base] = l;
  }
  global float4 *dst = (global float4 *)(PO + base * 256 + lane * 16);
  dst[0] = (float4)(o[0], o[1], o[2], o[3]);
  dst[1] = (float4)(o[4], o[5], o[6], o[7]);
  dst[2] = (float4)(o[8], o[9], o[10], o[11]);
  dst[3] = (float4)(o[12], o[13], o[14], o[15]);
}

// The key of slot j of row r: the selected key when the row is sparse, else j itself.
static inline long key_at(global const int *IDS, int sparse, int r, int j) {
  return sparse ? (long)IDS[(long)r * 2052 + j] : (long)j;
}

// GQA-shared int8 sparse attention: one work-group of 8 sub-groups owns KV head hk and its GQA (<= 8) query heads, so
// each selected key and value row is read from memory once for all of them. Grid: (NS, NKV, R), WG = 128.
// A slice of SPLIT keys runs in chunks of CHUNK: the 128 threads stage a chunk's K and V codes (16 bytes a thread
// each) and scales in SLM while holding the next chunk's codes in registers; then each sub-group folds the chunk into
// its head's online softmax with one rescale a chunk.
KERNEL(128) void fn_attn_sparse_gqa8_int8(global const ushort *Q, global const char *KC, global const float *KS,
                                          global const char *VC, global const float *VS, global const int *IDS,
                                          global const int *NKR, global const int *SPR, global float *PM,
                                          global float *PL, global float *PO, int NS, int NQ, int NKV) {
  local uint4 ks[CHUNK][16];
  local uint4 vs[CHUNK][16];
  local float ksc[CHUNK];
  local float vsc[CHUNK];
  const int sp = get_group_id(0), hk = get_group_id(1), r = get_group_id(2);
  const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return; // the merge reads only the (nkeys + 31) / 32 slices that hold keys
  const int j1 = min(j0 + SPLIT, nkeys);
  const bool active = sg < GQA;
  const int qh = hk * GQA + sg;
  const int k_idx = lid >> 4, c = lid & 15;
  const float k_mul = LOG2E / 16.0f; // 1 / sqrt(256) and log2(e) folded into the key scale

  float q[16], o[16];
  if (active) load_q16(Q, (long)r * NQ + qh, lane, q);
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;

  uint4 nk = (uint4)(0), nv = (uint4)(0);
  float nks = 0.0f, nvs = 0.0f;
  if (j0 + k_idx < j1) {
    const long kv = key_at(IDS, sparse, r, j0 + k_idx) * NKV + hk;
    nk = *(global const uint4 *)(KC + kv * 256 + c * 16);
    nv = *(global const uint4 *)(VC + kv * 256 + c * 16);
    nks = KS[kv] * k_mul;
    nvs = VS[kv];
  }
  for (int jb = j0; jb < j1; jb += CHUNK) {
    const int bk = min(CHUNK, j1 - jb);
    if (k_idx < bk) {
      ks[k_idx][c] = nk;
      vs[k_idx][c] = nv;
      if (c == 0) {
        ksc[k_idx] = nks;
        vsc[k_idx] = nvs;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (jb + CHUNK + k_idx < j1) {
      const long kv = key_at(IDS, sparse, r, jb + CHUNK + k_idx) * NKV + hk;
      nk = *(global const uint4 *)(KC + kv * 256 + c * 16);
      nv = *(global const uint4 *)(VC + kv * 256 + c * 16);
      nks = KS[kv] * k_mul;
      nvs = VS[kv];
    }
    if (active) {
      float s[CHUNK];
      float mn = m;
      UNROLL for (int t = 0; t < CHUNK; t++) {
        s[t] = -INFINITY;
        if (t < bk) {
          s[t] = sub_group_reduce_add(dot16_i8(q, ks[t][lane])) * ksc[t];
          mn = fmax(mn, s[t]);
        }
      }
      const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
      l *= al;
      UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
      UNROLL for (int t = 0; t < CHUNK; t++) {
        if (t < bk) {
          const float p = native_exp2(s[t] - mn);
          l += p;
          acc16_i8(o, p * vsc[t], vs[t][lane]);
        }
      }
      m = mn;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active) store_partials(PM, PL, PO, ((long)r * NQ + qh) * NS + sp, lane, m, l, o);
}

// The int8 sparse attention for GQA > 8 (Qwen3.8-125B at TP 1 and 2: 12 query heads a KV head): one sub-group a
// (slice, query head, row), reading its keys straight from memory. Grid: (NS, NQ, R), WG = 16. Same chunks, same
// order of operations as fn_attn_sparse_gqa8_int8, so the two give the same bits.
KERNEL(16) void fn_attn_sparse_int8(global const ushort *Q, global const char *KC, global const float *KS,
                                    global const char *VC, global const float *VS, global const int *IDS,
                                    global const int *NKR, global const int *SPR, global float *PM, global float *PL,
                                    global float *PO, int NS, int NQ, int NKV) {
  const int sp = get_group_id(0), qh = get_group_id(1), r = get_group_id(2), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV, hk = qh / GQA;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return;
  const int j1 = min(j0 + SPLIT, nkeys);
  const float k_mul = LOG2E / 16.0f;
  float q[16], o[16];
  load_q16(Q, (long)r * NQ + qh, lane, q);
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int jb = j0; jb < j1; jb += CHUNK) {
    const int bk = min(CHUNK, j1 - jb);
    long kv[CHUNK];
    float s[CHUNK];
    float mn = m;
    UNROLL for (int t = 0; t < CHUNK; t++) {
      s[t] = -INFINITY;
      kv[t] = 0;
      if (t < bk) {
        kv[t] = key_at(IDS, sparse, r, jb + t) * NKV + hk;
        s[t] = sub_group_reduce_add(dot16_i8(q, *(global const uint4 *)(KC + kv[t] * 256 + lane * 16))) * (KS[kv[t]] * k_mul);
        mn = fmax(mn, s[t]);
      }
    }
    const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
    l *= al;
    UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
    UNROLL for (int t = 0; t < CHUNK; t++) {
      if (t < bk) {
        const float p = native_exp2(s[t] - mn);
        l += p;
        acc16_i8(o, p * VS[kv[t]], *(global const uint4 *)(VC + kv[t] * 256 + lane * 16));
      }
    }
    m = mn;
  }
  store_partials(PM, PL, PO, ((long)r * NQ + qh) * NS + sp, lane, m, l, o);
}

// fn_attn_sparse_gqa8_int8 over the bf16 cache (KC, VC [cap, NKV, 256] bf16): one work-group a KV head, each key row
// staged once for its GQA (<= 8) query heads. Grid: (NS, NKV, R), WG = 128. Its partials are in log2 units for
// fn_attn_merge_gate. XPU_KV_INT8=0 keeps fn_attn_sparse (this image is loaded only for the int8 cache).
KERNEL(128) void fn_attn_sparse_gqa8_bf16(global const ushort *Q, global const ushort *KC, global const ushort *VC,
                                          global const int *IDS, global const int *NKR, global const int *SPR,
                                          global float *PM, global float *PL, global float *PO, int NS, int NQ,
                                          int NKV) {
  local uint4 ks[CHUNK][32];
  local uint4 vs[CHUNK][32];
  const int sp = get_group_id(0), hk = get_group_id(1), r = get_group_id(2);
  const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return;
  const int j1 = min(j0 + SPLIT, nkeys);
  const bool active = sg < GQA;
  const int qh = hk * GQA + sg;
  const int k_idx = lid >> 4, c = lid & 15;
  const float k_mul = LOG2E / 16.0f;

  float q[16], o[16];
  if (active) load_q16(Q, (long)r * NQ + qh, lane, q);
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int jb = j0; jb < j1; jb += CHUNK) {
    const int bk = min(CHUNK, j1 - jb);
    if (k_idx < bk) {
      global const uint4 *kr = (global const uint4 *)(KC + (key_at(IDS, sparse, r, jb + k_idx) * NKV + hk) * 256);
      global const uint4 *vr = (global const uint4 *)(VC + (key_at(IDS, sparse, r, jb + k_idx) * NKV + hk) * 256);
      ks[k_idx][2 * c] = kr[2 * c];
      ks[k_idx][2 * c + 1] = kr[2 * c + 1];
      vs[k_idx][2 * c] = vr[2 * c];
      vs[k_idx][2 * c + 1] = vr[2 * c + 1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
      float s[CHUNK];
      float mn = m;
      UNROLL for (int t = 0; t < CHUNK; t++) {
        s[t] = -INFINITY;
        if (t < bk) {
          s[t] = sub_group_reduce_add(dot16_bf(q, ks[t][2 * lane], ks[t][2 * lane + 1])) * k_mul;
          mn = fmax(mn, s[t]);
        }
      }
      const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
      l *= al;
      UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
      UNROLL for (int t = 0; t < CHUNK; t++) {
        if (t < bk) {
          const float p = native_exp2(s[t] - mn);
          l += p;
          acc16_bf(o, p, vs[t][2 * lane], vs[t][2 * lane + 1]);
        }
      }
      m = mn;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active) store_partials(PM, PL, PO, ((long)r * NQ + qh) * NS + sp, lane, m, l, o);
}

// fn_attn_merge and fn_attn_gate in one launch: merge a row's slices in ascending order (log2-unit partials), round
// the attention output to bf16 as fn_attn_merge does, and write bf16(o * sigmoid(gate)) straight to AGATED.
// Grid: (NQ, R), WG = 16 (16 dims a lane).
KERNEL(16) void fn_attn_merge_gate(global const float *PM, global const float *PL, global const float *PO,
                                   global const int *NKR, global const ushort *P, global ushort *AGATED, int NS, int NQ,
                                   int PW) {
  const int qh = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const int used = (NKR[r] + SPLIT - 1) / SPLIT;
  const long base = ((long)r * NQ + qh) * NS;
  float m = -INFINITY;
  for (int s = 0; s < used; s++) m = fmax(m, PM[base + s]);
  float l = 0.0f, o[16];
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  for (int s = 0; s < used; s++) {
    const float pm = PM[base + s];
    if (pm == -INFINITY) continue;
    const float w = native_exp2(pm - m);
    l = fma(PL[base + s], w, l);
    global const float *po = PO + (base + s) * 256;
    UNROLL for (int i = 0; i < 16; i++) o[i] = fma(po[i * 16 + lane], w, o[i]);
  }
  const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  global const ushort *gate = P + (long)r * PW + qh * 512 + 256;
  global ushort *out = AGATED + ((long)r * NQ + qh) * 256;
  UNROLL for (int i = 0; i < 16; i++) {
    const int d = i * 16 + lane;
    out[d] = to_bf(rbf(o[i] * inv) * tf_sigmoid(bf(gate[d])));
  }
}
