// Qwen3.8 Flash Next / Qwen4-35B 16-node (c = 1 + 1) best-first DDTree speculative verification kernels (XPU_DDTREE=1).
// Built at 128 GRF with -cl-mad-enable (matches fn_dflash2.cl, fn_mixers_fast.cl, fn_graph_kv.cl).
// Exact FP_CONTRACT OFF kernels (fn_ple_conv_tree, fn_gdn_step_tree, fn_gdn_replay_path) live in fn_ddtree_gdn.cl.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define UNROLL __attribute__((opencl_unroll_hint))

#define DF_TOPK 16
#define DF_RANK 256
#define IKC_MASK 16383
#define SPLIT 32
#define CHUNK 8
#define LOG2E 1.4426950408889634f

// 256-byte packed tree metadata, matching Zig `xpu_ddtree.TreeMeta` byte-for-byte.
typedef struct __attribute__((packed)) {
  ushort anc_mask[16];  // 0..32
  char parent[16];      // 32..48
  uchar depth[16];      // 48..64
  char gdn_save[16];    // 64..80
  char gdn_restore[16]; // 80..96
  char ple_anc[16][3];  // 96..144
  uchar n_nodes;        // 144
  uchar first_leaf;     // 145
  uchar is_tree;        // 146
  char ple_dil_anc[16][3]; // 147..195
  uchar _pad[61];       // 195..256
} fn_tree_meta;

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }

static inline float wg_sum(float v, local float *red, int nsg) {
  const float sg = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = sg;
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

static inline char q8(float x, float inv) { return (char)convert_int_sat(clamp(rint(x * inv), -127.0f, 127.0f)); }
static inline float q8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 0.0f; }
static inline float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }

static inline int partner_dim(int d, int half_d) {
  return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d);
}

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

// ---------------------------------------------------------------------------------------------------------------
// 1. DFlash-2 pairwise selector lattice: SCORES[e, pk, sk] for e in 0..nd-1, pk in 0..15, sk in 0..15.
// Grid: (nd, 16), WG = 256 (16 sub-groups = sk 0..15, 16 lanes = rank reduction).
// For e == 0, only pk == 0 is used (pred = anchor); for e > 0, pred = TI[(e - 1) * 16 + pk].
KERNEL(256) void fn_df2_lattice(global const float *TV, global const int *TI, global const ushort *HID,
                                global const ushort *PCB, global const ushort *SCB, int anchor, int nd, int vocab,
                                global float *SCORES) {
  const int e = get_group_id(0);
  const int pk = get_group_id(1);
  const int sk = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  if (e >= nd) return;
  if (e == 0 && pk > 0) {
    if (lane == 0) SCORES[(e * DF_TOPK + pk) * DF_TOPK + sk] = -INFINITY;
    return;
  }
  const int pred = (e == 0) ? anchor : TI[(e - 1) * DF_TOPK + pk];
  const int cand = TI[e * DF_TOPK + sk];
  const float un = TV[e * DF_TOPK + sk];
  const bool valid = (pred >= 0 && pred < vocab) && (cand >= 0 && cand < vocab);
  float acc = 0.0f;
  if (valid) {
    for (int j = 0; j < DF_RANK / 16; j++) {
      const int r = lane + 16 * j;
      const float ph = rbf(bf(PCB[(long)pred * DF_RANK + r]) * bf(HID[(long)e * DF_RANK + r]));
      acc = fma(ph, bf(SCB[(long)cand * DF_RANK + r]), acc);
    }
  }
  const float dot = sub_group_reduce_add(acc);
  if (lane == 0) SCORES[(e * DF_TOPK + pk) * DF_TOPK + sk] = valid ? rbf(un + rbf(dot)) : -INFINITY;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Attention prep (int8 KV): RoPE at pos0 + TREE->depth[r], writes K/V/IKC to slot pos0 + r.
// Grid: (R, NQ + NKV + 5), WG = 256.
KERNEL(256) void fn_attn_prep_int8_tree_dpos(global const ushort *P, global const int *DPOS,
                                             global const fn_tree_meta *TREE, global const float *QW,
                                             global const float *KW, global const float *IW, global const float *INV,
                                             global ushort *Q, global char *KC, global float *KS, global char *VC,
                                             global float *VS, global ushort *IQ, global ushort *IKC, float eps, int PW,
                                             int NQ, int NKV) {
  local float red[16];
  local float red_v[16];
  const int pos0 = DPOS[0];
  const int rope_delta = DPOS[1];
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos_slot = pos0 + r;
  const int pos_rope = pos0 + (int)TREE->depth[r] + rope_delta;
  const long row = (long)r * PW;
  if (head >= NQ + NKV + NI) {
    if (d < IHD) IKC[(long)(pos_slot & IKC_MASK) * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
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
  const float out = rbf(apply_rope(xn, xpn, d, HALF, pos_rope, INV));
  if (head < NQ) {
    Q[((long)r * NQ + head) * HD + d] = to_bf(out);
  } else if (!index) {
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
    const long at = (long)pos_slot * NKV + hk;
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

// ---------------------------------------------------------------------------------------------------------------
// 3. Ancestor-compacted int8 sparse attention (GQA <= 8 and GQA > 8) + QSA unpooled-block mask & NKR fixup.
// Compacts row r's (depth[r] + 1) visible ancestors into their exact serial logical indices so every 8-key CHUNK
// and 32-key SPLIT online-softmax reduction boundary matches serial decode bit-for-bit.
static inline int nth_anc(uint mask, int d) {
  for (int i = 0; i < d; i++) mask &= mask - 1u;
  return ctz(mask);
}

static inline long key_at_tree(global const int *IDS, int sparse, int r, int j, int pos0, int dep, uint anc_mask) {
  int lk;
  if (!sparse) {
    lk = j;
  } else if (j < 2048) {
    lk = IDS[(long)r * 2052 + j];
  } else {
    lk = ((pos0 + dep + 1) & ~3) + (j - 2048);
  }
  return lk < pos0 ? (long)lk : (long)(pos0 + nth_anc(anc_mask, lk - pos0));
}

// Compute exact pooled QSA block scores for tree-overlapping blocks b in [pos0/4 .. pos0/4 + 3] per row r,
// and mask out blocks >= (pos0 + depth[r] + 1) / 4 with -INFINITY so QSA top-512 matches serial decode
// bit-for-bit at any context length (>= 2048 tokens).
// Grid: (R, 4), WG = 128.
KERNEL(128) void fn_tree_qsa_tail_scores(global const ushort *IQ, global const ushort *IKC, global const float *W,
                                         global const float *INV, global const int *DPOS,
                                         global const fn_tree_meta *TREE, global float *SC, float eps, int nb_max,
                                         int R) {
  local float red[8];
  local float xs[128];
  local char pk[128];
  const int r = get_group_id(0);
  const int kb = get_group_id(1);
  const int d = get_local_id(0);
  if (r >= R) return;
  const int pos0 = DPOS[0];
  const int rope_delta = DPOS[1];
  const int b0 = pos0 / 4;
  const int b = b0 + kb;
  if (b >= nb_max) return;
  const int dep = (int)TREE->depth[r];
  const int complete_r = (pos0 + dep + 1) / 4;
  if (complete_r <= 512 || b >= complete_r) {
    if (d == 0) SC[(long)r * nb_max + b] = -INFINITY;
    return;
  }
  const int DI = 128, HALF = 32, RATIO = 4;
  const uint anc_mask = (uint)TREE->anc_mask[r];
  const int lp0 = RATIO * b;
  const int ph0 = lp0 < pos0 ? lp0 : (pos0 + nth_anc(anc_mask, lp0 - pos0));
  float acc = bf(IKC[(long)(ph0 & IKC_MASK) * DI + d]);
  for (int k = 1; k < RATIO; k++) {
    const int lp = lp0 + k;
    const int ph = lp < pos0 ? lp : (pos0 + nth_anc(anc_mask, lp - pos0));
    acc += bf(IKC[(long)(ph & IKC_MASK) * DI + d]);
  }
  const float x = rbf(acc * 0.25f);
  xs[d] = x;
  const float tot = wg_sum(x * x, red, 8);
  const float rinv = rsqrt(tot / (float)DI + eps);
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * W[d]);
  const float xpn = rbf((xs[p] * rinv) * W[p]);
  const float out = rbf(apply_rope(xn, xpn, d, HALF, lp0 + rope_delta, INV));
  const float amax = wg_max(fabs(out), red, 8);
  pk[d] = q8(out, q8_inv(amax));
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_id() == 0) {
    const int lane = get_sub_group_local_id();
    const int base = lane * 8;
    const float8 k8 = (float8)((float)pk[base + 0], (float)pk[base + 1], (float)pk[base + 2], (float)pk[base + 3],
                               (float)pk[base + 4], (float)pk[base + 5], (float)pk[base + 6], (float)pk[base + 7]);
    const float scale = q8_scale(amax) * 0.08838834764831845f; // 1 / sqrt(128)
    float total = 0.0f;
    UNROLL for (int h = 0; h < 4; h++) {
      const long q0 = ((long)r * 4 + h) * DI + base;
      float part = k8.s0 * bf(IQ[q0]);
      part = fma(k8.s1, bf(IQ[q0 + 1]), part);
      part = fma(k8.s2, bf(IQ[q0 + 2]), part);
      part = fma(k8.s3, bf(IQ[q0 + 3]), part);
      part = fma(k8.s4, bf(IQ[q0 + 4]), part);
      part = fma(k8.s5, bf(IQ[q0 + 5]), part);
      part = fma(k8.s6, bf(IQ[q0 + 6]), part);
      part = fma(k8.s7, bf(IQ[q0 + 7]), part);
      total += fmax(sub_group_reduce_add(part), 0.0f);
    }
    if (lane == 0) SC[(long)r * nb_max + b] = total * scale;
  }
}

// Set exact logical NKR[r] and SPR[r] matching serial decode at pos = pos0 + depth[r].
// Grid: (1), WG = 16.
KERNEL(16) void fn_tree_qsa_fix_nkr(global int *NKR, global int *SPR, global const int *DPOS,
                                    global const fn_tree_meta *TREE, int R) {
  const int r = get_local_id(0);
  if (r < R) {
    const int pos0 = DPOS[0];
    const int end = pos0 + (int)TREE->depth[r] + 1;
    if ((end >> 2) <= 512) {
      SPR[r] = 0;
      NKR[r] = end;
    } else {
      SPR[r] = 1;
      NKR[r] = 2048 + (end & 3);
    }
  }
}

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

// Grid: (NS, NKV, R), WG = 128.
KERNEL(128) void fn_attn_sparse_gqa8_int8_tree_dpos(global const ushort *Q, global const char *KC,
                                                    global const float *KS, global const char *VC,
                                                    global const float *VS, global const int *IDS,
                                                    global const int *NKR, global const int *SPR,
                                                    global const int *DPOS, global const fn_tree_meta *TREE,
                                                    global float *PM, global float *PL, global float *PO, int NS,
                                                    int NQ, int NKV) {
  local uint4 ks[CHUNK][16];
  local uint4 vs[CHUNK][16];
  local float ksc[CHUNK];
  local float vsc[CHUNK];
  const int sp = get_group_id(0), hk = get_group_id(1), r = get_group_id(2);
  const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return;
  const int j1 = min(j0 + SPLIT, nkeys);
  const int pos0 = DPOS[0];
  const int dep = (int)TREE->depth[r];
  const uint anc_mask = (uint)TREE->anc_mask[r];
  const bool active = sg < GQA;
  const int qh = hk * GQA + sg;
  const int k_idx = lid >> 4, c = lid & 15;
  const float k_mul = LOG2E / 16.0f;

  float q[16], o[16];
  if (active) load_q16(Q, (long)r * NQ + qh, lane, q);
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;

  uint4 nk = (uint4)(0), nv = (uint4)(0);
  float nks = 0.0f, nvs = 0.0f;
  if (j0 + k_idx < j1) {
    const long kv = key_at_tree(IDS, sparse, r, j0 + k_idx, pos0, dep, anc_mask) * NKV + hk;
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
      const long kv = key_at_tree(IDS, sparse, r, jb + CHUNK + k_idx, pos0, dep, anc_mask) * NKV + hk;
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

// Grid: (NS, NQ, R), WG = 16 (for GQA > 8, e.g. 125B).
KERNEL(16) void fn_attn_sparse_int8_tree_dpos(global const ushort *Q, global const char *KC, global const float *KS,
                                              global const char *VC, global const float *VS, global const int *IDS,
                                              global const int *NKR, global const int *SPR, global const int *DPOS,
                                              global const fn_tree_meta *TREE, global float *PM, global float *PL,
                                              global float *PO, int NS, int NQ, int NKV) {
  const int sp = get_group_id(0), qh = get_group_id(1), r = get_group_id(2), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV, hk = qh / GQA;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return;
  const int j1 = min(j0 + SPLIT, nkeys);
  const int pos0 = DPOS[0];
  const int dep = (int)TREE->depth[r];
  const uint anc_mask = (uint)TREE->anc_mask[r];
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
      if (t < bk) {
        kv[t] = key_at_tree(IDS, sparse, r, jb + t, pos0, dep, anc_mask) * NKV + hk;
        const uint4 kw = *(global const uint4 *)(KC + kv[t] * 256 + lane * 16);
        s[t] = sub_group_reduce_add(dot16_i8(q, kw)) * (KS[kv[t]] * k_mul);
        mn = fmax(mn, s[t]);
      }
    }
    const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
    l *= al;
    UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
    UNROLL for (int t = 0; t < CHUNK; t++) {
      if (t < bk) {
        const uint4 vw = *(global const uint4 *)(VC + kv[t] * 256 + lane * 16);
        const float p = native_exp2(s[t] - mn);
        l += p;
        acc16_i8(o, p * VS[kv[t]], vw);
      }
    }
    m = mn;
  }
  store_partials(PM, PL, PO, ((long)r * NQ + qh) * NS + sp, lane, m, l, o);
}

// ---------------------------------------------------------------------------------------------------------------
// 5. Tree compaction kernels for `keepRowsPath`:
// Compact accepted `path[0..keep-1]` from slots `pos0 + path[i]` -> `pos0 + i` in KC, VC, KS, VS, IKC.
// DFS pre-order guarantees `path[i] >= i`, so ascending `i = 1..keep-1` in-place copy is always race-free!
// Grid: (NKV + 1), WG = 256.
KERNEL(256) void fn_tree_compact_kv_int8(global char *KC, global float *KS, global char *VC, global float *VS,
                                         global ushort *IKC, int pos0, int keep, int NKV, ulong path_packed) {
  const int g = get_group_id(0), d = get_local_id(0);
  const int HD = 256, IHD = 128;
  for (int i = 1; i < keep; i++) {
    const int src_r = (int)((path_packed >> (i * 4)) & 0xFul);
    if (src_r == i) continue;
    if (g < NKV) {
      const long src = (long)(pos0 + src_r) * NKV + g;
      const long dst = (long)(pos0 + i) * NKV + g;
      KC[dst * HD + d] = KC[src * HD + d];
      VC[dst * HD + d] = VC[src * HD + d];
      if (d == 0) {
        KS[dst] = KS[src];
        VS[dst] = VS[src];
      }
    } else if (d < IHD) {
      const long src = (long)((pos0 + src_r) & IKC_MASK) * IHD + d;
      const long dst = (long)((pos0 + i) & IKC_MASK) * IHD + d;
      IKC[dst] = IKC[src];
    }
  }
}

// Shift PLE tail [9, WIDE] by `keep` rows along `saved_ple_nrow[path[i]]`.
// Grid: ((WIDE + 255) / 256), WG = 256.
KERNEL(256) void fn_tree_shift_ple(global ushort *TAIL, global const ushort *NROW, int keep, int WIDE,
                                   ulong path_packed) {
  const int ch = get_global_id(0);
  if (ch >= WIDE) return;
  const int taps = 9;
  ushort next[9];
  for (int j = 0; j < taps; j++) {
    const int src = j + keep;
    if (src < taps) {
      next[j] = TAIL[(long)src * WIDE + ch];
    } else {
      const int pi = src - taps;
      const int row = (int)((path_packed >> (pi * 4)) & 0xFul);
      next[j] = NROW[(long)row * WIDE + ch];
    }
  }
  for (int j = 0; j < taps; j++) TAIL[(long)j * WIDE + ch] = next[j];
}

// Compact [R, W] bf16 rows in-place along `path[0..keep-1]` (ascending i = 1..keep-1, path[i] >= i).
// Grid: ((W + 255) / 256), WG = 256.
KERNEL(256) void fn_tree_compact_rows(global ushort *BUF, int keep, int W, ulong path_packed) {
  const int ch = get_global_id(0);
  if (ch >= W) return;
  for (int i = 1; i < keep; i++) {
    const int src_r = (int)((path_packed >> (i * 4)) & 0xFul);
    if (src_r != i) BUF[(long)i * W + ch] = BUF[(long)src_r * W + ch];
  }
}
