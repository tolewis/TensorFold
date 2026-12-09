// Qwen3.8 Flash Next / Qwen4-35B 7-node best-first DDTree speculative verification kernels (XPU_DDTREE=1).
// Built at 128 GRF with -cl-mad-enable (matches fn_dflash2.cl, fn_mixers_fast.cl, fn_graph_kv.cl).
// GDN tree kernels live in fn_ddtree_gdn.cl (FP_CONTRACT OFF, no -cl-mad-enable).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define UNROLL __attribute__((opencl_unroll_hint))

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#elif FN_SHAPE == 125
#define FN_D 2560
#else
#error "Unsupported FN_SHAPE"
#endif
#define FN_WIDE (4 * FN_D)

#define DF_TOPK 16
#define DF_RANK 512
#define IKC_MASK 16383
#define SPLIT 32
#define CHUNK 8
#define LOG2E 1.4426950408889634f

// 128-byte packed tree metadata, matching Zig `xpu_ddtree.TreeMeta` byte-for-byte.
typedef struct __attribute__((packed)) {
  char parent[8];      // 0..8
  uchar depth[8];      // 8..16
  uchar anc_mask[8];   // 16..24
  char gdn_save[8];    // 24..32
  char gdn_restore[8]; // 32..40
  char ple_anc[8][3];  // 40..64
  uchar n_nodes;       // 64
  uchar first_leaf;    // 65
  uchar is_tree;       // 66
  uchar _pad[61];      // 67..128
} fn_tree_meta;

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float bsilu(float x) { return rbf(x * tf_sigmoid(x)); }

static inline float wg_sum(float v, local float *red, int nsg) {
  const float sg = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = sg;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < nsg; i++) tot += red[i];
  return tot;
}

static inline float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
static inline float q8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 0.0f; }
static inline char q8(float v, float inv) { return convert_char_sat_rte(v * inv); }

static inline int partner_dim(int d, int half_d) {
  return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d);
}

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *INV) {
  if (d >= 2 * half_d) return xn;
  const int f = d < half_d ? d : d - half_d;
  float s, c;
  s = sincos((float)pos * INV[f], &c);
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
// 2. Layer 1 PLE dilated conv along tree ancestors: TAPS = 4, DIL = 3, nt = 9.
// Grid: (R, FN_WIDE / 512), WG = 512.
KERNEL(512) void fn_ple_conv_tree(global const ushort *GATED, global const float *PSS, global const float *NC,
                                  global const ushort *TAIL, global const ushort *CW, global const fn_tree_meta *TREE,
                                  global ushort *H, global ushort *NROW, float eps) {
  const int r = get_group_id(0), e = get_group_id(1) * 512 + get_local_id(0);
  const int D = FN_D, S = 4, w = FN_WIDE, TAPS = 4, DIL = 3, nt = 9;
  if (e >= w) return;
  const int s = e / D;
  const float fd = (float)D;
  const int dep = (int)TREE->depth[r];

  // Walk ancestor chain for offsets 0, 3, 6, 9 (t = 3, 2, 1, 0 respectively).
  int anc_at[4];
  anc_at[3] = r;
  int cur = r;
  for (int step = 1; step <= 9; step++) {
    cur = (cur >= 0) ? (int)TREE->parent[cur] : -1;
    if (step == 3) anc_at[2] = cur;
    if (step == 6) anc_at[1] = cur;
    if (step == 9) anc_at[0] = cur;
  }

  float acc = 0.0f;
  for (int t = 0; t < TAPS; t++) {
    const int rr = anc_at[t];
    float xv;
    if (rr < 0) {
      // Crossing root 0: offset from r is (3 - t) * DIL; depth before root is (3 - t) * DIL - dep.
      const int tail_idx = dep + t * DIL;
      xv = bf(TAIL[(long)tail_idx * w + e]);
    } else {
      const float rinv = 1.0f / sqrt(PSS[rr * S + s] / fd + eps);
      xv = rbf((bf(GATED[(long)rr * w + e]) * rinv) * NC[e]);
    }
    acc = fma(bf(CW[(long)e * TAPS + t]), xv, acc);
  }
  const float act = bsilu(rbf(acc));
  const float g = bf(GATED[(long)r * w + e]);
  const float ple = rbf(g + act);
  const long at = (long)r * w + e;
  H[at] = to_bf(bf(H[at]) + ple);
  const float rinv = 1.0f / sqrt(PSS[r * S + s] / fd + eps);
  NROW[at] = to_bf((g * rinv) * NC[e]);
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Attention prep (int8 KV): RoPE at pos0 + TREE->depth[r], writes K/V/IKC to slot pos0 + r.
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
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos_slot = pos0 + r;
  const int pos_rope = pos0 + (int)TREE->depth[r];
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
// 4. Ancestor-masked int8 sparse attention (GQA <= 8 and GQA > 8) + QSA unpooled-block mask & NKR fixup.
static inline long key_at_tree(global const int *IDS, int sparse, int r, int j, int pos0) {
  if (!sparse) return (long)j;
  return j < 2048 ? (long)IDS[(long)r * 2052 + j] : (long)(pos0 & ~3) + (long)(j - 2048);
}

// Mask out unpooled partial/tree blocks b in [pos0/4 .. (pos0 + R)/4] from QSA top-512 competition.
// Grid: (R), WG = 16.
KERNEL(16) void fn_tree_qsa_mask_scores(global float *SC, global const int *DPOS, int nb_max, int R) {
  const int r = get_group_id(0);
  const int lid = get_local_id(0);
  if (r >= R) return;
  const int pos0 = DPOS[0];
  const int b0 = pos0 / 4;
  const int b1 = (pos0 + R) / 4;
  const int b = b0 + lid;
  if (b <= b1 && b < nb_max) SC[(long)r * nb_max + b] = -INFINITY;
}

// Extend NKR[r] for sparse rows so the tail covers [pos0 & ~3, pos0 + r + 1) without overflowing IDS[r, 2052].
// Grid: (1), WG = 16.
KERNEL(16) void fn_tree_qsa_fix_nkr(global int *NKR, global const int *SPR, global const int *DPOS, int R) {
  const int r = get_local_id(0);
  if (r < R && SPR[r] != 0) {
    const int pos0 = DPOS[0];
    NKR[r] = 2048 + (pos0 + r + 1 - (pos0 & ~3));
  }
}

static inline void load_q16(global const ushort *Q, long head_row, int lane, float q[16]) {
  const ushort8 lo = vload8(0, Q + head_row * 256 + lane * 16);
  const ushort8 hi = vload8(0, Q + head_row * 256 + lane * 16 + 8);
  q[0] = bf(lo.s0); q[1] = bf(lo.s1); q[2] = bf(lo.s2); q[3] = bf(lo.s3);
  q[4] = bf(lo.s4); q[5] = bf(lo.s5); q[6] = bf(lo.s6); q[7] = bf(lo.s7);
  q[8] = bf(hi.s0); q[9] = bf(hi.s1); q[10] = bf(hi.s2); q[11] = bf(hi.s3);
  q[12] = bf(hi.s4); q[13] = bf(hi.s5); q[14] = bf(hi.s6); q[15] = bf(hi.s7);
}

static inline float dot16_i8(const float q[16], uint4 w) {
  const char4 b0 = as_char4(w.x), b1 = as_char4(w.y), b2 = as_char4(w.z), b3 = as_char4(w.w);
  float s = q[0] * (float)b0.x + q[1] * (float)b0.y + q[2] * (float)b0.z + q[3] * (float)b0.w;
  s += q[4] * (float)b1.x + q[5] * (float)b1.y + q[6] * (float)b1.z + q[7] * (float)b1.w;
  s += q[8] * (float)b2.x + q[9] * (float)b2.y + q[10] * (float)b2.z + q[11] * (float)b2.w;
  s += q[12] * (float)b3.x + q[13] * (float)b3.y + q[14] * (float)b3.z + q[15] * (float)b3.w;
  return s;
}

static inline void acc16_i8(float o[16], float w, uint4 v) {
  const char4 b0 = as_char4(v.x), b1 = as_char4(v.y), b2 = as_char4(v.z), b3 = as_char4(v.w);
  o[0] += w * (float)b0.x; o[1] += w * (float)b0.y; o[2] += w * (float)b0.z; o[3] += w * (float)b0.w;
  o[4] += w * (float)b1.x; o[5] += w * (float)b1.y; o[6] += w * (float)b1.z; o[7] += w * (float)b1.w;
  o[8] += w * (float)b2.x; o[9] += w * (float)b2.y; o[10] += w * (float)b2.z; o[11] += w * (float)b2.w;
  o[12] += w * (float)b3.x; o[13] += w * (float)b3.y; o[14] += w * (float)b3.z; o[15] += w * (float)b3.w;
}

static inline void store_partials(global float *PM, global float *PL, global float *PO, long slot, int lane, float m,
                                  float l, const float o[16]) {
  if (lane == 0) {
    PM[slot] = m;
    PL[slot] = l;
  }
  UNROLL for (int i = 0; i < 16; i++) PO[slot * 256 + lane * 16 + i] = o[i];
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
  local uchar kvis[CHUNK];
  const int sp = get_group_id(0), hk = get_group_id(1), r = get_group_id(2);
  const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * SPLIT;
  if (j0 >= nkeys) return;
  const int j1 = min(j0 + SPLIT, nkeys);
  const int pos0 = DPOS[0];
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
  uchar nvis = 0;
  if (j0 + k_idx < j1) {
    const long kpos = key_at_tree(IDS, sparse, r, j0 + k_idx, pos0);
    nvis = (kpos < pos0) ? 1 : (uchar)((anc_mask >> (int)(kpos - pos0)) & 1u);
    const long kv = kpos * NKV + hk;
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
        kvis[k_idx] = nvis;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (jb + CHUNK + k_idx < j1) {
      const long kpos = key_at_tree(IDS, sparse, r, jb + CHUNK + k_idx, pos0);
      nvis = (kpos < pos0) ? 1 : (uchar)((anc_mask >> (int)(kpos - pos0)) & 1u);
      const long kv = kpos * NKV + hk;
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
        if (t < bk && kvis[t]) {
          s[t] = sub_group_reduce_add(dot16_i8(q, ks[t][lane])) * ksc[t];
          mn = fmax(mn, s[t]);
        }
      }
      if (mn > -INFINITY) {
        const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
        l *= al;
        UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
        UNROLL for (int t = 0; t < CHUNK; t++) {
          if (t < bk && kvis[t]) {
            const float p = native_exp2(s[t] - mn);
            l += p;
            acc16_i8(o, p * vsc[t], vs[t][lane]);
          }
        }
        m = mn;
      }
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
  const uint anc_mask = (uint)TREE->anc_mask[r];
  const float k_mul = LOG2E / 16.0f;

  float q[16], o[16];
  load_q16(Q, (long)r * NQ + qh, lane, q);
  UNROLL for (int i = 0; i < 16; i++) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int jb = j0; jb < j1; jb += CHUNK) {
    const int bk = min(CHUNK, j1 - jb);
    float s[CHUNK];
    uint4 vs[CHUNK];
    float vsc[CHUNK];
    uchar vis[CHUNK];
    float mn = m;
    UNROLL for (int t = 0; t < CHUNK; t++) {
      s[t] = -INFINITY;
      vis[t] = 0;
      if (t < bk) {
        const long kpos = key_at_tree(IDS, sparse, r, jb + t, pos0);
        const uchar v = (kpos < pos0) ? 1 : (uchar)((anc_mask >> (int)(kpos - pos0)) & 1u);
        vis[t] = v;
        if (v) {
          const long kv = kpos * NKV + hk;
          const uint4 kw = *(global const uint4 *)(KC + kv * 256 + lane * 16);
          vs[t] = *(global const uint4 *)(VC + kv * 256 + lane * 16);
          vsc[t] = VS[kv];
          s[t] = sub_group_reduce_add(dot16_i8(q, kw)) * (KS[kv] * k_mul);
          mn = fmax(mn, s[t]);
        }
      }
    }
    if (mn > -INFINITY) {
      const float al = m == -INFINITY ? 0.0f : native_exp2(m - mn);
      l *= al;
      UNROLL for (int i = 0; i < 16; i++) o[i] *= al;
      UNROLL for (int t = 0; t < CHUNK; t++) {
        if (t < bk && vis[t]) {
          const float p = native_exp2(s[t] - mn);
          l += p;
          acc16_i8(o, p * vsc[t], vs[t]);
        }
      }
      m = mn;
    }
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
    const int src_r = (int)((path_packed >> (i * 8)) & 0xFFul);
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
      const int row = (int)((path_packed >> (pi * 8)) & 0xFFul);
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
    const int src_r = (int)((path_packed >> (i * 8)) & 0xFFul);
    if (src_r != i) BUF[(long)i * W + ch] = BUF[(long)src_r * W + ch];
  }
}
