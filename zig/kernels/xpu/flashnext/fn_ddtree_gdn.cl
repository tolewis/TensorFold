// Qwen3.8 Flash Next / Qwen4-35B DDTree Gated DeltaNet & Layer 1 PLE kernels (XPU_DDTREE=1).
// Built like fn_gdn_exact.cl: `#pragma OPENCL FP_CONTRACT OFF`, NO -cl-mad-enable, 128 GRF,
// preserving 0-ULP bit-exact parity with serial `fn_gdn_exact.cl` and `fn_mixers.cl`.
//
// Single-read SLM tree state architecture:
// - `fn_gdn_tree_front` (Grid: (R, NK + NV), WG = 256): ancestor-gathered causal conv1d + SiLU + q/k L2 norm + (g, beta).
// - `fn_gdn_tree_rec_1read` (Grid: (16, NV), WG = 128 = 8 sub-groups, 1 V-row per sub-group): reads STATE_IN from VRAM
//   exactly once into 8 float registers per lane (`float s[8]`), stages all 8 tree branch save/restore slots in 32 KiB
//   on-chip SLM (`branch_s[8][8][128]`) with zero work-group barriers and zero global branch-state copies.
// - `fn_gdn_replay_front` + `fn_gdn_replay_rec` + `fn_tree_shift_gdn_conv`: 512-WG barrier-free path commit.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#define FN_GDN_RATIO 2
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_GDN_RATIO 3
#else
#error "Unsupported FN_SHAPE"
#endif

#define FN_WIDE (4 * FN_D)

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
  uchar _pad[109];      // 147..256
} fn_tree_meta;

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float tf_silu(float x) { return x / (1.0f + exp(-x)); }
static inline float bsilu(float x) { return rbf(tf_silu(x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// Layer 1 PLE dilated conv along tree ancestors (FP_CONTRACT OFF, matching fn_ple_conv in fn_mixers.cl bit-for-bit).
// Grid: (R, FN_WIDE / 512), WG = 512.
KERNEL(512) void fn_ple_conv_tree(global const ushort *GATED, global const float *PSS, global const float *NC,
                                  global const ushort *TAIL, global const ushort *CW, global const fn_tree_meta *TREE,
                                  global ushort *H, global ushort *NROW, float eps) {
  const int r = get_group_id(0), e = get_group_id(1) * 512 + get_local_id(0);
  const int D = FN_D, S = 4, w = FN_WIDE, TAPS = 4, DIL = 3;
  if (e >= w) return;
  const int s = e / D;
  const float fd = (float)D;
  const int dep = (int)TREE->depth[r];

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

static inline float gdn_conv_act_tree(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                      global const fn_tree_meta *TREE, int r, int c, int C, int PW) {
  const int dep = (int)TREE->depth[r];
  const int a3 = (int)TREE->ple_anc[r][2];
  const int a2 = (int)TREE->ple_anc[r][1];
  const int a1 = (int)TREE->ple_anc[r][0];
  const ushort w0 = a3 >= 0 ? P[(long)a3 * PW + c] : cs[(long)(dep + 0) * C + c];
  const ushort w1 = a2 >= 0 ? P[(long)a2 * PW + c] : cs[(long)(dep + 1) * C + c];
  const ushort w2 = a1 >= 0 ? P[(long)a1 * PW + c] : cs[(long)(dep + 2) * C + c];
  const ushort w3 = P[(long)r * PW + c];
  const long cwb = (long)c * 4;
  float acc = 0.0f;
  acc += bf(cw[cwb + 0]) * bf(w0);
  acc += bf(cw[cwb + 1]) * bf(w1);
  acc += bf(cw[cwb + 2]) * bf(w2);
  acc += bf(cw[cwb + 3]) * bf(w3);
  return rbf(acc * tf_sigmoid(acc));
}

// Tree GDN front-end: conv1d + SiLU + q/k L2 norm + decay/beta for all tree nodes in parallel.
// Grid: (R, NK + NV), WG = 256.
KERNEL(256) void fn_gdn_tree_front(global const ushort *P, global const ushort *CONV, global const ushort *CW,
                                   global const float *A_LOG, global const float *DT_BIAS,
                                   global const fn_tree_meta *TREE, global float *QN, global float *KN,
                                   global float *V, global float *GB, int NK, int NV) {
  local float x[2][128];
  const int r = get_group_id(0), u = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  if (u < NK) {
    const int hk = u;
    const int c = t < 128 ? (hk * 128 + t) : (NK * 128 + hk * 128 + (t - 128));
    x[t / 128][t % 128] = gdn_conv_act_tree(P, CONV, CW, TREE, r, c, C, PW);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 2) {
      float v8[8], ss = 0.0f;
      for (int i = 0; i < 8; i++) {
        v8[i] = x[sg][lane * 8 + i];
        ss += v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      float inv = rsqrt(ss + 1e-6f);
      if (sg == 0) inv *= rsqrt(128.0f);
      global float *dst = (sg == 0) ? (QN + ((long)r * NK + hk) * 128) : (KN + ((long)r * NK + hk) * 128);
      for (int i = 0; i < 8; i++) dst[lane * 8 + i] = v8[i] * inv;
    }
  } else {
    const int hv = u - NK;
    if (t < 128) {
      V[((long)r * NV + hv) * 128 + t] = gdn_conv_act_tree(P, CONV, CW, TREE, r, 2 * NK * 128 + hv * 128 + t, C, PW);
    } else if (t == 128) {
      const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
      GB[((long)r * NV + hv) * 2 + 0] = exp(-exp(A_LOG[hv]) * softplus_f(a + DT_BIAS[hv]));
      GB[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
    }
  }
}

// Single-read SLM tree GDN recurrence: 1 sub-group (16 lanes) per (1 V-row, 1 V-head), 8 sub-groups per WG.
// Reads STATE_IN from VRAM once into `float s[8]`, keeps all 8 tree branch slots in 32 KiB on-chip SLM with zero
// work-group barriers and zero global branch-state copies.
// Grid: (16, NV), WG = 128.
KERNEL(128) void fn_gdn_tree_rec_1read(global const float *QN, global const float *KN, global const float *V,
                                       global const float *GB, global const float *STATE_IN, global float *TMP_STATE,
                                       global const fn_tree_meta *TREE, global float *YS_OUT, int NK, int NV) {
  local float branch_s[8][8][128];
  const int vb = get_group_id(0), hv = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / FN_GDN_RATIO;
  const int vr = vb * 8 + sg;
  const int rows = (int)TREE->n_nodes;
  const int first_leaf = (int)TREE->first_leaf;
  const long sbase = (long)hv * (128 * 128) + (long)vr * 128;

  float s[8];
  for (int i = 0; i < 8; i++) s[i] = STATE_IN[sbase + i * 16 + lane];

  for (int r = 0; r < rows; r++) {
    const int restore_slot = (int)TREE->gdn_restore[r];
    if (restore_slot >= 0) {
      for (int i = 0; i < 8; i++) s[i] = branch_s[restore_slot][sg][i * 16 + lane];
    }

    float q8[8], k8[8];
    const long kbase = ((long)r * NK + hk) * 128 + lane;
    for (int i = 0; i < 8; i++) {
      q8[i] = QN[kbase + i * 16];
      k8[i] = KN[kbase + i * 16];
    }
    const float g = GB[((long)r * NV + hv) * 2 + 0];
    const float beta = GB[((long)r * NV + hv) * 2 + 1];

    float kv = 0.0f;
    for (int i = 0; i < 8; i++) {
      s[i] *= g;
      kv += s[i] * k8[i];
    }
    kv = sub_group_reduce_add(kv);
    const float delta = (V[((long)r * NV + hv) * 128 + vr] - kv) * beta;

    float o = 0.0f;
    for (int i = 0; i < 8; i++) {
      s[i] += k8[i] * delta;
      o += s[i] * q8[i];
    }
    o = rbf(sub_group_reduce_add(o));
    if (lane == 0) YS_OUT[((long)r * NV + hv) * 128 + vr] = o;

    const int save_slot = (int)TREE->gdn_save[r];
    if (save_slot >= 0) {
      for (int i = 0; i < 8; i++) branch_s[save_slot][sg][i * 16 + lane] = s[i];
    }
    if (r == first_leaf) {
      for (int i = 0; i < 8; i++) TMP_STATE[sbase + i * 16 + lane] = s[i];
    }
  }
}

static inline float gdn_conv_act_path(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                      ulong path_packed, int k, int c, int C, int PW) {
  const long cwb = (long)c * 4;
  float acc = 0.0f;
  for (int tap = 0; tap < 4; tap++) {
    const int at = k + tap;
    ushort wv;
    if (at < 3) {
      wv = cs[(long)at * C + c];
    } else {
      const int pk = at - 3;
      const int pr = (int)((path_packed >> (pk * 4)) & 0xFul);
      wv = P[(long)pr * PW + c];
    }
    acc += bf(cw[cwb + tap]) * bf(wv);
  }
  return rbf(acc * tf_sigmoid(acc));
}

// Accepted-path front-end for non-first-chain GDN commit: computes only KN, V, GB along `path_packed` (`0..keep-1`).
// Grid: (keep, NK + NV), WG = 128.
KERNEL(128) void fn_gdn_replay_front(global const ushort *P, global const ushort *CONV, global const ushort *CW,
                                     global const float *A_LOG, global const float *DT_BIAS, ulong path_packed,
                                     global float *KN, global float *V, global float *GB, int NK, int NV) {
  local float xk[128];
  const int k = get_group_id(0), u = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  if (u < NK) {
    const int hk = u;
    const int c = NK * 128 + hk * 128 + t;
    xk[t] = gdn_conv_act_path(P, CONV, CW, path_packed, k, c, C, PW);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      float v8[8], ss = 0.0f;
      for (int i = 0; i < 8; i++) {
        v8[i] = xk[lane * 8 + i];
        ss += v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      const float inv = rsqrt(ss + 1e-6f);
      global float *dst = KN + ((long)k * NK + hk) * 128;
      for (int i = 0; i < 8; i++) dst[lane * 8 + i] = v8[i] * inv;
    }
  } else {
    const int hv = u - NK;
    V[((long)k * NV + hv) * 128 + t] = gdn_conv_act_path(P, CONV, CW, path_packed, k, 2 * NK * 128 + hv * 128 + t, C, PW);
    if (t == 0) {
      const int pr = (int)((path_packed >> (k * 4)) & 0xFul);
      const float b = bf(P[(long)pr * PW + C + NV * 128 + hv]);
      const float a = bf(P[(long)pr * PW + C + NV * 128 + NV + hv]);
      GB[((long)k * NV + hv) * 2 + 0] = exp(-exp(A_LOG[hv]) * softplus_f(a + DT_BIAS[hv]));
      GB[((long)k * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
    }
  }
}

// 512-WG barrier-free, 0-SLM, 8-register accepted-path GDN state commit.
// Grid: (16, NV), WG = 128.
KERNEL(128) void fn_gdn_replay_rec(global const float *KN, global const float *V, global const float *GB,
                                   global float *STATE, int keep, int NK, int NV) {
  const int vb = get_group_id(0), hv = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / FN_GDN_RATIO;
  const int vr = vb * 8 + sg;
  const long sbase = (long)hv * (128 * 128) + (long)vr * 128;

  float s[8];
  for (int i = 0; i < 8; i++) s[i] = STATE[sbase + i * 16 + lane];

  for (int k = 0; k < keep; k++) {
    float k8[8];
    const long kbase = ((long)k * NK + hk) * 128 + lane;
    for (int i = 0; i < 8; i++) k8[i] = KN[kbase + i * 16];
    const float g = GB[((long)k * NV + hv) * 2 + 0];
    const float beta = GB[((long)k * NV + hv) * 2 + 1];

    float kv = 0.0f;
    for (int i = 0; i < 8; i++) {
      s[i] *= g;
      kv += s[i] * k8[i];
    }
    kv = sub_group_reduce_add(kv);
    const float delta = (V[((long)k * NV + hv) * 128 + vr] - kv) * beta;
    for (int i = 0; i < 8; i++) s[i] += k8[i] * delta;
  }

  for (int i = 0; i < 8; i++) STATE[sbase + i * 16 + lane] = s[i];
}

// Shift GDN conv window [3, C] along accepted `path_packed` (`0..keep-1`) from `P [rows, PW]`.
// Grid: ((C + 255) / 256), WG = 256.
KERNEL(256) void fn_tree_shift_gdn_conv(global ushort *CONV, global const ushort *P, int PW, int keep, int C,
                                        ulong path_packed) {
  const int ch = get_global_id(0);
  if (ch >= C) return;
  ushort next[3];
  for (int j = 0; j < 3; j++) {
    const int src = j + keep;
    if (src < 3) {
      next[j] = CONV[(long)src * C + ch];
    } else {
      const int pi = src - 3;
      const int pr = (int)((path_packed >> (pi * 4)) & 0xFul);
      next[j] = P[(long)pr * PW + ch];
    }
  }
  for (int j = 0; j < 3; j++) CONV[(long)j * C + ch] = next[j];
}
