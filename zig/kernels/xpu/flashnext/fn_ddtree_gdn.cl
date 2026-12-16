// Qwen3.8 Flash Next / Qwen4-35B DDTree Gated DeltaNet & Layer 1 PLE kernels (XPU_DDTREE=1).
// Built like fn_gdn_exact.cl: `#pragma OPENCL FP_CONTRACT OFF`, NO -cl-mad-enable, 128 GRF,
// preserving 0-ULP bit-exact parity with serial `fn_gdn_exact.cl` and `fn_mixers.cl`.
//
// Single-read SLM tree state architecture:
// - `fn_gdn_tree_front` (Grid: (R, NK), WG = 256 * FN_GDN_RATIO): ancestor-gathered causal conv1d + SiLU + q/k L2 norm
//   + (g, beta) + V copy, one WG per key head covering all its channels and value heads (zero idle threads).
// - `fn_gdn_tree_rec_1read` (Grid: (16, NV), WG = 128 = 8 sub-groups, 1 V-row per sub-group): reads STATE_IN from VRAM
//   exactly once into 8 float registers per lane (`float s[8]`), stages 4 tree branch save/restore slots in 16 KiB
//   on-chip SLM (`branch_s[4][8][128]`, 2x occupancy) with zero work-group barriers and zero global branch-state copies.
// - `fn_gdn_replay_path_exact` (Grid: (NK), WG = 256 * FN_GDN_RATIO): single-launch fused accepted-path GDN commit +
//   in-place CONV shift (replaces 3 separate replay launches with 1, zero global intermediates).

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
#define FN_GDN_WG (256 * FN_GDN_RATIO)
#define FN_GDN_CH (256 + 128 * FN_GDN_RATIO)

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
  anc_at[2] = (int)TREE->ple_dil_anc[r][0];
  anc_at[1] = (int)TREE->ple_dil_anc[r][1];
  anc_at[0] = (int)TREE->ple_dil_anc[r][2];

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

// Tree GDN front-end: conv1d + SiLU + q/k L2 norm + decay/beta + V for all tree nodes per key head.
// Grid: (R, NK), WG = 256 * FN_GDN_RATIO (zero idle threads, 1/3 the WGs).
KERNEL(FN_GDN_WG) void fn_gdn_tree_front(global const ushort *P, global const ushort *CONV, global const ushort *CW,
                                         global const float *A_LOG, global const float *DT_BIAS,
                                         global const fn_tree_meta *TREE, global float *QN, global float *KN,
                                         global float *V, global float *GB, int NK, int NV) {
  local float xs[256];
  const int r = get_group_id(0), hk = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  if (t < 256) {
    const int c = t < 128 ? (hk * 128 + t) : (NK * 128 + hk * 128 + (t - 128));
    xs[t] = gdn_conv_act_tree(P, CONV, CW, TREE, r, c, C, PW);
  } else if (t < FN_GDN_CH) {
    const int j = (t - 256) / 128, d = (t - 256) % 128;
    const int hv = hk * FN_GDN_RATIO + j;
    V[((long)r * NV + hv) * 128 + d] = gdn_conv_act_tree(P, CONV, CW, TREE, r, 2 * NK * 128 + hv * 128 + d, C, PW);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < 2) {
    float v8[8], ss = 0.0f;
    for (int i = 0; i < 8; i++) {
      v8[i] = xs[sg * 128 + lane * 8 + i];
      ss += v8[i] * v8[i];
    }
    ss = sub_group_reduce_add(ss);
    float inv = rsqrt(ss + 1e-6f);
    if (sg == 0) inv *= rsqrt(128.0f);
    global float *dst = (sg == 0) ? (QN + ((long)r * NK + hk) * 128) : (KN + ((long)r * NK + hk) * 128);
    for (int i = 0; i < 8; i++) dst[lane * 8 + i] = v8[i] * inv;
  } else if (sg == 2 && lane < FN_GDN_RATIO) {
    const int hv = hk * FN_GDN_RATIO + lane;
    const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
    const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
    GB[((long)r * NV + hv) * 2 + 0] = exp(-exp(A_LOG[hv]) * softplus_f(a + DT_BIAS[hv]));
    GB[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
  }
}

// Single-read SLM tree GDN recurrence: 1 sub-group (16 lanes) per (1 V-row, 1 V-head), 8 sub-groups per WG.
// Reads STATE_IN from VRAM once into `float s[8]`, keeps 4 tree branch slots in 16 KiB on-chip SLM (2x occupancy)
// with zero work-group barriers and zero global branch-state copies.
// Grid: (16, NV), WG = 128.
KERNEL(128) void fn_gdn_tree_rec_1read(global const float *QN, global const float *KN, global const float *V,
                                       global const float *GB, global const float *STATE_IN, global float *TMP_STATE,
                                       global const fn_tree_meta *TREE, global float *YS_OUT, int NK, int NV) {
  local float branch_s[4][8][128];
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

// Fused single-launch accepted-path GDN commit + in-place CONV shift (`fn_gdn_exact.cl` layout, FP_CONTRACT OFF).
// Replaces fn_gdn_replay_front + fn_gdn_replay_rec + fn_tree_shift_gdn_conv (3x36=108 launches -> 36 launches)
// with zero intermediate global VRAM writes/reads.
// Grid: (NK), WG = 256 * FN_GDN_RATIO.
KERNEL(FN_GDN_WG) void fn_gdn_replay_path_exact(global const ushort *P, global ushort *CONV, global const ushort *CW,
                                                global const float *A_LOG, global const float *DT_BIAS,
                                                global float *STATE, int keep, int NK, int NV, ulong path_packed) {
  local float xs[FN_GDN_CH];
  local float gbs[2 * FN_GDN_RATIO];
  const int kh = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;

  const int j = sg / 16, v0 = (sg % 16) * 8;
  const int hv = kh * FN_GDN_RATIO + j;
  const long sbase = (long)hv * (128 * 128);
  float s[8][8];
  __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++)
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++)
      s[jj][i] = STATE[sbase + (long)(v0 + jj) * 128 + i * 16 + lane];

  const bool conv_lane = t < FN_GDN_CH;
  const int c = t < 128 ? kh * 128 + t
                        : (t < 256 ? NK * 128 + kh * 128 + (t - 128) : 2 * NK * 128 + kh * FN_GDN_RATIO * 128 + (t - 256));
  ushort w0 = 0, w1 = 0, w2 = 0;
  ushort cw[4] = {0, 0, 0, 0};
  if (conv_lane) {
    w0 = CONV[c];
    w1 = CONV[C + c];
    w2 = CONV[2 * C + c];
    if (t >= 128) {
      __attribute__((opencl_unroll_hint)) for (int tap = 0; tap < 4; tap++) cw[tap] = CW[(long)c * 4 + tap];
    }
  }

  for (int k = 0; k < keep; k++) {
    const int pr = (int)((path_packed >> (k * 4)) & 0xFul);
    if (conv_lane) {
      const ushort w3 = P[(long)pr * PW + c];
      if (t >= 128) {
        float acc = 0.0f;
        acc += bf(cw[0]) * bf(w0);
        acc += bf(cw[1]) * bf(w1);
        acc += bf(cw[2]) * bf(w2);
        acc += bf(cw[3]) * bf(w3);
        xs[t] = rbf(acc * tf_sigmoid(acc));
      }
      w0 = w1;
      w1 = w2;
      w2 = w3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      float v8[8], ss = 0.0f;
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
        v8[i] = xs[128 + lane * 8 + i];
        ss += v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      const float inv = rsqrt(ss + 1e-6f);
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) xs[128 + lane * 8 + i] = v8[i] * inv;
    } else if (sg == 1 && lane < FN_GDN_RATIO) {
      const int h = kh * FN_GDN_RATIO + lane;
      const float b = bf(P[(long)pr * PW + C + NV * 128 + h]);
      const float a = bf(P[(long)pr * PW + C + NV * 128 + NV + h]);
      gbs[lane * 2 + 0] = exp(-exp(A_LOG[h]) * softplus_f(a + DT_BIAS[h]));
      gbs[lane * 2 + 1] = rbf(tf_sigmoid(b));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      float k8[8];
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) k8[i] = xs[128 + i * 16 + lane];
      const float g = gbs[j * 2 + 0];
      const float beta = gbs[j * 2 + 1];
      __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++) {
        float kv = 0.0f;
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
          s[jj][i] *= g;
          kv += s[jj][i] * k8[i];
        }
        kv = sub_group_reduce_add(kv);
        const float delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) s[jj][i] += k8[i] * delta;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++)
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++)
      STATE[sbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
  if (conv_lane) {
    CONV[c] = w0;
    CONV[C + c] = w1;
    CONV[2 * C + c] = w2;
  }
}
