// Qwen3.8 Flash Next / Qwen4-35B DDTree Gated DeltaNet kernels (XPU_DDTREE=1).
// Built like fn_gdn_exact.cl: `#pragma OPENCL FP_CONTRACT OFF`, NO -cl-mad-enable, 128 GRF,
// preserving bit-exact `cacheab` parity with serial `fn_gdn_exact.cl`.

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

// Tree GDN step: processes rows r = 0..TREE->n_nodes-1 in DFS pre-order.
// - Conv taps -3, -2, -1 come from TREE->ple_anc[r][2..0] (reading P[anc * PW + c] if anc >= 0,
//   else CONV[(3 + depth[r] - k) * C + c]).
// - Before row r: if TREE->gdn_restore[r] >= 0, reload s[8][8] from TREE_STATE[slot].
// - After row r: if TREE->gdn_save[r] >= 0, save s[8][8] to TREE_STATE[slot].
// - If r == TREE->first_leaf: save s[8][8] to TMP_STATE (fast flip if best chain 0..first_leaf is accepted).
// Grid: (NK), WG = FN_GDN_WG.
KERNEL(FN_GDN_WG) void fn_gdn_step_tree(global const ushort *P, global const ushort *CONV, global const ushort *CW,
                                        global const float *A_LOG, global const float *DT_BIAS,
                                        global const ushort *NORM_W, global const float *STATE_IN,
                                        global float *TMP_STATE, global float *TREE_STATE,
                                        global const fn_tree_meta *TREE, global ushort *OUT, float eps, int NK,
                                        int NV) {
  local float xs[FN_GDN_CH];
  local float ys[128 * FN_GDN_RATIO];
  local float gbs[2 * FN_GDN_RATIO];
  local float red[8 * FN_GDN_RATIO];

  const int kh = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int rows = (int)TREE->n_nodes;
  const int first_leaf = (int)TREE->first_leaf;

  const int j = sg / 16, v0 = (sg % 16) * 8;
  const int hv = kh * FN_GDN_RATIO + j;
  const long sbase = (long)hv * (128 * 128);
  const long slot_stride = (long)NV * (128 * 128);

  float s[8][8];
  for (int jj = 0; jj < 8; jj++)
    for (int i = 0; i < 8; i++)
      s[jj][i] = STATE_IN[sbase + (long)(v0 + jj) * 128 + i * 16 + lane];

  const bool conv_lane = t < FN_GDN_CH;
  const int c = t < 128 ? kh * 128 + t
                        : (t < 256 ? NK * 128 + kh * 128 + (t - 128) : 2 * NK * 128 + kh * FN_GDN_RATIO * 128 + (t - 256));
  ushort cw[4] = {0, 0, 0, 0};
  if (conv_lane) {
    for (int tap = 0; tap < 4; tap++) cw[tap] = CW[(long)c * 4 + tap];
  }

  for (int r = 0; r < rows; r++) {
    const int restore_slot = (int)TREE->gdn_restore[r];
    if (restore_slot >= 0) {
      const long tbase = (long)restore_slot * slot_stride + sbase;
      for (int jj = 0; jj < 8; jj++)
        for (int i = 0; i < 8; i++)
          s[jj][i] = TREE_STATE[tbase + (long)(v0 + jj) * 128 + i * 16 + lane];
    }

    if (conv_lane) {
      const int dep = (int)TREE->depth[r];
      const int a3 = (int)TREE->ple_anc[r][2];
      const int a2 = (int)TREE->ple_anc[r][1];
      const int a1 = (int)TREE->ple_anc[r][0];
      const ushort w0 = a3 >= 0 ? P[(long)a3 * PW + c] : CONV[(long)(dep + 0) * C + c];
      const ushort w1 = a2 >= 0 ? P[(long)a2 * PW + c] : CONV[(long)(dep + 1) * C + c];
      const ushort w2 = a1 >= 0 ? P[(long)a1 * PW + c] : CONV[(long)(dep + 2) * C + c];
      const ushort w3 = P[(long)r * PW + c];
      float acc = 0.0f;
      acc += bf(cw[0]) * bf(w0);
      acc += bf(cw[1]) * bf(w1);
      acc += bf(cw[2]) * bf(w2);
      acc += bf(cw[3]) * bf(w3);
      xs[t] = rbf(acc * tf_sigmoid(acc));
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
      for (int i = 0; i < 8; i++) xs[sg * 128 + lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane < FN_GDN_RATIO) {
      const int h = kh * FN_GDN_RATIO + lane;
      const float b = bf(P[(long)r * PW + C + NV * 128 + h]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + h]);
      gbs[lane * 2 + 0] = exp(-exp(A_LOG[h]) * softplus_f(a + DT_BIAS[h]));
      gbs[lane * 2 + 1] = rbf(tf_sigmoid(b));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
      float q8[8], k8[8];
      for (int i = 0; i < 8; i++) {
        q8[i] = xs[i * 16 + lane];
        k8[i] = xs[128 + i * 16 + lane];
      }
      const float g = gbs[j * 2 + 0];
      const float beta = gbs[j * 2 + 1];
      for (int jj = 0; jj < 8; jj++) {
        float kv = 0.0f;
        for (int i = 0; i < 8; i++) {
          s[jj][i] *= g;
          kv += s[jj][i] * k8[i];
        }
        kv = sub_group_reduce_add(kv);
        const float delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
        float o = 0.0f;
        for (int i = 0; i < 8; i++) {
          s[jj][i] += k8[i] * delta;
          o += s[jj][i] * q8[i];
        }
        o = rbf(sub_group_reduce_add(o));
        if (lane == 0) ys[j * 128 + v0 + jj] = o;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool norm_lane = t < 128 * FN_GDN_RATIO;
    float y = 0.0f;
    if (norm_lane) {
      y = ys[t];
      const float sq = sub_group_reduce_add(y * y);
      if (lane == 0) red[sg] = sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (norm_lane) {
      const int jh = t / 128, d = t % 128;
      float tot = 0.0f;
      for (int i = 0; i < 8; i++) tot += red[jh * 8 + i];
      const float rinv = rsqrt(tot / 128.0f + eps);
      const int h = kh * FN_GDN_RATIO + jh;
      const float yn = rbf(rbf(y * rinv) * bf(NORM_W[d]));
      const float z = bf(P[(long)r * PW + C + h * 128 + d]);
      const float o = rbf(yn * tf_sigmoid(z));
      OUT[((long)r * NV + h) * 128 + d] = to_bf(o);
    }

    const int save_slot = (int)TREE->gdn_save[r];
    if (save_slot >= 0) {
      const long tbase = (long)save_slot * slot_stride + sbase;
      for (int jj = 0; jj < 8; jj++)
        for (int i = 0; i < 8; i++)
          TREE_STATE[tbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
    }
    if (r == first_leaf) {
      for (int jj = 0; jj < 8; jj++)
        for (int i = 0; i < 8; i++)
          TMP_STATE[sbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
    }
  }
}

// Replay exact GDN recurrence along accepted `path[0..keep-1]` (packed 8 bits per entry in `path_packed`),
// reading `P` at row `path[k]`, updating `STATE` in-place and shifting `CONV` to the last 3 path tokens.
// Grid: (NK), WG = FN_GDN_WG.
KERNEL(FN_GDN_WG) void fn_gdn_replay_path(global const ushort *P, global ushort *CONV, global const ushort *CW,
                                          global const float *A_LOG, global const float *DT_BIAS,
                                          global float *STATE, int keep, ulong path_packed, int NK, int NV) {
  local float xs[FN_GDN_CH];
  local float gbs[2 * FN_GDN_RATIO];
  local ushort ws[3 * FN_GDN_CH];

  const int kh = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;

  const int j = sg / 16, v0 = (sg % 16) * 8;
  const int hv = kh * FN_GDN_RATIO + j;
  const long sbase = (long)hv * (128 * 128);
  float s[8][8];
  for (int jj = 0; jj < 8; jj++)
    for (int i = 0; i < 8; i++)
      s[jj][i] = STATE[sbase + (long)(v0 + jj) * 128 + i * 16 + lane];

  const bool conv_lane = t < FN_GDN_CH;
  const int c = t < 128 ? kh * 128 + t
                        : (t < 256 ? NK * 128 + kh * 128 + (t - 128) : 2 * NK * 128 + kh * FN_GDN_RATIO * 128 + (t - 256));
  if (conv_lane) {
    ws[t] = CONV[c];
    ws[FN_GDN_CH + t] = CONV[C + c];
    ws[2 * FN_GDN_CH + t] = CONV[2 * C + c];
  }

  __attribute__((opencl_unroll_hint(1)))
  for (int k = 0; k < keep; k++) {
    const int r = (int)((path_packed >> (k * 4)) & 0xFul);
    if (conv_lane) {
      const ushort w0 = ws[t];
      const ushort w1 = ws[FN_GDN_CH + t];
      const ushort w2 = ws[2 * FN_GDN_CH + t];
      const ushort w3 = P[(long)r * PW + c];
      const long cwb = (long)c * 4;
      float acc = 0.0f;
      acc += bf(CW[cwb + 0]) * bf(w0);
      acc += bf(CW[cwb + 1]) * bf(w1);
      acc += bf(CW[cwb + 2]) * bf(w2);
      acc += bf(CW[cwb + 3]) * bf(w3);
      xs[t] = rbf(acc * tf_sigmoid(acc));
      ws[t] = w1;
      ws[FN_GDN_CH + t] = w2;
      ws[2 * FN_GDN_CH + t] = w3;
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
      for (int i = 0; i < 8; i++) xs[sg * 128 + lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane < FN_GDN_RATIO) {
      const int h = kh * FN_GDN_RATIO + lane;
      const float b = bf(P[(long)r * PW + C + NV * 128 + h]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + h]);
      gbs[lane * 2 + 0] = exp(-exp(A_LOG[h]) * softplus_f(a + DT_BIAS[h]));
      gbs[lane * 2 + 1] = rbf(tf_sigmoid(b));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
      float k8[8];
      for (int i = 0; i < 8; i++) k8[i] = xs[128 + i * 16 + lane];
      const float g = gbs[j * 2 + 0];
      const float beta = gbs[j * 2 + 1];
      for (int jj = 0; jj < 8; jj++) {
        float kv = 0.0f;
        for (int i = 0; i < 8; i++) {
          s[jj][i] *= g;
          kv += s[jj][i] * k8[i];
        }
        kv = sub_group_reduce_add(kv);
        const float delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
        for (int i = 0; i < 8; i++) s[jj][i] += k8[i] * delta;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  for (int jj = 0; jj < 8; jj++)
    for (int i = 0; i < 8; i++)
      STATE[sbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
  if (conv_lane) {
    CONV[c] = ws[t];
    CONV[C + c] = ws[FN_GDN_CH + t];
    CONV[2 * C + c] = ws[2 * FN_GDN_CH + t];
  }
}
