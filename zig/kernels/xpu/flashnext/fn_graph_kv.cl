// XPU_L0_GRAPH=1: device-position copies of the int8 K/V attention-prep and QSA-select kernels, for the decode and
// verify passes that a regular Level Zero command list records once and replays.
//
// A recorded launch keeps the argument values of its recording. The stock kernels take the stream position `pos0` as an
// `int` argument, so a recorded pass could not move to the next position. Each `_dpos` kernel here is the stock kernel
// with that one argument replaced by `global const int *DPOS` and `const int pos0 = DPOS[0];` after its local
// declarations. The recorded pass copies the position from pinned host memory to DPOS before its first kernel. Every
// other line, every helper and the build options (GRF 128, -cl-mad-enable, no FP_CONTRACT OFF) are those of
// fn_mixers_fast.cl and fn_ctrl_fast.cl, so a `_dpos` kernel gives the same bits as its stock kernel at that position.
// xpu_graph_test.zig checks that the kernel bodies and helpers match the stock sources character for character.
//
// The grids of a recorded pass do not depend on pos0 (xpu_graph.zig):
//   fn_attn_prep_int8_dpos    (R, NQ + NKV + 5)            as stock
//   fn_qsa_pool_int8_dpos     ((R + 3) / 4 + 1)             work-groups past the last complete block return
//   fn_qsa_scores_int8_dpos   ((R + 15) / 16, blocks / 64)  work-groups past complete_max return (sparse buckets)
//   fn_qsa_fast_*_dpos        (QSA_P, R) and (R)            as stock; dense rows return, emit writes NKR and SPR = 0
// fn_attn_sparse_gqa8_int8 / fn_attn_sparse_int8 and fn_attn_merge_gate stay the stock kernels with NS = 65: the
// slices past NKR return and the merge reads only the slices that NKR covers, so NS is only a stride.
//
// The file builds two images, as the stock kernels live in two: `flashnext_graphkv` (prep, pool, scores, the
// fn_mixers_fast.cl part) and `flashnext_graphctrl` (-DFN_GRAPH_CTRL, the fn_ctrl_fast.cl part). IGC picks its sin/cos
// sequence for the RoPE in prep and pool from the whole module: with the QSA-select kernels in the same module it
// picked a different sequence than the stock image, so the two parts stay apart.
// Shape-free: the two images serve Qwen4-35B-A3B and Qwen3.8-125B at TP 1, 2 and 4.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define UNROLL __attribute__((opencl_unroll_hint))

#define IKC_MASK 16383

#ifndef FN_GRAPH_CTRL // the attention-prep image

// From fn_mixers_fast.cl, unchanged.
static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }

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

KERNEL(256) void fn_attn_prep_int8_dpos(global const ushort *P, global const int *DPOS, global const float *QW,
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
  const float out = rbf(apply_rope(xn, xpn, d, HALF, pos + rope_delta, INV));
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

KERNEL(128) void fn_qsa_pool_int8_dpos(global const ushort *IKC, global char *POOLED, global float *PS,
                                       global const int *DPOS, global const float *W, global const float *INV,
                                       float eps, int R) {
  local float red[8];
  local float xs[128];
  const int pos0 = DPOS[0];
  const int rope_delta = DPOS[1];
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
  const float out = rbf(apply_rope(xn, xpn, d, HALF, RATIO * b + rope_delta, INV));
  const float amax = wg_max(fabs(out), red, 8);
  POOLED[(long)b * DI + d] = q8(out, q8_inv(amax));
  if (d == 0) PS[b] = q8_scale(amax);
}

KERNEL(256) void fn_qsa_scores_int8_dpos(global const ushort *IQ, global const char *POOLED, global const float *PS,
                                         global const int *DPOS, global float *SC, int NB, int R) {
  local ushort qs[16][512];
  const int pos0 = DPOS[0];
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

#else // FN_GRAPH_CTRL: the QSA-select image

// From fn_ctrl_fast.cl, unchanged.
#define QSA_P 16
#define QSA_NB 2048
#define QSA_TOP 512
#define QSA_IDW 2052
#define QSA_SEG 4096

static inline uint qsa_order_key(float v) {
  const uint bits = as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static inline uint qsa_bin(uint key) { return (key & 0x80000000u) ? ((key >> 20) & 0x7FFu) : 0u; }

static inline void qsa_hist_add(local int *hist, uint h, int active) {
  const int n = sub_group_reduce_add(active ? 1 : 0);
  const uint h0 = sub_group_broadcast(h, 0);
  if (sub_group_all(!active || h == h0)) {
    if (get_sub_group_local_id() == 0 && n > 0) atomic_add(&hist[h0], n);
  } else if (active) {
    atomic_inc(&hist[h]);
  }
}

static inline int qsa_chunk_of(local const int *cpre, int j) {
  int p = 0;
  if (cpre[p + 8] <= j) p += 8;
  if (cpre[p + 4] <= j) p += 4;
  if (cpre[p + 2] <= j) p += 2;
  if (cpre[p + 1] <= j) p += 1;
  return p;
}

KERNEL(256) void fn_qsa_fast_hist_dpos(global const float *restrict SC, global const int *DPOS, global int *restrict GH,
                                       int NB) {
  local int hist[QSA_NB];
  const int pos0 = DPOS[0];
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  for (int i = t; i < QSA_NB; i += 256) hist[i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  global const float *row = SC + (long)r * NB;
  for (int b0 = lo; b0 < hi; b0 += 256) {
    const int b = b0 + t;
    const int act = b < hi;
    const uint key = act ? qsa_order_key(row[b]) : 0u;
    qsa_hist_add(hist, qsa_bin(key), act);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = t; i < QSA_NB; i += 256) {
    const int v = hist[i];
    if (v != 0) atomic_add(&GH[(long)r * QSA_NB + i], v);
  }
}

KERNEL(256) void fn_qsa_fast_collect_dpos(global const float *restrict SC, global const int *DPOS,
                                          global const int *restrict GH, global uint *restrict CAND,
                                          global int *restrict CNT, global int *restrict WIN, int NB) {
  local int red[16];
  local int win_s, above_s, ccount;
  const int pos0 = DPOS[0];
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  // The bin holding the 512th largest key: thread t owns bins 8t .. 8t + 7, counted from the top.
  const int8 hv = vload8(t, GH + (long)r * QSA_NB);
  const int v[8] = {hv.s0, hv.s1, hv.s2, hv.s3, hv.s4, hv.s5, hv.s6, hv.s7};
  int s = 0;
  for (int i = 0; i < 8; i++) s += v[i];
  const int s_tot = sub_group_reduce_add(s);
  int above = s_tot - sub_group_scan_inclusive_add(s);
  if (lane == 0) red[sg] = s_tot;
  if (t == 0) ccount = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sg + 1; i < 16; i++) above += red[i];
  for (int i = 7; i >= 0; i--) {
    if (above < QSA_TOP && above + v[i] >= QSA_TOP) {
      win_s = t * 8 + i;
      above_s = above;
    }
    above += v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint win = (uint)win_s;
  if (p == 0 && t == 0) {
    WIN[r * 2 + 0] = win_s;
    WIN[r * 2 + 1] = above_s;
  }
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  const int CS = (NB + QSA_P - 1) / QSA_P;
  global const float *row = SC + (long)r * NB;
  global uint *cand = CAND + ((long)r * QSA_P + p) * CS;
  int gt = 0;
  for (int b0 = lo; b0 < hi; b0 += 256) {
    const int b = b0 + t;
    const int act = b < hi;
    const uint key = act ? qsa_order_key(row[b]) : 0u;
    const uint h = qsa_bin(key);
    gt += (act && h > win) ? 1 : 0;
    const int isc = (act && h == win) ? 1 : 0;
    const int ex = sub_group_scan_exclusive_add(isc);
    const int n = sub_group_reduce_add(isc);
    int at = 0;
    if (lane == 0 && n > 0) at = atomic_add(&ccount, n);
    at = sub_group_broadcast(at, 0);
    if (isc) cand[at + ex] = key;
  }
  gt = sub_group_reduce_add(gt);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) red[sg] = gt;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    int tot = 0;
    for (int i = 0; i < 16; i++) tot += red[i];
    CNT[((long)r * QSA_P + p) * 2 + 0] = tot;
    CNT[((long)r * QSA_P + p) * 2 + 1] = ccount;
  }
}

KERNEL(256) void fn_qsa_fast_refine_dpos(global const int *DPOS, global int *restrict GH,
                                         global const uint *restrict CAND, global const int *restrict CNT,
                                         global const int *restrict WIN, global uint *restrict META,
                                         global int *restrict OFF, int NB) {
  local int hist[256];
  local int red[16];
  local int cpre[QSA_P + 1];
  local int gt1[QSA_P], gtc[QSA_P], eqc[QSA_P];
  local uint cut_s;
  local int need_s;
  const int pos0 = DPOS[0];
  const int r = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  const int CS = (NB + QSA_P - 1) / QSA_P;
  if (sg == 0) {
    const int g = CNT[((long)r * QSA_P + lane) * 2 + 0];
    const int e = CNT[((long)r * QSA_P + lane) * 2 + 1];
    const int ex = sub_group_scan_exclusive_add(e);
    cpre[lane] = ex;
    if (lane == QSA_P - 1) cpre[QSA_P] = ex + e;
    gt1[lane] = g;
    gtc[lane] = 0;
    eqc[lane] = 0;
  }
  const uint win = (uint)WIN[r * 2 + 0];
  const int above = WIN[r * 2 + 1];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int n_cand = cpre[QSA_P];
  global const uint *cand = CAND + (long)r * QSA_P * CS;
  // Radix select of the (512 - above)-th largest candidate key. A nonzero bin fixes the top 12 key bits.
  uint cut = win != 0u ? ((0x800u | win) << 20) : 0u;
  int need = QSA_TOP - above;
  const int passes = win != 0u ? 3 : 4;
  for (int pass = 0; pass < passes; pass++) {
    const int sh = win != 0u ? (pass == 0 ? 12 : (pass == 1 ? 4 : 0)) : 24 - 8 * pass;
    const int wd = (win != 0u && pass == 2) ? 4 : 8;
    const uint dmask = (1u << wd) - 1u;
    const int top = sh + wd;
    hist[t] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j0 = 0; j0 < n_cand; j0 += 256) {
      const int jx = j0 + t;
      int act = jx < n_cand;
      uint key = 0u;
      if (act) {
        const int pc = qsa_chunk_of(cpre, jx);
        key = cand[(long)pc * CS + (jx - cpre[pc])];
      }
      act = act && (top >= 32 || (key >> top) == (cut >> top));
      qsa_hist_add(hist, (key >> sh) & dmask, act);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int hc = hist[t];
    const int h_tot = sub_group_reduce_add(hc);
    int ab = h_tot - sub_group_scan_inclusive_add(hc);
    if (lane == 0) red[sg] = h_tot;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = sg + 1; i < 16; i++) ab += red[i];
    if (ab < need && ab + hc >= need) {
      cut_s = cut | ((uint)t << sh);
      need_s = need - ab;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cut = cut_s;
    need = need_s;
  }
  const int rem = need;
  const int high = QSA_TOP - rem;
  // Per-chunk counts of candidates above and at the cut.
  for (int j0 = 0; j0 < n_cand; j0 += 256) {
    const int jx = j0 + t;
    const int act = jx < n_cand;
    int pc = 0;
    uint key = 0u;
    if (act) {
      pc = qsa_chunk_of(cpre, jx);
      key = cand[(long)pc * CS + (jx - cpre[pc])];
    }
    const int g = (act && key > cut) ? 1 : 0;
    const int e = (act && key == cut) ? 1 : 0;
    const int pc0 = sub_group_broadcast(pc, 0);
    if (sub_group_all(!act || pc == pc0)) {
      const int gs = sub_group_reduce_add(g), es = sub_group_reduce_add(e);
      if (lane == 0) {
        if (gs) atomic_add(&gtc[pc0], gs);
        if (es) atomic_add(&eqc[pc0], es);
      }
    } else if (act) {
      if (g) atomic_inc(&gtc[pc]);
      if (e) atomic_inc(&eqc[pc]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    const int gp = gt1[lane] + gtc[lane], ep = eqc[lane];
    OFF[((long)r * QSA_P + lane) * 2 + 0] = sub_group_scan_exclusive_add(gp);
    OFF[((long)r * QSA_P + lane) * 2 + 1] = sub_group_scan_exclusive_add(ep);
    if (lane == 0) {
      META[r * 4 + 0] = cut;
      META[r * 4 + 1] = (uint)high;
      META[r * 4 + 2] = (uint)rem;
      META[r * 4 + 3] = 0u;
    }
  }
  vstore8((int8)(0), t, GH + (long)r * QSA_NB);
}

KERNEL(256) void fn_qsa_fast_emit_dpos(global const float *restrict SC, global const int *DPOS,
                                       global const uint *restrict META, global const int *restrict OFF,
                                       global int *restrict IDS, global int *restrict NKR, global int *restrict SPR,
                                       int NB) {
  local int tile_tot[16 * 16];
  local int tile_off[16 * 16];
  local int seg_tot_s;
  const int pos0 = DPOS[0];
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int end = pos0 + r + 1, complete = end / 4;
  if (complete <= QSA_TOP) {
    if (p == 0 && t == 0) {
      NKR[r] = end;
      SPR[r] = 0;
    }
    return;
  }
  global int *out = IDS + (long)r * QSA_IDW;
  if (p == 0) {
    if (t < 4) {
      const int tail = 4 * complete + t;
      if (tail < end) out[QSA_TOP * 4 + t] = tail;
    }
    if (t == 0) {
      NKR[r] = QSA_TOP * 4 + (end - 4 * complete);
      SPR[r] = 1;
    }
  }
  const uint cut = META[r * 4 + 0];
  const int high = (int)META[r * 4 + 1], rem = (int)META[r * 4 + 2];
  int gt_at = OFF[((long)r * QSA_P + p) * 2 + 0];
  int eq_at = OFF[((long)r * QSA_P + p) * 2 + 1];
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  global const float *row = SC + (long)r * NB;
  for (int seg = lo; seg < hi; seg += QSA_SEG) {
    const int seg_hi = min(hi, seg + QSA_SEG);
    const int nt = (seg_hi - seg + 255) / 256;
    uint key[16];
    int pre[16];
    // Packed counts: low 16 bits = keys above the cut, high 16 bits = keys at the cut (a segment has <= 4096 keys).
    for (int i = 0; i < 16; i++) {
      if (i < nt) {
        const int b = seg + i * 256 + t;
        const int act = b < seg_hi;
        const uint k = act ? qsa_order_key(row[b]) : 0u;
        key[i] = k;
        const int f = act ? (k > cut ? 1 : (k == cut ? 0x10000 : 0)) : 0;
        pre[i] = sub_group_scan_exclusive_add(f);
        const int tt = sub_group_reduce_add(f);
        if (lane == 0) tile_tot[i * 16 + sg] = tt;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      // Lane l scans tile l's 16 subgroup totals; tiles in order, subgroups in order within a tile.
      int part[16];
      int sum = 0;
      for (int jj = 0; jj < 16; jj++) {
        part[jj] = sum;
        sum += lane < nt ? tile_tot[lane * 16 + jj] : 0;
      }
      const int base = sub_group_scan_exclusive_add(sum);
      if (lane < nt)
        for (int jj = 0; jj < 16; jj++) tile_off[lane * 16 + jj] = base + part[jj];
      const int all = sub_group_reduce_add(sum);
      if (lane == 0) seg_tot_s = all;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = 0; i < 16; i++) {
      if (i < nt) {
        const int b = seg + i * 256 + t;
        if (b < seg_hi) {
          const int o = tile_off[i * 16 + sg] + pre[i];
          const uint k = key[i];
          const int4 ids = (int4)(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
          if (k > cut) {
            vstore4(ids, gt_at + (o & 0xFFFF), out);
          } else if (k == cut) {
            const int e = eq_at + (o >> 16);
            if (e < rem) vstore4(ids, high + e, out);
          }
        }
      }
    }
    const int st = seg_tot_s;
    gt_at += st & 0xFFFF;
    eq_at += st >> 16;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

#endif // FN_GRAPH_CTRL
