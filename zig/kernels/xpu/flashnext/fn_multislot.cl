// XPU_MULTISLOT=1: pointer-table multi-slot kernels of the Flash Next shared verify pass (xpu_multislot.zig).
//
// A shared verify pass runs the windows of S streams (slots) as one batch of `total` rows. Each slot has its own
// position, its own Gated DeltaNet conv window and state, its own K/V caches and its own PLE tail. The stock pass
// launches the per-sequence kernels once a slot. Here one launch covers every slot: each kernel reads the slot's
// position, rows and buffer addresses from one device table, the MultiSlotMeta (MS) of xpu_multislot.zig, which the
// host fills in pinned memory and copies to the device before the pass. A recorded pass (XPU_L0_GRAPH=1) then depends
// only on the row count, the slot count, the KV bucket and the logits mode, not on which sequences are in it.
//
// The file builds three images (zig/build/xpu.zig), as the kernels they copy live in three:
//   FN_MS_PART 0 (`flashnext_multislot`, `flashnext35_multislot`): FP_CONTRACT OFF, no -cl-mad-enable, like
//     fn_gdn_exact.cl and flashnext.cl. fn_ms_gdn_step runs gdn_step of fn_gdn_exact.cl (included) on each slot's
//     window; fn_ms_ple_conv is the body of fn_ple_conv (fn_mixers.cl); fn_ms_save_streams copies bits only.
//   FN_MS_PART 1 (`flashnext_multislot_kv`, shape-free, -cl-mad-enable): fn_mixers_fast.cl included, and the bodies
//     of fn_attn_prep_int8_dpos, fn_qsa_pool_int8_dpos, fn_qsa_scores_int8_dpos (fn_graph_kv.cl) and of
//     fn_attn_sparse_gqa8_int8 (fn_mixers_fast.cl).
//   FN_MS_PART 2 (`flashnext_multislot_ctrl`, shape-free, -cl-mad-enable): fn_graph_kv.cl's select part included, and
//     the bodies of fn_qsa_fast_{hist,collect,refine,emit}_dpos.
// Every copied body is the source kernel's text after a short prologue that reads the slot's position and addresses
// from MS and moves the row-indexed pointers to the slot's first row. xpu_multislot_test.zig checks the bodies
// against their sources character for character, and the MS_OFF_* offsets against the Zig table.
//
// Grids: per-slot kernels take the slot in grid z (S) and run each slot's rows in x or y, sized for the longest
// window; rows past a slot's window return. fn_ms_attn_sparse_gqa8_int8 and fn_ms_ple_conv run over all rows and
// look up the slot of each row.

#ifndef FN_MS_PART
#define FN_MS_PART 0
#endif

// MultiSlotMeta byte offsets (xpu_multislot.zig `Meta`; the test checks each one).
#define MS_MAX_SLOTS 8
#define MS_MAX_ROWS 48
#define MS_MAX_LINEAR 48
#define MS_MAX_ATTN 16
#define MS_OFF_POS0 0
#define MS_OFF_ROW_START 32
#define MS_OFF_ROW_LEN 64
#define MS_OFF_HEADER 96
#define MS_OFF_ROW_SLOT 128
#define MS_OFF_ROW_LOCAL 320
#define MS_OFF_ROW_POS 512
#define MS_OFF_CONV 768
#define MS_OFF_STATE 3840
#define MS_OFF_TMP_STATE 6912
#define MS_OFF_SAVED_PROJ 9984
#define MS_OFF_KC 13056
#define MS_OFF_KC_S 14080
#define MS_OFF_VC 15104
#define MS_OFF_VC_S 16128
#define MS_OFF_POOLED 17152
#define MS_OFF_POOLED_S 18176
#define MS_OFF_IKC 19200
#define MS_OFF_PLE_TAIL 20224
#define MS_OFF_SAVED_PLE_NROW 20288
#define MS_OFF_VERIFY_STREAMS 20352
#define MS_OFF_LAST_STREAMS 20416
#define MS_OFF_VTAPS 20480
#define MS_BYTES 20544

// An i32 entry i of the table at byte `off`; the address of slot s in pointer table `off`, layer `layer`.
#define MS_I32(off, i) (((global const int *)(MS + (off)))[(i)])
#define MS_PTR(off, layer, s) (((global const ulong *)(MS + (off)))[(layer) * MS_MAX_SLOTS + (s)])

#if FN_MS_PART == 0

#include "fn_gdn_exact.cl"

#if FN_SHAPE == 35
#define FN_D 2048
#define FN_WIDE 8192
#else
#define FN_D 2560
#define FN_WIDE 10240
#endif

// The helpers of flashnext.cl that fn_ple_conv uses and fn_gdn_exact.cl does not define, unchanged.
static inline float tf_silu(float x) { return x / (1.0f + exp(-x)); }
static inline float bsilu(float x) { return rbf(tf_silu(x)); }

// gdn_step (fn_gdn_exact.cl) of every slot's window in one launch: the stock per-slot fn_gdn_step_mr_exact with
// inplace = 0, plus the slot's saved_proj copy (the projection rows, for a partial keep). Grid: (NK, S).
// P [total, PW] bf16 and OUT [total, NV * 128] bf16 are the pass's rows; the slot's rows start at ROW_START[s].
KERNEL(FN_GDN_WG) void fn_ms_gdn_step(global const ushort *P, global const ushort *CW, global const float *A_LOG,
                                      global const float *DT_BIAS, global const ushort *NORM_W, global ushort *OUT,
                                      float eps, int NK, int NV, global const uchar *MS, int LI) {
  local float xs[FN_GDN_CH];
  local float ys[128 * FN_GDN_RATIO];
  local float gbs[2 * FN_GDN_RATIO];
  local float red[8 * FN_GDN_RATIO];
  const int s = get_group_id(1);
  const int rs = MS_I32(MS_OFF_ROW_START, s), m = MS_I32(MS_OFF_ROW_LEN, s);
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  global const ushort *Ps = P + (long)rs * PW;
  global ushort *SP = (global ushort *)MS_PTR(MS_OFF_SAVED_PROJ, LI, s);
  const long n = (long)m * PW, stride = (long)get_num_groups(0) * FN_GDN_WG;
  for (long i = (long)get_group_id(0) * FN_GDN_WG + get_local_id(0); i < n; i += stride) SP[i] = Ps[i];
  gdn_step(Ps, (global ushort *)MS_PTR(MS_OFF_CONV, LI, s), CW, A_LOG, DT_BIAS, NORM_W,
           (global const float *)MS_PTR(MS_OFF_STATE, LI, s), (global float *)MS_PTR(MS_OFF_TMP_STATE, LI, s),
           OUT + (long)rs * NV * 128, eps, m, 0, NK, NV, xs, ys, gbs, red);
}

// fn_ple_conv (fn_mixers.cl) over all rows of all slots. Grid: (total, WIDE / 512), WG = 512. Row rg belongs to
// slot ROW_SLOT[rg] at window row ROW_LOCAL[rg]; GATED, PSS and H are the pass's rows, TAIL and NROW the slot's.
KERNEL(512) void fn_ms_ple_conv(global const ushort *GATED, global const float *PSS, global const float *NC,
                                global const ushort *TAIL, global const ushort *CW, global ushort *H,
                                global ushort *NROW, float eps, global const uchar *MS) {
  // -- multi-slot prologue (the rest is the body of fn_ple_conv, with r the slot's window row)
  const int ms_rg = get_group_id(0), ms_s = MS_I32(MS_OFF_ROW_SLOT, ms_rg);
  const int ms_rs = MS_I32(MS_OFF_ROW_START, ms_s);
  GATED += (long)ms_rs * FN_WIDE;
  PSS += (long)ms_rs * 4;
  H += (long)ms_rs * FN_WIDE;
  TAIL = (global const ushort *)MS_PTR(MS_OFF_PLE_TAIL, 0, ms_s);
  NROW = (global ushort *)MS_PTR(MS_OFF_SAVED_PLE_NROW, 0, ms_s);
  const int r = MS_I32(MS_OFF_ROW_LOCAL, ms_rg), e = get_group_id(1) * 512 + get_local_id(0);
  // -- end of prologue
  const int D = FN_D, S = 4, w = FN_WIDE, TAPS = 4, DIL = 3, nt = 9;
  if (e >= w) return;
  const int s = e / D;
  const float fd = (float)D;
  float acc = 0.0f;
  for (int t = 0; t < TAPS; t++) {
    const int at = r + t * DIL;
    float xv;
    if (at < nt) {
      xv = bf(TAIL[(long)at * w + e]);
    } else {
      const int rr = at - nt;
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

// Every slot's kept-row copies in one launch (the stock pass: 2 or 3 copies a slot): VERIFY_STREAMS[s] <- the slot's
// rows of H, LAST_STREAMS[s] <- its last row, and VTAPS[s] <- its rows of the DFlash2 taps when VTAPS[s] != 0.
// Grid: (groups, S), WG = 256, 16 bytes a thread. Byte counts a row (wide_b, tap_b) are multiples of 16.
KERNEL(256) void fn_ms_save_streams(global const uint4 *H, global const uint4 *TAPS, int wide_b, int tap_b,
                                    global const uchar *MS) {
  const int s = get_group_id(1);
  const int rs = MS_I32(MS_OFF_ROW_START, s), m = MS_I32(MS_OFF_ROW_LEN, s);
  const long first = (long)get_group_id(0) * 256 + get_local_id(0), stride = (long)get_num_groups(0) * 256;
  const long w16 = wide_b / 16, t16 = tap_b / 16;
  global uint4 *vs = (global uint4 *)MS_PTR(MS_OFF_VERIFY_STREAMS, 0, s);
  global uint4 *ls = (global uint4 *)MS_PTR(MS_OFF_LAST_STREAMS, 0, s);
  global const uint4 *hs = H + (long)rs * w16;
  for (long i = first; i < (long)m * w16; i += stride) vs[i] = hs[i];
  for (long i = first; i < w16; i += stride) ls[i] = hs[(long)(m - 1) * w16 + i];
  const ulong vt = MS_PTR(MS_OFF_VTAPS, 0, s);
  if (vt != 0 && t16 > 0) {
    global uint4 *vd = (global uint4 *)vt;
    global const uint4 *ts = TAPS + (long)rs * t16;
    for (long i = first; i < (long)m * t16; i += stride) vd[i] = ts[i];
  }
}

#elif FN_MS_PART == 1

#include "fn_mixers_fast.cl"

KERNEL(256) void fn_ms_attn_prep_int8(
    global const ushort *P, global const uchar *MS, int AI, global const float *QW, global const float *KW,
    global const float *IW, global const float *INV, global ushort *Q, global char *KC, global float *KS,
    global char *VC, global float *VS, global ushort *IQ, global ushort *IKC, float eps, int PW, int NQ, int NKV) {
  local float red[16];
  local float red_v[16];
  // -- multi-slot prologue (the rest is the body of fn_attn_prep_int8_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  if ((int)get_group_id(0) >= ms_len) return;
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  P += (long)ms_rs * PW;
  Q += (long)ms_rs * NQ * 256;
  IQ += (long)ms_rs * 4 * 128;
  KC = (global char *)MS_PTR(MS_OFF_KC, AI, ms_s);
  KS = (global float *)MS_PTR(MS_OFF_KC_S, AI, ms_s);
  VC = (global char *)MS_PTR(MS_OFF_VC, AI, ms_s);
  VS = (global float *)MS_PTR(MS_OFF_VC_S, AI, ms_s);
  IKC = (global ushort *)MS_PTR(MS_OFF_IKC, AI, ms_s);
  // -- end of prologue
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

KERNEL(128) void fn_ms_qsa_pool_int8(
    global const ushort *IKC, global char *POOLED, global float *PS, global const uchar *MS, int AI,
    global const float *W, global const float *INV, float eps, int R) {
  local float red[8];
  local float xs[128];
  // -- multi-slot prologue (the rest is the body of fn_qsa_pool_int8_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  R = ms_len;
  (void)ms_rs;
  IKC = (global const ushort *)MS_PTR(MS_OFF_IKC, AI, ms_s);
  POOLED = (global char *)MS_PTR(MS_OFF_POOLED, AI, ms_s);
  PS = (global float *)MS_PTR(MS_OFF_POOLED_S, AI, ms_s);
  // -- end of prologue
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

KERNEL(256) void fn_ms_qsa_scores_int8(
    global const ushort *IQ, global const char *POOLED, global const float *PS, global const uchar *MS, int AI,
    global float *SC, int NB, int R) {
  local ushort qs[16][512];
  // -- multi-slot prologue (the rest is the body of fn_qsa_scores_int8_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  R = ms_len;
  IQ += (long)ms_rs * 512;
  SC += (long)ms_rs * NB;
  POOLED = (global const char *)MS_PTR(MS_OFF_POOLED, AI, ms_s);
  PS = (global const float *)MS_PTR(MS_OFF_POOLED_S, AI, ms_s);
  // -- end of prologue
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

KERNEL(128) void fn_ms_attn_sparse_gqa8_int8(
    global const ushort *Q, global const char *KC, global const float *KS, global const char *VC,
    global const float *VS, global const int *IDS, global const int *NKR, global const int *SPR, global float *PM,
    global float *PL, global float *PO, int NS, int NQ, int NKV, global const uchar *MS, int AI) {
  local uint4 ks[CHUNK][16];
  local uint4 vs[CHUNK][16];
  local float ksc[CHUNK];
  local float vsc[CHUNK];
  // -- multi-slot prologue (the rest is the body of fn_attn_sparse_gqa8_int8, unchanged)
  const int ms_s = MS_I32(MS_OFF_ROW_SLOT, get_group_id(2));
  KC = (global const char *)MS_PTR(MS_OFF_KC, AI, ms_s);
  KS = (global const float *)MS_PTR(MS_OFF_KC_S, AI, ms_s);
  VC = (global const char *)MS_PTR(MS_OFF_VC, AI, ms_s);
  VS = (global const float *)MS_PTR(MS_OFF_VC_S, AI, ms_s);
  // -- end of prologue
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

#else // FN_MS_PART 2: the QSA-select image

#define FN_GRAPH_CTRL
#include "fn_graph_kv.cl"

KERNEL(256) void fn_ms_qsa_fast_hist(
    global const float *restrict SC, global const uchar *MS, int AI, global int *restrict GH, int NB) {
  local int hist[QSA_NB];
  // -- multi-slot prologue (the rest is the body of fn_qsa_fast_hist_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  if ((int)get_group_id(1) >= ms_len) return;
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  SC += (long)ms_rs * NB;
  GH += (long)ms_rs * QSA_NB;
  // -- end of prologue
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

KERNEL(256) void fn_ms_qsa_fast_collect(
    global const float *restrict SC, global const uchar *MS, int AI, global const int *restrict GH,
    global uint *restrict CAND, global int *restrict CNT, global int *restrict WIN, int NB) {
  local int red[16];
  local int win_s, above_s, ccount;
  // -- multi-slot prologue (the rest is the body of fn_qsa_fast_collect_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  if ((int)get_group_id(1) >= ms_len) return;
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  SC += (long)ms_rs * NB;
  GH += (long)ms_rs * QSA_NB;
  CAND += (long)ms_rs * QSA_P * ((NB + QSA_P - 1) / QSA_P);
  CNT += (long)ms_rs * QSA_P * 2;
  WIN += (long)ms_rs * 2;
  // -- end of prologue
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

KERNEL(256) void fn_ms_qsa_fast_refine(
    global const uchar *MS, int AI, global int *restrict GH, global const uint *restrict CAND,
    global const int *restrict CNT, global const int *restrict WIN, global uint *restrict META,
    global int *restrict OFF, int NB) {
  local int hist[256];
  local int red[16];
  local int cpre[QSA_P + 1];
  local int gt1[QSA_P], gtc[QSA_P], eqc[QSA_P];
  local uint cut_s;
  local int need_s;
  // -- multi-slot prologue (the rest is the body of fn_qsa_fast_refine_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  if ((int)get_group_id(0) >= ms_len) return;
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  GH += (long)ms_rs * QSA_NB;
  CAND += (long)ms_rs * QSA_P * ((NB + QSA_P - 1) / QSA_P);
  CNT += (long)ms_rs * QSA_P * 2;
  WIN += (long)ms_rs * 2;
  META += (long)ms_rs * 4;
  OFF += (long)ms_rs * QSA_P * 2;
  // -- end of prologue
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

KERNEL(256) void fn_ms_qsa_fast_emit(
    global const float *restrict SC, global const uchar *MS, int AI, global const uint *restrict META,
    global const int *restrict OFF, global int *restrict IDS, global int *restrict NKR, global int *restrict SPR,
    int NB) {
  local int tile_tot[16 * 16];
  local int tile_off[16 * 16];
  local int seg_tot_s;
  // -- multi-slot prologue (the rest is the body of fn_qsa_fast_emit_dpos, unchanged)
  const int ms_s = get_group_id(2), ms_rs = MS_I32(MS_OFF_ROW_START, ms_s), ms_len = MS_I32(MS_OFF_ROW_LEN, ms_s);
  if ((int)get_group_id(1) >= ms_len) return;
  const int pos0 = MS_I32(MS_OFF_POS0, ms_s);
  SC += (long)ms_rs * NB;
  META += (long)ms_rs * 4;
  OFF += (long)ms_rs * QSA_P * 2;
  IDS += (long)ms_rs * QSA_IDW;
  NKR += ms_rs;
  SPR += ms_rs;
  // -- end of prologue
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

#endif
