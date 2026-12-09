// Qwen3.8 Flash Next / Qwen4-35B fast control kernels for Intel Xe2 (XPU_FAST_CTRL=1).
// A separate image from flashnext.cl: compiled without `#pragma OPENCL FP_CONTRACT OFF`, with -cl-mad-enable.
// The stock kernels in flashnext.cl, fn_mixers.cl, fn_dpas.cl and fn_moe_head.cl stay the reference (ctrl=ref).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#define FN_D_CHUNKS 8
#define FN_GDN_RATIO 2
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#define FN_D_CHUNKS 10
#define FN_GDN_RATIO 3
#else
#error "Unsupported FN_SHAPE"
#endif

// One fused GDN work-group owns a key head and its FN_GDN_RATIO value heads: 16 subgroups of 8 V-rows per value head.
#define FN_GDN_WG (256 * FN_GDN_RATIO)

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// Deterministic work-group sum over N threads (N a multiple of 16, up to 1024), as flashnext.cl.
static inline float wg_sum(float v, local float *red, int nsg) {
  const float s = sub_group_reduce_add(v);
  const int sg = get_sub_group_id();
  if (get_sub_group_local_id() == 0) red[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < nsg; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

// 1. HC writeback + stream RMSNorm. Grid: (4, rows), WG = 256. Thread t owns d = it * 1024 + 4t .. +3 (it = 0, 1) and,
// for D = 2560, d = 2048 + 2t .. +1: ushort4 / float4 loads, all issued before the first store.
#define HC_TAIL (FN_D - 2048)
KERNEL(256) void fn_hc_writeback_norm_fast(global ushort *restrict H, global const float *restrict BR,
                                           global const ushort *restrict INJ, global const float *restrict SCALE,
                                           global ushort *restrict NORM, float eps, int has_br) {
  local float red[16];
  const int s = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  const int D = FN_D;
  global ushort *hrow = H + (long)r * (4 * D) + (long)s * D;
  global ushort *nrow = NORM + (long)r * (4 * D) + (long)s * D;
  global const float *brow = BR + (long)r * D;
  global const float *srow = SCALE + (long)s * D;
  float4 hv[2], br[2], sc[2];
  ushort4 h0 = vload4(lid, hrow), h1 = vload4(256 + lid, hrow);
  sc[0] = vload4(lid, srow);
  sc[1] = vload4(256 + lid, srow);
#if HC_TAIL > 0
  ushort2 h2 = vload2(lid, hrow + 2048);
  float2 sc2 = vload2(lid, srow + 2048), br2 = (float2)(0.0f), hv2;
#endif
  float inj_v = 0.0f;
  if (has_br) {
    inj_v = bf(INJ[(long)r * 4 + s]);
    br[0] = vload4(lid, brow);
    br[1] = vload4(256 + lid, brow);
#if HC_TAIL > 0
    br2 = vload2(lid, brow + 2048);
#endif
  }
  hv[0] = (float4)(bf(h0.s0), bf(h0.s1), bf(h0.s2), bf(h0.s3));
  hv[1] = (float4)(bf(h1.s0), bf(h1.s1), bf(h1.s2), bf(h1.s3));
#if HC_TAIL > 0
  hv2 = (float2)(bf(h2.s0), bf(h2.s1));
#endif
  if (has_br) {
    const float4 b0 = (float4)(rbf(br[0].s0), rbf(br[0].s1), rbf(br[0].s2), rbf(br[0].s3));
    const float4 b1 = (float4)(rbf(br[1].s0), rbf(br[1].s1), rbf(br[1].s2), rbf(br[1].s3));
    const float4 v0 = fma(b0, (float4)(inj_v), hv[0]), v1 = fma(b1, (float4)(inj_v), hv[1]);
    hv[0] = (float4)(rbf(v0.s0), rbf(v0.s1), rbf(v0.s2), rbf(v0.s3));
    hv[1] = (float4)(rbf(v1.s0), rbf(v1.s1), rbf(v1.s2), rbf(v1.s3));
    vstore4((ushort4)(to_bf(hv[0].s0), to_bf(hv[0].s1), to_bf(hv[0].s2), to_bf(hv[0].s3)), lid, hrow);
    vstore4((ushort4)(to_bf(hv[1].s0), to_bf(hv[1].s1), to_bf(hv[1].s2), to_bf(hv[1].s3)), 256 + lid, hrow);
#if HC_TAIL > 0
    const float2 v2 = fma((float2)(rbf(br2.s0), rbf(br2.s1)), (float2)(inj_v), hv2);
    hv2 = (float2)(rbf(v2.s0), rbf(v2.s1));
    vstore2((ushort2)(to_bf(hv2.s0), to_bf(hv2.s1)), lid, hrow + 2048);
#endif
  }
  float ss = 0.0f;
  ss = fma(hv[0].s0, hv[0].s0, ss);
  ss = fma(hv[0].s1, hv[0].s1, ss);
  ss = fma(hv[0].s2, hv[0].s2, ss);
  ss = fma(hv[0].s3, hv[0].s3, ss);
  ss = fma(hv[1].s0, hv[1].s0, ss);
  ss = fma(hv[1].s1, hv[1].s1, ss);
  ss = fma(hv[1].s2, hv[1].s2, ss);
  ss = fma(hv[1].s3, hv[1].s3, ss);
#if HC_TAIL > 0
  ss = fma(hv2.s0, hv2.s0, ss);
  ss = fma(hv2.s1, hv2.s1, ss);
#endif
  const float tot = wg_sum(ss, red, 16);
  const float rinv = rsqrt(tot / (float)D + eps);
  const float4 n0 = (hv[0] * rinv) * sc[0], n1 = (hv[1] * rinv) * sc[1];
  vstore4((ushort4)(to_bf(n0.s0), to_bf(n0.s1), to_bf(n0.s2), to_bf(n0.s3)), lid, nrow);
  vstore4((ushort4)(to_bf(n1.s0), to_bf(n1.s1), to_bf(n1.s2), to_bf(n1.s3)), 256 + lid, nrow);
#if HC_TAIL > 0
  const float2 n2 = (hv2 * rinv) * sc2;
  vstore2((ushort2)(to_bf(n2.s0), to_bf(n2.s1)), lid, nrow + 2048);
#endif
}

// 1b. XPU_PREFILL_V2=1: fn_hc_writeback_norm_fast for 4 rows a work-group. The SCALE row of the stream loads once
// into registers for the 4 rows; each row runs the exact per-row code of fn_hc_writeback_norm_fast (same thread
// mapping, same sums, same order), so H and NORM get the same bits. Grid: (4, ceil(rows / 4)), WG = 256.
// fn_hc_writeback_norm_pre4_q8 also writes NORM quantized like fn_act_q8_g32 (fn_prefill_fast.cl, K = 4 FN_D): XQ
// [ms][4 D] int8 in group slot order, XS [4 D / 32][ms] f32, XB [gt][4][ms][16] bf16.

// Element (row, 16 gt) of part 0 of XB (fn_prefill_fast.cl Q8_XB).
#define HQ8_XB(row, gt, ms) (((long)(gt) * 4 * (ms) + (row)) * 16)

static inline int hq8_round(float x, float inv) { return clamp(convert_int_rte(x * inv), -127, 127); }

// One group's XS and XB entries: sx = amax / 127 and the split xsum parts (fn_act_q8_g32). Lanes p < 4 of the
// group's lanes write part p; part p = 4 writes XS.
static inline void hq8_meta(int p, float amax, float xsum, int row, int g, global float *XS, global ushort *XB,
                            int ms) {
  const float x8 = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort v = p == 0 ? hi : (p == 1 ? to_bf(xsum - bf(hi)) : (p == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (p < 4) XB[HQ8_XB(row, g >> 4, ms) + (long)p * ms * 16 + (g & 15)] = v;
  if (p == 4) XS[(long)g * ms + row] = amax / 127.0f;
}

// A group held by 8 lanes (lane & 8 picks the half of the sub-group) with 4 BF16 values each: lane m = lane & 7
// holds K 4 m .. 4 m + 3 of group g. Lane m writes byte word m of the group (group slot order: word 2 j = K 8 j + 0,
// 2, 4, 6, word 2 j + 1 = K 8 j + 1, 3, 5, 7), amax over the 8 lanes, xsum in ascending K.
static inline void hq8_group4(float4 v, int row, int g, global uchar *XQ, global float *XS, global ushort *XB, int ms,
                              int K) {
  const int lane = get_sub_group_local_id(), base = lane & 8, m = lane & 7;
  float amax = fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 2));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 4));
  float xsum = 0.0f;
  for (int j = 0; j < 8; j++) {
    xsum += intel_sub_group_shuffle(v.s0, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s1, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s2, (uint)(base + j));
    xsum += intel_sub_group_shuffle(v.s3, (uint)(base + j));
  }
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint q0 = (uint)(hq8_round(v.s0, inv) & 0xFF), q1 = (uint)(hq8_round(v.s1, inv) & 0xFF);
  const uint q2 = (uint)(hq8_round(v.s2, inv) & 0xFF), q3 = (uint)(hq8_round(v.s3, inv) & 0xFF);
  const uint pe = q0 | (q2 << 8), po = q1 | (q3 << 8);
  const uint src = (uint)(base + (m & 6));
  const uint e0 = intel_sub_group_shuffle(pe, src), e1 = intel_sub_group_shuffle(pe, src + 1);
  const uint o0 = intel_sub_group_shuffle(po, src), o1 = intel_sub_group_shuffle(po, src + 1);
  const uint w = (m & 1) ? (o0 | (o1 << 16)) : (e0 | (e1 << 16));
  ((global uint *)(XQ + (long)row * K + g * 32))[m] = w;
  hq8_meta(m, amax, xsum, row, g, XS, XB, ms);
}

// A group held by the 16 lanes of a sub-group with 2 BF16 values each: lane l holds K 2 l, 2 l + 1. Lane m < 8 writes
// word m (word m = K 8 (m / 2) + (m & 1) + 2 b of lanes 4 (m / 2) + b, b = 0..3).
static inline void hq8_group2(float2 v, int row, int g, global uchar *XQ, global float *XS, global ushort *XB, int ms,
                              int K) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(v.s0), fabs(v.s1)));
  float xsum = 0.0f;
  for (int j = 0; j < 16; j++) {
    xsum += sub_group_broadcast(v.s0, j);
    xsum += sub_group_broadcast(v.s1, j);
  }
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint q0 = (uint)(hq8_round(v.s0, inv) & 0xFF), q1 = (uint)(hq8_round(v.s1, inv) & 0xFF);
  const uint src = (uint)(4 * ((lane & 7) >> 1));
  uint w = 0;
  for (int b = 0; b < 4; b++) {
    const uint e = intel_sub_group_shuffle(q0, src + b), o = intel_sub_group_shuffle(q1, src + b);
    w |= ((lane & 1) ? o : e) << (8 * b);
  }
  if (lane < 8) ((global uint *)(XQ + (long)row * K + g * 32))[lane] = w;
  hq8_meta(lane, amax, xsum, row, g, XS, XB, ms);
}

#define HC_PRE4_BODY(Q8)                                                                                     \
  local float red[16];                                                                                       \
  const int s = get_group_id(0), lid = get_local_id(0);                                                      \
  const int D = FN_D;                                                                                        \
  global const float *srow = SCALE + (long)s * D;                                                            \
  float4 sc[2];                                                                                              \
  sc[0] = vload4(lid, srow);                                                                                 \
  sc[1] = vload4(256 + lid, srow);                                                                           \
  HC_PRE4_TAIL_SC                                                                                            \
  for (int rr = 0; rr < 4; rr++) {                                                                           \
    const int r = (int)get_group_id(1) * 4 + rr;                                                             \
    if (r >= R) break;                                                                                       \
    global ushort *hrow = H + (long)r * (4 * D) + (long)s * D;                                               \
    global ushort *nrow = NORM + (long)r * (4 * D) + (long)s * D;                                            \
    global const float *brow = BR + (long)r * D;                                                             \
    float4 hv[2], br[2];                                                                                     \
    ushort4 h0 = vload4(lid, hrow), h1 = vload4(256 + lid, hrow);                                            \
    HC_PRE4_TAIL_LOAD                                                                                        \
    float inj_v = 0.0f;                                                                                      \
    if (has_br) {                                                                                            \
      inj_v = bf(INJ[(long)r * 4 + s]);                                                                      \
      br[0] = vload4(lid, brow);                                                                             \
      br[1] = vload4(256 + lid, brow);                                                                       \
      HC_PRE4_TAIL_BR                                                                                        \
    }                                                                                                        \
    hv[0] = (float4)(bf(h0.s0), bf(h0.s1), bf(h0.s2), bf(h0.s3));                                            \
    hv[1] = (float4)(bf(h1.s0), bf(h1.s1), bf(h1.s2), bf(h1.s3));                                            \
    HC_PRE4_TAIL_HV                                                                                          \
    if (has_br) {                                                                                            \
      const float4 b0 = (float4)(rbf(br[0].s0), rbf(br[0].s1), rbf(br[0].s2), rbf(br[0].s3));                \
      const float4 b1 = (float4)(rbf(br[1].s0), rbf(br[1].s1), rbf(br[1].s2), rbf(br[1].s3));                \
      const float4 v0 = fma(b0, (float4)(inj_v), hv[0]), v1 = fma(b1, (float4)(inj_v), hv[1]);               \
      hv[0] = (float4)(rbf(v0.s0), rbf(v0.s1), rbf(v0.s2), rbf(v0.s3));                                      \
      hv[1] = (float4)(rbf(v1.s0), rbf(v1.s1), rbf(v1.s2), rbf(v1.s3));                                      \
      vstore4((ushort4)(to_bf(hv[0].s0), to_bf(hv[0].s1), to_bf(hv[0].s2), to_bf(hv[0].s3)), lid, hrow);     \
      vstore4((ushort4)(to_bf(hv[1].s0), to_bf(hv[1].s1), to_bf(hv[1].s2), to_bf(hv[1].s3)), 256 + lid,      \
              hrow);                                                                                         \
      HC_PRE4_TAIL_WB                                                                                        \
    }                                                                                                        \
    float ss = 0.0f;                                                                                         \
    ss = fma(hv[0].s0, hv[0].s0, ss);                                                                        \
    ss = fma(hv[0].s1, hv[0].s1, ss);                                                                        \
    ss = fma(hv[0].s2, hv[0].s2, ss);                                                                        \
    ss = fma(hv[0].s3, hv[0].s3, ss);                                                                        \
    ss = fma(hv[1].s0, hv[1].s0, ss);                                                                        \
    ss = fma(hv[1].s1, hv[1].s1, ss);                                                                        \
    ss = fma(hv[1].s2, hv[1].s2, ss);                                                                        \
    ss = fma(hv[1].s3, hv[1].s3, ss);                                                                        \
    HC_PRE4_TAIL_SS                                                                                          \
    const float tot = wg_sum(ss, red, 16);                                                                   \
    const float rinv = rsqrt(tot / (float)D + eps);                                                          \
    const float4 n0 = (hv[0] * rinv) * sc[0], n1 = (hv[1] * rinv) * sc[1];                                   \
    const ushort4 o0 = (ushort4)(to_bf(n0.s0), to_bf(n0.s1), to_bf(n0.s2), to_bf(n0.s3));                    \
    const ushort4 o1 = (ushort4)(to_bf(n1.s0), to_bf(n1.s1), to_bf(n1.s2), to_bf(n1.s3));                    \
    vstore4(o0, lid, nrow);                                                                                  \
    vstore4(o1, 256 + lid, nrow);                                                                            \
    HC_PRE4_TAIL_OUT                                                                                         \
    if (Q8) {                                                                                                \
      const int g0 = (s * D) >> 5;                                                                           \
      hq8_group4((float4)(bf(o0.s0), bf(o0.s1), bf(o0.s2), bf(o0.s3)), r, g0 + (lid >> 3), XQ, XS, XB, ms,   \
                 4 * D);                                                                                     \
      hq8_group4((float4)(bf(o1.s0), bf(o1.s1), bf(o1.s2), bf(o1.s3)), r, g0 + 32 + (lid >> 3), XQ, XS, XB,  \
                 ms, 4 * D);                                                                                 \
      HC_PRE4_TAIL_Q8                                                                                        \
    }                                                                                                        \
  }

#if HC_TAIL > 0
#define HC_PRE4_TAIL_SC const float2 sc2 = vload2(lid, srow + 2048);
#define HC_PRE4_TAIL_LOAD                                                                                    \
  ushort2 h2 = vload2(lid, hrow + 2048);                                                                     \
  float2 br2 = (float2)(0.0f), hv2;
#define HC_PRE4_TAIL_BR br2 = vload2(lid, brow + 2048);
#define HC_PRE4_TAIL_HV hv2 = (float2)(bf(h2.s0), bf(h2.s1));
#define HC_PRE4_TAIL_WB                                                                                      \
  const float2 v2 = fma((float2)(rbf(br2.s0), rbf(br2.s1)), (float2)(inj_v), hv2);                           \
  hv2 = (float2)(rbf(v2.s0), rbf(v2.s1));                                                                    \
  vstore2((ushort2)(to_bf(hv2.s0), to_bf(hv2.s1)), lid, hrow + 2048);
#define HC_PRE4_TAIL_SS                                                                                      \
  ss = fma(hv2.s0, hv2.s0, ss);                                                                              \
  ss = fma(hv2.s1, hv2.s1, ss);
#define HC_PRE4_TAIL_OUT                                                                                     \
  const float2 n2 = (hv2 * rinv) * sc2;                                                                      \
  const ushort2 o2 = (ushort2)(to_bf(n2.s0), to_bf(n2.s1));                                                  \
  vstore2(o2, lid, nrow + 2048);
#define HC_PRE4_TAIL_Q8 hq8_group2((float2)(bf(o2.s0), bf(o2.s1)), r, g0 + 64 + (lid >> 4), XQ, XS, XB, ms, 4 * D);
#else
#define HC_PRE4_TAIL_SC
#define HC_PRE4_TAIL_LOAD
#define HC_PRE4_TAIL_BR
#define HC_PRE4_TAIL_HV
#define HC_PRE4_TAIL_WB
#define HC_PRE4_TAIL_SS
#define HC_PRE4_TAIL_OUT
#define HC_PRE4_TAIL_Q8
#endif

KERNEL(256) void fn_hc_writeback_norm_pre4(global ushort *restrict H, global const float *restrict BR,
                                           global const ushort *restrict INJ, global const float *restrict SCALE,
                                           global ushort *restrict NORM, float eps, int has_br, int R) {
  global uchar *XQ = 0;
  global float *XS = 0;
  global ushort *XB = 0;
  const int ms = 0;
  HC_PRE4_BODY(0)
}

KERNEL(256) void fn_hc_writeback_norm_pre4_q8(global ushort *restrict H, global const float *restrict BR,
                                              global const ushort *restrict INJ, global const float *restrict SCALE,
                                              global ushort *restrict NORM, float eps, int has_br, int R,
                                              global uchar *restrict XQ, global float *restrict XS,
                                              global ushort *restrict XB, int ms) {
  HC_PRE4_BODY(1)
}

// 2. Exact top-FN_TOPK of FN_EXPERTS experts (ties: lowest id) + the shared-expert sigmoid gate in one subgroup.
// Grid: (R), WG = 16. Bit-identical PICK/WTS to fn_route_topk, without its 2 * FN_TOPK work-group barriers.
KERNEL(16) void fn_route_topk_fast(global const float *restrict L, global int *restrict PICK,
                                   global float *restrict WTS) {
  const int r = get_group_id(0), lane = get_sub_group_local_id();
  global const float *row = L + (long)r * (FN_EXPERTS + 1);
  float v[FN_EXPERTS / 16];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) v[j] = row[j * 16 + lane];
  const float shared_logit = row[FN_EXPERTS];
  float top = 0.0f, total = 0.0f, mine = 0.0f;
  int my_pick = 0;
  for (int k = 0; k < FN_TOPK; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      const int idx = j * 16 + lane;
      if (v[j] > bv || (v[j] == bv && idx < bi)) {
        bv = v[j];
        bi = idx;
      }
    }
    const float win_v = sub_group_reduce_max(bv);
    const int win_i = sub_group_reduce_min(bv == win_v ? bi : 0x7fffffff);
    if (k == 0) top = win_v;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      if (j * 16 + lane == win_i) v[j] = -INFINITY;
    }
    const float ex = exp(win_v - top);
    total += ex;
    if (lane == k) {
      mine = ex;
      my_pick = win_i;
    }
  }
  if (lane < FN_TOPK) {
    PICK[(long)r * FN_SLOTS + lane] = my_pick;
    WTS[(long)r * FN_SLOTS + lane] = rbf(mine / total);
  }
  if (lane == 0) {
    PICK[(long)r * FN_SLOTS + FN_TOPK] = FN_EXPERTS;
    WTS[(long)r * FN_SLOTS + FN_TOPK] = rbf(tf_sigmoid(rbf(shared_logit)));
  }
}

// 3. Expert compaction for R = 1..16 (the per-pair fn_moe_up_1 / fn_moe_down_1 path). Grid: (1), WG = 256.
// R == 1: the stock slot-order layout from one subgroup, no barrier. R = 2..16: every expert holds at most 16 pairs
// (one 32-pair group), so a 16-bit row mask per expert gives each pair its index with popcounts and one scan.
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_moe_compact_fast(global const int *restrict PICK, global int *restrict ACTIVE,
                                     global int *restrict EXP_GRP, global int *restrict N_ACT,
                                     global int *restrict ROW_LIST, int R, int first_e, int local_e) {
  local uint emask[FN_EXPERTS];
  local int estart[FN_EXPERTS];
  local uint rmask[16];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (R == 1) {
    if (sg != 0) return;
    const int le = lane < FN_TOPK ? PICK[lane] - first_e : -1;
    const int ok = (lane < FN_TOPK && le >= 0 && le < local_e) ? 1 : 0;
    const int rc = sub_group_scan_exclusive_add(ok);
    const int n = sub_group_reduce_add(ok);
    if (ok) {
      ACTIVE[rc] = (lane << 10) | le;
      EXP_GRP[rc] = (le << 22) | (1 << 16) | rc;
      ROW_LIST[rc] = rc;
    }
    if (lane == 0) {
      ROW_LIST[n] = -1;
      N_ACT[0] = n;
      N_ACT[1] = n;
    }
    return;
  }
  for (int e = tid; e < FN_EXPERTS; e += 256) emask[e] = 0u;
  if (tid < 16) rmask[tid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int picks = R * FN_TOPK;
  const int pr = tid / FN_TOPK, ps = tid - pr * FN_TOPK;
  int ple = -1;
  if (tid < picks) {
    ple = PICK[(long)pr * FN_SLOTS + ps] - first_e;
    if (ple >= 0 && ple < local_e) {
      atomic_or(&emask[ple], 1u << pr);
      atomic_or(&rmask[pr], 1u << ps);
    } else {
      ple = -1;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Experts [tid * FN_E_PER, tid * FN_E_PER + FN_E_PER) in ascending order: pair and group offsets by one scan.
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    c[i] = e < local_e ? popcount(emask[e]) : 0;
    cs += c[i];
    gs += c[i] > 0 ? 1 : 0;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < 16; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    if (c[i] > 0) {
      EXP_GRP[g0] = (e << 22) | (c[i] << 16) | p0;
      estart[e] = p0;
      p0 += c[i];
      g0 += 1;
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ple >= 0) {
    const int pair = estart[ple] + popcount(emask[ple] & ((1u << pr) - 1u));
    ACTIVE[pair] = (pr << 14) | (ps << 10) | ple;
    ROW_LIST[(long)pr * FN_SLOTS + popcount(rmask[pr] & ((1u << ps) - 1u))] = pair;
  }
  if (tid < R) ROW_LIST[(long)tid * FN_SLOTS + popcount(rmask[tid])] = -1;
}

// 4. MoE combine in exact ascending slot order, 4 columns a thread. Grid: (FN_D / 256, R), WG = 64.
// The same fma chain per column as fn_moe_combine; the row's slot list loads once and every expert row loads at once.
KERNEL(64) void fn_moe_combine_fast(global const float *restrict MOE_DOWN, global const float *restrict SH_OUT,
                                    global const int *restrict ACTIVE, global const int *restrict ROW_LIST,
                                    global const float *restrict WTS, global float *restrict OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float4 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    md[c] = vload4(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  }
  float4 total = (float4)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    if (live[c]) total = fma(md[c], (float4)(w[c]), total);
  }
  if (has_sh) {
    const float4 sh = vload4(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float4)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore4(total, 0, OUT + (long)r * FN_D + col);
}

// 5. One-row Gated DeltaNet step: conv + SiLU + q/k L2 norms + decay/beta + state recurrence + RMSNorm * sigmoid(z)
// (+ the conv window shift when `inplace`) in ONE launch, replacing fn_gdn_front + fn_gdn_rows + fn_gdn_norm +
// fn_shift_window. Grid: (NK), WG = 256 * FN_GDN_RATIO. A work-group owns key head `kh` and value heads
// kh * RATIO .. kh * RATIO + RATIO - 1, so its conv channels are its own and the window shift has no race.
KERNEL(FN_GDN_WG) void fn_gdn_step_fused_1(global const ushort *restrict P, global ushort *restrict CONV,
                                            global const ushort *restrict CW, global const float *restrict A_LOG,
                                            global const float *restrict DT_BIAS, global const ushort *restrict NORM_W,
                                            global const float *STATE_IN, global float *STATE_OUT,
                                            global ushort *restrict OUT, float eps, int inplace, int NK, int NV) {
  local float xs[256 + 128 * FN_GDN_RATIO]; // q[128], k[128] (normalized in place), v[RATIO][128]
  local float ys[128 * FN_GDN_RATIO];
  local float gbs[FN_GDN_RATIO][2];
  local float red[8 * FN_GDN_RATIO];
  const int kh = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;

  // State rows for this subgroup: value head j, V-rows v0 .. v0 + 7, K-cols i * 16 + lane. Issued first.
  const int j = sg / 16, v0 = (sg % 16) * 8;
  const int hv = kh * FN_GDN_RATIO + j;
  const long sbase = (long)hv * (128 * 128);
  float s[8][8];
  __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++)
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++)
      s[jj][i] = STATE_IN[sbase + (long)(v0 + jj) * 128 + i * 16 + lane];

  // Phase A: 4-tap depthwise conv + SiLU over this key head's q, k and its value heads' v channels.
  if (t < 256 + 128 * FN_GDN_RATIO) {
    const int c = t < 128 ? kh * 128 + t
                          : (t < 256 ? NK * 128 + kh * 128 + (t - 128) : 2 * NK * 128 + kh * FN_GDN_RATIO * 128 + (t - 256));
    const ushort c0 = CONV[c], c1 = CONV[C + c], c2 = CONV[2 * C + c], c3 = P[c];
    const ushort4 w = vload4(c, CW);
    // bf16 x bf16 products are exact in fp32, so each fma equals stock's `acc += w * x`; +0 seeds it as stock does.
    float acc = fma(bf(w.s0), bf(c0), 0.0f);
    acc = fma(bf(w.s1), bf(c1), acc);
    acc = fma(bf(w.s2), bf(c2), acc);
    acc = fma(bf(w.s3), bf(c3), acc);
    xs[t] = rbf(acc * tf_sigmoid(acc));
    if (inplace) {
      CONV[c] = c1;
      CONV[C + c] = c2;
      CONV[2 * C + c] = c3;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Subgroup 0 normalizes q (scaled by 1/sqrt(128)), subgroup 1 normalizes k, subgroup 2 computes decay and beta.
  if (sg < 2) {
    float v8[8], ss = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
      v8[i] = xs[sg * 128 + lane * 8 + i];
      ss = fma(v8[i], v8[i], ss);
    }
    ss = sub_group_reduce_add(ss);
    float inv = rsqrt(ss + 1e-6f);
    if (sg == 0) inv *= rsqrt(128.0f);
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) xs[sg * 128 + lane * 8 + i] = v8[i] * inv;
  } else if (sg == 2 && lane < FN_GDN_RATIO) {
    const int h = kh * FN_GDN_RATIO + lane;
    const float b = bf(P[C + NV * 128 + h]);
    const float a = bf(P[C + NV * 128 + NV + h]);
    gbs[lane][0] = exp(-exp(A_LOG[h]) * softplus_f(a + DT_BIAS[h]));
    gbs[lane][1] = rbf(tf_sigmoid(b));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Phase B: decay, delta-rule update and readout for 8 V-rows (as fn_gdn_rows with one row).
  {
    float q8[8], k8[8];
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
      q8[i] = xs[i * 16 + lane];
      k8[i] = xs[128 + i * 16 + lane];
    }
    const float g = gbs[j][0], beta = gbs[j][1];
    __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++) {
      float kv = 0.0f;
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
        s[jj][i] *= g;
        kv = fma(s[jj][i], k8[i], kv);
      }
      kv = sub_group_reduce_add(kv);
      const float delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
      float o = 0.0f;
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
        s[jj][i] = fma(k8[i], delta, s[jj][i]);
        o = fma(s[jj][i], q8[i], o);
      }
      o = rbf(sub_group_reduce_add(o));
      if (lane == 0) ys[j * 128 + v0 + jj] = o;
    }
    __attribute__((opencl_unroll_hint)) for (int jj = 0; jj < 8; jj++)
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++)
        STATE_OUT[sbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Phase C: per value head RMSNorm (8 subgroups of 16, summed in subgroup order as fn_gdn_norm) * sigmoid(z).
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
    const float z = bf(P[C + h * 128 + d]);
    OUT[(long)h * 128 + d] = to_bf(rbf(yn * tf_sigmoid(z)));
  }
}

// 6. QSA top-512 block select in 4 launches over QSA_P = 16 chunks a row, bit-identical to fn_qsa_select.
//   fn_qsa_fast_hist    (QSA_P, R): 2048-bin coarse histogram of each chunk, added into GH[r] with global atomics.
//   fn_qsa_fast_collect (QSA_P, R): every WG finds the bin `win` holding the 512th largest key; each chunk counts its
//                                   keys above `win` and stores its `win` keys in its own candidate region.
//   fn_qsa_fast_refine  (R):        exact radix select of the cut key among the candidates, per-chunk output offsets;
//                                   clears GH[r] for the next launch.
//   fn_qsa_fast_emit    (QSA_P, R): ordered (ascending block) stream compaction of each chunk into IDS.
// Scratch per row: GH [2048] i32 (zero between launches), CAND [QSA_P * CS] u32 with CS = ceil(NB / QSA_P),
// CNT [QSA_P][2] i32, WIN [2] i32, META [4] u32, OFF [QSA_P][2] i32.
#define QSA_P 16
#define QSA_NB 2048
#define QSA_TOP 512
#define QSA_IDW 2052
#define QSA_SEG 4096

static inline uint qsa_order_key(float v) {
  const uint bits = as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Order-preserving coarse bin: the 8 exponent bits and 3 mantissa bits of a non-negative score; every negative
// score shares bin 0 (keys below 0x80000000), so key order implies bin order for any float.
static inline uint qsa_bin(uint key) { return (key & 0x80000000u) ? ((key >> 20) & 0x7FFu) : 0u; }

// Histogram increment with one SLM atomic per subgroup when the active lanes share a bin. Every lane must call.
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

KERNEL(256) void fn_qsa_fast_hist(global const float *restrict SC, int pos0, global int *restrict GH, int NB) {
  local int hist[QSA_NB];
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

KERNEL(256) void fn_qsa_fast_collect(global const float *restrict SC, int pos0, global const int *restrict GH,
                                     global uint *restrict CAND, global int *restrict CNT, global int *restrict WIN,
                                     int NB) {
  local int red[16];
  local int win_s, above_s, ccount;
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

KERNEL(256) void fn_qsa_fast_refine(int pos0, global int *restrict GH, global const uint *restrict CAND,
                                    global const int *restrict CNT, global const int *restrict WIN,
                                    global uint *restrict META, global int *restrict OFF, int NB) {
  local int hist[256];
  local int red[16];
  local int cpre[QSA_P + 1];
  local int gt1[QSA_P], gtc[QSA_P], eqc[QSA_P];
  local uint cut_s;
  local int need_s;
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

KERNEL(256) void fn_qsa_fast_emit(global const float *restrict SC, int pos0, global const uint *restrict META,
                                  global const int *restrict OFF, global int *restrict IDS, global int *restrict NKR,
                                  global int *restrict SPR, int NB) {
  local int tile_tot[16 * 16];
  local int tile_off[16 * 16];
  local int seg_tot_s;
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
