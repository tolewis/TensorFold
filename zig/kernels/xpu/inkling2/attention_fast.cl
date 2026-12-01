// Inkling 2 Mini's fused attention on Intel Xe2 (XPU_SLIDE_FUSE, XPU_ATTN_FAST). This image is built at 256 GRF with FMA
// contraction on (no `FP_CONTRACT OFF`, no correctly rounded divide or sqrt), so Q.K and P.V run as `mad` instructions.
// The formulas are attention.cl's: the bf16 roundings, the int8 scale rule and the online softmax are the same, and the
// result is the same to within the rounding of a reassociated fold. The launches are fewer:
//   tf_ink2_slide_fused8        one launch for conv_kv, prep8, rel_table, attn_decode8 and merge (sliding visits)
//   tf_ink2_conv_prep8_slide    the convolution folded into prep8 (sliding visits, two-launch mode)
//   tf_ink2_slide_attn8_24wg    one query head a work-group: the relative table, the key scan and the merge (two-launch mode)
//   tf_ink2_slide_decode8_rel   tf_ink2_attn_decode8 for a sliding visit with the bias taken from rel_prep and the projection
//                               in registers, no table (XPU_SLIDE_FUSE=3); its partials go to the stock tf_ink2_merge
//   tf_ink2_attn_decode8_fast   tf_ink2_attn_decode8 with FMA and V in smaller batches (the global visits)
// A one-row sliding visit owns its own K/V head, so the whole window fits in one work-group: the K/V codes it writes and
// the bias table it builds stay in SLM, and no grid barrier is needed.

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#define D 128       // head width
#define REL 16      // relative-bias taps a head
#define EXTENT 1024 // distances the bias table covers
#define GROUP 3     // query heads one K/V head serves
#define SGS 16      // sub-groups of a 256-thread work-group
#define BLOCK 16    // keys a sub-group scores at once, one a lane

#define LOG2E 1.4426950408889634f
#define SQRT5 0x1.1e377ap+1f

#define UNROLL __attribute__((opencl_unroll_hint))

typedef struct {
  int row0, n, p0, pad;
  long off; // elements into the K/V cache buffers
} InkSeg;

static inline float bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); } // round to nearest even
static inline float bf_round(float f) { return bf2f(f2bf(f)); }

static inline float clip_factor(float ss, float threshold) { return fmin(threshold / (sqrt(ss) + 1e-6f), 1.0f); }

static inline float sum8(float8 x) {
  return ((((((x.s0 * x.s0 + x.s1 * x.s1) + x.s2 * x.s2) + x.s3 * x.s3) + x.s4 * x.s4) + x.s5 * x.s5) + x.s6 * x.s6) + x.s7 * x.s7;
}

static inline float8 bf2f8(ushort8 h) { return as_float8(convert_uint8(h) << 16); }

static inline float max8abs(float8 x) {
  return fmax(fmax(fmax(fabs(x.s0), fabs(x.s1)), fmax(fabs(x.s2), fabs(x.s3))),
              fmax(fmax(fabs(x.s4), fabs(x.s5)), fmax(fabs(x.s6), fabs(x.s7))));
}

// One int8 code: the value over the scale, rounded to nearest even, clamped to [-127, 127]; zero when the scale is zero.
static inline char q8(float v, float scale) {
  const float t = scale > 0.0f ? rint(v / scale) : 0.0f;
  return (char)convert_int_sat(clamp(t, -127.0f, 127.0f));
}

// fuse.cl's static convolution at row 0: the current value, four taps of the history window, one bf16 round, then the
// history shift and the staged taps of `commit1` (bit 0 commits, bit 1 skips the taps). One channel a call, so the
// caller owns the channels of its head.
static inline ushort conv_y1(global ushort *history, global const ushort *current, global ushort *taps,
                             global const ushort *weight, uint c, uint channels, uint commit1) {
  float window[4];
  window[0] = bf2f(history[c]);
  window[1] = bf2f(history[channels + c]);
  window[2] = bf2f(history[2 * channels + c]);
  window[3] = bf2f(current[c]);
  if ((commit1 & 2) == 0) {
    taps[c] = history[c];
    taps[channels + c] = history[channels + c];
    taps[2 * channels + c] = history[2 * channels + c];
    taps[3 * channels + c] = current[c];
  }
  float sum = bf2f(current[c]);
  UNROLL
  for (uint tap = 0; tap < 4; ++tap) sum = fma(bf2f(weight[c * 4 + tap]), window[tap], sum);
  const ushort y = f2bf(sum / SQRT5);
  if ((commit1 & 1) && c < channels) {
    // the host commit for one row: the next history is history[1], history[2], current[0]. Read all three first.
    const ushort h1 = history[channels + c];
    const ushort h2 = history[2 * channels + c];
    const ushort cur = current[c];
    history[c] = h1;
    history[channels + c] = h2;
    history[2 * channels + c] = cur;
  }
  return y;
}

// One row's int8 K/V write of tf_ink2_prep8 for `vals` (the eight channels a lane owns of head `h`): the largest
// magnitude, one scale, one code a value, into the 16-position K tile or the V row, and the scale of the position.
__attribute__((always_inline)) static inline void kv_write8(global char *kc, global float *ksc, global char *vc, global float *vsc, uint h, uint at,
                             uint ring, float8 vals, bool key, uint lane) {
  const float amax = sub_group_reduce_max(max8abs(vals));
  const float qs = amax > 0.0f ? amax / 127.0f : 0.0f;
  const char8 c = (char8)(q8(vals.s0, qs), q8(vals.s1, qs), q8(vals.s2, qs), q8(vals.s3, qs),
                          q8(vals.s4, qs), q8(vals.s5, qs), q8(vals.s6, qs), q8(vals.s7, qs));
  if (key) {
    global char *kt = kc + (size_t)h * ring * D + (size_t)(at / 16) * 2048;
    vstore4((char4)(c.s0, c.s1, c.s2, c.s3), 0, kt + (size_t)lane * 128 + (size_t)(at % 16) * 4);
    vstore4((char4)(c.s4, c.s5, c.s6, c.s7), 0, kt + (size_t)lane * 128 + 64 + (size_t)(at % 16) * 4);
    if (lane == 0) ksc[(size_t)h * ring + at] = qs;
  } else {
    global char *vt = vc + (size_t)h * ring * D + (size_t)at * D;
    vstore8(c, 0, vt + lane * 8);
    if (lane == 0) vsc[(size_t)h * ring + at] = qs;
  }
}

// The K codes of one 16-position tile: four 32-dim slabs, one block read a slab. Lane `l` gets dims 32j + 4i .. +3 of
// its own key `l` of the tile, so the dot below pairs each dim with the query dim of the same index.
__attribute__((always_inline)) static inline void k_tile(global const char *kh, uint slot, uint kr[4][8]) {
  global const char *kt = kh + (size_t)(slot / 16) * 2048;
  UNROLL
  for (uint j = 0; j < 4; ++j) {
    const uint8 x = intel_sub_group_block_read_ui8((global const uint *)(kt + (size_t)j * 512));
    kr[j][0] = x.s0; kr[j][1] = x.s1; kr[j][2] = x.s2; kr[j][3] = x.s3;
    kr[j][4] = x.s4; kr[j][5] = x.s5; kr[j][6] = x.s6; kr[j][7] = x.s7;
  }
}

// Q.K of one tile with explicit FMA: `n` query heads, the query dims from SLM, the tile's codes in `kr`.
__attribute__((always_inline)) static inline void qk_tile(local const float *qs, uint n, const uint kr[4][8], float dot[GROUP]) {
  UNROLL
  for (uint g = 0; g < n; ++g) dot[g] = 0.0f;
  UNROLL
  for (uint j = 0; j < 4; ++j)
    UNROLL
    for (uint gi = 0; gi < 8; ++gi) {
      const char4 cd = as_char4(kr[j][gi]);
      const uint d0 = 32 * j + 4 * gi;
      UNROLL
      for (uint g = 0; g < n; ++g) {
        local const float *qg = qs + g * D;
        float a = dot[g];
        a = fma(qg[d0 + 0], (float)cd.s0, a);
        a = fma(qg[d0 + 1], (float)cd.s1, a);
        a = fma(qg[d0 + 2], (float)cd.s2, a);
        a = fma(qg[d0 + 3], (float)cd.s3, a);
        dot[g] = a;
      }
    }
}

// P.V of one tile with explicit FMA: `n` query heads, the tile's 16 weights one a lane, four V rows a batch so the live
// registers stay well inside 128 GRF. A key outside [lo, to) enters as an exact zero by a select, never a multiply.
__attribute__((always_inline)) static inline void pv_tile(global const char *vh, uint slot, uint kp0, uint lo, uint to, uint lane, global const float *vs,
                           uint n, float p[GROUP], float acc[GROUP][D / 16]) {
  const float vown = vs[slot + lane];
  UNROLL
  for (uint base_k = 0; base_k < BLOCK; base_k += 4) {
    uchar8 vr[4];
    UNROLL
    for (uint k = 0; k < 4; ++k) vr[k] = intel_sub_group_block_read_uc8((global const uchar *)(vh + (size_t)(slot + base_k + k) * D));
    UNROLL
    for (uint k = 0; k < 4; ++k) {
      const float vk = sub_group_broadcast(vown, base_k + k);
      // the block read returns unsigned bytes: the codes are signed, so they are converted as char, not as uchar
      const float8 v8 = convert_float8(as_char8(vr[k])) * vk;
      const uint kp = kp0 + base_k + k;
      const bool kl = kp >= lo && kp < to;
      const float8 v = kl ? v8 : (float8)(0.0f);
      UNROLL
      for (uint g = 0; g < n; ++g) {
        const float w = sub_group_broadcast(p[g], base_k + k);
        acc[g][0] = fma(w, v.s0, acc[g][0]); acc[g][1] = fma(w, v.s1, acc[g][1]);
        acc[g][2] = fma(w, v.s2, acc[g][2]); acc[g][3] = fma(w, v.s3, acc[g][3]);
        acc[g][4] = fma(w, v.s4, acc[g][4]); acc[g][5] = fma(w, v.s5, acc[g][5]);
        acc[g][6] = fma(w, v.s6, acc[g][6]); acc[g][7] = fma(w, v.s7, acc[g][7]);
      }
    }
  }
}

// One 16-key tile of the scan: Q.K with explicit FMA (`n` query heads), the online softmax with the bias read from SLM,
// then P.V with explicit FMA. `ksf` is the lane's own key scale times the head scale; `tab` is `tab_s[0]`.
__attribute__((always_inline)) static inline void scan_tile(global const char *kh, global const char *vh, global const float *ks, global const float *vs,
                             uint slot, uint kp0, uint pos, uint lo, uint to, uint lane, local const float *qs, uint n,
                             local const ushort *tab, float scale, float top[GROUP], float total[GROUP],
                             float acc[GROUP][D / 16]) {
  uint kr[4][8];
  k_tile(kh, slot, kr);
  const float ksf = ks[slot + lane] * scale;
  const bool live = kp0 + lane >= lo && kp0 + lane < to;
  const uint distance = pos - (kp0 + lane);
  float dot[GROUP];
  qk_tile(qs, n, kr, dot);
  float p[GROUP];
  UNROLL
  for (uint g = 0; g < n; ++g) {
    const float bias = distance < EXTENT ? bf2f(tab[g * EXTENT + distance]) : 0.0f;
    const float score = live ? (dot[g] * ksf + bias) * LOG2E : -INFINITY;
    const float next = fmax(top[g], sub_group_reduce_max(score));
    const float keep = exp2(top[g] - next);
    p[g] = live ? bf_round(exp2(score - next)) : 0.0f;
    total[g] = total[g] * keep + sub_group_reduce_add(p[g]);
    top[g] = next;
    UNROLL
    for (uint j = 0; j < D / 16; ++j) acc[g][j] *= keep;
  }
  pv_tile(vh, slot, kp0, lo, to, lane, vs, n, p, acc);
}
// FAST-CONTINUE

// The sink, the gate and the one bf16 store of tf_ink2_merge, over a folded (max, sum, weighted V) of one channel.
static inline ushort gate_out(float mm, float ll, float o, global const ushort *sink, global const ushort *gate,
                              uint rh, uint d) {
  const float sk = bf2f(sink[rh]) * LOG2E;
  const float mf = fmax(mm, sk), a0 = exp2(mm - mf);
  const float y = o * a0 / (ll * a0 + exp2(sk - mf));
  const float gv = bf2f(gate[(size_t)rh * D + d]);
  return f2bf(y * (1.0f / (1.0f + exp(-gv))));
}

// XPU_SLIDE_FUSE=1. One launch a K/V head for a one-row sliding visit: the static convolution of the head's 128 K and 128 V
// channels, their int8 codes and scales, the three query heads of the group and their relative taps, the bias table of
// those heads, the 1,024-key window scan over 16 sub-groups and the sink and gate merge. Grid (kv_heads).
// Sub-group 0 convolves and quantizes K, 1 V, and 2, 3, 4 prepare the query head `3 h + g` and its taps.
KERNEL(256) void tf_ink2_slide_fused8(global const ushort *hk, global const ushort *ck, global ushort *tk, global const ushort *wk,
                                      global const ushort *hv, global const ushort *cv, global ushort *tv, global const ushort *wv,
                                      global const ushort *q_raw, global const ushort *q_scale, global const ushort *rel_raw,
                                      global const ushort *rel_scale, global const ushort *proj, global const int *rpos,
                                      global char *kc, global float *ksc, global char *vc, global float *vsc,
                                      global const ushort *sink, global const ushort *gate, global ushort *out,
                                      uint heads, uint kv_heads, uint ring, uint window, float qk_clip, float rel_clip,
                                      float eps, float scale, uint commit1) {
  const uint h = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), tid = get_local_id(0);
  const uint pos = (uint)rpos[0], channels = kv_heads * D, at = pos % ring;
  local float qs_s[GROUP][D];
  local float rel_s[GROUP][REL];
  local ushort tab_s[GROUP][EXTENT];
  local float2 sm_ml[GROUP][SGS];
  local float sm_o[GROUP][SGS][D];
  if (sg == 0) {
    ushort yv[8];
    UNROLL
    for (uint i = 0; i < 8; ++i) yv[i] = conv_y1(hk, ck, tk, wk, h * D + lane * 8 + i, channels, commit1);
    const float8 x = bf2f8((ushort8)(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], yv[7]));
    const float f = clip_factor(sub_group_reduce_add(sum8(x)), qk_clip);
    ushort8 o;
    o.s0 = f2bf(x.s0 * f); o.s1 = f2bf(x.s1 * f); o.s2 = f2bf(x.s2 * f); o.s3 = f2bf(x.s3 * f);
    o.s4 = f2bf(x.s4 * f); o.s5 = f2bf(x.s5 * f); o.s6 = f2bf(x.s6 * f); o.s7 = f2bf(x.s7 * f);
    kv_write8(kc, ksc, vc, vsc, h, at, ring, bf2f8(o), true, lane);
  } else if (sg == 1) {
    ushort yv[8];
    UNROLL
    for (uint i = 0; i < 8; ++i) yv[i] = conv_y1(hv, cv, tv, wv, h * D + lane * 8 + i, channels, commit1);
    const float8 x = bf2f8((ushort8)(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], yv[7]));
    const float s = rsqrt(sub_group_reduce_add(sum8(x)) / (float)D + eps);
    ushort8 o;
    o.s0 = f2bf(x.s0 * s); o.s1 = f2bf(x.s1 * s); o.s2 = f2bf(x.s2 * s); o.s3 = f2bf(x.s3 * s);
    o.s4 = f2bf(x.s4 * s); o.s5 = f2bf(x.s5 * s); o.s6 = f2bf(x.s6 * s); o.s7 = f2bf(x.s7 * s);
    kv_write8(kc, ksc, vc, vsc, h, at, ring, bf2f8(o), false, lane);
  } else {
    const uint g = sg - 2, qh = GROUP * h + g;
    const float8 x = bf2f8(vload8(0, q_raw + (size_t)qh * D + lane * 8)) * bf2f8(vload8(0, q_scale + (size_t)qh * D + lane * 8));
    const float f = clip_factor(sub_group_reduce_add(sum8(x)), qk_clip);
    UNROLL
    for (uint i = 0; i < 8; ++i) qs_s[g][lane * 8 + i] = bf_round(x[i] * f);
    const float r = bf2f(rel_raw[(size_t)qh * REL + lane]) * bf2f(rel_scale[(size_t)qh * REL + lane]);
    const float rf = clip_factor(sub_group_reduce_add(r * r), rel_clip);
    rel_s[g][lane] = bf_round(r * rf);
  }
  // the codes, the scales and the query prep are in SLM or in the ring; the bias table and the scan read them
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  // the bias table: one sub-group 64 distances of each head, four a lane, so each tap of the projection is one contiguous
  // 8-byte load and the four accumulations run in registers
  for (uint g = 0; g < GROUP; ++g) {
    const uint d0 = sg * (EXTENT / SGS) + lane * 4;
    float4 acc = (float4)(0.0f);
    #pragma unroll 4
    for (uint j = 0; j < REL; ++j) {
      const ushort4 pv = vload4(0, proj + (size_t)j * EXTENT + d0);
      const float r = rel_s[g][j];
      acc.s0 = fma(r, bf2f(pv.s0), acc.s0);
      acc.s1 = fma(r, bf2f(pv.s1), acc.s1);
      acc.s2 = fma(r, bf2f(pv.s2), acc.s2);
      acc.s3 = fma(r, bf2f(pv.s3), acc.s3);
    }
    tab_s[g][d0 + 0] = f2bf(acc.s0);
    tab_s[g][d0 + 1] = f2bf(acc.s1);
    tab_s[g][d0 + 2] = f2bf(acc.s2);
    tab_s[g][d0 + 3] = f2bf(acc.s3);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint to = pos + 1, lo = window && to > window ? to - window : 0;
  global const char *kh = kc + (size_t)h * ring * D, *vh = vc + (size_t)h * ring * D;
  global const float *ks = ksc + (size_t)h * ring, *vs = vsc + (size_t)h * ring;
  float top[GROUP], total[GROUP], acc[GROUP][D / 16];
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    top[g] = -INFINITY;
    total[g] = 0.0f;
    UNROLL
    for (uint j = 0; j < D / 16; ++j) acc[g][j] = 0.0f;
  }
  // the tile's first ring slot: `lo & ~15` and the slot are multiples of 16 and `ring` is too, so a tile never crosses the
  // ring end; one sub-group a tile, 16 tiles a round
  const uint base = lo & ~15u;
  uint slot = base % ring;
  slot += 16u * sg;
  if (slot >= ring) slot -= ring;
  for (uint kp0 = base + 16u * sg; kp0 < to; kp0 += 16u * SGS) {
    scan_tile(kh, vh, ks, vs, slot, kp0, pos, lo, to, lane, &qs_s[0][0], GROUP, &tab_s[0][0], scale, top, total, acc);
    slot += 16u * SGS;
    if (slot >= ring) slot -= ring;
  }
  if (lane == 0) {
    UNROLL
    for (uint g = 0; g < GROUP; ++g) sm_ml[g][sg] = (float2)(top[g], total[g]);
  }
  UNROLL
  for (uint g = 0; g < GROUP; ++g)
    UNROLL
    for (uint j = 0; j < D / 16; ++j) sm_o[g][sg][j * 16 + lane] = acc[g][j];
  barrier(CLK_LOCAL_MEM_FENCE);
  // every thread folds one channel of one query head over the 16 sub-groups, then the sink and the gate
  for (uint i = tid; i < GROUP * D; i += 256) {
    const uint g = i / D, d = i % D, rh = GROUP * h + g;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    UNROLL
    for (uint s = 0; s < SGS; ++s) {
      const float2 ml = sm_ml[g][s];
      const float mn = fmax(mm, ml.x);
      const float x = mm == -INFINITY ? 0.0f : exp2(mm - mn);
      const float y = ml.x == -INFINITY ? 0.0f : exp2(ml.x - mn);
      ll = fma(ll, x, ml.y * y);
      o = fma(o, x, sm_o[g][s][d] * y);
      mm = mn;
    }
    out[(size_t)rh * D + d] = gate_out(mm, ll, o, sink, gate, rh, d);
  }
}
// XPU_SLIDE_FUSE=2, launch 1. fuse.cl's static convolution folded into tf_ink2_prep8, one sub-group a unit: units
// `0 .. heads-1` prepare a query head and its relative taps, then the K heads, then the V heads. Grid (heads + 2 kv_heads).
// No convolution launch and no conv output buffer: the codes come from the convolution's own bf16 value.
KERNEL(16) void tf_ink2_conv_prep8_slide(global const ushort *hk, global const ushort *ck, global ushort *tk, global const ushort *wk,
                                        global const ushort *hv, global const ushort *cv, global ushort *tv, global const ushort *wv,
                                        global const ushort *q_raw, global const ushort *rel_raw, global const ushort *q_scale,
                                        global const ushort *rel_scale, global const int *rpos, global ushort *q_out,
                                        global ushort *rel_out, global char *kc, global float *ksc, global char *vc, global float *vsc,
                                        uint heads, uint kv_heads, uint ring, float qk_clip, float rel_clip, float eps,
                                        uint commit1) {
  const uint unit = get_group_id(0), lane = get_sub_group_local_id(), pos = (uint)rpos[0];
  const uint channels = kv_heads * D, at = pos % ring;
  if (unit < heads) {
    const float8 x = bf2f8(vload8(0, q_raw + (size_t)unit * D + lane * 8)) * bf2f8(vload8(0, q_scale + (size_t)unit * D + lane * 8));
    const float f = clip_factor(sub_group_reduce_add(sum8(x)), qk_clip);
    ushort8 o;
    o.s0 = f2bf(x.s0 * f); o.s1 = f2bf(x.s1 * f); o.s2 = f2bf(x.s2 * f); o.s3 = f2bf(x.s3 * f);
    o.s4 = f2bf(x.s4 * f); o.s5 = f2bf(x.s5 * f); o.s6 = f2bf(x.s6 * f); o.s7 = f2bf(x.s7 * f);
    vstore8(o, 0, q_out + (size_t)unit * D + lane * 8);
    const float r = bf2f(rel_raw[(size_t)unit * REL + lane]) * bf2f(rel_scale[(size_t)unit * REL + lane]);
    const float rf = clip_factor(sub_group_reduce_add(r * r), rel_clip);
    rel_out[(size_t)unit * REL + lane] = f2bf(r * rf);
    return;
  }
  const bool key = unit < heads + kv_heads;
  const uint h = key ? unit - heads : unit - heads - kv_heads;
  ushort yv[8];
  UNROLL
  for (uint i = 0; i < 8; ++i)
    yv[i] = key ? conv_y1(hk, ck, tk, wk, h * D + lane * 8 + i, channels, commit1)
                : conv_y1(hv, cv, tv, wv, h * D + lane * 8 + i, channels, commit1);
  const float8 x = bf2f8((ushort8)(yv[0], yv[1], yv[2], yv[3], yv[4], yv[5], yv[6], yv[7]));
  const float ss = sub_group_reduce_add(sum8(x));
  const float s = key ? clip_factor(ss, qk_clip) : rsqrt(ss / (float)D + eps);
  ushort8 o;
  o.s0 = f2bf(x.s0 * s); o.s1 = f2bf(x.s1 * s); o.s2 = f2bf(x.s2 * s); o.s3 = f2bf(x.s3 * s);
  o.s4 = f2bf(x.s4 * s); o.s5 = f2bf(x.s5 * s); o.s6 = f2bf(x.s6 * s); o.s7 = f2bf(x.s7 * s);
  kv_write8(kc, ksc, vc, vsc, h, at, ring, bf2f8(o), key, lane);
}

// XPU_SLIDE_FUSE=2, launch 2. One query head a work-group (grid heads, 24 on one B70): the bias table of that head, the
// 1,024-key window scan over 16 sub-groups and the sink and gate merge, all in this work-group's SLM. One query head a
// work-group keeps the live registers at a third of the fused kernel's, and it puts three times the work-groups on the card.
KERNEL(256) void tf_ink2_slide_attn8_24wg(global const ushort *q, global const ushort *rel, global const ushort *proj,
                                         global const char *kc, global const float *ksc, global const char *vc,
                                         global const float *vsc, global const ushort *sink, global const ushort *gate,
                                         global ushort *out, global const int *rpos, uint heads, uint kv_heads, uint ring,
                                         uint window, float scale) {
  const uint qh = get_group_id(0), h = qh / GROUP, sg = get_sub_group_id(), lane = get_sub_group_local_id(), tid = get_local_id(0);
  const uint pos = (uint)rpos[0];
  local float qs_s[D];
  local float rel_s[REL];
  local ushort tab_s[EXTENT];
  local float2 sm_ml[SGS];
  local float sm_o[SGS][D];
  UNROLL
  for (uint j = 0; j < D / 16; ++j) qs_s[j * 16 + lane] = bf2f(q[(size_t)qh * D + j * 16 + lane]);
  rel_s[lane] = bf2f(rel[(size_t)qh * REL + lane]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // one sub-group 64 distances, four a lane: each tap of the projection is one contiguous 8-byte load
  {
    const uint d0 = sg * (EXTENT / SGS) + lane * 4;
    float4 acc = (float4)(0.0f);
    #pragma unroll 4
    for (uint j = 0; j < REL; ++j) {
      const ushort4 pv = vload4(0, proj + (size_t)j * EXTENT + d0);
      const float r = rel_s[j];
      acc.s0 = fma(r, bf2f(pv.s0), acc.s0);
      acc.s1 = fma(r, bf2f(pv.s1), acc.s1);
      acc.s2 = fma(r, bf2f(pv.s2), acc.s2);
      acc.s3 = fma(r, bf2f(pv.s3), acc.s3);
    }
    tab_s[d0 + 0] = f2bf(acc.s0);
    tab_s[d0 + 1] = f2bf(acc.s1);
    tab_s[d0 + 2] = f2bf(acc.s2);
    tab_s[d0 + 3] = f2bf(acc.s3);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint to = pos + 1, lo = window && to > window ? to - window : 0;
  global const char *kh = kc + (size_t)h * ring * D, *vh = vc + (size_t)h * ring * D;
  global const float *ks = ksc + (size_t)h * ring, *vs = vsc + (size_t)h * ring;
  float top[1], total[1], acc[1][D / 16];
  top[0] = -INFINITY;
  total[0] = 0.0f;
  UNROLL
  for (uint j = 0; j < D / 16; ++j) acc[0][j] = 0.0f;
  const uint base = lo & ~15u;
  uint slot = base % ring;
  slot += 16u * sg;
  if (slot >= ring) slot -= ring;
  for (uint kp0 = base + 16u * sg; kp0 < to; kp0 += 16u * SGS) {
    scan_tile(kh, vh, ks, vs, slot, kp0, pos, lo, to, lane, &qs_s[0], 1, &tab_s[0], scale, top, total, acc);
    slot += 16u * SGS;
    if (slot >= ring) slot -= ring;
  }
  if (lane == 0) sm_ml[sg] = (float2)(top[0], total[0]);
  UNROLL
  for (uint j = 0; j < D / 16; ++j) sm_o[sg][j * 16 + lane] = acc[0][j];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < D) {
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    UNROLL
    for (uint s = 0; s < SGS; ++s) {
      const float2 ml = sm_ml[s];
      const float mn = fmax(mm, ml.x);
      const float x = mm == -INFINITY ? 0.0f : exp2(mm - mn);
      const float y = ml.x == -INFINITY ? 0.0f : exp2(ml.x - mn);
      ll = fma(ll, x, ml.y * y);
      o = fma(o, x, sm_o[s][tid] * y);
      mm = mn;
    }
    out[(size_t)qh * D + tid] = gate_out(mm, ll, o, sink, gate, qh, tid);
  }
}
// XPU_ATTN_FAST=1. tf_ink2_attn_decode8 with explicit FMA in the Q.K and P.V loops and the V rows in batches of four, so
// the image compiles at 256 GRF with no spill. The grid, the chunk partials and the merge are decode8's.
KERNEL(16) void tf_ink2_attn_decode8_fast(global const ushort *q, global const char *kc, global const float *ksc,
                                          global const char *vc, global const float *vsc, global const ushort *tab,
                                          global const InkSeg *segs, global float *part_o, global float2 *part_ml,
                                          global const int *rpos, global const int *rseg, uint heads, uint kv_heads,
                                          uint ring, uint window, uint chunk, uint c0, uint chunks, float scale) {
  const uint unit = get_group_id(0), row = unit / kv_heads, kvh = unit % kv_heads, lane = get_sub_group_local_id();
  const uint pos = (uint)rpos[row];
  const uint lo = window && pos + 1 > window ? pos + 1 - window : 0;
  const uint first = window ? lo / chunk : c0;
  const uint c = first + get_group_id(1);
  if (c > pos / chunk || (window && c < lo / chunk)) return;
  const uint from = max(lo, c * chunk), to = min(pos + 1, (c + 1) * chunk);
  const InkSeg s = segs[rseg[row]];
  global const char *kh = kc + s.off + (size_t)kvh * ring * D;
  global const char *vh = vc + s.off + (size_t)kvh * ring * D;
  global const float *ks = ksc + (size_t)kvh * ring;
  global const float *vs = vsc + (size_t)kvh * ring;
  const size_t rh0 = (size_t)row * heads + kvh * GROUP;
  local float qs[GROUP][D];
  UNROLL
  for (uint g = 0; g < GROUP; ++g)
    UNROLL
    for (uint j = 0; j < D / 16; ++j) qs[g][j * 16 + lane] = bf2f(q[(rh0 + g) * D + j * 16 + lane]);
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  float top[GROUP], total[GROUP], acc[GROUP][D / 16];
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    top[g] = -INFINITY;
    total[g] = 0.0f;
    UNROLL
    for (uint j = 0; j < D / 16; ++j) acc[g][j] = 0.0f;
  }
  // the tile's first ring slot: one modulo a chunk, then add and wrap by a compare. `ring` and kp0 are multiples of 16,
  // so a tile never crosses the ring end
  uint t0 = (from & ~15u) % ring;
  for (uint kp0 = from & ~15u; kp0 < to; kp0 += 16) {
    const uint slot = t0;
    uint kr[4][8];
    k_tile(kh, slot, kr);
    const float ksf = ks[slot + lane] * scale;
    const bool live = kp0 + lane >= from && kp0 + lane < to;
    const uint distance = pos - (kp0 + lane);
    float dot[GROUP];
    qk_tile(&qs[0][0], GROUP, kr, dot);
    float p[GROUP];
    UNROLL
    for (uint g = 0; g < GROUP; ++g) {
      const float bias = distance < EXTENT ? bf2f(tab[(rh0 + g) * EXTENT + distance]) : 0.0f;
      const float score = live ? (dot[g] * ksf + bias) * LOG2E : -INFINITY;
      const float next = fmax(top[g], sub_group_reduce_max(score));
      const float keep = exp2(top[g] - next);
      p[g] = live ? bf_round(exp2(score - next)) : 0.0f;
      total[g] = total[g] * keep + sub_group_reduce_add(p[g]);
      top[g] = next;
      UNROLL
      for (uint j = 0; j < D / 16; ++j) acc[g][j] *= keep;
    }
    pv_tile(vh, slot, kp0, from, to, lane, vs, GROUP, p, acc);
    t0 += 16;
    if (t0 == ring) t0 = 0;
  }
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    const size_t slot = (rh0 + g) * chunks + get_group_id(1);
    if (lane == 0) part_ml[slot] = (float2)(top[g], total[g]);
    UNROLL
    for (uint j = 0; j < D / 16; ++j) part_o[slot * D + j * 16 + lane] = acc[g][j];
  }
}

// XPU_SLIDE_FUSE=3, launch 2. tf_ink2_attn_decode8_fast for a one-row sliding visit, without the bias table. One sub-group a
// (K/V head, key chunk) shares every K tile and V row across the three query heads of the group, as decode8 does, so the K/V
// codes are read once and not once a query head. The bias of a key is the table's value: the 16 taps of the head (`rel`, the
// bf16 conv_prep8_slide wrote, held in SLM) dotted with column `distance` of the projection (`proj[j * EXTENT + distance]`),
// accumulated in tap order and rounded once to bf16. A lane owns key `kp0 + lane`, so a tile's 16 lanes read 16 consecutive
// distances of each tap row, and the 32 KB projection stays in cache. No segment table: an int8 cache takes no segment offset.
// The partials are decode8's: slot (row * heads + head) * chunks + (chunk - first chunk), for tf_ink2_merge at the same chunk.
KERNEL(16) void tf_ink2_slide_decode8_rel(global const ushort *q, global const ushort *rel, global const ushort *proj,
                                          global const char *kc, global const float *ksc, global const char *vc,
                                          global const float *vsc, global float *part_o, global float2 *part_ml,
                                          global const int *rpos, uint heads, uint kv_heads, uint ring, uint window,
                                          uint chunk, uint chunks, float scale) {
  const uint kvh = get_group_id(0), lane = get_sub_group_local_id();
  const uint pos = (uint)rpos[0];
  const uint lo = window && pos + 1 > window ? pos + 1 - window : 0;
  const uint c = lo / chunk + get_group_id(1);
  if (c > pos / chunk) return;
  const uint from = max(lo, c * chunk), to = min(pos + 1, (c + 1) * chunk);
  global const char *kh = kc + (size_t)kvh * ring * D;
  global const char *vh = vc + (size_t)kvh * ring * D;
  global const float *ks = ksc + (size_t)kvh * ring;
  global const float *vs = vsc + (size_t)kvh * ring;
  const size_t rh0 = (size_t)kvh * GROUP;
  local float qs[GROUP][D];
  local float rqs[GROUP][REL];
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    UNROLL
    for (uint j = 0; j < D / 16; ++j) qs[g][j * 16 + lane] = bf2f(q[(rh0 + g) * D + j * 16 + lane]);
    rqs[g][lane] = bf2f(rel[(rh0 + g) * REL + lane]);
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  float top[GROUP], total[GROUP], acc[GROUP][D / 16];
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    top[g] = -INFINITY;
    total[g] = 0.0f;
    UNROLL
    for (uint j = 0; j < D / 16; ++j) acc[g][j] = 0.0f;
  }
  uint t0 = (from & ~15u) % ring;
  for (uint kp0 = from & ~15u; kp0 < to; kp0 += 16) {
    const uint slot = t0;
    uint kr[4][8];
    k_tile(kh, slot, kr);
    const float ksf = ks[slot + lane] * scale;
    const bool live = kp0 + lane >= from && kp0 + lane < to;
    const uint distance = pos - (kp0 + lane);
    float dot[GROUP];
    qk_tile(&qs[0][0], GROUP, kr, dot);
    float bias[GROUP];
    UNROLL
    for (uint g = 0; g < GROUP; ++g) bias[g] = 0.0f;
    if (live && distance < EXTENT) {
      #pragma unroll 4
      for (uint j = 0; j < REL; ++j) {
        const float pj = bf2f(proj[(size_t)j * EXTENT + distance]);
        UNROLL
        for (uint g = 0; g < GROUP; ++g) bias[g] = fma(rqs[g][j], pj, bias[g]);
      }
    }
    float p[GROUP];
    UNROLL
    for (uint g = 0; g < GROUP; ++g) {
      const float score = live ? (dot[g] * ksf + bf_round(bias[g])) * LOG2E : -INFINITY;
      const float next = fmax(top[g], sub_group_reduce_max(score));
      const float keep = exp2(top[g] - next);
      p[g] = live ? bf_round(exp2(score - next)) : 0.0f;
      total[g] = total[g] * keep + sub_group_reduce_add(p[g]);
      top[g] = next;
      UNROLL
      for (uint j = 0; j < D / 16; ++j) acc[g][j] *= keep;
    }
    pv_tile(vh, slot, kp0, from, to, lane, vs, GROUP, p, acc);
    t0 += 16;
    if (t0 == ring) t0 = 0;
  }
  UNROLL
  for (uint g = 0; g < GROUP; ++g) {
    const size_t slot = (rh0 + g) * chunks + get_group_id(1);
    if (lane == 0) part_ml[slot] = (float2)(top[g], total[g]);
    UNROLL
    for (uint j = 0; j < D / 16; ++j) part_o[slot * D + j * 16 + lane] = acc[g][j];
  }
}

// WP-3A (XPU_VERIFY_SHARED_KV=1): tf_ink2_attn_decode8 for a verify window of 2 to 8 rows in one work-group of four
// sub-groups, so every 16-key K/V tile is read from GDDR6 once for all the rows. The grid is (kv_heads, grid_y) with
// grid_y the chunks from the earliest row's first chunk to the latest row's last, and the partials are decode8's:
// slot (row * heads + kvh * GROUP + g) * chunks + (c - first[row]), where first is the row's lo / chunk (sliding) or c0.
// Sub-group sg owns rows sg + ri * 4 (ri < R_PER_SG), and the tile bounds are the window's (lo_min of the earliest row
// to the latest row's position) for every sub-group, so the one local barrier a tile is reached by all 64 threads the
// same number of times. A row only computes a tile that overlaps its own [from, to), and a key outside that range
// enters as an exact zero by a select, so a row's fold is decode8's bit for bit (same dim order, same bf_round(exp2)).
// The K and V codes and the scales sit in SLM, one buffer, one barrier before the reads and one after them.
#define SHARED_DECODE8(NAME, R_PER_SG)                                                                                  \
  KERNEL(64) void NAME(global const ushort *q, global const char *kc, global const float *ksc,                           \
                       global const char *vc, global const float *vsc, global const ushort *tab,                         \
                       global const InkSeg *segs, global float *part_o, global float2 *part_ml,                          \
                       global const int *rpos, global const int *rseg, uint heads, uint kv_heads, uint ring,             \
                       uint window, uint chunk, uint c0, uint chunks, uint rows, uint c_first_min, float scale) {        \
    const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();                                                \
    const uint kvh = get_group_id(0), c = c_first_min + get_group_id(1);                                                \
    const uint pos0 = (uint)rpos[0], pos_last = (uint)rpos[rows - 1];                                                   \
    const uint lo_min = (window && pos0 + 1 > window) ? pos0 + 1 - window : 0;                                          \
    const uint tile_from = max(lo_min, c * chunk) & ~15u;                                                               \
    const uint tile_to = min(pos_last + 1, (c + 1) * chunk);                                                            \
    if (tile_from >= tile_to) return;                                                                                   \
    const InkSeg seg = segs[rseg[0]];                                                                                   \
    global const char *kh = kc + seg.off + (size_t)kvh * ring * D;                                                      \
    global const char *vh = vc + seg.off + (size_t)kvh * ring * D;                                                      \
    global const float *ks = ksc + (size_t)kvh * ring;                                                                  \
    global const float *vs = vsc + (size_t)kvh * ring;                                                                  \
    local float qs_s[R_PER_SG * 4][GROUP][D];                                                                           \
    local uint k_slm[4][8][16];                                                                                         \
    local uint2 v_slm[16][16];                                                                                          \
    local float ks_slm[16], vs_slm[16];                                                                                 \
    uint row[R_PER_SG], pos[R_PER_SG], first[R_PER_SG], from[R_PER_SG], to[R_PER_SG];                                   \
    bool act[R_PER_SG], inch[R_PER_SG];                                                                                 \
    UNROLL                                                                                                              \
    for (uint ri = 0; ri < R_PER_SG; ++ri) {                                                                            \
      row[ri] = sg + ri * 4u;                                                                                           \
      act[ri] = row[ri] < rows;                                                                                         \
      inch[ri] = false;                                                                                                 \
      pos[ri] = 0; first[ri] = 0; from[ri] = 0; to[ri] = 0;                                                             \
      if (act[ri]) {                                                                                                    \
        pos[ri] = (uint)rpos[row[ri]];                                                                                  \
        const uint lo = (window && pos[ri] + 1 > window) ? pos[ri] + 1 - window : 0;                                     \
        first[ri] = window ? lo / chunk : c0;                                                                           \
        inch[ri] = c >= first[ri] && c <= pos[ri] / chunk;                                                              \
        from[ri] = max(lo, c * chunk);                                                                                  \
        to[ri] = min(pos[ri] + 1, (c + 1) * chunk);                                                                     \
        const size_t rh0 = (size_t)row[ri] * heads + kvh * GROUP;                                                       \
        UNROLL                                                                                                          \
        for (uint g = 0; g < GROUP; ++g)                                                                                \
          UNROLL                                                                                                        \
          for (uint j = 0; j < D / 16; ++j)                                                                             \
            qs_s[sg * R_PER_SG + ri][g][j * 16 + lane] = bf2f(q[(rh0 + g) * D + j * 16 + lane]);                        \
      }                                                                                                                 \
    }                                                                                                                   \
    float top[R_PER_SG][GROUP], total[R_PER_SG][GROUP], acc[R_PER_SG][GROUP][D / 16];                                   \
    UNROLL                                                                                                              \
    for (uint ri = 0; ri < R_PER_SG; ++ri)                                                                              \
      UNROLL                                                                                                            \
      for (uint g = 0; g < GROUP; ++g) {                                                                                \
        top[ri][g] = -INFINITY;                                                                                         \
        total[ri][g] = 0.0f;                                                                                            \
        UNROLL                                                                                                          \
        for (uint j = 0; j < D / 16; ++j) acc[ri][g][j] = 0.0f;                                                         \
      }                                                                                                                 \
    uint t0 = tile_from % ring;                                                                                         \
    for (uint kp0 = tile_from; kp0 < tile_to; kp0 += 16) {                                                              \
      const uint kp = kp0 + lane;                                                                                       \
      /* one sub-group a K slab and four V rows, all 64 threads in the same step */                                     \
      const uint8 kx = intel_sub_group_block_read_ui8((global const uint *)(kh + (size_t)(t0 / 16) * 2048 + (size_t)sg * 512)); \
      k_slm[sg][0][lane] = kx.s0; k_slm[sg][1][lane] = kx.s1; k_slm[sg][2][lane] = kx.s2; k_slm[sg][3][lane] = kx.s3;   \
      k_slm[sg][4][lane] = kx.s4; k_slm[sg][5][lane] = kx.s5; k_slm[sg][6][lane] = kx.s6; k_slm[sg][7][lane] = kx.s7;   \
      UNROLL                                                                                                            \
      for (uint k = 0; k < 4; ++k)                                                                                      \
        v_slm[sg * 4 + k][lane] = as_uint2(intel_sub_group_block_read_uc8((global const uchar *)(vh + (size_t)(t0 + sg * 4 + k) * D))); \
      if (sg == 0) { ks_slm[lane] = ks[t0 + lane]; vs_slm[lane] = vs[t0 + lane]; }                                      \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                                     \
      const float ksf = ks_slm[lane] * scale;                                                                           \
      const float vown = vs_slm[lane];                                                                                  \
      UNROLL                                                                                                            \
      for (uint ri = 0; ri < R_PER_SG; ++ri) {                                                                          \
        if (act[ri] && inch[ri] && kp0 + 16 > from[ri] && kp0 < to[ri]) {                                                \
          uint kr[4][8];                                                                                                \
          UNROLL                                                                                                        \
          for (uint j = 0; j < 4; ++j)                                                                                  \
            UNROLL                                                                                                      \
            for (uint gi = 0; gi < 8; ++gi) kr[j][gi] = k_slm[j][gi][lane];                                              \
          const bool live = kp >= from[ri] && kp < to[ri];                                                              \
          const uint distance = pos[ri] - kp;                                                                           \
          const size_t rh0 = (size_t)row[ri] * heads + kvh * GROUP;                                                     \
          float dot[GROUP];                                                                                             \
          UNROLL                                                                                                        \
          for (uint g = 0; g < GROUP; ++g) dot[g] = 0.0f;                                                               \
          UNROLL                                                                                                        \
          for (uint j = 0; j < 4; ++j)                                                                                  \
            UNROLL                                                                                                      \
            for (uint gi = 0; gi < 8; ++gi) {                                                                           \
              const char4 cd = as_char4(kr[j][gi]);                                                                     \
              const uint d0 = 32 * j + 4 * gi;                                                                          \
              UNROLL                                                                                                    \
              for (uint g = 0; g < GROUP; ++g) {                                                                        \
                local const float *qg = &qs_s[sg * R_PER_SG + ri][g][0];                                                \
                float a = dot[g];                                                                                       \
                a = fma(qg[d0 + 0], (float)cd.s0, a);                                                                   \
                a = fma(qg[d0 + 1], (float)cd.s1, a);                                                                   \
                a = fma(qg[d0 + 2], (float)cd.s2, a);                                                                   \
                a = fma(qg[d0 + 3], (float)cd.s3, a);                                                                   \
                dot[g] = a;                                                                                             \
              }                                                                                                         \
            }                                                                                                           \
          float p[GROUP];                                                                                               \
          UNROLL                                                                                                        \
          for (uint g = 0; g < GROUP; ++g) {                                                                            \
            const float bias = distance < EXTENT ? bf2f(tab[(rh0 + g) * EXTENT + distance]) : 0.0f;                     \
            const float score = live ? (dot[g] * ksf + bias) * LOG2E : -INFINITY;                                       \
            const float next = fmax(top[ri][g], sub_group_reduce_max(score));                                           \
            const float keep = exp2(top[ri][g] - next);                                                                 \
            p[g] = live ? bf_round(exp2(score - next)) : 0.0f;                                                          \
            total[ri][g] = total[ri][g] * keep + sub_group_reduce_add(p[g]);                                            \
            top[ri][g] = next;                                                                                          \
            UNROLL                                                                                                      \
            for (uint j = 0; j < D / 16; ++j) acc[ri][g][j] *= keep;                                                    \
          }                                                                                                             \
          UNROLL                                                                                                        \
          for (uint k = 0; k < 16; ++k) {                                                                               \
            const float vk = sub_group_broadcast(vown, k);                                                              \
            const float8 v8 = convert_float8(as_char8(v_slm[k][lane])) * vk;                                            \
            const uint kpk = kp0 + k;                                                                                   \
            const bool kl = kpk >= from[ri] && kpk < to[ri];                                                            \
            const float8 v = kl ? v8 : (float8)(0.0f);                                                                  \
            UNROLL                                                                                                      \
            for (uint g = 0; g < GROUP; ++g) {                                                                          \
              const float w = sub_group_broadcast(p[g], k);                                                             \
              acc[ri][g][0] = fma(w, v.s0, acc[ri][g][0]); acc[ri][g][1] = fma(w, v.s1, acc[ri][g][1]);                 \
              acc[ri][g][2] = fma(w, v.s2, acc[ri][g][2]); acc[ri][g][3] = fma(w, v.s3, acc[ri][g][3]);                 \
              acc[ri][g][4] = fma(w, v.s4, acc[ri][g][4]); acc[ri][g][5] = fma(w, v.s5, acc[ri][g][5]);                 \
              acc[ri][g][6] = fma(w, v.s6, acc[ri][g][6]); acc[ri][g][7] = fma(w, v.s7, acc[ri][g][7]);                 \
            }                                                                                                           \
          }                                                                                                             \
        }                                                                                                               \
      }                                                                                                                 \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                                     \
      t0 += 16;                                                                                                         \
      if (t0 == ring) t0 = 0;                                                                                           \
    }                                                                                                                   \
    UNROLL                                                                                                              \
    for (uint ri = 0; ri < R_PER_SG; ++ri) {                                                                            \
      if (act[ri] && inch[ri]) {                                                                                        \
        const size_t rh0 = (size_t)row[ri] * heads + kvh * GROUP;                                                       \
        UNROLL                                                                                                          \
        for (uint g = 0; g < GROUP; ++g) {                                                                              \
          const size_t slot = (rh0 + g) * chunks + (c - first[ri]);                                                     \
          if (lane == 0) part_ml[slot] = (float2)(top[ri][g], total[ri][g]);                                            \
          UNROLL                                                                                                        \
          for (uint j = 0; j < D / 16; ++j) part_o[slot * D + j * 16 + lane] = acc[ri][g][j];                           \
        }                                                                                                               \
      }                                                                                                                 \
    }                                                                                                                   \
  }

// 2 to 4 rows: one row a sub-group, 24 GRFs of V fold and 6 KB of query rows in SLM.
SHARED_DECODE8(tf_ink2_attn_decode8_shared4, 1)
// 5 to 8 rows: two rows a sub-group, 48 GRFs of V fold and 12 KB of query rows in SLM.
SHARED_DECODE8(tf_ink2_attn_decode8_shared8, 2)
