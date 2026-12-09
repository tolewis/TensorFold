// Qwen3.8 Flash Next / Qwen4-35B sub-range Gated DeltaNet prefill kernels for Intel Xe2 (XPU_PREFILL_V2=1 with
// XPU_GDN_CHUNK=1 and XPU_FAST_PREFILL=2). Its own image (flashnext_gdnsub), built like flashnext.cl: `#pragma OPENCL
// FP_CONTRACT OFF`, no -cl-mad-enable, 128 GRF, so fn_gdn_front_r0 and fn_gdn_norm_q8 do every floating-point
// operation of fn_gdn_front and fn_gdn_norm (fn_mixers.cl) with the same bits. The kernels take NK and NV as
// arguments: one image serves both shapes and every TP shard. A separate image keeps flashnext.cl unchanged.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

// The helpers of flashnext.cl and fn_mixers.cl, unchanged.
static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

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

static inline float gdn_conv_act(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                 int r, int c, int C, int PW) {
  float acc = 0.0f;
  for (int tap = 0; tap < 4; tap++) {
    const int at = r + tap;
    const float x = at < 3 ? bf(cs[(long)at * C + c]) : bf(P[(long)(at - 3) * PW + c]);
    acc += bf(cw[(long)c * 4 + tap]) * x;
  }
  return rbf(acc * tf_sigmoid(acc));
}

// XPU_PREFILL_V2=1 sub-range GDN prefill (xpu_ops.zig gdnRank): fn_gdn_front for rows r0 .. r0 + gridx - 1 of a
// prompt chunk (the same code with r = r0 + group id: the conv taps of row r read CONV rows only for r < 3), and
// fn_gdn_norm for rows r0 .. with the gated output also quantized like fn_act_q8_g32 (fn_prefill_fast.cl), the input
// of the W4A8 out projection.
KERNEL(256) void fn_gdn_front_r0(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                 global const float *a_log, global const float *dt_bias,
                                 global float *qn, global float *kn, global float *v, global float *gb,
                                 int NK, int NV, int r0) {
  local float x[2][128];
  const int r = r0 + (int)get_group_id(0), u = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  if (u < NK) {
    const int hk = u;
    x[t / 128][t % 128] = gdn_conv_act(P, cs, cw, r, t < 128 ? hk * 128 + t : NK * 128 + hk * 128 + (t - 128), C, PW);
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
      global float *dst = (sg == 0) ? (qn + ((long)r * NK + hk) * 128) : (kn + ((long)r * NK + hk) * 128);
      for (int i = 0; i < 8; i++) dst[lane * 8 + i] = v8[i] * inv;
    }
  } else {
    const int hv = u - NK;
    if (t < 128) {
      v[((long)r * NV + hv) * 128 + t] = gdn_conv_act(P, cs, cw, r, 2 * NK * 128 + hv * 128 + t, C, PW);
    } else if (t == 128) {
      const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
      gb[((long)r * NV + hv) * 2 + 0] = exp(-exp(a_log[hv]) * softplus_f(a + dt_bias[hv]));
      gb[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
    }
  }
}

// The fn_act_q8_g32 group of one row: a0 at group column lane, a1 at 16 + lane (BF16 values); amax, xsum in
// ascending K, the group bytes in slot order (slot s = 8 j + 4 h + b holds K 8 j + 2 b + h), XS and the split XB.
#define FQ8_SLOT_K(s) ((((s) >> 3) << 3) + (((s) & 3) << 1) + (((s) >> 2) & 1))
#define FQ8_XB(row, gt, ms) (((long)(gt) * 4 * (ms) + (row)) * 16)
static inline void fq8_store_group(float a0, float a1, int row, int g, global uchar *XQ, global float *XS,
                                   global ushort *XB, int ms, int K) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(a0), fabs(a1)));
  float xsum = 0.0f;
  for (int k = 0; k < 16; k++) xsum += sub_group_broadcast(a0, k);
  for (int k = 0; k < 16; k++) xsum += sub_group_broadcast(a1, k);
  const float sx = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  const uint pk = (uint)(clamp(convert_int_rte(a0 * inv), -127, 127) & 0xFF) |
                  ((uint)(clamp(convert_int_rte(a1 * inv), -127, 127) & 0xFF) << 8);
  const int ka = FQ8_SLOT_K(2 * lane), kb = FQ8_SLOT_K(2 * lane + 1);
  const uint va = (intel_sub_group_shuffle(pk, (uint)(ka & 15)) >> (8 * (ka >> 4))) & 0xFFu;
  const uint vb = (intel_sub_group_shuffle(pk, (uint)(kb & 15)) >> (8 * (kb >> 4))) & 0xFFu;
  intel_sub_group_block_write_us((global ushort *)(XQ + (long)row * K + g * 32), (ushort)(va | (vb << 8)));
  const float x8 = 8.0f * xsum;
  const ushort hi = to_bf(xsum), h8 = to_bf(x8);
  const ushort w = lane == 0 ? hi : (lane == 1 ? to_bf(xsum - bf(hi)) : (lane == 2 ? h8 : to_bf(x8 - bf(h8))));
  if (lane < 4) XB[FQ8_XB(row, g >> 4, ms) + (long)lane * ms * 16 + (g & 15)] = w;
  if (lane == 4) XS[(long)g * ms + row] = sx;
}

// Grid: (rows, NV), WG = 128: row r0 + group id. OUT as fn_gdn_norm; XQ / XS / XB (ms rows, K = NV * 128).
KERNEL(128) void fn_gdn_norm_q8(global const float *ys_in, global const ushort *P, global const ushort *norm_w,
                                float eps, global ushort *out, int NK, int NV, int r0, global uchar *XQ,
                                global float *XS, global ushort *XB, int ms) {
  local float red[8];
  local ushort xo[128];
  const int r = r0 + (int)get_group_id(0), hv = get_group_id(1), t = get_local_id(0);
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const float y = ys_in[((long)r * NV + hv) * 128 + t];
  const float tot = wg_sum(y * y, red, 8);
  const float rinv = rsqrt(tot / 128.0f + eps);
  const float yn = rbf(rbf(y * rinv) * bf(norm_w[t]));
  const float z = bf(P[(long)r * PW + C + hv * 128 + t]);
  const float o = rbf(yn * tf_sigmoid(z));
  const ushort ob = to_bf(o);
  out[((long)r * NV + hv) * 128 + t] = ob;
  xo[t] = ob;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (sg < 4) fq8_store_group(bf(xo[32 * sg + lane]), bf(xo[32 * sg + 16 + lane]), r, hv * 4 + sg, XQ, XS, XB, ms, NV * 128);
}


// WP-K14b fast (XPU_PF_GDN4) twins. Same bits: acc = (((w0*x(r-3) + w1*x(r-2)) + w2*x(r-1)) + w3*x(r)) with
// FP_CONTRACT OFF, act = rbf(acc * sigmoid(acc)), ss lane-local sum of the 8 squares then one reduce_add,
// inv = rsqrt(ss + 1e-6) (Q heads once more * rsqrt(128)) - the exact per-column values of fn_gdn_front.
// fn_gdn_front_fast: grid ((R + 15) / 16, (2 * NK + NV + 7) / 8), WG = 128 (8 SGs); one SG = one 128-channel
// strip (strips 0..NK-1 -> qn, NK..2*NK-1 -> kn, rest -> v + gb), 16 rows per group, no SLM, no barriers.
// fn_gdn_norm_fast: grid ((R + 31) / 32, NV), WG = 128 (8 SGs); each SG covers 4 rows of one V head.

// Value of conv window row ai (gdn_conv_act: ai < 3 -> cs row ai, else P row ai - 3).
static inline float gdn_conv_row(global const ushort *P, global const ushort *cs, int ai, int c, int C, int PW) {
  return ai < 3 ? bf(cs[(long)ai * C + c]) : bf(P[(long)(ai - 3) * PW + c]);
}

// The same row as ushort8 (16 lanes x 8: lane l, slot j covers channel j*16 + l). Rows 0..2 come from cs, rows
// 3+ from P gamma-half rows with index ai - 3. One 128-ushort read per call.
static inline ushort8 gdn_conv_row8(global const ushort *P, global const ushort *cs, int ai, int c0, int C, int PW) {
  const long off = ai < 3 ? (long)ai * C : (long)(ai - 3) * PW;
  return intel_sub_group_block_read_us8((ai < 3 ? cs : P) + off + c0);
}

KERNEL(128) void fn_gdn_front_fast(
    global const ushort *P, global const ushort *cs, global const ushort *cw,
    global const float *a_log, global const float *dt_bias,
    global float *qn, global float *kn, global float *v, global float *gb,
    int R, int NK, int NV) {
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int NS = 2 * NK + NV;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int strip = (int)get_group_id(1) * 8 + sg;
  if (strip >= NS) return;
  const int c0 = strip * 128;
  const int r0 = (int)get_group_id(0) * 16;
  const int r_end = min(R, r0 + 16);
  float w[8][4], act[8];
  for (int j = 0; j < 8; j++) {
    const int c = c0 + lane * 8 + j;
    w[j][0] = bf(cw[(long)c * 4 + 0]);
    w[j][1] = bf(cw[(long)c * 4 + 1]);
    w[j][2] = bf(cw[(long)c * 4 + 2]);
    w[j][3] = bf(cw[(long)c * 4 + 3]);
  }
  // 4-tap window rolled through registers: x0..x2 hold rows r-3 .. r0-1 (preloaded once), only the fresh row
  // r is read per iteration (one block read), acc = (((w0*x(r-3) + w1*x(r-2)) + w2*x(r-1)) + w3*x(r)), the same
  // order and values as gdn_conv_act under FP_CONTRACT OFF.
  float x0[8], x1[8], x2[8], xn[8];
  for (int t = 0; t < 3; t++) {
    float *xv = t == 0 ? x0 : (t == 1 ? x1 : x2);
    const ushort8 rv = gdn_conv_row8(P, cs, r0 + t, c0, C, PW);
    for (int j = 0; j < 8; j++) xv[j] = bf(rv[j]);
  }
  if (strip < 2 * NK) {
    // Q (strip < NK, extra rsqrt(128)) or K head.
    const int hk = strip - (strip < NK ? 0 : NK);
    const float extra = strip < NK ? rsqrt(128.0f) : 1.0f;
    global float *dst = strip < NK ? qn : kn;
    for (int r = r0; r < r_end; r++) {
      const ushort8 v3 = gdn_conv_row8(P, cs, r + 3, c0, C, PW);
      float ss = 0.0f;
      for (int j = 0; j < 8; j++) {
        const float x3 = bf(v3[j]);
        const float acc = ((w[j][0] * x0[j] + w[j][1] * x1[j]) + w[j][2] * x2[j]) + w[j][3] * x3;
        const float a = acc * tf_sigmoid(acc);
        act[j] = rbf(a);
        ss += act[j] * act[j];
        xn[j] = x3;
      }
      const float inv = rsqrt(sub_group_reduce_add(ss) + 1e-6f) * extra;
      float *row = dst + ((long)r * NK + hk) * 128;
      for (int j = 0; j < 8; j++) row[lane * 8 + j] = act[j] * inv;
      for (int j = 0; j < 8; j++) { x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = xn[j]; }
    }
  } else {
    // V head + gb (written by lane 0).
    const int hv = strip - 2 * NK;
    const float alog = a_log[hv], dtb = dt_bias[hv];
    for (int r = r0; r < r_end; r++) {
      const ushort8 v3 = gdn_conv_row8(P, cs, r + 3, c0, C, PW);
      for (int j = 0; j < 8; j++) {
        const float x3 = bf(v3[j]);
        const float acc = ((w[j][0] * x0[j] + w[j][1] * x1[j]) + w[j][2] * x2[j]) + w[j][3] * x3;
        // v row is 128-channel: columns c0 = .strip*128, local j index lane*8 + j (block_read_us8 layout).
        v[((long)r * NV + hv) * 128 + lane * 8 + j] = rbf(acc * tf_sigmoid(acc));
        xn[j] = x3;
      }
      if (lane == 0) {
        const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
        const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
        gb[((long)r * NV + hv) * 2 + 0] = exp(-exp(alog) * softplus_f(a + dtb));
        gb[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
      }
      for (int j = 0; j < 8; j++) { x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = xn[j]; }
    }
  }
}

// fn_gdn_norm_fast: per-column form of fn_gdn_norm/fn_gdn_norm_q8's per-thread body
// (yb = y * rinv; yn = rbf(yb * bf(norm_w)); out = to_bf(rbf(yn * sigmoid(z)))), block reads/writes.
// Grid ((R + 31) / 32, NV): rows of work-group 32 c, each SG covers 4 rows (dr) of one V head.
KERNEL(128) void fn_gdn_norm_fast(
    global const float *ys_in, global const ushort *P, global const ushort *norm_w,
    float eps, global ushort *out, int R, int NK, int NV) {
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int hv = (int)get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r_base = (int)get_group_id(0) * 32 + sg * 4;
  float nw[8];
  for (int j = 0; j < 8; j++) nw[j] = bf(norm_w[j * 16 + lane]);
  for (int dr = 0; dr < 4; dr++) {
    const int r = r_base + dr;
    if (r >= R) break;
    const int rowoff = ((long)r * NV + hv) * 128;
    float ss = 0.0f, y8[8];
    for (int j = 0; j < 8; j++) {
      y8[j] = intel_sub_group_block_read8((const global uint *)(ys_in + rowoff))[j];  // col j*16 + lane
      ss += y8[j] * y8[j];
    }
    const float rinv = rsqrt(sub_group_reduce_add(ss) / 128.0f + eps);
    const global ushort *gate = P + (long)r * PW + C + hv * 128;
    ushort8 ob;
    for (int j = 0; j < 8; j++) {
      const float yy = y8[j] * rinv;
      const float yn = rbf(rbf(yy) * nw[j]);
      ob[j] = to_bf(rbf(yn * tf_sigmoid(bf(gate[j * 16 + lane]))));
    }
    intel_sub_group_block_write_us8(out + rowoff, ob);
  }
}
