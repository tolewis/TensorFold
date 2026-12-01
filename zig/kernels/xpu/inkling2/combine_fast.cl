// WP-2B: the expert combine of a one-row decode in slot order, without experts.cl's O(topk^2) sort of the routes by
// (expert, slot). The baseline combine fixes its accumulation order by ascending expert id, which costs a nested loop
// of topk^2 id reads a column (64 iterations at topk 8). This kernel walks slots 0 to topk - 1 once, skips a route whose
// id is not this rank's expert (id < 0 or id >= experts: tp_keep_local writes nlocal there) and whose weight is 0, and
// accumulates with FMA. The routes of a row are disjoint, so the sum is the same routes; the order is the slots'.
//
// Built at 256 GRF a thread like every other decode image (the mode of the decode step). `XPU_COMBINE_FAST=1` takes it;
// 0 keeps experts.cl's combine.

// WP-3B-1 (`XPU_COMBINE_FAST=1`): the convolution's arithmetic is fuse.cl's, which builds with FP_CONTRACT OFF and
// correctly rounded division. The two combine kernels above spell every fma out, so the pragma changes nothing there.
#pragma OPENCL FP_CONTRACT OFF

static inline float tf_ink2_cf_bf_to_f(ushort v) { return as_float((uint)v << 16); }
static inline ushort tf_ink2_cf_f_to_bf(float v) { return intel_convert_bfloat16_as_ushort(v); }

// The slot-order sum, BF16 out, with the optional f32 copy a split rank reads after the cross-rank add.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void tf_ink2_combine_fast(__global const ushort *down, __global const int *ids, __global const float *weights,
                                   __global ushort *Y, __global float *wide, uint n, uint topk, uint experts) {
  const uint col = get_global_id(0), token = get_group_id(1);
  if (col >= n) return;
  float sum = 0.0f;
  for (uint slot = 0; slot < topk; ++slot) {
    const int id = ids[token * topk + slot];
    if (id < 0 || (uint)id >= experts) continue;
    const float w = weights[token * topk + slot];
    if (w == 0.0f) continue;
    sum = fma(w, tf_ink2_cf_bf_to_f(down[(ulong)(token * topk + slot) * n + col]), sum);
  }
  Y[(ulong)token * n + col] = tf_ink2_cf_f_to_bf(sum);
  if (wide) wide[(ulong)token * n + col] = sum;
}

// fuse.cl's conv_y at row `r`: the window is history[r], history[r + 1], history[r + 2] and current[r - 3], each of
// which the shift register below holds (h0, h1, h2, y), and the sum is current[r] plus the four taps in that order,
// divided by SQRT5 and rounded once. The taps and the commit are conv_y's and commit3's, byte for byte.
#define CF_SQRT5 0x1.1e377ap+1f

// WP-3B-1: fuse.cl's tf_ink2_down_epilogue at 64 threads a work-group (36 work-groups for 2,304 channels), no SLM and
// no barrier. One thread owns one channel across the block's rows and keeps the convolution's window in registers, so
// no row is written to global memory and read back. The combine sum is tf_ink2_combine_fast's slot order and skips the
// routes a weight of zero marks (one GPU: every id is valid); the p write is fuse.cl's FUSE_EPI 1.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void tf_ink2_down_epilogue_fast(__global const ushort *down, __global const int *ids, __global const float *weights,
                                         __global ushort *history, __global ushort *taps, __global const ushort *conv_w,
                                         __global ushort *current, __global ushort *conv_out, __global const float *partial,
                                         __global ushort *p, uint n, uint topk, uint channels, uint rows, uint commit1) {
  const uint c = get_global_id(0);
  if (c >= n || c >= channels) return;
  ushort h0 = history[c], h1 = history[channels + c], h2 = history[2 * channels + c];
  const float w0 = tf_ink2_cf_bf_to_f(conv_w[c * 4]), w1 = tf_ink2_cf_bf_to_f(conv_w[c * 4 + 1]);
  const float w2 = tf_ink2_cf_bf_to_f(conv_w[c * 4 + 2]), w3 = tf_ink2_cf_bf_to_f(conv_w[c * 4 + 3]);
  ushort y = 0;
  for (uint r = 0; r < rows; ++r) {
    float sum = 0.0f;
    for (uint slot = 0; slot < topk; ++slot) {
      if (ids[(size_t)r * topk + slot] < 0) continue;
      const float wv = weights[(size_t)r * topk + slot];
      if (wv == 0.0f) continue;
      sum = fma(wv, tf_ink2_cf_bf_to_f(down[((size_t)r * topk + slot) * n + c]), sum);
    }
    y = tf_ink2_cf_f_to_bf(sum);
    current[(size_t)r * channels + c] = y;
    if ((commit1 & 2) == 0) {
      if (r == 0) {
        taps[c] = h0;
        taps[channels + c] = h1;
        taps[2 * channels + c] = h2;
      }
      taps[(size_t)(r + 3) * channels + c] = y;
    }
    float cs = tf_ink2_cf_bf_to_f(y);
    cs += w0 * tf_ink2_cf_bf_to_f(h0);
    cs += w1 * tf_ink2_cf_bf_to_f(h1);
    cs += w2 * tf_ink2_cf_bf_to_f(h2);
    cs += w3 * tf_ink2_cf_bf_to_f(y);
    const ushort cy = tf_ink2_cf_f_to_bf(cs / CF_SQRT5);
    conv_out[(size_t)r * channels + c] = cy;
    p[(size_t)r * channels + c] = tf_ink2_cf_f_to_bf(partial[(size_t)r * channels + c] + tf_ink2_cf_bf_to_f(cy));
    h0 = h1;
    h1 = h2;
    h2 = y;
  }
  if ((commit1 & 1) && rows == 1) {
    history[c] = h0;
    history[channels + c] = h1;
    history[2 * channels + c] = h2;
  }
}

// The same sum as f32, so a split rank rounds once after the cross-rank add (combineF32's shape).
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void tf_ink2_combine_f32_fast(__global const ushort *down, __global const int *ids, __global const float *weights,
                                       __global float *Y, uint n, uint topk, uint experts) {
  const uint col = get_global_id(0), token = get_group_id(1);
  if (col >= n) return;
  float sum = 0.0f;
  for (uint slot = 0; slot < topk; ++slot) {
    const int id = ids[token * topk + slot];
    if (id < 0 || (uint)id >= experts) continue;
    const float w = weights[token * topk + slot];
    if (w == 0.0f) continue;
    sum = fma(w, tf_ink2_cf_bf_to_f(down[(ulong)(token * topk + slot) * n + col]), sum);
  }
  Y[(ulong)token * n + col] = sum;
}
