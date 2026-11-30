// WP-2B: the expert combine of a one-row decode in slot order, without experts.cl's O(topk^2) sort of the routes by
// (expert, slot). The baseline combine fixes its accumulation order by ascending expert id, which costs a nested loop
// of topk^2 id reads a column (64 iterations at topk 8). This kernel walks slots 0 to topk - 1 once, skips a route whose
// id is not this rank's expert (id < 0 or id >= experts: tp_keep_local writes nlocal there) and whose weight is 0, and
// accumulates with FMA. The routes of a row are disjoint, so the sum is the same routes; the order is the slots'.
//
// Built at 256 GRF a thread like every other decode image (the mode of the decode step), with FMA contraction on and
// without -cl-fp32-correctly-rounded-divide-sqrt. `XPU_COMBINE_FAST=1` takes it; 0 keeps experts.cl's combine.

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
