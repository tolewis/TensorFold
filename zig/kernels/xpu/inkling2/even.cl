// tp2-even (XPU_TP_EXPERT_EVEN): the decode-path keep of a TP 2 rank that holds all 128 experts. For each row, the rank
// keeps 4 of the 8 picks: rank 0 (half 0) the 4 lowest ids, rank 1 (half 1) the 4 highest. The rule reads only the set
// of the 8 picked ids, so both ranks agree when their sets agree, and the kept sets are disjoint with the 8 as union.
// Kept ids are global (0 to 127). Slots 4 to 7 get the sentinel `nlocal` (128) and weight 0, and counts[row] is 4.
// The host mirror of the rule is place.zig `evenKeep`. The image loads only with the switch on, so the other images
// keep the sources of 8da6eaa81.

#pragma OPENCL FP_CONTRACT OFF

// Grid (rows). tf_ink2_router_pick_keep (fuse.cl) with the even keep in place of the half keep. The pick (keys, rank,
// masks, den) is that kernel's code, byte for byte, so the picks and the weights are its bits. The eight slots are in
// expert order: slot `at` of a pick is its place in ascending id order, so the 4 lowest are slots 0 to 3. A pick with
// at / 4 == keep_half stores its global id and weight at slot at - 4 keep_half.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1))) kernel void tf_ink2_router_pick_even(
    global const float *scores_in, global const float *bias, global uint *ids, global float *weights, uint rows,
    global int *counts, uint keep_half, uint nlocal) {
  const uint row = get_group_id(0), t = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
  if (row >= rows) return;
  local float4 keys4[32];
  local float scores[128];
  local uint masks[8];
  local float *keys = (local float *)keys4;
  const float sc = scores_in[(size_t)row * 128 + t];
  scores[t] = sc;
  const float key = sc + bias[t];
  const float ke = isnan(key) ? -INFINITY : key;
  keys[t] = ke;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint rank = 0;
  for (uint q = 0; q < 32; ++q) {
    const float4 k4 = keys4[q];
    const uint j = 4 * q;
    rank += (k4.x > ke || (k4.x == ke && j < t)) ? 1u : 0u;
    rank += (k4.y > ke || (k4.y == ke && j + 1 < t)) ? 1u : 0u;
    rank += (k4.z > ke || (k4.z == ke && j + 2 < t)) ? 1u : 0u;
    rank += (k4.w > ke || (k4.w == ke && j + 3 < t)) ? 1u : 0u;
  }
  const uint flag = rank < 8 ? 1u : 0u;
  const uint mask = sub_group_reduce_add(flag << lane); // the bits are disjoint, so the sum is the mask
  if (lane == 0) masks[sg] = mask;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t >= 4 && t < 8) {
    ids[(size_t)row * 8 + t] = nlocal;
    weights[(size_t)row * 8 + t] = 0.0f;
  }
  if (t == 0) counts[row] = 4;
  if (!flag) return;
  uint at = popcount(mask & ((1u << lane) - 1u));
  for (uint g = 0; g < sg; ++g) at += popcount(masks[g]);
  float den = 1e-20f;
  for (uint g = 0; g < 8; ++g) {
    uint m = masks[g];
    while (m != 0u) {
      den += scores[16 * g + ctz(m)];
      m &= m - 1u;
    }
  }
  if (at < 8 && at / 4u == keep_half) {
    ids[(size_t)row * 8 + (at - 4u * keep_half)] = t;
    weights[(size_t)row * 8 + (at - 4u * keep_half)] = sc / den * 8.0f;
  }
}

// One work-item a row (as tp_keep_local, tp.cl). The even keep on the ids and weights of a pick with no keep: the rank of
// each slot's id among the row's 8 (ties by slot, as evenKeep) selects it, in slot order, packed at the front. The ids may
// come in any slot order. Weight bits are copied.
__kernel void tp_keep_even(__global int *ids, __global float *weights, __global int *counts, int rows, int keep_half, int nlocal) {
  const int row = get_global_id(0);
  if (row >= rows) return;
  int in[8];
  float w[8];
  for (int j = 0; j < 8; ++j) {
    in[j] = ids[row * 8 + j];
    w[j] = weights[row * 8 + j];
  }
  int kept = 0;
  int loc[4];
  float kw[4];
  for (int j = 0; j < 8; ++j) {
    int below = 0;
    for (int i = 0; i < 8; ++i) below += (in[i] < in[j] || (in[i] == in[j] && i < j)) ? 1 : 0;
    if (below / 4 == keep_half && kept < 4) {
      loc[kept] = in[j];
      kw[kept] = w[j];
      kept++;
    }
  }
  for (int j = 0; j < 8; ++j) {
    if (j < kept) {
      ids[row * 8 + j] = loc[j];
      weights[row * 8 + j] = kw[j];
    } else {
      ids[row * 8 + j] = nlocal;
      weights[row * 8 + j] = 0.0f;
    }
  }
  counts[row] = kept;
}
