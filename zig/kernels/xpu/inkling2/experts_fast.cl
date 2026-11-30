// Inkling 2 Mini's NVFP4 decode experts, factored: one DPAS a 16-weight block and one FMA for its E4M3 scale, then the
// per-expert factor phi once a row (XPU_NVFP4_FAST=1 LUT, 2 shuffle). The one-row decode path only, as experts.cl's
// nv_decode_one: a work-group is 3 sub-groups over a slice of k, a lane is a row, every route has its own expert.
//
// The arithmetic the checkpoint wants is sum over blocks of (e2m1 * e4m3(scale)) * phi * x, with the DPAS sum in FP32.
// Factoring it as e4m3(scale) * DPAS(x, e2m1) * phi keeps every product in FP32 and rounds once a row instead of once a
// weight: it is more accurate than bf16((e2m1 * scale) * phi) a weight, and it removes the per-weight BF16 convert.
//
// E2M1 magnitudes as BF16 (exact: 0, 0.5, 1, 1.5, 2, 3, 4, 6), nibbles 8 to 15 the same with the sign bit.
// A byte holds the even column 2p in its low nibble and the odd column 2p + 1 in its high nibble.
// This image builds without -cl-fp32-correctly-rounded-divide-sqrt and without FP_CONTRACT OFF: fma is asked for.

#define INK2_FAST_KS 3

__constant ushort E2M1_BF16[16] = {
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u
};

static inline float tf_ink2_fast_bf_to_f(ushort v) { return as_float((uint)v << 16); }
static inline ushort tf_ink2_fast_f_to_bf(float v) { return intel_convert_bfloat16_as_ushort(v); }

// E4M3 (finite only: 0x7f and 0xff are NaN) as the exact FP32 value: the code's 7 bits under an FP32 exponent.
static inline float tf_ink2_fast_e4m3(uint c) {
  float v = as_float((c & 0x7fu) << 20) * 0x1p120f;
  v = ((c & 0x7fu) == 0x7fu) ? NAN : v;
  return as_float(as_uint(v) | ((c & 0x80u) << 24));
}

// bf16(amax[e]) / bf16(den[0]): the two globals the checkpoint stores, divided in FP32.
static inline float tf_ink2_fast_phi(__global const float *amax, __global const float *den, uint expert) {
  const float a = tf_ink2_fast_bf_to_f(tf_ink2_fast_f_to_bf(amax[expert]));
  const float d = tf_ink2_fast_bf_to_f(tf_ink2_fast_f_to_bf(den[0]));
  return a / d;
}

static inline float tf_ink2_fast_cap(float x, float cap) { return cap * tanh(x / cap); }

// Both GEMM results round to BF16 before the soft-capped SwiGLU; the sigmoid reads the rounded gate.
static inline ushort tf_ink2_fast_act(float gate_dot, float up_dot) {
  const float gate = tf_ink2_fast_bf_to_f(tf_ink2_fast_f_to_bf(gate_dot));
  const float up = tf_ink2_fast_bf_to_f(tf_ink2_fast_f_to_bf(up_dot));
  const float left = tf_ink2_fast_cap(gate, 4.0f) * (1.0f / (1.0f + exp(-gate)));
  return tf_ink2_fast_f_to_bf(left * tf_ink2_fast_cap(up, 25.0f));
}

// A byte of the packed weight row as the B operand dword of one 16-column block: low 16 bits the even column's BF16,
// high 16 bits the odd column's.
static inline int tf_ink2_fast_byte_lut(local const uint *byte_lut, uint byte) { return (int)byte_lut[byte]; }

// One nibble as BF16 through the shuffle: every lane holds its own E2M1 value, so the nibble picks the lane.
static inline uint tf_ink2_fast_byte_shuf(uint my_val, uint byte) {
  const uint lo = intel_sub_group_shuffle(my_val, byte & 15u);
  const uint hi = intel_sub_group_shuffle(my_val, byte >> 4);
  return lo | (hi << 16);
}

// One sub-group's slice of k: `chunks` 64-byte lines a row, one line a lane, 8 blocks a line.
static inline float tf_ink2_fast_slice_lut(uint sg, __global const uchar *wr, __global const uchar *sr, uint nb,
                                           __global const ushort *xr, local const uint *byte_lut,
                                           local const float *scale_lut) {
  float acc = 0.0f;
  if ((nb & 7u) == 0) {
    const uint chunks = nb / 8u;
    for (uint c = sg; c < chunks; c += INK2_FAST_KS) {
      const uint16 v = vload16(0, (__global const uint *)(wr + 64u * c));
      const uint2 s2 = vload2(0, (__global const uint *)(sr + 8u * c));
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const uint sc = (s2[u >> 2] >> (8 * (u & 3))) & 255u;
        int8 b;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint dw = j < 4 ? v[2 * u] : v[2 * u + 1];
          b[j] = tf_ink2_fast_byte_lut(byte_lut, (dw >> (8 * (j & 3))) & 255u);
        }
        const short a = (short)intel_sub_group_block_read_us(xr + 128u * c + 16u * u);
        const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
        acc = fma(scale_lut[sc], d, acc);
      }
    }
  } else { // a row of blocks that does not fill whole 64-byte lines
    for (uint blk = sg; blk < nb; blk += INK2_FAST_KS) {
      const uint2 v = vload2(0, (__global const uint *)(wr + 8u * blk));
      int8 b;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint dw = j < 4 ? v.x : v.y;
        b[j] = tf_ink2_fast_byte_lut(byte_lut, (dw >> (8 * (j & 3))) & 255u);
      }
      const short a = (short)intel_sub_group_block_read_us(xr + 16u * blk);
      const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
      acc = fma(scale_lut[(uint)sr[blk]], d, acc);
    }
  }
  return acc;
}

static inline float tf_ink2_fast_slice_shuf(uint sg, __global const uchar *wr, __global const uchar *sr, uint nb,
                                            __global const ushort *xr, uint my_val, local const float *scale_lut) {
  float acc = 0.0f;
  if ((nb & 7u) == 0) {
    const uint chunks = nb / 8u;
    for (uint c = sg; c < chunks; c += INK2_FAST_KS) {
      const uint16 v = vload16(0, (__global const uint *)(wr + 64u * c));
      const uint2 s2 = vload2(0, (__global const uint *)(sr + 8u * c));
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const uint sc = (s2[u >> 2] >> (8 * (u & 3))) & 255u;
        int8 b;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint dw = j < 4 ? v[2 * u] : v[2 * u + 1];
          b[j] = (int)tf_ink2_fast_byte_shuf(my_val, (dw >> (8 * (j & 3))) & 255u);
        }
        const short a = (short)intel_sub_group_block_read_us(xr + 128u * c + 16u * u);
        const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
        acc = fma(scale_lut[sc], d, acc);
      }
    }
  } else {
    for (uint blk = sg; blk < nb; blk += INK2_FAST_KS) {
      const uint2 v = vload2(0, (__global const uint *)(wr + 8u * blk));
      int8 b;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint dw = j < 4 ? v.x : v.y;
        b[j] = (int)tf_ink2_fast_byte_shuf(my_val, (dw >> (8 * (j & 3))) & 255u);
      }
      const short a = (short)intel_sub_group_block_read_us(xr + 16u * blk);
      const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
      acc = fma(scale_lut[(uint)sr[blk]], d, acc);
    }
  }
  return acc;
}

// One route of a one-row call: every route has its own expert. Reduces the k slices in sub-group order, multiplies the
// per-expert factor once, and writes the 16 rows of the tile.
static inline void tf_ink2_fast_body_lut(bool gu, __global const ushort *X, __global const uchar *W,
                                         __global const uchar *S, __global const float *amax, __global const float *den,
                                         __global const int *ids, __global ushort *Y, uint k, uint n, uint topk,
                                         uint experts, local float *part, local const uint *byte_lut,
                                         local const float *scale_lut) {
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint tile = get_group_id(0), route = get_group_id(1);
  const uint e = (uint)ids[route];
  const uint rows_total = gu ? 2u * n : n;
  const uint raw = tile * 16u + lane;
  // A split rank passes a packed table. An id past that table is not this rank's expert: write zero and do not read.
  if (e >= experts) {
    if (gu) {
      if ((lane & 1u) == 0 && raw < rows_total) Y[(ulong)route * n + (raw >> 1)] = 0;
    } else if (raw < rows_total) {
      Y[(ulong)route * n + raw] = 0;
    }
    return;
  }
  const uint row = raw < rows_total ? raw : 0u;
  const uint nb = k / 16u;
  __global const uchar *wr = W + ((ulong)e * rows_total + row) * (k / 2u);
  __global const uchar *sr = S + ((ulong)e * rows_total + row) * nb;
  __global const ushort *xr = X + (ulong)(gu ? route / topk : route) * k;
  const float phi = tf_ink2_fast_phi(amax, den, e);
  const float acc = tf_ink2_fast_slice_lut(sg, wr, sr, nb, xr, byte_lut, scale_lut);
  part[sg * 16u + lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0) return;
  float sum = part[lane];
#pragma unroll
  for (uint s = 1; s < INK2_FAST_KS; s++) sum += part[s * 16u + lane];
  sum *= phi;
  if (gu) {
    const float other = sub_group_shuffle_xor(sum, 1);
    if ((lane & 1u) == 0 && raw < rows_total) Y[(ulong)route * n + (raw >> 1)] = tf_ink2_fast_act(sum, other);
  } else if (raw < rows_total) {
    Y[(ulong)route * n + raw] = tf_ink2_fast_f_to_bf(sum);
  }
}

static inline void tf_ink2_fast_body_shuf(bool gu, __global const ushort *X, __global const uchar *W,
                                          __global const uchar *S, __global const float *amax, __global const float *den,
                                          __global const int *ids, __global ushort *Y, uint k, uint n, uint topk,
                                          uint experts, local float *part, local const float *scale_lut) {
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint tile = get_group_id(0), route = get_group_id(1);
  const uint e = (uint)ids[route];
  const uint rows_total = gu ? 2u * n : n;
  const uint raw = tile * 16u + lane;
  if (e >= experts) {
    if (gu) {
      if ((lane & 1u) == 0 && raw < rows_total) Y[(ulong)route * n + (raw >> 1)] = 0;
    } else if (raw < rows_total) {
      Y[(ulong)route * n + raw] = 0;
    }
    return;
  }
  const uint row = raw < rows_total ? raw : 0u;
  const uint nb = k / 16u;
  __global const uchar *wr = W + ((ulong)e * rows_total + row) * (k / 2u);
  __global const uchar *sr = S + ((ulong)e * rows_total + row) * nb;
  __global const ushort *xr = X + (ulong)(gu ? route / topk : route) * k;
  const uint my_val = (uint)E2M1_BF16[lane]; // this lane's nibble, one register, no table traffic
  const float phi = tf_ink2_fast_phi(amax, den, e);
  const float acc = tf_ink2_fast_slice_shuf(sg, wr, sr, nb, xr, my_val, scale_lut);
  part[sg * 16u + lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0) return;
  float sum = part[lane];
#pragma unroll
  for (uint s = 1; s < INK2_FAST_KS; s++) sum += part[s * 16u + lane];
  sum *= phi;
  if (gu) {
    const float other = sub_group_shuffle_xor(sum, 1);
    if ((lane & 1u) == 0 && raw < rows_total) Y[(ulong)route * n + (raw >> 1)] = tf_ink2_fast_act(sum, other);
  } else if (raw < rows_total) {
    Y[(ulong)route * n + raw] = tf_ink2_fast_f_to_bf(sum);
  }
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_gu_lut(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                   __global const float *amax, __global const float *den, __global const int *ids,
                                   __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local uint byte_lut[256];
  local float scale_lut[256];
  local float part[INK2_FAST_KS * 16];
  const uint tid = get_local_id(0);
  for (uint i = tid; i < 256; i += 16 * INK2_FAST_KS) {
    byte_lut[i] = (uint)E2M1_BF16[i & 15u] | ((uint)E2M1_BF16[i >> 4] << 16);
    scale_lut[i] = tf_ink2_fast_e4m3(i);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  tf_ink2_fast_body_lut(true, X, W, S, amax, den, ids, Y, k, n, topk, experts, part, byte_lut, scale_lut);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_down_lut(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                     __global const float *amax, __global const float *den, __global const int *ids,
                                     __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local uint byte_lut[256];
  local float scale_lut[256];
  local float part[INK2_FAST_KS * 16];
  const uint tid = get_local_id(0);
  for (uint i = tid; i < 256; i += 16 * INK2_FAST_KS) {
    byte_lut[i] = (uint)E2M1_BF16[i & 15u] | ((uint)E2M1_BF16[i >> 4] << 16);
    scale_lut[i] = tf_ink2_fast_e4m3(i);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  tf_ink2_fast_body_lut(false, X, W, S, amax, den, ids, Y, k, n, topk, experts, part, byte_lut, scale_lut);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_gu_shuf(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                    __global const float *amax, __global const float *den, __global const int *ids,
                                    __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float scale_lut[256];
  local float part[INK2_FAST_KS * 16];
  const uint tid = get_local_id(0);
  for (uint i = tid; i < 256; i += 16 * INK2_FAST_KS) scale_lut[i] = tf_ink2_fast_e4m3(i);
  barrier(CLK_LOCAL_MEM_FENCE);
  tf_ink2_fast_body_shuf(true, X, W, S, amax, den, ids, Y, k, n, topk, experts, part, scale_lut);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_down_shuf(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                      __global const float *amax, __global const float *den, __global const int *ids,
                                      __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float scale_lut[256];
  local float part[INK2_FAST_KS * 16];
  const uint tid = get_local_id(0);
  for (uint i = tid; i < 256; i += 16 * INK2_FAST_KS) scale_lut[i] = tf_ink2_fast_e4m3(i);
  barrier(CLK_LOCAL_MEM_FENCE);
  tf_ink2_fast_body_shuf(false, X, W, S, amax, den, ids, Y, k, n, topk, experts, part, scale_lut);
}
