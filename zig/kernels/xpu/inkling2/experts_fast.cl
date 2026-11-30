// Inkling 2 Mini's NVFP4 one-row decode, factored, pure register: no local table, no sub-group shuffle, no BF16 convert
// a weight, and one DPAS a 16-weight block with the exact E4M3 scale and the per-expert factor once a row. The local
// memory is the 48 floats the k slices meet in, nothing else (XPU_NVFP4_FAST=1 bf16, 2 fp16).
//
// The arithmetic the checkpoint wants is sum over blocks of (e2m1 * e4m3(scale)) * phi * x, with the DPAS sum in FP32.
// Factoring it as e4m3(scale) * DPAS(x, e2m1) * phi keeps every product in FP32 and rounds once a row instead of once a
// weight: it is more accurate than bf16((e2m1 * scale) * phi) a weight, and it removes the per-weight BF16 convert.
//
// E2M1 has one mantissa bit, so its FP32 bits under the exponent of 2^-126 have the low 16 bits zero. `t * 0x1p126f`
// gives e2m1 exactly, and its high 16 bits are the BF16 encoding of that weight (mode 1).
// The same one bit makes the FP16 encoding of e2m1 exact: the nibble's magnitude in bits 9 to 11 under the exponent
// 2^-14, times 2^14 in packed FP16 (mode 2). The activation converts to FP16 once a block, not once a weight.
// This image builds without -cl-fp32-correctly-rounded-divide-sqrt and without FP_CONTRACT OFF: fma is asked for.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define INK2_FAST_KS 3

static inline float tf_ink2_fast_bf_to_f(ushort v) { return as_float((uint)v << 16); }
static inline ushort tf_ink2_fast_f_to_bf(float v) { return intel_convert_bfloat16_as_ushort(v); }

// E4M3 as the exact FP32 value, in registers: the code's 7 bits under an FP32 exponent (bias 127) read as e - 127 + 120.
// A scale byte is a magnitude; 0x7f would be NaN and no checkpoint writes it.
static inline float tf_ink2_fast_e4m3(uint c) { return as_float((c & 0x7fu) << 20) * 0x1p120f; }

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

// Nibble `i` of a dword as e2m1 * 2^-126: the magnitude bits under an FP32 exponent and the sign bit, two shifts each.
#define INK2_FAST_NIBBLE_T(w, i) \
  as_float((((i) < 6 ? ((w) << (22 - 4 * (i))) : ((w) >> (4 * (i) - 22))) & 0x01c00000u) | (((w) << (28 - 4 * (i))) & 0x80000000u))

// One sub-group's slice of k, mode 1: a weight pair as the BF16 B dword of a DPAS, straight from the nibbles.
static inline float tf_ink2_fast_slice_bf16(uint sg, __global const uchar *wr, __global const uchar *sr, uint nb,
                                            __global const ushort *xr) {
  float acc = 0.0f;
  if ((nb & 7u) == 0) {
    const uint chunks = nb / 8u;
    for (uint c = sg; c < chunks; c += INK2_FAST_KS) {
      const uint16 v = vload16(0, (__global const uint *)(wr + 64u * c));
      const uint2 s2 = vload2(0, (__global const uint *)(sr + 8u * c));
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const uint sc = (s2[u >> 2] >> (8 * (u & 3))) & 255u;
        const float scale = tf_ink2_fast_e4m3(sc);
        int8 b;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint dw = j < 4 ? v[2 * u] : v[2 * u + 1];
          const int i = 2 * (j & 3);
          const uint lo = as_uint(INK2_FAST_NIBBLE_T(dw, i) * 0x1p126f);
          const uint hi = as_uint(INK2_FAST_NIBBLE_T(dw, i + 1) * 0x1p126f);
          b[j] = (int)((lo >> 16) | hi);
        }
        const short a = (short)intel_sub_group_block_read_us(xr + 128u * c + 16u * u);
        const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
        acc = fma(scale, d, acc);
      }
    }
  } else { // a row of blocks that does not fill whole 64-byte lines
    for (uint blk = sg; blk < nb; blk += INK2_FAST_KS) {
      const uint2 v = vload2(0, (__global const uint *)(wr + 8u * blk));
      const float scale = tf_ink2_fast_e4m3((uint)sr[blk]);
      int8 b;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint dw = j < 4 ? v.x : v.y;
        const int i = 2 * (j & 3);
        const uint lo = as_uint(INK2_FAST_NIBBLE_T(dw, i) * 0x1p126f);
        const uint hi = as_uint(INK2_FAST_NIBBLE_T(dw, i + 1) * 0x1p126f);
        b[j] = (int)((lo >> 16) | hi);
      }
      const short a = (short)intel_sub_group_block_read_us(xr + 16u * blk);
      const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
      acc = fma(scale, d, acc);
    }
  }
  return acc;
}

// Mode 2: the weight pair as the FP16 B dword, both nibbles in one packed FP16 multiply, and the activation as FP16.
static inline float tf_ink2_fast_slice_fp16(uint sg, __global const uchar *wr, __global const uchar *sr, uint nb,
                                            __global const ushort *xr) {
  float acc = 0.0f;
  const half2 bias = (half2)(16384.0h);
  if ((nb & 7u) == 0) {
    const uint chunks = nb / 8u;
    for (uint c = sg; c < chunks; c += INK2_FAST_KS) {
      const uint16 v = vload16(0, (__global const uint *)(wr + 64u * c));
      const uint2 s2 = vload2(0, (__global const uint *)(sr + 8u * c));
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const uint sc = (s2[u >> 2] >> (8 * (u & 3))) & 255u;
        const float scale = tf_ink2_fast_e4m3(sc);
        int8 b;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint dw = j < 4 ? v[2 * u] : v[2 * u + 1];
          const uint byte = dw >> (8 * (j & 3));
          const ushort2 u2 = as_ushort2((byte & 0x000Fu) | ((byte & 0x00F0u) << 12));
          const ushort2 raw = ((u2 & (ushort2)8u) << 12) | ((u2 & (ushort2)7u) << 9);
          b[j] = as_int(as_half2(raw) * bias);
        }
        const ushort ab = intel_sub_group_block_read_us(xr + 128u * c + 16u * u);
        const half a_h = convert_half(as_float((uint)ab << 16));
        const float d = intel_sub_group_f16_f16_matrix_mad_k16(as_short(a_h), b, 0.0f);
        acc = fma(scale, d, acc);
      }
    }
  } else {
    for (uint blk = sg; blk < nb; blk += INK2_FAST_KS) {
      const uint2 v = vload2(0, (__global const uint *)(wr + 8u * blk));
      const float scale = tf_ink2_fast_e4m3((uint)sr[blk]);
      int8 b;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint dw = j < 4 ? v.x : v.y;
        const uint byte = dw >> (8 * (j & 3));
        const ushort2 u2 = as_ushort2((byte & 0x000Fu) | ((byte & 0x00F0u) << 12));
        const ushort2 raw = ((u2 & (ushort2)8u) << 12) | ((u2 & (ushort2)7u) << 9);
        b[j] = as_int(as_half2(raw) * bias);
      }
      const ushort ab = intel_sub_group_block_read_us(xr + 16u * blk);
      const half a_h = convert_half(as_float((uint)ab << 16));
      const float d = intel_sub_group_f16_f16_matrix_mad_k16(as_short(a_h), b, 0.0f);
      acc = fma(scale, d, acc);
    }
  }
  return acc;
}

// One route of a one-row call: every route has its own expert. Reduces the k slices in sub-group order, multiplies the
// per-expert factor once, and writes the 16 rows of the tile.
static inline void tf_ink2_fast_body_bf16(bool gu, __global const ushort *X, __global const uchar *W,
                                          __global const uchar *S, __global const float *amax, __global const float *den,
                                          __global const int *ids, __global ushort *Y, uint k, uint n, uint topk,
                                          uint experts, local float *part) {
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
  const float acc = tf_ink2_fast_slice_bf16(sg, wr, sr, nb, xr);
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

static inline void tf_ink2_fast_body_fp16(bool gu, __global const ushort *X, __global const uchar *W,
                                          __global const uchar *S, __global const float *amax, __global const float *den,
                                          __global const int *ids, __global ushort *Y, uint k, uint n, uint topk,
                                          uint experts, local float *part) {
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
  const float phi = tf_ink2_fast_phi(amax, den, e);
  const float acc = tf_ink2_fast_slice_fp16(sg, wr, sr, nb, xr);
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
__kernel void tf_ink2_nvfp4_gu_bf16(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                    __global const float *amax, __global const float *den, __global const int *ids,
                                    __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float part[INK2_FAST_KS * 16];
  tf_ink2_fast_body_bf16(true, X, W, S, amax, den, ids, Y, k, n, topk, experts, part);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_down_bf16(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                      __global const float *amax, __global const float *den, __global const int *ids,
                                      __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float part[INK2_FAST_KS * 16];
  tf_ink2_fast_body_bf16(false, X, W, S, amax, den, ids, Y, k, n, topk, experts, part);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_gu_fp16(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                    __global const float *amax, __global const float *den, __global const int *ids,
                                    __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float part[INK2_FAST_KS * 16];
  tf_ink2_fast_body_fp16(true, X, W, S, amax, den, ids, Y, k, n, topk, experts, part);
}

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * INK2_FAST_KS, 1, 1)))
__kernel void tf_ink2_nvfp4_down_fp16(__global const ushort *X, __global const uchar *W, __global const uchar *S,
                                      __global const float *amax, __global const float *den, __global const int *ids,
                                      __global ushort *Y, uint k, uint n, uint topk, uint experts) {
  local float part[INK2_FAST_KS * 16];
  tf_ink2_fast_body_fp16(false, X, W, S, amax, den, ids, Y, k, n, topk, experts, part);
}
