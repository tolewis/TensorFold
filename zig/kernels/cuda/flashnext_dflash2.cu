// Qwen4-35B-A3B DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): target tap rows, BF16 residuals, grouped dynamic
// convolutions, sliding-window context and causal block-8 GQA, and path selection. inkling2/dflash2.cu's sums at
// Qwen4-35B-A3B's shape (16 query heads, 2 KV heads, 128-wide heads); ABI in Popeye-RTX5090-Recipe
// docs/qwen4-35b/ABI-CONTRACT.md section 3.
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/reduce.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int G = QH / KVH;  // 8 query heads a KV head
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;  // a head's partial: HD sums, then its maximum and its total
constexpr int TOPK = 16;
constexpr int WARPS = 2;        // tf_fn_df2_attend: two warps a KV head
constexpr int WG = G / WARPS;   // 4 query heads a warp
static_assert(G == WARPS * WG, "each warp takes whole query heads");

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
using tf_common::warp_sum;
struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 load4(const uint16_t* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  return {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
}
__device__ __forceinline__ void store4(uint16_t* p, V4 v) {
  uint2 raw = {(uint32_t)rb(v.x) | ((uint32_t)rb(v.y) << 16), (uint32_t)rb(v.z) | ((uint32_t)rb(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = raw;
}
__device__ __forceinline__ V4 fma4(V4 a, float b, V4 c) {
  return {__fmaf_rn(a.x, b, c.x), __fmaf_rn(a.y, b, c.y), __fmaf_rn(a.z, b, c.z), __fmaf_rn(a.w, b, c.w)};
}
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// One candidate into a thread's best TOPK (descending, ties to the lower id), every index fixed: no local memory.
__device__ __forceinline__ void insert(float (&v)[TOPK], int (&id)[TOPK], float score, int tok) {
  if (!beats(score, tok, v[TOPK - 1], id[TOPK - 1])) return;
#pragma unroll
  for (int k = TOPK - 1; k >= 0; --k) {
    if (k > 0 && beats(score, tok, v[k - 1], id[k - 1])) { v[k] = v[k - 1]; id[k] = id[k - 1]; }
    else if (beats(score, tok, v[k], id[k])) { v[k] = score; id[k] = tok; }
  }
}

// A bf16 logit: nonfinite raises the row's flag, else it joins the thread's list.
__device__ __forceinline__ void consider(float (&v)[TOPK], int (&id)[TOPK], uint16_t raw, int tok, int& nonfinite) {
  if ((raw & 0x7f80u) == 0x7f80u) { nonfinite = 1; return; }
  insert(v, id, bf(raw), tok);
}

__device__ void head_norm_rope(const uint16_t* src, const uint16_t* weight, uint32_t pos, float eps, float theta,
                               uint16_t* dst, float* nrm) {
  const int lane = threadIdx.x;
  float v[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf(src[lane + 32 * j]);
    sum = __fmaf_rn(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = bf(rb(bf(weight[d]) * bf(rb(v[j] * inv))));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j, i = d % 64;
    const float angle = (float)pos / powf(theta, (float)(2 * i) / 128.f);
    const float c = bf(rb(cosf(angle))), s = bf(rb(sinf(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(bf(rb(nrm[d] * c)) + bf(rb(rot * s)));
  }
}
}  // namespace

struct FnDf2EmbedArgs { uint32_t rows, width; };
struct FnDf2NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct FnDf2ConvArgs { uint32_t rows, width, block, groups, side; };
struct FnDf2CtxArgs { uint32_t rows, pos0, ring; float eps, theta; };
struct FnDf2BlockQkvArgs { uint32_t rows, block, pos0; float eps, theta; };
struct FnDf2AttendArgs { uint32_t rows, anchor, from, lo, retained, keys, window, ring, chunks, block, is_causal; float scale; };
struct FnDf2ActArgs { uint32_t count; };
struct FnDf2TopkArgs { uint32_t rows, vocab, k, stride; };
struct FnDf2WalkArgs { uint32_t slots, rank, top, vocab; float softcap; };

// One target tap's rows into its place in the concatenated [rows][n_taps * width] input, 8 values a copy.
// Any 1D or 2D grid: its blocks in order, then a grid stride.
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_tap_cat(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t rows, uint32_t width, uint32_t tap_idx,
    uint32_t n_taps) {
  const size_t stride = (size_t)gridDim.x * gridDim.y * blockDim.x;
  const size_t first = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const bool wide = width % 8 == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0;
  if (wide) {
    const size_t n8 = width / 8, total = (size_t)rows * n8;
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (size_t i = first; i < total; i += stride) {
      const size_t r = i / n8, c = i % n8;
      d[(r * n_taps + tap_idx) * n8 + c] = s[i];
    }
    return;
  }
  const size_t total = (size_t)rows * width;
  for (size_t i = first; i < total; i += stride) {
    const size_t r = i / width, c = i % width;
    dst[(r * n_taps + tap_idx) * width + c] = src[i];
  }
}

// The drafter's token embeddings, bf16 to fp32 (no norm: the block's first layer norms them).
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_embed(
    const uint32_t* __restrict__ ids, const uint16_t* __restrict__ table, FnDf2EmbedArgs a, float* __restrict__ out) {
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  const uint16_t* src = table + (size_t)ids[row] * a.width;
  float* dst = out + (size_t)row * a.width;
  if (a.width % 8 == 0 && (reinterpret_cast<uintptr_t>(table) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
    for (uint32_t i = t * 8; i < a.width; i += 256 * 8) {
      const uint4 raw = *reinterpret_cast<const uint4*>(src + i);
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
      float4* o = reinterpret_cast<float4*>(dst + i);
      o[0] = make_float4(bf((uint16_t)w[0]), bf((uint16_t)(w[0] >> 16)), bf((uint16_t)w[1]), bf((uint16_t)(w[1] >> 16)));
      o[1] = make_float4(bf((uint16_t)w[2]), bf((uint16_t)(w[2] >> 16)), bf((uint16_t)w[3]), bf((uint16_t)(w[3] >> 16)));
    }
    return;
  }
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = bf(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight, FnDf2NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) { const float v = bf(xr[i]); sum = __fmaf_rn(v, v, sum); }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(bf(xr[i]) * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm(
    float* __restrict__ resid, const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    FnDf2NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  float* r = resid + (size_t)row * a.width;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    float v = r[i];
    if (a.add) { v = bf(rb(v + bf(xr[i]))); r[i] = v; }
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(r[i] * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_conv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    FnDf2ConvArgs a, uint16_t* __restrict__ out) {
  const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= a.rows || ch >= a.width) return;
  const uint32_t group = ch / (a.width / a.groups);
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = bf(rb(bf(base[a.side * 2 * a.width + ch]) + bf(d[group])));
  const float c1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + ch]) + bf(d[a.groups + group])));
  float y = bf(rb(c0 * bf(x[(size_t)r * a.width + ch])));
  if (r % a.block >= 1) y = bf(rb(y + bf(rb(c1 * bf(x[(size_t)(r - 1) * a.width + ch])))));
  out[(size_t)r * a.width + ch] = rb(y);
}

// The context's keys (normed, roped at their positions) and values into the sliding-window rings.
extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv(
    const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr, const uint16_t* __restrict__ kw,
    FnDf2CtxArgs a, uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= a.rows) return;
  const uint32_t pos = a.pos0 + row, slot = pos % a.ring;
  head_norm_rope(kr + ((size_t)row * KVH + head) * HD, kw, pos, a.eps, a.theta,
                 k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

// The block's queries and keys (normed, roped at pos0 + their place in the block) and values.
extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_block_qkv(
    const uint16_t* __restrict__ qr, const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr,
    const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw, FnDf2BlockQkvArgs a,
    uint16_t* __restrict__ q, uint16_t* __restrict__ kb, uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= a.rows) return;
  const uint32_t pos = a.pos0 + row % a.block;
  if (unit < QH) {
    const size_t off = ((size_t)row * QH + unit) * HD;
    head_norm_rope(qr + off, qw, pos, a.eps, a.theta, q + off, nrm);
    return;
  }
  const int head = unit - QH;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(kr + off, kw, pos, a.eps, a.theta, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[off + threadIdx.x + 32 * j];
}

// Program (KV head, row, chunk) of two warps, each warp WG of the KV head's G query heads over the chunk's keys.
// Context keys (key < retained, ring slot (lo + key) % ring) are live inside the row's window; block keys (kb and vb
// rows of the row's own block) are live up to the row's own place when is_causal, all of them otherwise.
extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_fn_df2_attend(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring, FnDf2AttendArgs a, float* __restrict__ part) {
  const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g_base = warp * WG;
  if (kh >= KVH || row >= a.rows || chunk * CHUNK >= a.keys) return;
  const uint32_t in_block = row % a.block, block_row0 = row - in_block;
  const uint32_t reach = a.anchor + in_block + 1;
  const uint32_t row_lo = max(a.from, reach > a.window ? reach - a.window : 0u);
  const uint16_t* qr = q + ((size_t)row * QH + kh * G + g_base) * HD;
  V4 out[WG];
  float maximum[WG], total[WG];
#pragma unroll
  for (int g = 0; g < WG; ++g) { maximum[g] = -CUDART_INF_F; total[g] = 0.f; out[g] = {0.f, 0.f, 0.f, 0.f}; }
  const uint32_t first = chunk * CHUNK, last = min(a.keys, first + CHUNK);
  for (uint32_t base = first; base < last; base += 32) {
    const uint32_t key = base + lane;
    const bool in_range = key < last, is_ctx = key < a.retained;
    const bool live = in_range && (is_ctx ? a.lo + key >= row_lo : (!a.is_causal || key - a.retained <= in_block));
    float dot[WG] = {0.f, 0.f, 0.f, 0.f};
    uint32_t row_off = 0;
    if (in_range) {
      const uint32_t krow = is_ctx ? (a.lo + key) % a.ring : block_row0 + key - a.retained;
      row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + row_off;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
#pragma unroll
        for (int g = 0; g < WG; ++g) {
          const V4 qv = load4(qr + (g * 32 + d) * 4);
          dot[g] = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[WG];
#pragma unroll
    for (int g = 0; g < WG; ++g) {
      float score = live ? dot[g] * a.scale : -CUDART_INF_F;
      bool nan = isnan(maximum[g]) || __any_sync(0xffffffffu, isnan(score));
      float mx = score;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = fmaxf(mx, other);
      }
      const float next = nan ? CUDART_NAN_F : fmaxf(maximum[g], mx);
      const float old_w = maximum[g] == -CUDART_INF_F ? 0.f : expf(maximum[g] - next);
      p[g] = live ? expf(score - next) : 0.f;
      total[g] = __fmaf_rn(total[g], old_w, warp_sum(p[g]));
      out[g].x *= old_w; out[g].y *= old_w; out[g].z *= old_w; out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const uint32_t off = __shfl_sync(0xffffffffu, row_off, j);
      const uint16_t* vp = (base + j < a.retained ? v_ring : vb) + off;
      const V4 x = seen ? load4(vp + lane * 4) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < WG; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
  }
#pragma unroll
  for (int g = 0; g < WG; ++g) {
    float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g_base + g) * PART;
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) { o[HD] = maximum[g]; o[HD + 1] = total[g]; }
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend_merge(
    const float* __restrict__ part, FnDf2AttendArgs a, uint16_t* __restrict__ out) {
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= QH || row >= a.rows) return;
  const int kh = head / G, g = head % G;
  const float* first = part + (((size_t)row * KVH + kh) * a.chunks * G + g) * PART;
  const size_t step = G * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float v = first[c * step + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float* p = first + c * step;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

extern "C" __global__ void tf_fn_df2_silu_mul(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, FnDf2ActArgs a, uint16_t* __restrict__ out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.count) return;
  const float g = bf(gate[i]), e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[i] = rb(bf(rb(g * s)) * bf(up[i]));
}

// A row's best TOPK logits (ties to the lower id), 8 logits a load: each thread's own list, then TOPK tree picks.
// Any nonfinite logit marks the row: -inf and 0xffffffff ids.
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16(
    const uint16_t* __restrict__ logits, FnDf2TopkArgs a, float* __restrict__ vals, uint32_t* __restrict__ ids) {
  __shared__ float hv[256];
  __shared__ int hi[256], ht[256], nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) { v[k] = -CUDART_INF_F; id[k] = 0x7fffffff; }
  int bad = 0;
  uint32_t tail = 0;
  if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    tail = a.vocab & ~7u;
    for (uint32_t tok = t * 8; tok < tail; tok += 256 * 8) {
      const uint4 raw = *reinterpret_cast<const uint4*>(x + tok);
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) consider(v, id, (uint16_t)(w[e / 2] >> (16 * (e % 2))), (int)(tok + e), bad);
    }
  }
  for (uint32_t tok = tail + t; tok < a.vocab; tok += 256) consider(v, id, x[tok], (int)tok, bad);
  if (bad) nonfinite = 1;
  __syncthreads();
  if (nonfinite) {
    if (t < a.k) { vals[(size_t)row * a.k + t] = -CUDART_INF_F; ids[(size_t)row * a.k + t] = 0xffffffffu; }
    return;
  }
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = v[0];
    hi[t] = id[0];
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) { hv[t] = hv[t + o]; hi[t] = hi[t + o]; ht[t] = ht[t + o]; }
      __syncthreads();
    }
    if (t == 0 && pick < a.k) {
      vals[(size_t)row * a.k + pick] = hv[0];
      ids[(size_t)row * a.k + pick] = (uint32_t)hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) {  // the winner's next best moves up: its list's head is always its next candidate
#pragma unroll
      for (int k = 0; k < TOPK - 1; ++k) { v[k] = v[k + 1]; id[k] = id[k + 1]; }
      v[TOPK - 1] = -CUDART_INF_F;
      id[TOPK - 1] = 0x7fffffff;
    }
  }
}

// The selector's walk over the block's slots: each slot's candidates scored against the previous pick's low-rank
// state (uv + A[prev] * h . B[cand], soft-capped when softcap > 0), the best finite one taken.
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, FnDf2WalkArgs a, uint32_t* __restrict__ seq) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t prev;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t == 0) prev = seq[0];
  __syncthreads();
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) seq[1 + e] = 0xffffffffu;
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float s = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      float best = -CUDART_INF_F;
      uint32_t best_id = 0xffffffffu;
      for (uint32_t c = 0; c < a.top; ++c) {
        const uint32_t cand = ui[e * a.top + c];
        if (cand >= a.vocab) continue;
        float s = uv[e * a.top + c];
        for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
        if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
        if (isfinite(s) && s > best) { best = s; best_id = cand; }
      }
      prev = best_id;
      seq[1 + e] = prev;
    }
    __syncthreads();
  }
}
