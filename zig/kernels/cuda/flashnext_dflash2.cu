// Flash Next DFlash2: BF16 residuals, grouped dynamic convolutions, sliding/block GQA, and selector walk.
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/cp_async.cuh"
#include "common/reduce.cuh"
#include "flashnext_pdl.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int G = 8;
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;
constexpr int TOPK = 16;
constexpr int WARPS = 4;        // tf_fn_df2_attend: four warps a KV head
constexpr int WG = G / WARPS;   // 2 query heads a warp
static_assert(G == WARPS * WG, "each warp takes whole query heads");
constexpr int KT = 32;         // tf_fn_df2_attend: keys a step, one a lane
constexpr int KLD = HD + 8;   // a staged key row (bf16), padded: the lanes' 16-byte reads of their own rows miss each other's banks
constexpr int TOPK_SPLITS = 32; // tf_fn_df2_topk16_part: slices of a row's vocabulary, one a lane of the merge
constexpr int TOPK_BATCH = 4;  // tf_fn_df2_topk16_part: 8-logit loads a thread holds at once
static_assert(256 / 32 * TOPK == 32 * 4, "the part's block merge gives each lane four of the warps' picks");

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

// The warp's best (value, id) under beats, every lane: an xor butterfly (a strict order, so every lane gets one pair).
__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, id, o);
    if (beats(ov, oi, v, id)) { v = ov; id = oi; }
  }
}

// A sorted list's head out: every later entry moves up one and the tail takes the empty entry (fixed indices).
template <int N>
__device__ __forceinline__ void pop(float (&v)[N], int (&id)[N]) {
#pragma unroll
  for (int k = 0; k < N - 1; ++k) { v[k] = v[k + 1]; id[k] = id[k + 1]; }
  v[N - 1] = -CUDART_INF_F;
  id[N - 1] = 0x7fffffff;
}

// The 16th largest of the warp's 32 values, every lane: a bitonic sort across the lanes, ascending.
__device__ __forceinline__ float warp_sixteenth(float x) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1)
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float y = __shfl_xor_sync(0xffffffffu, x, j);
      x = (((lane & j) == 0) == ((lane & k) == 0)) ? fminf(x, y) : fmaxf(x, y);
    }
  return __shfl_sync(0xffffffffu, x, 32 - TOPK);
}

struct EmbedArgs { uint32_t rows, width; };
struct NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct ConvArgs { uint32_t rows, width, block, groups, side; };
struct DraftMeta { uint32_t anchor, from, lo, retained, keys; };
struct CtxArgs { uint32_t rows, pos0, ring; float eps, theta; };
struct BlockQkvArgs { uint32_t rows, block; float eps, theta; };
struct AttendArgs { uint32_t rows, window, ring, chunks, block; float scale; uint32_t causal; };
struct ActArgs { uint32_t count; };
struct TopkArgs { uint32_t rows, vocab, k, stride; };
struct WalkArgs { uint32_t slots, rank, top, vocab; float softcap; };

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
    const double angle = (double)pos / pow((double)theta, (double)(2 * i) / 128.0);
    const float c = bf(rb((float)cos(angle))), s = bf(rb((float)sin(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(bf(rb(nrm[d] * c)) + bf(rb(rot * s)));
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_embed(
    const uint32_t* ids, const uint16_t* table, EmbedArgs a, float* out) {
  flashnext_pdl::enter();
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* src = table + (size_t)ids[row] * a.width;
  float* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = bf(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm16(
    const uint16_t* x, const uint16_t* weight, NormArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    const float v = bf(xr[i]);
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
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(bf(xr[i]) * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm(
    float* residual, const uint16_t* x, const uint16_t* weight,
    NormArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  float* r = residual + (size_t)row * a.width;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    float v = r[i];
    if (a.add) {
      v = bf(rb(v + bf(xr[i])));
      r[i] = v;
    }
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
    const uint16_t* x, const uint16_t* dyn, const uint16_t* base,
    ConvArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= (int)a.rows || ch >= (int)a.width) return;
  const uint32_t group = ch / (a.width / a.groups);
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = bf(rb(bf(base[a.side * 2 * a.width + ch]) + bf(d[group])));
  const float c1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + ch]) + bf(d[a.groups + group])));
  float y = bf(rb(c0 * bf(x[(size_t)r * a.width + ch])));
  if (r % (int)a.block >= 1) y = bf(rb(y + bf(rb(c1 * bf(x[(size_t)(r - 1) * a.width + ch])))));
  out[(size_t)r * a.width + ch] = rb(y);
}

// WP5-1: the vectorized conv. Each thread's uint4 loads bring 8 whole channels of one row at
// a time; the per-element scalar rounds stay exactly the ones of tf_fn_df2_conv (0 ULP).
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_conv_vec(
    const uint16_t* x, const uint16_t* dyn, const uint16_t* base,
    ConvArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  const int r = blockIdx.y, c0 = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (r >= (int)a.rows || c0 >= (int)a.width) return;
  const uint16_t* xr = x + (size_t)r * a.width + c0;
  const uint16_t* pr = (r % (int)a.block >= 1) ? x + (size_t)(r - 1) * a.width + c0 : nullptr;
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  uint16_t vals[8];
  if (c0 + 8 <= (int)a.width) {
    uint16_t xbuf[8], pbuf[8];
    *reinterpret_cast<uint4*>(xbuf) = *reinterpret_cast<const uint4*>(xr);
    if (pr) *reinterpret_cast<uint4*>(pbuf) = *reinterpret_cast<const uint4*>(pr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t c = c0 + i;
      const uint32_t group = c / (a.width / a.groups);
      const float k0 = bf(rb(bf(base[a.side * 2 * a.width + c]) + bf(d[group])));
      const float k1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + c]) + bf(d[a.groups + group])));
      float y = bf(rb(k0 * bf(xbuf[i])));
      if (pr) y = bf(rb(y + bf(rb(k1 * bf(pbuf[i])))));
      vals[i] = rb(y);
    }
    *reinterpret_cast<uint4*>(out + (size_t)r * a.width + c0) = *reinterpret_cast<uint4*>(vals);
  } else {
    for (int i = 0; i < 8 && c0 + i < (int)a.width; ++i) {
      const uint32_t c = c0 + i;
      const uint32_t group = c / (a.width / a.groups);
      const float k0 = bf(rb(bf(base[a.side * 2 * a.width + c]) + bf(d[group])));
      const float k1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + c]) + bf(d[a.groups + group])));
      float y = bf(rb(k0 * bf(xr[i])));
      if (pr) y = bf(rb(y + bf(rb(k1 * bf(pr[i])))));
      out[(size_t)r * a.width + c] = rb(y);
    }
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv(
    const uint16_t* kr, const uint16_t* vr, const uint16_t* kw,
    CtxArgs a, uint16_t* k_ring, uint16_t* v_ring) {
  flashnext_pdl::enter();
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const uint32_t pos = a.pos0 + row, slot = pos % a.ring;
  head_norm_rope(kr + ((size_t)row * KVH + head) * HD, kw, pos, a.eps, a.theta,
                 k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

// WP5-1: the graphed absorb's ctx_kv. pos comes from the lane's device meta buffer, so one
// captured graph per rows count serves every start without re-capturing.
struct AbsorbMeta { uint64_t start; uint32_t rows, kp; };
extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv_meta(
    const uint16_t* kr, const uint16_t* vr, const uint16_t* kw,
    CtxArgs a, const AbsorbMeta* meta, uint16_t* k_ring, uint16_t* v_ring) {
  flashnext_pdl::enter();
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const uint32_t pos = (uint32_t)meta->start + meta->kp + row, slot = pos % a.ring;
  head_norm_rope(kr + ((size_t)row * KVH + head) * HD, kw, pos, a.eps, a.theta,
                 k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_block_qkv(
    const uint16_t* qr, const uint16_t* kr, const uint16_t* vr,
    const uint16_t* qw, const uint16_t* kw, const DraftMeta* meta,
    BlockQkvArgs a, uint16_t* q, uint16_t* kb, uint16_t* vb) {
  flashnext_pdl::enter();
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= (int)a.rows) return;
  const uint32_t pos = meta->anchor + row % a.block;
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

// Program (KV head, row, chunk) of four warps, each warp WG of the KV head's G query heads over the chunk's keys.
// Context keys (key < retained, ring slot (lo + key) % ring) are live inside the row's window; block keys (kb and vb
// rows of the row's own block) are live up to the row's own place when is_causal, all of them otherwise.
// The KV head's queries sit in shared memory as fp32, loaded once; each step's 32 key and value rows are staged by
// cp.async a step ahead. A lane's dot is one fma chain over its key's 128 features in order, and every other sum
// keeps its order: the partials are the two-warp kernel's bits.
extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_fn_df2_attend(
    const uint16_t* q, const uint16_t* kb, const uint16_t* vb,
    const uint16_t* k_ring, const uint16_t* v_ring, const DraftMeta* meta,
    AttendArgs a, float* part) {
  flashnext_pdl::enter();
  __shared__ __align__(16) float qs[G][HD];
  __shared__ __align__(16) uint16_t ks[2][KT][KLD];
  __shared__ __align__(16) uint16_t vs[2][KT][HD];
  const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g_base = warp * WG;
  const uint32_t anchor = meta->anchor, from = meta->from, lo = meta->lo, retained = meta->retained, keys = meta->keys;
  if (kh >= KVH || row >= (int)a.rows || chunk * CHUNK >= keys) return;
  const uint32_t in_block = row % a.block, block_row0 = row - in_block;
  const uint32_t reach = anchor + in_block + 1;
  const uint32_t row_lo = max(from, reach > a.window ? reach - a.window : 0u);
  const uint32_t first = chunk * CHUNK, last = min(keys, first + CHUNK);
  const uint32_t steps = (last - first + KT - 1) / KT;
  // a step's key and value rows into buffer step & 1, 16 bytes a copy; zeros past the chunk
  auto stage = [&](uint32_t step) {
    const int buf = step & 1;
    const uint32_t base = first + step * KT;
    for (int e = threadIdx.x; e < 2 * KT * (HD / 8); e += WARPS * 32) {
      const bool value = e >= KT * (HD / 8);
      const int p = e % (KT * (HD / 8)), k = p / (HD / 8), piece = p % (HD / 8);
      const uint32_t key = base + k;
      const bool in_range = key < last, is_ctx = key < retained;
      const uint32_t krow = !in_range ? 0u : is_ctx ? (lo + key) % a.ring : block_row0 + key - retained;
      const uint16_t* src = (is_ctx ? (value ? v_ring : k_ring) : (value ? vb : kb)) + ((size_t)krow * KVH + kh) * HD + piece * 8;
      tf_common::cp16z(value ? &vs[buf][k][piece * 8] : &ks[buf][k][piece * 8], src, in_range);
    }
  };
  stage(0);
  tf_common::cp_commit();
  if (steps > 1) stage(1);
  tf_common::cp_commit();
  const uint16_t* qh = q + ((size_t)row * QH + kh * G) * HD;
  for (int i = threadIdx.x; i < G * HD / 4; i += WARPS * 32) {
    const V4 x = load4(qh + i * 4);
    *reinterpret_cast<float4*>(&qs[0][0] + i * 4) = make_float4(x.x, x.y, x.z, x.w);
  }
  V4 out[WG];
  float maximum[WG], total[WG];
#pragma unroll
  for (int g = 0; g < WG; ++g) { maximum[g] = -CUDART_INF_F; total[g] = 0.f; out[g] = {0.f, 0.f, 0.f, 0.f}; }
  for (uint32_t step = 0; step < steps; ++step) {
    const int buf = step & 1;
    const uint32_t base = first + step * KT;
    tf_common::cp_wait<1>();
    __syncthreads();  // the step's rows (and, at step 0, the queries) are in
    const uint32_t key = base + lane;
    const bool in_range = key < last, is_ctx = key < retained;
    const bool live = in_range && (is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= in_block));
    float dot[WG] = {};
    if (in_range) {
      const uint16_t* kp = ks[buf][lane];
#pragma unroll
      for (int d = 0; d < 32; d += 2) {
        const uint4 raw = *reinterpret_cast<const uint4*>(kp + d * 4);
        const V4 k0 = {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)raw.y >> 16)};
        const V4 k1 = {bf((uint16_t)raw.z), bf((uint16_t)(raw.z >> 16)), bf((uint16_t)raw.w), bf((uint16_t)raw.w >> 16)};
#pragma unroll
        for (int g = 0; g < WG; ++g) {
          const float4 q0 = *reinterpret_cast<const float4*>(&qs[g_base + g][d * 4]);
          const float4 q1 = *reinterpret_cast<const float4*>(&qs[g_base + g][d * 4 + 4]);
          dot[g] = __fmaf_rn(q0.w, k0.w, __fmaf_rn(q0.z, k0.z, __fmaf_rn(q0.y, k0.y, __fmaf_rn(q0.x, k0.x, dot[g]))));
          dot[g] = __fmaf_rn(q1.w, k1.w, __fmaf_rn(q1.z, k1.z, __fmaf_rn(q1.y, k1.y, __fmaf_rn(q1.x, k1.x, dot[g]))));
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
      out[g].x *= old_w;
      out[g].y *= old_w;
      out[g].z *= old_w;
      out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const V4 x = seen ? load4(&vs[buf][j][lane * 4]) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < WG; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
    __syncthreads();  // every warp is done with the buffer: the step two on takes it
    if (step + 2 < steps) stage(step + 2);
    tf_common::cp_commit();
  }
#pragma unroll
  for (int g = 0; g < WG; ++g) {
    float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g_base + g) * PART;
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) {
      o[HD] = maximum[g];
      o[HD + 1] = total[g];
    }
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend_merge(
    const float* part, AttendArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= QH || row >= (int)a.rows) return;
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

// WP5-1: one-pass fused attention (TF_FLASHNEXT_DFLASH_FAST=1).
// Same proven double-buffered cp.async + warp-per-WG-heads math as tf_fn_df2_attend across all
// keys [0, keys), writing BF16 directly to `out` with zero DRAM partials and zero merge launch.
extern "C" __global__ void __launch_bounds__(WARPS * 32) tf_fn_df2_attend_fused(
    const uint16_t* q, const uint16_t* kb, const uint16_t* vb,
    const uint16_t* k_ring, const uint16_t* v_ring, const DraftMeta* meta,
    AttendArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  __shared__ __align__(16) float qs[G][HD];
  __shared__ __align__(16) uint16_t ks[2][KT][KLD];
  __shared__ __align__(16) uint16_t vs[2][KT][HD];
  const int kh = blockIdx.x, row = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g_base = warp * WG;
  const uint32_t anchor = meta->anchor, from = meta->from, lo = meta->lo, retained = meta->retained, keys = meta->keys;
  if (kh >= KVH || row >= (int)a.rows || keys == 0) return;
  const uint32_t in_block = row % a.block, block_row0 = row - in_block;
  const uint32_t reach = anchor + in_block + 1;
  const uint32_t row_lo = max(from, reach > a.window ? reach - a.window : 0u);
  const uint32_t steps = (keys + KT - 1) / KT;
  auto stage = [&](uint32_t step) {
    const int buf = step & 1;
    const uint32_t base = step * KT;
    for (int e = threadIdx.x; e < 2 * KT * (HD / 8); e += WARPS * 32) {
      const bool value = e >= KT * (HD / 8);
      const int p = e % (KT * (HD / 8)), k = p / (HD / 8), piece = p % (HD / 8);
      const uint32_t key = base + k;
      const bool in_range = key < keys, is_ctx = key < retained;
      const uint32_t krow = !in_range ? 0u : is_ctx ? (lo + key) % a.ring : block_row0 + key - retained;
      const uint16_t* src = (is_ctx ? (value ? v_ring : k_ring) : (value ? vb : kb)) + ((size_t)krow * KVH + kh) * HD + piece * 8;
      tf_common::cp16z(value ? &vs[buf][k][piece * 8] : &ks[buf][k][piece * 8], src, in_range);
    }
  };
  stage(0);
  tf_common::cp_commit();
  if (steps > 1) stage(1);
  tf_common::cp_commit();
  const uint16_t* qh = q + ((size_t)row * QH + kh * G) * HD;
  for (int i = threadIdx.x; i < G * HD / 4; i += WARPS * 32) {
    const V4 x = load4(qh + i * 4);
    *reinterpret_cast<float4*>(&qs[0][0] + i * 4) = make_float4(x.x, x.y, x.z, x.w);
  }
  V4 acc[WG];
  float maximum[WG], total[WG];
#pragma unroll
  for (int g = 0; g < WG; ++g) { maximum[g] = -CUDART_INF_F; total[g] = 0.f; acc[g] = {0.f, 0.f, 0.f, 0.f}; }
  for (uint32_t step = 0; step < steps; ++step) {
    const int buf = step & 1;
    const uint32_t base = step * KT;
    tf_common::cp_wait<1>();
    __syncthreads();
    const uint32_t key = base + lane;
    const bool in_range = key < keys, is_ctx = key < retained;
    const bool live = in_range && (is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= in_block));
    float dot[WG] = {};
    if (in_range) {
      const uint16_t* kp = ks[buf][lane];
#pragma unroll
      for (int d = 0; d < 32; d += 2) {
        const uint4 raw = *reinterpret_cast<const uint4*>(kp + d * 4);
        const V4 k0 = {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
        const V4 k1 = {bf((uint16_t)raw.z), bf((uint16_t)(raw.z >> 16)), bf((uint16_t)raw.w), bf((uint16_t)(raw.w >> 16))};
#pragma unroll
        for (int g = 0; g < WG; ++g) {
          const float4 q0 = *reinterpret_cast<const float4*>(&qs[g_base + g][d * 4]);
          const float4 q1 = *reinterpret_cast<const float4*>(&qs[g_base + g][d * 4 + 4]);
          dot[g] = __fmaf_rn(q0.w, k0.w, __fmaf_rn(q0.z, k0.z, __fmaf_rn(q0.y, k0.y, __fmaf_rn(q0.x, k0.x, dot[g]))));
          dot[g] = __fmaf_rn(q1.w, k1.w, __fmaf_rn(q1.z, k1.z, __fmaf_rn(q1.y, k1.y, __fmaf_rn(q1.x, k1.x, dot[g]))));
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
      acc[g].x *= old_w;
      acc[g].y *= old_w;
      acc[g].z *= old_w;
      acc[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, keys - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const V4 x = seen ? load4(&vs[buf][j][lane * 4]) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < WG; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        acc[g] = {__fmaf_rn(weight, x.x, acc[g].x), __fmaf_rn(weight, x.y, acc[g].y),
                  __fmaf_rn(weight, x.z, acc[g].z), __fmaf_rn(weight, x.w, acc[g].w)};
      }
    }
    __syncthreads();
    if (step + 2 < steps) stage(step + 2);
    tf_common::cp_commit();
  }
#pragma unroll
  for (int g = 0; g < WG; ++g) {
    const int head = kh * G + g_base + g;
    uint16_t* target = out + ((size_t)row * QH + head) * HD + lane * 4;
    if (total[g] == 0.f) store4(target, {0.f, 0.f, 0.f, 0.f});
    else store4(target, {acc[g].x / total[g], acc[g].y / total[g], acc[g].z / total[g], acc[g].w / total[g]});
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_silu_mul(
    const uint16_t* gate, const uint16_t* up, ActArgs a, uint16_t* out) {
  flashnext_pdl::enter();
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.count) return;
  const float g = bf(gate[i]), e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[i] = rb(bf(rb(g * s)) * bf(up[i]));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16(
    const uint16_t* logits, TopkArgs a, float* vals, uint32_t* ids) {
  flashnext_pdl::enter();
  __shared__ float hv[256];
  __shared__ int hi[256], ht[256], nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    v[k] = -CUDART_INF_F;
    id[k] = 0x7fffffff;
  }
  for (uint32_t tok = t; tok < a.vocab; tok += 256) {
    const uint16_t raw = x[tok];
    if ((raw & 0x7f80u) == 0x7f80u) {
      nonfinite = 1;
      continue;
    }
    const float score = bf(raw);
    if (!beats(score, tok, v[TOPK - 1], id[TOPK - 1])) continue;
    int k = TOPK - 1;
    while (k > 0 && beats(score, tok, v[k - 1], id[k - 1])) {
      v[k] = v[k - 1];
      id[k] = id[k - 1];
      --k;
    }
    v[k] = score;
    id[k] = tok;
  }
  __syncthreads();
  if (nonfinite) {
    if (t < (int)a.k) {
      vals[(size_t)row * a.k + t] = -CUDART_INF_F;
      ids[(size_t)row * a.k + t] = 0xffffffffu;
    }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = ptr < TOPK ? v[ptr] : -CUDART_INF_F;
    hi[t] = ptr < TOPK ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0 && pick < (int)a.k) {
      vals[(size_t)row * a.k + pick] = hv[0];
      ids[(size_t)row * a.k + pick] = (uint32_t)hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

// tf_fn_df2_topk16 in two passes, the same picks. Pass 1, program (split, row) of 256 threads: the best TOPK of the
// split-th slice of the row's vocabulary into part [rows][TOPK_SPLITS][TOPK], in order. A logit below its warp's 16th
// largest lane maximum has 16 better logits, so only the rest enter the threads' lists; each warp takes TOPK picks of
// its lanes' lists and the first warp TOPK picks of the warps'. A nonfinite logit marks the slice: slot 0 id 0xffffffff.
extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16_part(
    const uint16_t* logits, TopkArgs a, float* part_v, uint32_t* part_i) {
  flashnext_pdl::enter();
  __shared__ float wv[8][TOPK];
  __shared__ int wi[8][TOPK];
  const int split = blockIdx.x, row = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (split >= TOPK_SPLITS || row >= (int)a.rows) return;
  const uint32_t per = ((a.vocab + TOPK_SPLITS - 1) / TOPK_SPLITS + 7) & ~7u;
  const uint32_t lo = min(a.vocab, split * per), hi = min(a.vocab, lo + per);
  const uint16_t* x = logits + (size_t)row * a.stride;
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) { v[k] = -CUDART_INF_F; id[k] = 0x7fffffff; }
  int bad = 0;
  const uint32_t tail = (reinterpret_cast<uintptr_t>(x + lo) & 15) == 0 ? lo + ((hi - lo) & ~7u) : lo;
  for (uint32_t base = lo; base < tail; base += TOPK_BATCH * 256 * 8) {
    uint4 raw[TOPK_BATCH];
#pragma unroll
    for (int b = 0; b < TOPK_BATCH; ++b) {
      const uint32_t tok = base + (b * 256 + t) * 8;
      raw[b] = tok < tail ? *reinterpret_cast<const uint4*>(x + tok) : make_uint4(0u, 0u, 0u, 0u);
    }
    float most = -CUDART_INF_F;
#pragma unroll
    for (int b = 0; b < TOPK_BATCH; ++b) {
      if (base + (b * 256 + t) * 8 >= tail) continue;
      const uint32_t w[4] = {raw[b].x, raw[b].y, raw[b].z, raw[b].w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint16_t r = (uint16_t)(w[e / 2] >> (16 * (e % 2)));
        if ((r & 0x7f80u) == 0x7f80u) bad = 1;
        else most = fmaxf(most, bf(r));
      }
    }
    const float floor = warp_sixteenth(most);
#pragma unroll
    for (int b = 0; b < TOPK_BATCH; ++b) {
      const uint32_t tok = base + (b * 256 + t) * 8;
      if (tok >= tail) continue;
      const uint32_t w[4] = {raw[b].x, raw[b].y, raw[b].z, raw[b].w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint16_t r = (uint16_t)(w[e / 2] >> (16 * (e % 2)));
        if ((r & 0x7f80u) != 0x7f80u && !(bf(r) < floor)) insert(v, id, bf(r), (int)(tok + e));
      }
    }
  }
  for (uint32_t tok = tail + t; tok < hi; tok += 256) consider(v, id, x[tok], (int)tok, bad);
  float* pv = part_v + ((size_t)row * TOPK_SPLITS + split) * TOPK;
  uint32_t* pi = part_i + ((size_t)row * TOPK_SPLITS + split) * TOPK;
  if (__syncthreads_or(bad)) {
    if (t == 0) { pv[0] = -CUDART_INF_F; pi[0] = 0xffffffffu; }
    return;
  }
  float mine_v = -CUDART_INF_F;
  int mine_i = 0x7fffffff;
#pragma unroll 1
  for (int pick = 0; pick < TOPK; ++pick) {  // lane k keeps the warp's k-th best
    float bv = v[0];
    int bi = id[0];
    warp_best(bv, bi);
    if (lane == pick) { mine_v = bv; mine_i = bi; }
    if (id[0] == bi) pop(v, id);
  }
  if (lane < TOPK) { wv[warp][lane] = mine_v; wi[warp][lane] = mine_i; }
  __syncthreads();
  if (warp != 0) return;
  float c[4];
  int ci[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) { c[j] = wv[lane >> 2][(lane & 3) * 4 + j]; ci[j] = wi[lane >> 2][(lane & 3) * 4 + j]; }
#pragma unroll 1
  for (int pick = 0; pick < TOPK; ++pick) {
    float bv = c[0];
    int bi = ci[0];
    warp_best(bv, bi);
    if (lane == pick) { mine_v = bv; mine_i = bi; }
    if (ci[0] == bi) pop(c, ci);
  }
  if (lane < TOPK) { pv[lane] = mine_v; pi[lane] = (uint32_t)mine_i; }
}

// Pass 2, program (row) of one warp: lane s holds split s's TOPK, in order, and the warp takes TOPK picks of the
// lanes' heads (ties to the lower id). A marked split marks the row: -inf and 0xffffffff ids, as tf_fn_df2_topk16.
extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_topk16_merge(
    const float* part_v, const uint32_t* part_i, TopkArgs a, float* vals,
    uint32_t* ids) {
  flashnext_pdl::enter();
  static_assert(TOPK_SPLITS == 32, "a split a lane");
  const int row = blockIdx.x, lane = threadIdx.x;
  if (row >= (int)a.rows) return;
  const float* pv = part_v + ((size_t)row * TOPK_SPLITS + lane) * TOPK;
  const uint32_t* pi = part_i + ((size_t)row * TOPK_SPLITS + lane) * TOPK;
  if (__any_sync(0xffffffffu, pi[0] == 0xffffffffu)) {
    if ((uint32_t)lane < a.k) { vals[(size_t)row * a.k + lane] = -CUDART_INF_F; ids[(size_t)row * a.k + lane] = 0xffffffffu; }
    return;
  }
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int q = 0; q < TOPK / 4; ++q) {
    const float4 fv = reinterpret_cast<const float4*>(pv)[q];
    const uint4 iv = reinterpret_cast<const uint4*>(pi)[q];
    v[4 * q] = fv.x; v[4 * q + 1] = fv.y; v[4 * q + 2] = fv.z; v[4 * q + 3] = fv.w;
    id[4 * q] = (int)iv.x; id[4 * q + 1] = (int)iv.y; id[4 * q + 2] = (int)iv.z; id[4 * q + 3] = (int)iv.w;
  }
  float mine_v = -CUDART_INF_F;
  int mine_i = 0x7fffffff;
#pragma unroll 1
  for (int pick = 0; pick < TOPK; ++pick) {
    float bv = v[0];
    int bi = id[0];
    warp_best(bv, bi);
    if (lane == pick) { mine_v = bv; mine_i = bi; }
    if (id[0] == bi) pop(v, id);
  }
  if (lane < TOPK && (uint32_t)lane < a.k) { vals[(size_t)row * a.k + lane] = mine_v; ids[(size_t)row * a.k + lane] = (uint32_t)mine_i; }
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk(
    const float* uv, const uint32_t* ui, const uint16_t* h,
    const uint16_t* A, const uint16_t* B, WalkArgs a, uint32_t* seq) {
  flashnext_pdl::enter();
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
        if (isfinite(s) && s > best) {
          best = s;
          best_id = cand;
        }
      }
      prev = best_id;
      seq[1 + e] = prev;
    }
    __syncthreads();
  }
}
