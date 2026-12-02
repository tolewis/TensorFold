// WP-4A2 (TF_DFLASH2_FAST=1): faster copies of DFlash 2's block attention, residual norms and per-head norms. The
// shipped kernels in dflash2.cl and dspark.cl do not change; the drafter launches from this image only with the switch.
//
// - attn_fast: one work-group a (chunk, key/value head) for all eight block rows. Sub-group s owns block row s. The
//   work-group reads each key and value once into local memory, as contiguous 256-byte rows. It writes the same
//   partial layout as tf_ink2_dflash2_attention, but every row's chunks start at row 0's first context position.
// - merge_fast: merges all `chunks` partials of a row and skips a chunk with no live key (max -inf).
// - conv_residual_norm: the output convolution, its BF16 store rounding, the residual add and the RMS norm in one launch.
// - residual_norm_fast: dspark's residual norm with a parallel sum of squares.
// - block_qk_fast, context_kv_fast: a parallel per-head sum of squares and a table of the RoPE frequencies.
//
// Build with -cl-fp32-correctly-rounded-divide-sqrt and GRF 256.

#define DF_H 2304
#define DF_Q 4096
#define DF_KV 1024
#define DF_HEAD 128
#define DF_KVHEADS 8
#define DF_GROUPS 144
#define DF_GROUP 16
#define DF_DYN 576
#define DF_BLOCK 8
#define DF_EPS 1e-6f
#define DF_SCALE 0x1.6a09e6p-4f
#define DF_CHUNK 128
#define DF_TILE 16

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); } // round to nearest even
static inline float rbf(float f) { return bf2f(f2bf(f)); }

// The first context row a block row at position committed + row sees: the window is 2,048 positions.
static inline uint df_first(uint from, uint committed, uint row) {
  const uint low = committed + row > 2047u ? committed + row - 2047u : 0u;
  return max(from, low);
}

// 10000^(-p / 64) for p = 0 .. 63, each the FP32 value nearest the exact one.
constant float df_inv_freq[64] = {
    0x1p+0f, 0x1.bb5faep-1f, 0x1.7ff222p-1f, 0x1.4c7bcp-1f, 0x1.1feb34p-1f, 0x1.f2a79ep-2f, 0x1.afd136p-2f, 0x1.75f034p-2f,
    0x1.43d136p-2f, 0x1.186a08p-2f, 0x1.e5a848p-3f, 0x1.a48fdap-3f, 0x1.6c310ep-3f, 0x1.3b608p-3f, 0x1.111aeep-3f, 0x1.d8ffaap-4f,
    0x1.99999ap-4f, 0x1.62b2fp-4f, 0x1.33281cp-4f, 0x1.09fc9ap-4f, 0x1.ccab86p-5f, 0x1.8eec7ep-5f, 0x1.59742ap-5f, 0x1.2b269p-5f,
    0x1.030dc4p-5f, 0x1.c0a9a4p-6f, 0x1.8486ap-6f, 0x1.507316p-6f, 0x1.235a72p-6f, 0x1.f89a66p-7f, 0x1.b4f7e2p-7f, 0x1.7a6622p-7f,
    0x1.47ae14p-7f, 0x1.1bc25ap-7f, 0x1.eb736p-8f, 0x1.a99428p-8f, 0x1.708938p-8f, 0x1.3f2398p-8f, 0x1.145ceep-8f, 0x1.dea41ap-9f,
    0x1.9e7c6ep-9f, 0x1.66ee1ep-9f, 0x1.36d21ap-9f, 0x1.0d28dep-9f, 0x1.d22a5p-10f, 0x1.93aeb8p-10f, 0x1.5d931cp-10f, 0x1.2eb81cp-10f,
    0x1.0624dep-10f, 0x1.c603c4p-11f, 0x1.892918p-11f, 0x1.547686p-11f, 0x1.26d42cp-11f, 0x1.fe9f5ap-12f, 0x1.ba2e4cp-12f, 0x1.7ee9aep-12f,
    0x1.4b96bep-12f, 0x1.1f24e4p-12f, 0x1.f15028p-13f, 0x1.aea7cap-13f, 0x1.74eea6p-13f, 0x1.42f22ep-13f, 0x1.17a8e4p-13f, 0x1.e459c6p-14f,
};

// Block attention, first pass, for all eight rows. Key j (0 .. count0 - 1) of the shared stream is the context row at
// position first0 + j for j < retained0, else block key j - retained0. Row r sees key j iff j >= first_r - first0.
// part[(row * 8 + kv) * chunks + chunk] holds m[4], l[4], o[4][128]; a chunk with no live key for a row holds -inf, 0, 0.
KERNEL(128) void tf_ink2_dflash2_attn_fast(global const ushort *q, global const ushort *block_k, global const ushort *block_v,
                                           global const ushort *context_k, global const ushort *context_v, global float *part,
                                           uint committed, uint ring, uint from, uint chunks) {
  const uint chunk = get_group_id(0), kv = get_group_id(1);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint row = sg;
  const uint first0 = df_first(from, committed, 0u);
  const uint retained0 = committed > first0 ? committed - first0 : 0u;
  const uint count0 = retained0 + DF_BLOCK;
  const uint skip = df_first(from, committed, row) - first0;
  const uint start = chunk * DF_CHUNK;
  const uint len = min((uint)DF_CHUNK, count0 - min(count0, start));
  local ushort ks[DF_TILE][DF_HEAD];
  local ushort vs[DF_TILE][DF_HEAD];

  float qr[4][8], o[4][8], m[4], l[4];
  for (uint a = 0; a < 4; ++a) {
    for (uint k = 0; k < 8; ++k) {
      qr[a][k] = bf2f(q[row * DF_Q + (kv * 4 + a) * DF_HEAD + k * 16 + lane]);
      o[a][k] = 0.0f;
    }
    m[a] = -INFINITY;
    l[a] = 0.0f;
  }

  for (uint base = 0; base < len; base += DF_TILE) {
    const uint n = min((uint)DF_TILE, len - base);
    // sub-group s loads keys 2s and 2s + 1 of the tile: 16 lanes of 16 bytes, one 256-byte row each
    for (uint e = 0; e < 2; ++e) {
      const uint u = sg * 2 + e;
      if (u < n) {
        const uint j = start + base + u;
        const ulong at = j < retained0 ? (ulong)((first0 + j) % ring) * DF_KV + kv * DF_HEAD : (ulong)(j - retained0) * DF_KV + kv * DF_HEAD;
        global const ushort *kp = j < retained0 ? context_k : block_k;
        global const ushort *vp = j < retained0 ? context_v : block_v;
        vstore8(vload8(0, kp + at + lane * 8), 0, &ks[u][lane * 8]);
        vstore8(vload8(0, vp + at + lane * 8), 0, &vs[u][lane * 8]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // the tile's live keys for this row: u in [lo, n)
    const uint lo = skip > start + base ? min(n, skip - start - base) : 0u;
    if (lo < n) {
      // pass A: lane u keeps key u's score
      float mine[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
      for (uint u = lo; u < n; ++u) {
        float kf[8];
        for (uint k = 0; k < 8; ++k) kf[k] = bf2f(ks[u][k * 16 + lane]);
        for (uint a = 0; a < 4; ++a) {
          float dot = 0.0f;
          for (uint k = 0; k < 8; ++k) dot += qr[a][k] * kf[k];
          const float s = sub_group_reduce_add(dot) * DF_SCALE;
          if (lane == u) mine[a] = s;
        }
      }
      // one rescale a tile, then each lane's exponential at once
      float p[4];
      for (uint a = 0; a < 4; ++a) {
        const float tmax = sub_group_reduce_max(mine[a]);
        const float nm = fmax(m[a], tmax);
        const float alpha = m[a] == -INFINITY ? 0.0f : exp(m[a] - nm);
        l[a] *= alpha;
        for (uint k = 0; k < 8; ++k) o[a][k] *= alpha;
        m[a] = nm;
        p[a] = mine[a] == -INFINITY ? 0.0f : exp(mine[a] - nm);
        l[a] += sub_group_reduce_add(p[a]);
      }
      // pass B: the weighted values
      for (uint u = lo; u < n; ++u) {
        float vf[8];
        for (uint k = 0; k < 8; ++k) vf[k] = bf2f(vs[u][k * 16 + lane]);
        for (uint a = 0; a < 4; ++a) {
          const float w = sub_group_broadcast(p[a], u);
          for (uint k = 0; k < 8; ++k) o[a][k] += w * vf[k];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  global float *out = part + ((ulong)(row * DF_KVHEADS + kv) * chunks + chunk) * 520;
  if (lane < 4) {
    const float mm = lane == 0 ? m[0] : lane == 1 ? m[1] : lane == 2 ? m[2] : m[3];
    const float ll = lane == 0 ? l[0] : lane == 1 ? l[1] : lane == 2 ? l[2] : l[3];
    out[lane] = mm;
    out[4 + lane] = ll;
  }
  for (uint a = 0; a < 4; ++a) {
    for (uint k = 0; k < 8; ++k) out[8 + a * DF_HEAD + k * 16 + lane] = o[a][k];
  }
}

#pragma OPENCL FP_CONTRACT OFF

// Second pass: one (row, query head) a work-group merges all `chunks` partials, BF16 out [row][4096]. A chunk with no
// live key for the row (max -inf) is skipped.
KERNEL(128) void tf_ink2_dflash2_merge_fast(global const float *part, global ushort *out, uint committed, uint from, uint chunks) {
  const uint d = get_local_id(0);
  const uint row = get_group_id(0), h = get_group_id(1), kv = h / 4, a = h % 4;
  global const float *base = part + (ulong)(row * DF_KVHEADS + kv) * chunks * 520;
  float mx = -INFINITY;
  for (uint c = 0; c < chunks; ++c) mx = fmax(mx, base[(ulong)c * 520 + a]);
  float den = 0.0f, value = 0.0f;
  for (uint c = 0; c < chunks; ++c) {
    const float mc = base[(ulong)c * 520 + a];
    if (mc == -INFINITY) continue;
    const float w = exp(mc - mx);
    den += w * base[(ulong)c * 520 + 4 + a];
    value += w * base[(ulong)c * 520 + 8 + a * DF_HEAD + d];
  }
  out[row * DF_Q + h * DF_HEAD + d] = f2bf(value / den);
}

// The sum of a 256-thread work-group's values, the same in every thread: sub-groups, then 16 partials in order.
static inline float sum256(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0.0f;
  for (uint i = 0; i < 16; ++i) total += red[i];
  return total;
}

// The sum of a 128-thread work-group's values, the same in every thread: sub-groups, then 8 partials in order.
static inline float sum128(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += red[i];
  return total;
}

// One row a work-group: c = bf16(two-tap causal conv of x), sigma = c + residual, new_residual = bf16(sigma),
// normalized = bf16(sigma * rms_scale * weight). The same values as dflash2 conv, then dspark residual_norm (init 0).
KERNEL(256) void tf_ink2_dflash2_conv_residual_norm(global const ushort *x, global const ushort *dyn, global const ushort *base,
                                                    global const ushort *residual, global const ushort *weight,
                                                    global ushort *new_residual, global ushort *normalized) {
  const uint row = get_group_id(0), t = get_local_id(0);
  local float red[16];
  float sigma[9];
  float sq = 0.0f;
  for (uint n = 0; n < 9; ++n) {
    const uint d = n * 256 + t, g = d / DF_GROUP;
    float sum = 0.0f;
    for (uint off = 0; off < 2; ++off) {
      if ((row & 7u) < off) continue;
      const float k = bf2f(base[off * DF_H + d]) + bf2f(dyn[row * DF_DYN + off * DF_GROUPS + g]);
      sum += k * bf2f(x[(row - off) * DF_H + d]);
    }
    sigma[n] = rbf(sum) + bf2f(residual[row * DF_H + d]);
    sq += sigma[n] * sigma[n];
  }
  const float scale = 1.0f / sqrt(sum256(sq, red) / (float)DF_H + DF_EPS);
  for (uint n = 0; n < 9; ++n) {
    const uint d = n * 256 + t, at = row * DF_H + d;
    new_residual[at] = f2bf(sigma[n]);
    normalized[at] = f2bf(sigma[n] * scale * bf2f(weight[d]));
  }
}

// dspark residual_norm with a parallel sum of squares: sigma = x (init) or x + residual. Each thread reads its columns
// before it writes them, so new_residual may alias residual or x.
KERNEL(256) void tf_ink2_dflash2_residual_norm_fast(global const ushort *x, global const ushort *residual, global const ushort *weight,
                                                    global ushort *new_residual, global ushort *normalized, uint init) {
  const uint row = get_group_id(0), t = get_local_id(0);
  local float red[16];
  float sigma[9];
  float sq = 0.0f;
  for (uint n = 0; n < 9; ++n) {
    const uint at = row * DF_H + n * 256 + t;
    sigma[n] = init ? bf2f(x[at]) : bf2f(x[at]) + bf2f(residual[at]);
    sq += sigma[n] * sigma[n];
  }
  const float scale = 1.0f / sqrt(sum256(sq, red) / (float)DF_H + DF_EPS);
  for (uint n = 0; n < 9; ++n) {
    const uint d = n * 256 + t, at = row * DF_H + d;
    new_residual[at] = f2bf(sigma[n]);
    normalized[at] = f2bf(sigma[n] * scale * bf2f(weight[d]));
  }
}

// Per-head RMS norm with a learned weight, then rotate-half RoPE: dflash2 block_qk with a parallel norm.
KERNEL(128) void tf_ink2_dflash2_block_qk_fast(global const ushort *q_raw, global const ushort *k_raw, global const ushort *q_weight,
                                               global const ushort *k_weight, global ushort *q, global ushort *k, uint base) {
  const uint group = get_group_id(0), d = get_local_id(0);
  const uint row = group / 40, work = group % 40;
  const bool query = work < 32;
  const uint h = query ? work : work - 32;
  global const ushort *raw = query ? q_raw + row * DF_Q + h * DF_HEAD : k_raw + row * DF_KV + h * DF_HEAD;
  global const ushort *weight = query ? q_weight : k_weight;
  local float red[8];
  const float xd = bf2f(raw[d]);
  const float scale = 1.0f / sqrt(sum128(xd * xd, red) / (float)DF_HEAD + DF_EPS);
  const uint partner = d < 64 ? d + 64 : d - 64;
  const float x = rbf(xd * scale * bf2f(weight[d]));
  const float other = rbf(bf2f(raw[partner]) * scale * bf2f(weight[partner]));
  const float angle = (float)(base + row) * df_inv_freq[d % 64];
  const float cs = cos(angle), sn = sin(angle);
  const float rotated = d < 64 ? x * cs - other * sn : other * sn + x * cs;
  if (query) q[row * DF_Q + h * DF_HEAD + d] = f2bf(rotated);
  else k[row * DF_KV + h * DF_HEAD + d] = f2bf(rotated);
}

// Committed rows' context keys (norm, RoPE) and values into the ring: dflash2 context_kv with a parallel norm.
KERNEL(128) void tf_ink2_dflash2_context_kv_fast(global const ushort *k_raw, global const ushort *v_raw, global const ushort *weight,
                                                 global ushort *keys, global ushort *values, uint base, uint ring) {
  const uint group = get_group_id(0), d = get_local_id(0);
  const uint row = group / DF_KVHEADS, h = group % DF_KVHEADS;
  local float red[8];
  const uint src = row * DF_KV + h * DF_HEAD;
  const float xd = bf2f(k_raw[src + d]);
  const float scale = 1.0f / sqrt(sum128(xd * xd, red) / (float)DF_HEAD + DF_EPS);
  const uint position = base + row;
  const uint at = (position % ring) * DF_KV + h * DF_HEAD + d;
  const uint partner = d < 64 ? d + 64 : d - 64;
  const float x = rbf(xd * scale * bf2f(weight[d]));
  const float other = rbf(bf2f(k_raw[src + partner]) * scale * bf2f(weight[partner]));
  const float angle = (float)position * df_inv_freq[d % 64];
  const float cs = cos(angle), sn = sin(angle);
  keys[at] = f2bf(d < 64 ? x * cs - other * sn : other * sn + x * cs);
  values[at] = v_raw[src + d];
}
