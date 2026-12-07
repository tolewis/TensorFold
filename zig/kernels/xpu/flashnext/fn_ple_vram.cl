// WP-K12b: Opt-In Sharded VRAM PLE gather + dequant kernels (128 GRF, SIMD16).
// Bit-exact port of xpu_ple.zig:lastIds + Hash.locate + dequantRow.
#pragma OPENCL FP_CONTRACT OFF

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf(ushort u) { return as_float((uint)u << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }

typedef struct {
  long sizes[64];
  long offsets[64];
  long mult[8];
  long starts[129];
  long eos;
  ulong w_off[128];
  ulong sb_off[128];
  int slab_idx[128];
  float w_scale;
  int n;
  int per;
  int heads;
  int dh;
  int shards;
  int shard_lo;
  int shard_hi;
} PleHashParams;

// Compute global PLE table row ID for (row, head) matching xpu_ple.zig:lastIds.
static inline long ple_compute_row_id(
    global const int *ids,
    global const long *hist,
    global const PleHashParams *p,
    int row,
    int head) {
  const int n = p->n;
  const int hlen = n - 1;
  const long eos = p->eos;

  long seq[8];
  for (int i = 0; i < hlen; i++) {
    int src_row = row - (hlen - i);
    seq[i] = (src_row >= 0) ? (long)ids[src_row] : hist[i + row];
  }
  seq[hlen] = (long)ids[row];

  long acc = -1;
  long before_last = -1;
  for (int i = 0; i < n; i++) {
    if (i == hlen) before_last = acc;
    if (seq[i] == eos) acc = (long)i;
  }

  const long pos = (long)(n - 1);
  const long in_segment = pos - (before_last + 1);
  long shifted[8];
  for (int shift = 0; shift < n; shift++) {
    long source = pos - (long)shift;
    long taken = seq[source > 0 ? (int)source : 0];
    int keep = (in_segment >= (long)shift) && (source >= 0);
    shifted[shift] = keep ? taken : eos;
  }

  const int ngram = 2 + (head / p->per);
  long mixed = (long)((ulong)shifted[0] * (ulong)p->mult[0]);
  for (int k = 1; k < ngram; k++) {
    mixed ^= (long)((ulong)shifted[k] * (ulong)p->mult[k]);
  }
  long sz = p->sizes[head];
  long rem = mixed % sz;
  if (rem < 0) rem += sz;
  return rem + p->offsets[head];
}

// Binary search starts[0..shards] matching xpu_ple.zig:Hash.locate.
static inline int ple_locate_shard(global const PleHashParams *p, long row_id, long *local_out) {
  int lo = 0;
  int hi = p->shards;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (p->starts[mid] <= row_id) lo = mid;
    else hi = mid;
  }
  *local_out = row_id - p->starts[lo];
  return lo;
}

static inline void ple_dequant_head(
    int lid,
    int shard,
    long local_row,
    global const PleHashParams *p,
    global const uchar *w_slab0,
    global const uchar *w_slab1,
    global const uchar *w_slab2,
    global const uchar *w_slab3,
    global const uchar *s_slab0,
    global const uchar *s_slab1,
    global const uchar *s_slab2,
    global const uchar *s_slab3,
    global const uchar *b_slab0,
    global const uchar *b_slab1,
    global const uchar *b_slab2,
    global const uchar *b_slab3,
    global void *out_ptr,
    long out_base,
    int out_is_f32) {
  const int dh = p->dh;
  if (shard < p->shard_lo || shard >= p->shard_hi) {
    if (out_is_f32) {
      global float *out_f = (global float *)out_ptr;
      for (int d = lid; d < dh; d += 128) out_f[out_base + d] = 0.0f;
    } else {
      global ushort *out_b = (global ushort *)out_ptr;
      for (int d = lid; d < dh; d += 128) out_b[out_base + d] = (ushort)0;
    }
    return;
  }

  const int si = p->slab_idx[shard];
  global const uchar *wb = (si == 0) ? w_slab0 : (si == 1) ? w_slab1 : (si == 2) ? w_slab2 : w_slab3;
  global const uchar *sb = (si == 0) ? s_slab0 : (si == 1) ? s_slab1 : (si == 2) ? s_slab2 : s_slab3;
  global const uchar *bb = (si == 0) ? b_slab0 : (si == 1) ? b_slab1 : (si == 2) ? b_slab2 : b_slab3;

  const ulong words = (ulong)(dh >> 3);
  const ulong groups = (ulong)(dh >> 5);
  global const uint *w_row = (global const uint *)(wb + p->w_off[shard] + (ulong)local_row * words * 4UL);
  global const ushort *s_row = (global const ushort *)(sb + p->sb_off[shard] + (ulong)local_row * groups * 2UL);
  global const ushort *b_row = (global const ushort *)(bb + p->sb_off[shard] + (ulong)local_row * groups * 2UL);
  const float w_scale = p->w_scale;

  for (int d = lid; d < dh; d += 128) {
    const int g = d >> 5;
    const uint word = w_row[d >> 3];
    const float q = (float)((word >> ((d & 7) << 2)) & 0xFU);
    const float scale = bf(s_row[g]);
    const float bias = bf(b_row[g]);
    const ushort raw = to_bf(q * scale + bias);
    const ushort val = (w_scale == 1.0f) ? raw : to_bf(bf(raw) * w_scale);
    if (out_is_f32) {
      ((global float *)out_ptr)[out_base + d] = bf(val);
    } else {
      ((global ushort *)out_ptr)[out_base + d] = val;
    }
  }
}

// Linear pass PLE gather: computes lastIds on GPU from ids[0..rows) + hist[0..n-1).
// Grid: (rows, heads, 1), WG: (128, 1, 1).
KERNEL(128) void fn_ple_gather_vram(
    global const int *ids,
    global const long *hist,
    global const PleHashParams *params,
    global const uchar *w_slab0,
    global const uchar *w_slab1,
    global const uchar *w_slab2,
    global const uchar *w_slab3,
    global const uchar *s_slab0,
    global const uchar *s_slab1,
    global const uchar *s_slab2,
    global const uchar *s_slab3,
    global const uchar *b_slab0,
    global const uchar *b_slab1,
    global const uchar *b_slab2,
    global const uchar *b_slab3,
    global void *out_ptr,
    int out_is_f32) {
  const int row = get_group_id(0);
  const int head = get_group_id(1);
  const int lid = get_local_id(0);

  local int l_shard;
  local long l_local_row;
  if (lid == 0) {
    long row_id = ple_compute_row_id(ids, hist, params, row, head);
    long local_row = 0;
    l_shard = ple_locate_shard(params, row_id, &local_row);
    l_local_row = local_row;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const long out_base = ((long)row * (long)params->heads + (long)head) * (long)params->dh;
  ple_dequant_head(
      lid, l_shard, l_local_row, params,
      w_slab0, w_slab1, w_slab2, w_slab3,
      s_slab0, s_slab1, s_slab2, s_slab3,
      b_slab0, b_slab1, b_slab2, b_slab3,
      out_ptr, out_base, out_is_f32);
}

// Precomputed-ID PLE gather (for tree verify passBodyTree and batched decode).
// ple_ids: [rows, heads] i64 global table row IDs.
// Grid: (rows, heads, 1), WG: (128, 1, 1).
KERNEL(128) void fn_ple_gather_ids_vram(
    global const long *ple_ids,
    global const PleHashParams *params,
    global const uchar *w_slab0,
    global const uchar *w_slab1,
    global const uchar *w_slab2,
    global const uchar *w_slab3,
    global const uchar *s_slab0,
    global const uchar *s_slab1,
    global const uchar *s_slab2,
    global const uchar *s_slab3,
    global const uchar *b_slab0,
    global const uchar *b_slab1,
    global const uchar *b_slab2,
    global const uchar *b_slab3,
    global void *out_ptr,
    int out_is_f32) {
  const int row = get_group_id(0);
  const int head = get_group_id(1);
  const int lid = get_local_id(0);

  local int l_shard;
  local long l_local_row;
  if (lid == 0) {
    long row_id = ple_ids[(long)row * (long)params->heads + (long)head];
    long local_row = 0;
    l_shard = ple_locate_shard(params, row_id, &local_row);
    l_local_row = local_row;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const long out_base = ((long)row * (long)params->heads + (long)head) * (long)params->dh;
  ple_dequant_head(
      lid, l_shard, l_local_row, params,
      w_slab0, w_slab1, w_slab2, w_slab3,
      s_slab0, s_slab1, s_slab2, s_slab3,
      b_slab0, b_slab1, b_slab2, b_slab3,
      out_ptr, out_base, out_is_f32);
}

// Convert f32 [n] -> bf16 [n] after spin AllReduce (TP > 1, rows <= 16).
// Grid: ((n + 255) / 256, 1, 1), WG: (256, 1, 1).
KERNEL(256) void fn_ple_f32_to_bf16(
    global const float *src,
    global ushort *dst,
    int n) {
  int i = get_global_id(0);
  if (i < n) dst[i] = to_bf(src[i]);
}
