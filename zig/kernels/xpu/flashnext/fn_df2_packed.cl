// WP-K15 DCBD Stage 3: Packed multi-stream DFlash2 proposal (XPU_DF2_PACKED=1, TP=1).
// Image flashnext_df2packed.bin: -cl-std=CL3.0 -cl-intel-128-GRF-per-thread -cl-mad-enable. Every kernel SIMD16, 128 GRF.
//
// Packs the proposal blocks of up to max_packed_slots streams into one batched table (Df2PackedMeta): every
// layer-0 embed, conv, QKV, attention, conv-resid-norm and walk runs once over the M_total rows (or N_draft draft
// rows after the trunk) instead of once per stream. Session isolation comes from the per-row slot tables: conv tap 1
// and every K/V ring pointer read META PK_OFF_ROW_LOCAL (must be >= 1) and PK_OFF_SLOT-ring addresses, never the
// previous batch's adjacent rows.
//
// Shapes match fn_dflash2.cl / fn_df2_fast.cl: hidden 2048, head 128, 16 query heads over 2 KV heads, conv taps 2,
// selector rank 256, top 16 candidates, a block of at most max_packed_rows rows (<= 16 per stream).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#define DF_D 2048
#define DF_HD 128
#define DF_NH 16
#define DF_KVH 2
#define DF_GQA 8
#define DF_KV 256
#define DF_QKV 2560
#define DF_DYN 512
#define DF_GROUPS 128
#define DF_CONV_G 16
#define DF_TAPS 2
#define DF_TOPK 16
#define DF_FAST_CH 32
#define DF_PART 136  // partial floats a (row, head, chunk): m, l, 6 pad, o[128]
#define DF_SCALE 0.12751743074f // log2(e) / sqrt(128)

// Byte offsets of the Df2PackedMeta fields, in i32 words (Zig @offsetOf / 4). Header: [0] slots, [1] rows,
// [2] drafts, [3] max_chunks, [4] fast_span, [5..7] 0.
#define PK_OFF_HEADER 0
#define PK_OFF_ROW_TOK 8
#define PK_OFF_ROW_SLOT 72
#define PK_OFF_ROW_LOCAL 136
#define PK_OFF_ROW_POS 200
#define PK_OFF_DRAFT_SRC_ROW 264
#define PK_OFF_SLOT_ROW_START 328
#define PK_OFF_SLOT_ROWS 336
#define PK_OFF_SLOT_ND 344
#define PK_OFF_SLOT_DRAFT_START 352
#define PK_OFF_SLOT_COMMITTED 360
#define PK_OFF_SLOT_FIRST 368
#define PK_OFF_SLOT_ANCHOR 376
#define PK_OFF_SLOT_OUT_SLOT 384
#define PK_OFF_SLOT_RING 392

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float8 bf8(ushort8 h) { return as_float8(convert_uint8(h) << 16); }
static inline ushort8 to_bf8(float8 f) {
  return (ushort8)(to_bf(f.s0), to_bf(f.s1), to_bf(f.s2), to_bf(f.s3), to_bf(f.s4), to_bf(f.s5), to_bf(f.s6), to_bf(f.s7));
}
static inline float8 rbf8(float8 f) { return bf8(to_bf8(f)); }

static inline float wg_sum256(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < 16; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

static inline void df_norm_row(float8 v, global const ushort *W, global ushort *y, float eps, local float *red) {
  const int lid = get_local_id(0);
  const float8 sq = v * v;
  const float ss = ((sq.s0 + sq.s1) + (sq.s2 + sq.s3)) + ((sq.s4 + sq.s5) + (sq.s6 + sq.s7));
  const float tot = wg_sum256(ss, red);
  const float inv = rsqrt(tot / (float)DF_D + eps);
  vstore8(to_bf8(bf8(vload8(lid, W)) * rbf8(v * inv)), lid, y);
}

// Subgroup-coalesced RMSNorm for block-read layout: subgroup sg owns channels b = sg * 128 .. b + 127,
// lane l holds channels b + j * 16 + l (j = 0..7). Matches intel_sub_group_block_{read,write}_us8.
static inline void df_norm_row_sg(float8 v, global const ushort *W, global ushort *y, int b, float eps,
                                  local float *red) {
  const float8 sq = v * v;
  const float ss = ((sq.s0 + sq.s1) + (sq.s2 + sq.s3)) + ((sq.s4 + sq.s5) + (sq.s6 + sq.s7));
  const float tot = wg_sum256(ss, red);
  const float inv = rsqrt(tot / (float)DF_D + eps);
  const float8 nw = bf8(intel_sub_group_block_read_us8(W + b));
  intel_sub_group_block_write_us8(y + b, to_bf8(nw * rbf8(v * inv)));
}

// Per-head RMSNorm and NeoX RoPE of one 128-wide head; lane l holds channels l + 16 j (j < 4: the first half).
static inline void df_norm_rope(global const ushort *src, global const ushort *W, global const float *INV, long pos,
                                float eps, float o[8]) {
  const int lane = get_sub_group_local_id();
  float x[8];
  float ss = 0.0f;
  for (int j = 0; j < 8; j++) {
    x[j] = bf(src[lane + 16 * j]);
    ss = fma(x[j], x[j], ss);
  }
  const float inv = rsqrt(sub_group_reduce_add(ss) / (float)DF_HD + eps);
  for (int j = 0; j < 8; j++) x[j] = rbf(bf(W[lane + 16 * j]) * rbf(x[j] * inv));
  for (int j = 0; j < 4; j++) {
    const float a = (float)pos * INV[lane + 16 * j];
    const float cs = rbf(cos(a)), sn = rbf(sin(a));
    o[j] = rbf(rbf(x[j] * cs) - rbf(x[j + 4] * sn));
    o[j + 4] = rbf(rbf(x[j + 4] * cs) + rbf(x[j] * sn));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1a: fused embed + layer-0 RMSNorm over the packed rows. Grid (M_total), WG 256. Row tok from the table.
KERNEL(256) void fn_df2_embed_norm_packed_bf16(global const ushort *E, global const ushort *NW, global const int *META,
                                              global ushort *X, global ushort *H, float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const int sg = get_sub_group_id();
  const int b = sg * 128;
  const long tok = META[PK_OFF_ROW_TOK + r];
  const ushort8 raw = intel_sub_group_block_read_us8(E + tok * DF_D + b);
  intel_sub_group_block_write_us8(X + r * DF_D + b, raw);
  df_norm_row_sg(bf8(raw), NW, H + r * DF_D, b, eps, red);
}

KERNEL(256) void fn_df2_embed_norm_packed_q4(global const uint *W, global const ushort *S, global const ushort *B,
                                            global const ushort *NW, global const int *META, global ushort *X,
                                            global ushort *H, float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const int lid = get_local_id(0);
  const long tok = META[PK_OFF_ROW_TOK + r];
  const uint w = W[tok * (DF_D / 8) + lid];
  const long g = tok * (DF_D / 32) + (lid >> 2);
  const float s = bf(S[g]);
  const float b = bf(B[g]);
  const float8 q = (float8)((float)(w & 15u), (float)((w >> 4) & 15u), (float)((w >> 8) & 15u),
                            (float)((w >> 12) & 15u), (float)((w >> 16) & 15u), (float)((w >> 20) & 15u),
                            (float)((w >> 24) & 15u), (float)((w >> 28) & 15u));
  const ushort8 raw = to_bf8(q * s + b);
  vstore8(raw, lid, X + r * DF_D);
  df_norm_row(bf8(raw), NW, H + r * DF_D, eps, red);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2a: conv(side=0) prepare over the packed rows. Grid (M_total), WG 256. Tap 1 skips the first row of a
// session (local_r == 0): no bleed from the previous stream's last row.
KERNEL(256) void fn_df2_conv0_packed(global const ushort *X, global const ushort *DYN, global const ushort *BASE,
                                     global const int *META, global ushort *Y) {
  const int r = get_group_id(0);
  const int sg = get_sub_group_id();
  const int b = sg * 128;
  const int g0 = sg * 8;
  const long dyn_row = (long)r * DF_DYN + g0;
  const long base_side = (long)b;
  const float8 v0 = bf8(intel_sub_group_block_read_us8(X + (long)r * DF_D + b));
  const float8 k0 = bf8(intel_sub_group_block_read_us8(BASE + base_side));
  const float8 dy0 = bf8(vload8(0, DYN + dyn_row));
  float8 o = rbf8(k0 * v0);
  o = rbf8(fma(dy0, v0, o));
  const int local_r = META[PK_OFF_ROW_LOCAL + r];
  if (r >= 1 && local_r >= 1) {
    const float8 v1 = bf8(intel_sub_group_block_read_us8(X + (long)(r - 1) * DF_D + b));
    const float8 k1 = bf8(intel_sub_group_block_read_us8(BASE + base_side + DF_D));
    const float8 dy1 = bf8(vload8(0, DYN + dyn_row + DF_GROUPS));
    o = rbf8(o + rbf8(k1 * v1));
    o = rbf8(fma(dy1, v1, o));
  }
  intel_sub_group_block_write_us8(Y + (long)r * DF_D + b, to_bf8(o));
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2b: fused conv(side=1) + residual add + RMSNorm over the packed rows. Grid (M_total), WG 256.
// Subgroup-coalesced block reads/writes match DCBD Stage 3 (DF_CONV_G = 16 == SIMD16: every lane in subgroup sg
// shares dy[j] across channels sg*128 + j*16 + lane). Tap 1 is strictly gated on r >= 1 && local_r >= 1.

KERNEL(256) void fn_df2_conv_res_norm_packed(global const ushort *AO, global const ushort *DYN, global const ushort *BASE,
                                            global const int *META, global ushort *X, global const ushort *NW,
                                            global ushort *H, float eps) {
  local float red[16];
  const int r = get_group_id(0);
  const int sg = get_sub_group_id();
  const int b = sg * 128;
  const int g0 = sg * 8;
  const long dyn_row = (long)r * DF_DYN + (long)(DF_TAPS * DF_GROUPS + g0);
  const long base_side = (long)DF_TAPS * DF_D + b;

  const float8 v0 = bf8(intel_sub_group_block_read_us8(AO + (long)r * DF_D + b));
  const float8 k0 = bf8(intel_sub_group_block_read_us8(BASE + base_side));
  const float8 dy0 = bf8(vload8(0, DYN + dyn_row));
  float8 o = rbf8(k0 * v0);
  o = rbf8(fma(dy0, v0, o));

  const int local_r = META[PK_OFF_ROW_LOCAL + r];
  if (r >= 1 && local_r >= 1) {
    const float8 v1 = bf8(intel_sub_group_block_read_us8(AO + (long)(r - 1) * DF_D + b));
    const float8 k1 = bf8(intel_sub_group_block_read_us8(BASE + base_side + DF_D));
    const float8 dy1 = bf8(vload8(0, DYN + dyn_row + DF_GROUPS));
    o = rbf8(o + rbf8(k1 * v1));
    o = rbf8(fma(dy1, v1, o));
  }

  const float8 xv = rbf8(bf8(intel_sub_group_block_read_us8(X + (long)r * DF_D + b)) + o);
  intel_sub_group_block_write_us8(X + (long)r * DF_D + b, to_bf8(xv));
  df_norm_row_sg(xv, NW, H + (long)r * DF_D, b, eps, red);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2c: the packed block's Q, K and V from QKV [rows, 2560]. Row r at position PK_OFF_ROW_POS[r]. Grid
// (M_total, 18). Outputs: QB [rows, 2048], KB and VB [rows, 256].

KERNEL(16) void fn_df2_block_qkv_packed(global const ushort *QKV, global const ushort *QNW, global const ushort *KNW,
                                        global const float *INV, global const int *META, global ushort *QB,
                                        global ushort *KB, global ushort *VB, float eps) {
  const long r = get_group_id(0);
  const int hh = get_group_id(1);
  const int lane = get_sub_group_local_id();
  float o[8];
  const long pos = META[PK_OFF_ROW_POS + r];
  if (hh < DF_NH) {
    df_norm_rope(QKV + r * DF_QKV + hh * DF_HD, QNW, INV, pos, eps, o);
    for (int j = 0; j < 8; j++) QB[r * DF_D + hh * DF_HD + lane + 16 * j] = to_bf(o[j]);
  } else {
    const int h = hh - DF_NH;
    df_norm_rope(QKV + r * DF_QKV + DF_D + h * DF_HD, KNW, INV, pos, eps, o);
    for (int j = 0; j < 8; j++) {
      const int d = lane + 16 * j;
      KB[r * DF_KV + h * DF_HD + d] = to_bf(o[j]);
      VB[r * DF_KV + h * DF_HD + d] = QKV[r * DF_QKV + DF_D + DF_KV + h * DF_HD + d];
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: register-Q GQA-8 CH=32 attention over the packed rows, each work-group reads the session's ring. Grid
// (2, M_total, max_chunks), WG 128 (8 sub-groups = 8 GQA query heads per KV head). nctx = committed - first,
// nk = nctx + (causal ? local_r + 1 : rows). Context keys j < nctx live iff pos - kpos < window; block keys live
// iff !causal || key delta <= local_r, always isolated (row_pos is the session's own committed + local_r).

KERNEL(128) void fn_df2_attend_fast_packed(global const ushort *QB, global const ushort *KB, global const ushort *VB,
                                          global const int *META, global ushort *OUT, global float *PART, int layer,
                                          int ring, int window, int causal) {
  const int kv = get_group_id(0), qi = get_group_id(1), chunk = get_group_id(2);
  const int tid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int head = kv * DF_GQA + sg;

  local ushort ks[DF_FAST_CH][DF_HD];
  local ushort vs[DF_FAST_CH][DF_HD];

  const float8 qreg = bf8(vload8(0, QB + (long)qi * DF_D + head * DF_HD + lane * 8)) * DF_SCALE;

  const long r = qi;
  const int s = META[PK_OFF_ROW_SLOT + r];
  const int local_r = META[PK_OFF_ROW_LOCAL + r];
  const long r_start = META[PK_OFF_SLOT_ROW_START + s];
  const int rows_s = META[PK_OFF_SLOT_ROWS + s];
  const int committed = META[PK_OFF_SLOT_COMMITTED + s];
  const int first = META[PK_OFF_SLOT_FIRST + s];
  const int qpos = META[PK_OFF_ROW_POS + r];  // committed + local_r
  const int nctx = committed - first;
  const int nk = nctx + (causal ? local_r + 1 : rows_s);
  const int max_chunks = META[PK_OFF_HEADER + 3];
  const int span = META[PK_OFF_HEADER + 4];

  // This session's K/V ring rows of `layer`.
  const ulong ring_addr = ((global const ulong *)(META + PK_OFF_SLOT_RING))[s];
  global const ushort *RK = (global const ushort *)ring_addr + (long)(layer * 2 + 0) * ring * DF_KV;
  global const ushort *RV = (global const ushort *)ring_addr + (long)(layer * 2 + 1) * ring * DF_KV;
  // This session's block K/V rows.
  global const ushort *KBs = KB + (long)r_start * DF_KV;
  global const ushort *VBs = VB + (long)r_start * DF_KV;

  const int start = chunk * span;
  const int len = min(span, nk - min(nk, start));

  float m = -INFINITY, l = 0.0f;
  float8 o = (float8)(0.0f);

  for (int base = 0; base < len; base += DF_FAST_CH) {
    for (int e = 0; e < 4; e++) {
      const int idx = tid + 128 * e;
      const int u = idx >> 4, part = idx & 15;
      const int j = start + base + u;
      ushort8 kk = (ushort8)(0), vv = (ushort8)(0);
      if (base + u < len) {
        if (j < nctx) {
          const long at = (long)((first + j) % ring) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, RK + at);
          vv = vload8(0, RV + at);
        } else {
          const long at = (long)(j - nctx) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, KBs + at);
          vv = vload8(0, VBs + at);
        }
      }
      vstore8(kk, 0, &ks[u][part * 8]);
      vstore8(vv, 0, &vs[u][part * 8]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float sc0 = -INFINITY;
    float sc1 = -INFINITY;
    for (int u = 0; u < 16; u++) {
      const int j = start + base + u;
      const bool live = (base + u < len) &&
                        (j < nctx ? (qpos - (first + j)) < window : (!causal || (j - nctx) <= local_r));
      if (live) {
        const float8 kv8 = bf8(vload8(0, &ks[u][lane * 8]));
        const float8 prod = qreg * kv8;
        const float part_sum = ((prod.s0 + prod.s1) + (prod.s2 + prod.s3)) + ((prod.s4 + prod.s5) + (prod.s6 + prod.s7));
        const float s = sub_group_reduce_add(part_sum);
        if (lane == u) sc0 = s;
      }
    }
    for (int u = 0; u < 16; u++) {
      const int j = start + base + 16 + u;
      const bool live = (base + 16 + u < len) &&
                        (j < nctx ? (qpos - (first + j)) < window : (!causal || (j - nctx) <= local_r));
      if (live) {
        const float8 kv8 = bf8(vload8(0, &ks[16 + u][lane * 8]));
        const float8 prod = qreg * kv8;
        const float part_sum = ((prod.s0 + prod.s1) + (prod.s2 + prod.s3)) + ((prod.s4 + prod.s5) + (prod.s6 + prod.s7));
        const float s = sub_group_reduce_add(part_sum);
        if (lane == u) sc1 = s;
      }
    }

    const float tmax = fmax(sub_group_reduce_max(sc0), sub_group_reduce_max(sc1));
    if (tmax != -INFINITY) {
      const float nm = fmax(m, tmax);
      const float alpha = m == -INFINITY ? 0.0f : native_exp2(m - nm);
      const float p0 = sc0 == -INFINITY ? 0.0f : native_exp2(sc0 - nm);
      const float p1 = sc1 == -INFINITY ? 0.0f : native_exp2(sc1 - nm);
      l = l * alpha + sub_group_reduce_add(p0) + sub_group_reduce_add(p1);
      o *= alpha;
      m = nm;
      for (int u = 0; u < 16; u++) {
        o = fma((float8)(sub_group_broadcast(p0, u)), bf8(vload8(0, &vs[u][lane * 8])), o);
      }
      for (int u = 0; u < 16; u++) {
        o = fma((float8)(sub_group_broadcast(p1, u)), bf8(vload8(0, &vs[16 + u][lane * 8])), o);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (max_chunks == 1) {
    const float8 v = l > 0.0f ? o / l : (float8)(0.0f);
    vstore8(to_bf8(v), 0, OUT + (long)qi * DF_D + head * DF_HD + lane * 8);
  } else {
    global float *out = PART + ((long)(qi * DF_NH + head) * max_chunks + chunk) * DF_PART;
    if (lane == 0) {
      out[0] = m;
      out[1] = l;
    }
    vstore8(o, 0, out + 8 + lane * 8);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4: gather the packed draft rows (the post-norm hidden rows the walk selects from) into DRAFT_H. Grid
// (N_draft), WG 256. Source row from the table: row_start[s] + 1 + j.

KERNEL(256) void fn_df2_gather_drafts(global const ushort *H, global const int *META, global ushort *DRAFT_H) {
  const long d = get_group_id(0);
  const int sg = get_sub_group_id();
  const int b = sg * 128;
  const int src_r = META[PK_OFF_DRAFT_SRC_ROW + d];
  intel_sub_group_block_write_us8(DRAFT_H + d * DF_D + b,
                                  intel_sub_group_block_read_us8(H + (long)src_r * DF_D + b));
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 5: the CandidateSelector walk, greedy, over the packed draft rows. Grid (num_slots), WG 256 (sub-group k
// candidate k), per work-group session s anchored at its slot anchor, writing OUT_ID / OUT_P at out_slot * 16.
// DCBD Stage 3 upgrade: computes rbf(PCB[pred] * HID[slot]) once across all 256 threads into SLM ph_s[256] (16x
// fewer global reads of PCB/HID), block-reads SCB[cand] via 2x intel_sub_group_block_read_us8 in exact lane+16*j
// order, caches cand_s[16] in SLM, guards pred/cand/isfinite, and breaks ties deterministically by lowest id.

KERNEL(256) void fn_df2_walk_packed(global const float *TV, global const int *TI, global const ushort *HID, global const ushort *PCB,
                                   global const ushort *SCB, global const int *META, int vocab, global int *OUT_ID,
                                   global float *OUT_P) {
  local float sc[DF_TOPK];
  local int cand_s[DF_TOPK];
  local float ph_s[256];
  local int pred_s;
  const int lid = get_local_id(0);
  const int k = get_sub_group_id(), lane = get_sub_group_local_id();
  const int s = get_group_id(0);
  const int d_start = META[PK_OFF_SLOT_DRAFT_START + s];
  const int nd = META[PK_OFF_SLOT_ND + s];
  const int anchor = META[PK_OFF_SLOT_ANCHOR + s];
  const int out_slot = META[PK_OFF_SLOT_OUT_SLOT + s];
  if (lid == 0) pred_s = anchor;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int e = 0; e < nd; e++) {
    const long pred = pred_s;
    const long slot = (long)(d_start + e);
    if (pred < 0 || pred >= vocab) {
      if (lid == 0) {
        OUT_ID[(long)out_slot * DF_TOPK + e] = (int)pred;
        OUT_P[(long)out_slot * DF_TOPK + e] = 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      continue;
    }
    ph_s[lid] = rbf(bf(PCB[pred * 256 + lid]) * bf(HID[slot * 256 + lid]));
    barrier(CLK_LOCAL_MEM_FENCE);

    const int cand = TI[slot * DF_TOPK + k];
    const float un = TV[slot * DF_TOPK + k];
    const bool valid = (cand >= 0 && cand < vocab) && isfinite(un);
    float acc = 0.0f;
    if (valid) {
      global const ushort *s_row = SCB + (long)cand * 256;
      const float8 s0 = bf8(intel_sub_group_block_read_us8(s_row));
      const float8 s1 = bf8(intel_sub_group_block_read_us8(s_row + 128));
      acc = fma(ph_s[lane +   0], s0.s0, acc);
      acc = fma(ph_s[lane +  16], s0.s1, acc);
      acc = fma(ph_s[lane +  32], s0.s2, acc);
      acc = fma(ph_s[lane +  48], s0.s3, acc);
      acc = fma(ph_s[lane +  64], s0.s4, acc);
      acc = fma(ph_s[lane +  80], s0.s5, acc);
      acc = fma(ph_s[lane +  96], s0.s6, acc);
      acc = fma(ph_s[lane + 112], s0.s7, acc);
      acc = fma(ph_s[lane + 128], s1.s0, acc);
      acc = fma(ph_s[lane + 144], s1.s1, acc);
      acc = fma(ph_s[lane + 160], s1.s2, acc);
      acc = fma(ph_s[lane + 176], s1.s3, acc);
      acc = fma(ph_s[lane + 192], s1.s4, acc);
      acc = fma(ph_s[lane + 208], s1.s5, acc);
      acc = fma(ph_s[lane + 224], s1.s6, acc);
      acc = fma(ph_s[lane + 240], s1.s7, acc);
    }
    const float dot = sub_group_reduce_add(acc);
    if (lane == 0) {
      const float tot = valid ? rbf(un + rbf(dot)) : -INFINITY;
      sc[k] = isfinite(tot) ? tot : -INFINITY;
      cand_s[k] = cand;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
      float best = -INFINITY;
      int best_id = -1;
      int bk = -1;
      for (int c = 0; c < DF_TOPK; c++) {
        const float v = sc[c];
        const int id = cand_s[c];
        if (id >= 0 && id < vocab && isfinite(v)) {
          if (bk < 0 || v > best || (v == best && id < best_id)) {
            best = v;
            best_id = id;
            bk = c;
          }
        }
      }
      int tok = (int)pred;
      float prob = 0.0f;
      if (bk >= 0) {
        float den = 0.0f;
        for (int c = 0; c < DF_TOPK; c++)
          if (cand_s[c] >= 0 && cand_s[c] < vocab && isfinite(sc[c])) den += exp(sc[c] - best);
        tok = best_id;
        prob = den > 0.0f ? (1.0f / den) : 0.0f;
      }
      OUT_ID[(long)out_slot * DF_TOPK + e] = tok;
      OUT_P[(long)out_slot * DF_TOPK + e] = prob;
      pred_s = tok;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}