// WP-K14e: 128-GRF MoE glue kernels (compact 128-pair tiles, coalesced gather v2, 128-GRF combines). Builds with
// -DFN_SHAPE=35|125 -cl-mad-enable at 128 GRF (-cl-intel-128-GRF-per-thread). The math is bit-identical to
// fn_prefill_fast.cl: fn_moe_compact128 is fn_moe_compact64 with 128-pair tiles (uint2 entries, no 16-bit field
// overflow up to 8192 * 10 = 81920 pairs), fn_moe_gather_q8_v2 gathers the same rows with coalesced copies, and the
// combines keep the exact ascending-slot fma chain of fn_moe_combine with all FN_TOPK loads out before the fma.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#ifndef FN_MOE_ISHARD
#define FN_MOE_ISHARD 1
#endif
#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_D 2048
#define FN_WIDE 8192
#define FN_LOW 256
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_WIDE_GROUPS 256
#define FN_LOW_GROUPS 8
#define FN_MOE_W (512 / FN_MOE_ISHARD)
#define FN_MOE_TILES (FN_MOE_W / 16)
#define FN_MOE_GROUPS (FN_MOE_W / 32)
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_WIDE_GROUPS 320
#define FN_LOW_GROUPS 10
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#else
#error "Unsupported FN_SHAPE"
#endif

// EXP_GRP128 entry of fn_moe_compact128 (uint2): x = first pair p0 (plain uint, no overflow at 81920 pairs), y =
// le << 16 | pairs m (1..128). Accessors mirror the G64_ ones of fn_prefill_fast.cl.
#define G128_LE(v) ((int)(((v).y >> 16) & 0xFFFFu))
#define G128_M(v) ((int)(((v).y) & 0xFFFFu))
#define G128_P0(v) ((int)((v).x))

// Element (row, 16 gt) of the XB layout; part t is t MS 16 further (fn_prefill_fast.cl Q8_XB).
#define Q8_XB(row, gt, MS) (((long)(gt) * 4 * (MS) + (row)) * 16)

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }

// ===============================================================================================================
// fn_moe_compact128: expert compaction into 128-pair tiles. The same SLM scan as fn_moe_compact64 (atomic count per
// expert, one sub-group scan of the expert and tile totals, then each row's pairs in ascending slot order). Grid:
// (1), WG = 256. ACTIVE and ROW_LIST keep the fn_moe_compact64 layout; N_ACT = (tiles, pairs).
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_moe_compact128(global const int *PICK, global int *ACTIVE, global uint2 *EXP_GRP128,
                                   global int *N_ACT, global int *ROW_LIST, int R, int first_e, int local_e) {
  local int e_cnt[FN_EXPERTS];
  local int e_cur[FN_EXPERTS];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (int e = tid; e < FN_EXPERTS; e += 256) e_cnt[e] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) atomic_inc(&e_cnt[le]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    c[i] = e < local_e ? e_cnt[e] : 0;
    cs += c[i];
    gs += (c[i] + 127) >> 7;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < 16; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    if (c[i] > 0) {
      e_cur[e] = p0;
      for (int t = 0; t * 128 < c[i]; t++) {
        const uint mt = (uint)min(128, c[i] - t * 128);
        EXP_GRP128[g0 + t] = (uint2)((uint)(p0) + (uint)t * 128u, ((uint)e << 16) | mt);
      }
      g0 += (c[i] + 127) >> 7;
      p0 += c[i];
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    int rc = 0;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) {
        const int pair = atomic_inc(&e_cur[le]);
        ACTIVE[pair] = (r << 14) | (s << 10) | le;
        ROW_LIST[(long)r * FN_SLOTS + rc++] = pair;
      }
    }
    ROW_LIST[(long)r * FN_SLOTS + rc] = -1;
  }
}

// fn_moe_gather_q8_v2: GQ, GS, GB (scratch of ms_out rows) row p = XQ, XS, XB row of pair p's token, for the
// N_ACT[1] pairs, K = FN_D. One work-group covers 8 consecutive pairs: GQ copies are 32-thread strides of uint4
// (16 banks line up per 16 lanes, so every lane is a 16 B line write), GS threads write float8 stores (8 rows of
// one group are already consecutive), and GB lanes write the per-group xb tile per row. Grid: (ceil(pairs / 8)),
// WG = 256. One barrier: copying after the row list lands in SLM.
KERNEL(256) void fn_moe_gather_q8_v2(global const uchar *XQ, global const float *XS, global const ushort *XB,
                                    int ms_in, global const int *ACTIVE, global const int *N_ACT, global uchar *GQ,
                                    global float *GS, global ushort *GB, int ms_out) {
  const int p0 = (int)get_group_id(0) * 8;
  const int lid = (int)get_local_id(0);
  const int n_pairs = N_ACT[1];
  if (p0 >= n_pairs) return;
  local int r_slm[8];
  // Rows of all 8 pairs land in SLM (row 0 for missing pairs; the copies below never touch those rows).
  if (lid < 8 && p0 + lid < n_pairs) r_slm[lid] = (ACTIVE[p0 + lid] >> 14) & 0x3FFF;
  const bool full = p0 + 8 <= n_pairs;
  barrier(CLK_LOCAL_MEM_FENCE);
  // GQ: pair j copied by threads j * 32 .. j * 32 + 31 of the group; pairs past N_ACT[1] in a partial tail
  // work-group are skipped entirely, so no write escapes the initialized rows.
  {
    const int j = lid >> 5, t = lid & 31;
    if (full || j < n_pairs - p0) {
      const int row = (full || j < n_pairs - p0) ? r_slm[j] : 0;
      global const uint4 *src = (global const uint4 *)(XQ + (long)row * FN_D);
      global uint4 *dst = (global uint4 *)(GQ + (long)(p0 + j) * FN_D);
      for (int i = t; i < FN_D / 16; i += 32) dst[i] = src[i];
    }
  }
  // GS: the 8 rows of group g are consecutive in the pair scratch, but g rows are ms_out apart: one float8 store
  // per thread at GS[g * ms_out + p0] when the full 8-row block exists (one 32 B line per lane group), scalar.
  if (lid < FN_D_GROUPS) {
    if (full) {
      float8 s = (float8)(0);
      for (int k = 0; k < 8; k++) s[k] = XS[(long)lid * ms_in + r_slm[k]];
      vstore8(s, 0, GS + (long)lid * ms_out + p0);
    } else {
      for (int k = 0; k < 8 && k < n_pairs - p0; k++)
        GS[(long)lid * ms_out + p0 + k] = XS[(long)lid * ms_in + r_slm[k]];
    }
  }
  // GB: each subgroup owns one (part, 16-group tile) slice (t, gt). A full block is the same 128 contiguous
  // ushorts of XB (rows p0 .. p0 + 7 x 16 columns), so one block write per slice; the tail WG copies rows scalar.
  const int nt = FN_D_GROUPS >> 4;
  __attribute__((opencl_unroll_hint(1))) for (int idx = (lid >> 4); idx < 4 * nt; idx += 16) {
    const int t = idx / nt, gt = idx % nt;
    const long td_in = (long)t * ms_in * 16, td_out = (long)t * ms_out * 16;
    const long gb0 = (long)gt * 4 * ms_out * 16 + td_out;
    if (full) {
      // block_write_us8: v[k] of lane lands at ptr[k * 16 + lane], the XB element layout (row stride 16).
      ushort8 v = (ushort8)(0);
      const int lane = (int)get_sub_group_local_id();
      for (int k = 0; k < 8; k++) v[k] = *(global const ushort *)(XB + Q8_XB(r_slm[k], gt, ms_in) + td_in + lane);
      intel_sub_group_block_write_us8(GB + gb0 + (long)p0 * 16, v);
    } else {
      for (int k = 0; k < 8 && k < n_pairs - p0; k++) {
        const int col = (int)get_sub_group_local_id();
        global const ushort *src = XB + Q8_XB(r_slm[k], gt, ms_in) + td_in + col;
        global ushort *dst = GB + gb0 + (long)(p0 + k) * 16 + col;
        dst[0] = src[0];
      }
    }
  }
}

// fn_moe_combine_bf16_128: MoE combine in exact ascending slot order from BF16 routed outputs (2 columns a thread),
// all FN_TOPK MOE_DOWN loads issued before the fma chain. Bit-identical to fn_moe_combine_bf16. Grid:
// (FN_D / 256, R), WG = 128.
KERNEL(128) void fn_moe_combine_bf16_128(global const ushort *MOE_DOWN, global const float *SH_OUT,
                                        global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                        global float *OUT, int has_sh, int R) {
  const int col = (int)get_group_id(0) * 256 + (int)get_local_id(0) * 2;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  ushort2 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++)
    md[c] = vload2(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  float2 total = (float2)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const float2 v = (float2)(bf(md[c].s0), bf(md[c].s1));
    if (live[c]) total = fma(v, (float2)(w[c]), total);
  }
  if (has_sh) {
    const float2 sh = vload2(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float2)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore2(total, 0, OUT + (long)r * FN_D + col);
}

// fn_moe_combine_f32_128: MoE combine in exact ascending slot order from FP32 routed partials (FN_MOE_ISHARD > 1),
// same indexing and loads as fn_moe_combine_f32. Grid: (FN_D / 256, R), WG = 128.
KERNEL(128) void fn_moe_combine_f32_128(global const float *MOE_DOWN, global const float *SH_OUT,
                                       global const int *ACTIVE, global const int *ROW_LIST, global const float *WTS,
                                       global float *OUT, int has_sh, int R) {
  const int col = (int)get_group_id(0) * 256 + (int)get_local_id(0) * 2;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float2 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++)
    md[c] = vload2(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  float2 total = (float2)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    if (live[c]) total = fma(md[c], (float2)(w[c]), total);
  }
  if (has_sh) {
    const float2 sh = vload2(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float2)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore2(total, 0, OUT + (long)r * FN_D + col);
}
