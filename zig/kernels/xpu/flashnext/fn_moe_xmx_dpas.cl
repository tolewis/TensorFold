// DCBD Stage 4: Layer MoE Xe2 XMX `dpas` kernels for Intel Arc Pro B70 (`XPU_MOE_XMX_DPAS=1`), R = 1..48 rows.
// Image flashnext_moexmx / flashnext35_moexmx / flashnext35_moexmx_is2: -cl-std=CL3.0 -cl-intel-128-GRF-per-thread
// -cl-mad-enable. Every kernel: SIMD16, 128 GRF, 0 B register spill.
//
// Design (adapted from DCBD Stage 4 `dcbd_b70_xmx_dpas_moe_gate_up_m8` to TensorFold's packed 16-column Q4-G32
// tile layout and EXP_GRP / ACTIVE / N_ACT routing tables):
//   - `fn_moe_xmx_up_all_1` (R = 1): WG = 128 (8 sub-groups, 8-way split-K, 2 KiB SLM), fusing routed+shared
//     gate+up+SwiGLU. Each sub-group loads activations (al, ah) ONCE and computes `xs = dpas(al, ah, ONES_BF16)`
//     ONCE per K-group, sharing both across gate and up (50% fewer X loads, 25% fewer DPAS vs separate gate/up SGs)
//     while saturating B70's 2048 hardware thread slots at R = 1 (32 * 9 * 8 = 2304 threads).
//   - `fn_moe_xmx_up_all` (R = 2..48): WG = 128 (8 sub-groups = 8-way split-K, 8 KiB SLM = 100% occupancy on B70's
//     128 KiB SLM), fusing routed+shared gate+up+SwiGLU. Shares (al, ah) and `xs` across gate and up with specialized
//     1/2/4/8-row XMX DPAS tiles (routed, MU_KS=8) and 1/2/4-row XMX DPAS tiles (shared, SH_KS=16).
//   - `fn_moe_xmx_down_all` (R = 1..48): WG = 64 (4 sub-groups = 4 N-tiles), 0 B SLM, 0 barriers, fused routed down +
//     shared down in one launch (exact BF16 across R = 1..48).
//
// Bit-exactness & row invariance:
//   Every kernel accumulates K in the exact chunk left-fold order of `fn_q4_fast.cl` (MU_KS=8 chunks of 2*QB for
//   routed up, SH_KS=16 chunks of QB for shared up, MD_KS=4/ISHARD chunks of QB for routed down, sh_ks chunks for
//   shared down). Because Xe2 `dpas` row r of M=4 and M=8 equals M=1 bit for bit, outputs match `XPU_FAST_Q4=1` /
//   `XPU_FUSE_STEP=1` bit-for-bit across R = 1..48 (decode, verify, DDTree, and multi-slot).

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
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_MOE_W (512 / FN_MOE_ISHARD)
#define FN_MOE_TILES (FN_MOE_W / 16)
#define FN_MOE_GROUPS (FN_MOE_W / 32)
#elif FN_SHAPE == 125
#define FN_D 2560
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#else
#error "Unsupported FN_SHAPE"
#endif

// Chunk partitions matching fn_q4_fast.cl (0-ULP register left-fold parity across R = 1..48).
#define QB (FN_D_GROUPS / 16)
#define SH_KS 16                  // shared gate/up: 16 x QB of FN_D_GROUPS
#define MU_KS 8                   // routed gate/up: 8 x (2 * QB) of FN_D_GROUPS
#define MD_KS (4 / FN_MOE_ISHARD) // routed down: (4 | 2) x QB of FN_MOE_GROUPS
#if (FN_D_GROUPS != SH_KS * QB) || (FN_D_GROUPS != MU_KS * 2 * QB) || (FN_MOE_GROUPS != MD_KS * QB)
#error "fn_moe_xmx_dpas.cl partition does not divide the shape"
#endif

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }

INLINE float dpas32_1(short a0, short a1, int8 b0, int8 b1) {
  const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float2 dpas32_2(short2 a0, short2 a1, int8 b0, int8 b1) {
  const float2 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float2)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float4 dpas32_4(short4 a0, short4 a1, int8 b0, int8 b1) {
  const float4 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float4)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// Two nibbles (K 2p, 2p+1) -> BF16 pair (128 + q) via magic exponent bias (zero int->float convert).
INLINE int q4_pair(uint w, int p) {
  const uint b = w >> (8 * p);
  return (int)(((b & 0x0Fu) | ((b & 0xF0u) << 12)) | Q4_MAGIC);
}

INLINE void q4_unpack(uint4 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
    lo[p] = q4_pair(w.s0, p);
    lo[p + 4] = q4_pair(w.s1, p);
    hi[p] = q4_pair(w.s2, p);
    hi[p + 4] = q4_pair(w.s3, p);
  }
  *b0 = lo;
  *b1 = hi;
}

INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

// 1-row fused gate+up chunk [g0, g0 + n): 2-group batched loads to hide LSC latency, shares (al, ah) & xs.
INLINE void xmx_gu_chunk1(global const ushort *xr,
                          global const uint *GW, global const ushort *GS, global const ushort *GB,
                          global const uint *UW, global const ushort *US, global const ushort *UB,
                          int tgb, int g0, int n, int lane, float *g_out, float *u_out) {
  float gq = 0.0f, uq = 0.0f;
  int j = 0;
  for (; j + 2 <= n; j += 2) {
    const int ga = g0 + j, gb = ga + 1;
    const int tga = tgb + ga, tgb1 = tgb + gb;
    const uint4 gwa = q4_w(GW, tga), uwa = q4_w(UW, tga);
    const ushort gsa = q4_s(GS, tga), gba_h = q4_s(GB, tga);
    const ushort usa = q4_s(US, tga), uba_h = q4_s(UB, tga);
    const short ala = (short)xr[ga * 32 + lane], aha = (short)xr[ga * 32 + 16 + lane];

    const uint4 gwb = q4_w(GW, tgb1), uwb = q4_w(UW, tgb1);
    const ushort gsb = q4_s(GS, tgb1), gbb_h = q4_s(GB, tgb1);
    const ushort usb = q4_s(US, tgb1), ubb_h = q4_s(UB, tgb1);
    const short alb = (short)xr[gb * 32 + lane], ahb = (short)xr[gb * 32 + 16 + lane];

    int8 b0, b1;
    {
      const float gsc = bf(gsa), gba = fma(-128.0f, gsc, bf(gba_h));
      const float usc = bf(usa), uba = fma(-128.0f, usc, bf(uba_h));
      const float xs = dpas32_1(ala, aha, ONES_BF16, ONES_BF16);
      q4_unpack(gwa, &b0, &b1);
      gq = fma(xs, gba, fma(dpas32_1(ala, aha, b0, b1), gsc, gq));
      q4_unpack(uwa, &b0, &b1);
      uq = fma(xs, uba, fma(dpas32_1(ala, aha, b0, b1), usc, uq));
    }
    {
      const float gsc = bf(gsb), gba = fma(-128.0f, gsc, bf(gbb_h));
      const float usc = bf(usb), uba = fma(-128.0f, usc, bf(ubb_h));
      const float xs = dpas32_1(alb, ahb, ONES_BF16, ONES_BF16);
      q4_unpack(gwb, &b0, &b1);
      gq = fma(xs, gba, fma(dpas32_1(alb, ahb, b0, b1), gsc, gq));
      q4_unpack(uwb, &b0, &b1);
      uq = fma(xs, uba, fma(dpas32_1(alb, ahb, b0, b1), usc, uq));
    }
  }
  for (; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 gw = q4_w(GW, tg);
    const float gsc = bf(q4_s(GS, tg));
    const float gba = fma(-128.0f, gsc, bf(q4_s(GB, tg)));
    const uint4 uw = q4_w(UW, tg);
    const float usc = bf(q4_s(US, tg));
    const float uba = fma(-128.0f, usc, bf(q4_s(UB, tg)));
    const int k = g * 32;
    const short al = (short)xr[k + lane];
    const short ah = (short)xr[k + 16 + lane];
    const float xs = dpas32_1(al, ah, ONES_BF16, ONES_BF16);
    int8 b0, b1;
    q4_unpack(gw, &b0, &b1);
    gq = fma(xs, gba, fma(dpas32_1(al, ah, b0, b1), gsc, gq));
    q4_unpack(uw, &b0, &b1);
    uq = fma(xs, uba, fma(dpas32_1(al, ah, b0, b1), usc, uq));
  }
  *g_out = gq;
  *u_out = uq;
}

// 2-row fused gate+up chunk [g0, g0 + n) using native Xe2 dpas.8x2 (shares gw/uw unpack and xs across 2 rows).
INLINE void xmx_gu_chunk2(global const ushort *X, int r0, int r1,
                          global const uint *GW, global const ushort *GS, global const ushort *GB,
                          global const uint *UW, global const ushort *US, global const ushort *UB,
                          int tgb, int g0, int n, int lane, float2 *g_out, float2 *u_out) {
  float2 gq = (float2)(0.0f);
  float2 uq = (float2)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 gw = q4_w(GW, tg);
    const float gsc = bf(q4_s(GS, tg));
    const float gba = fma(-128.0f, gsc, bf(q4_s(GB, tg)));
    const uint4 uw = q4_w(UW, tg);
    const float usc = bf(q4_s(US, tg));
    const float uba = fma(-128.0f, usc, bf(q4_s(UB, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short2 al = (short2)((short)X[(long)r0 * FN_D + k0], (short)X[(long)r1 * FN_D + k0]);
    const short2 ah = (short2)((short)X[(long)r0 * FN_D + k1], (short)X[(long)r1 * FN_D + k1]);
    const float2 xs = dpas32_2(al, ah, ONES_BF16, ONES_BF16);
    int8 b0, b1;
    q4_unpack(gw, &b0, &b1);
    gq = fma(xs, (float2)(gba), fma(dpas32_2(al, ah, b0, b1), (float2)(gsc), gq));
    q4_unpack(uw, &b0, &b1);
    uq = fma(xs, (float2)(uba), fma(dpas32_2(al, ah, b0, b1), (float2)(usc), uq));
  }
  *g_out = gq;
  *u_out = uq;
}

// 4-row fused gate+up chunk [g0, g0 + n) for shared expert (SH_KS=16 fits in 8 KiB SLM with 1 barrier).
INLINE void xmx_gu_chunk4(global const ushort *X, int r0, int r1, int r2, int r3,
                          global const uint *GW, global const ushort *GS, global const ushort *GB,
                          global const uint *UW, global const ushort *US, global const ushort *UB,
                          int tgb, int g0, int n, int lane, float4 *g_out, float4 *u_out) {
  float4 gq = (float4)(0.0f);
  float4 uq = (float4)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 gw = q4_w(GW, tg);
    const float gsc = bf(q4_s(GS, tg));
    const float gba = fma(-128.0f, gsc, bf(q4_s(GB, tg)));
    const uint4 uw = q4_w(UW, tg);
    const float usc = bf(q4_s(US, tg));
    const float uba = fma(-128.0f, usc, bf(q4_s(UB, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short4 al = (short4)((short)X[(long)r0 * FN_D + k0], (short)X[(long)r1 * FN_D + k0],
                               (short)X[(long)r2 * FN_D + k0], (short)X[(long)r3 * FN_D + k0]);
    const short4 ah = (short4)((short)X[(long)r0 * FN_D + k1], (short)X[(long)r1 * FN_D + k1],
                               (short)X[(long)r2 * FN_D + k1], (short)X[(long)r3 * FN_D + k1]);
    const float4 xs = dpas32_4(al, ah, ONES_BF16, ONES_BF16);
    int8 b0, b1;
    q4_unpack(gw, &b0, &b1);
    gq = fma(xs, (float4)(gba), fma(dpas32_4(al, ah, b0, b1), (float4)(gsc), gq));
    q4_unpack(uw, &b0, &b1);
    uq = fma(xs, (float4)(uba), fma(dpas32_4(al, ah, b0, b1), (float4)(usc), uq));
  }
  *g_out = gq;
  *u_out = uq;
}

// Multi-row (2..8 rows, arbitrary row ids r0..r7) fused gate+up chunk [g0, g0 + n): shares (al, ah) and xs.
INLINE void xmx_gu_chunk8(global const ushort *X, int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7,
                          global const uint *GW, global const ushort *GS, global const ushort *GB,
                          global const uint *UW, global const ushort *US, global const ushort *UB,
                          int tgb, int g0, int n, int lane, float8 *g_out, float8 *u_out) {
  float8 gq = (float8)(0.0f);
  float8 uq = (float8)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 gw = q4_w(GW, tg);
    const float gsc = bf(q4_s(GS, tg));
    const float gba = fma(-128.0f, gsc, bf(q4_s(GB, tg)));
    const uint4 uw = q4_w(UW, tg);
    const float usc = bf(q4_s(US, tg));
    const float uba = fma(-128.0f, usc, bf(q4_s(UB, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short8 al = (short8)((short)X[(long)r0 * FN_D + k0], (short)X[(long)r1 * FN_D + k0],
                               (short)X[(long)r2 * FN_D + k0], (short)X[(long)r3 * FN_D + k0],
                               (short)X[(long)r4 * FN_D + k0], (short)X[(long)r5 * FN_D + k0],
                               (short)X[(long)r6 * FN_D + k0], (short)X[(long)r7 * FN_D + k0]);
    const short8 ah = (short8)((short)X[(long)r0 * FN_D + k1], (short)X[(long)r1 * FN_D + k1],
                               (short)X[(long)r2 * FN_D + k1], (short)X[(long)r3 * FN_D + k1],
                               (short)X[(long)r4 * FN_D + k1], (short)X[(long)r5 * FN_D + k1],
                               (short)X[(long)r6 * FN_D + k1], (short)X[(long)r7 * FN_D + k1]);
    const float8 xs = dpas32_8(al, ah, ONES_BF16, ONES_BF16);
    int8 b0, b1;
    q4_unpack(gw, &b0, &b1);
    gq = fma(xs, (float8)(gba), fma(dpas32_8(al, ah, b0, b1), (float8)(gsc), gq));
    q4_unpack(uw, &b0, &b1);
    uq = fma(xs, (float8)(uba), fma(dpas32_8(al, ah, b0, b1), (float8)(usc), uq));
  }
  *g_out = gq;
  *u_out = uq;
}

// 1-row down projection chunk [g0, g0 + n) with 2-group batched loads.
INLINE float xmx_down_chunk1(global const ushort *xr,
                             global const uint *W, global const ushort *S, global const ushort *B,
                             int tgb, int g0, int n, int lane) {
  float q = 0.0f;
  int j = 0;
  for (; j + 2 <= n; j += 2) {
    const int ga = g0 + j, gb = ga + 1;
    const int tga = tgb + ga, tgb1 = tgb + gb;
    const uint4 wva = q4_w(W, tga), wvb = q4_w(W, tgb1);
    const ushort sa = q4_s(S, tga), ba_h = q4_s(B, tga);
    const ushort sb = q4_s(S, tgb1), bb_h = q4_s(B, tgb1);
    const short ala = (short)xr[ga * 32 + lane], aha = (short)xr[ga * 32 + 16 + lane];
    const short alb = (short)xr[gb * 32 + lane], ahb = (short)xr[gb * 32 + 16 + lane];
    int8 b0, b1;
    {
      const float sc = bf(sa), ba = fma(-128.0f, sc, bf(ba_h));
      q4_unpack(wva, &b0, &b1);
      q = fma(dpas32_1(ala, aha, ONES_BF16, ONES_BF16), ba, fma(dpas32_1(ala, aha, b0, b1), sc, q));
    }
    {
      const float sc = bf(sb), ba = fma(-128.0f, sc, bf(bb_h));
      q4_unpack(wvb, &b0, &b1);
      q = fma(dpas32_1(alb, ahb, ONES_BF16, ONES_BF16), ba, fma(dpas32_1(alb, ahb, b0, b1), sc, q));
    }
  }
  for (; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 wv = q4_w(W, tg);
    const float sc = bf(q4_s(S, tg));
    const float ba = fma(-128.0f, sc, bf(q4_s(B, tg)));
    const int k = g * 32;
    const short al = (short)xr[k + lane];
    const short ah = (short)xr[k + 16 + lane];
    int8 b0, b1;
    q4_unpack(wv, &b0, &b1);
    q = fma(dpas32_1(al, ah, ONES_BF16, ONES_BF16), ba, fma(dpas32_1(al, ah, b0, b1), sc, q));
  }
  return q;
}

// 2-row contiguous down chunk [g0, g0 + n) using native Xe2 dpas.8x2.
INLINE float2 xmx_down_chunk2(global const ushort *xbase, int xstride,
                              global const uint *W, global const ushort *S, global const ushort *B,
                              int tgb, int g0, int n, int lane) {
  float2 q = (float2)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 wv = q4_w(W, tg);
    const float sc = bf(q4_s(S, tg));
    const float ba = fma(-128.0f, sc, bf(q4_s(B, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short2 al = (short2)((short)xbase[k0], (short)xbase[(long)xstride + k0]);
    const short2 ah = (short2)((short)xbase[k1], (short)xbase[(long)xstride + k1]);
    int8 b0, b1;
    q4_unpack(wv, &b0, &b1);
    q = fma(dpas32_2(al, ah, ONES_BF16, ONES_BF16), (float2)(ba), fma(dpas32_2(al, ah, b0, b1), (float2)(sc), q));
  }
  return q;
}

// 3..4-row contiguous down chunk [g0, g0 + n) using native Xe2 dpas.8x4.
INLINE float4 xmx_down_chunk4(global const ushort *xbase, int xstride, int mm,
                              global const uint *W, global const ushort *S, global const ushort *B,
                              int tgb, int g0, int n, int lane) {
  const int r1 = min(1, mm - 1);
  const int r2 = min(2, mm - 1);
  const int r3 = min(3, mm - 1);
  float4 q = (float4)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 wv = q4_w(W, tg);
    const float sc = bf(q4_s(S, tg));
    const float ba = fma(-128.0f, sc, bf(q4_s(B, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short4 al = (short4)((short)xbase[k0],
                               (short)xbase[(long)r1 * xstride + k0],
                               (short)xbase[(long)r2 * xstride + k0],
                               (short)xbase[(long)r3 * xstride + k0]);
    const short4 ah = (short4)((short)xbase[k1],
                               (short)xbase[(long)r1 * xstride + k1],
                               (short)xbase[(long)r2 * xstride + k1],
                               (short)xbase[(long)r3 * xstride + k1]);
    int8 b0, b1;
    q4_unpack(wv, &b0, &b1);
    q = fma(dpas32_4(al, ah, ONES_BF16, ONES_BF16), (float4)(ba), fma(dpas32_4(al, ah, b0, b1), (float4)(sc), q));
  }
  return q;
}

// Multi-row (2..8 contiguous rows starting at `xbase`, stride `xstride`, valid rows `mm`) down chunk [g0, g0 + n).
INLINE float8 xmx_down_chunk8(global const ushort *xbase, int xstride, int mm,
                              global const uint *W, global const ushort *S, global const ushort *B,
                              int tgb, int g0, int n, int lane) {
  const int r1 = min(1, mm - 1);
  const int r2 = min(2, mm - 1);
  const int r3 = min(3, mm - 1);
  const int r4 = min(4, mm - 1);
  const int r5 = min(5, mm - 1);
  const int r6 = min(6, mm - 1);
  const int r7 = min(7, mm - 1);
  float8 q = (float8)(0.0f);
  for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    const int tg = tgb + g;
    const uint4 wv = q4_w(W, tg);
    const float sc = bf(q4_s(S, tg));
    const float ba = fma(-128.0f, sc, bf(q4_s(B, tg)));
    const int k0 = g * 32 + lane;
    const int k1 = k0 + 16;
    const short8 al = (short8)((short)xbase[k0],
                               (short)xbase[(long)r1 * xstride + k0],
                               (short)xbase[(long)r2 * xstride + k0],
                               (short)xbase[(long)r3 * xstride + k0],
                               (short)xbase[(long)r4 * xstride + k0],
                               (short)xbase[(long)r5 * xstride + k0],
                               (short)xbase[(long)r6 * xstride + k0],
                               (short)xbase[(long)r7 * xstride + k0]);
    const short8 ah = (short8)((short)xbase[k1],
                               (short)xbase[(long)r1 * xstride + k1],
                               (short)xbase[(long)r2 * xstride + k1],
                               (short)xbase[(long)r3 * xstride + k1],
                               (short)xbase[(long)r4 * xstride + k1],
                               (short)xbase[(long)r5 * xstride + k1],
                               (short)xbase[(long)r6 * xstride + k1],
                               (short)xbase[(long)r7 * xstride + k1]);
    int8 b0, b1;
    q4_unpack(wv, &b0, &b1);
    q = fma(dpas32_8(al, ah, ONES_BF16, ONES_BF16), (float8)(ba), fma(dpas32_8(al, ah, b0, b1), (float8)(sc), q));
  }
  return q;
}

INLINE float xmx_fold(local const float *p, const int n, const int stride) {
  float s = p[0];
  for (int k = 1; k < n; k++) s += p[k * stride];
  return s;
}

INLINE void kp_put2(local float *dst, int lane, float2 v) {
  dst[0 * 16 + lane] = v.s0;
  dst[1 * 16 + lane] = v.s1;
}

INLINE void kp_put4(local float *dst, int lane, float4 v) {
  dst[0 * 16 + lane] = v.s0;
  dst[1 * 16 + lane] = v.s1;
  dst[2 * 16 + lane] = v.s2;
  dst[3 * 16 + lane] = v.s3;
}

INLINE void kp_put8(local float *dst, int lane, float8 v) {
  dst[0 * 16 + lane] = v.s0;
  dst[1 * 16 + lane] = v.s1;
  dst[2 * 16 + lane] = v.s2;
  dst[3 * 16 + lane] = v.s3;
  dst[4 * 16 + lane] = v.s4;
  dst[5 * 16 + lane] = v.s5;
  dst[6 * 16 + lane] = v.s6;
  dst[7 * 16 + lane] = v.s7;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 0: 1-row high-occupancy split-K fused routed + shared gate+up+SwiGLU on Xe2 XMX DPAS.
// Grid: (max(FN_MOE_TILES, sh_w / 16), pairs + has_sh), WG = 128 (MU_KS = 8 sub-groups), 2 KiB SLM.
KERNEL(128) void fn_moe_xmx_up_all_1(global const ushort *X, global const int *ACTIVE, global const int *N_ACT,
                                     global const uint *GW, global const ushort *GS, global const ushort *GB,
                                     global const uint *UW, global const ushort *US, global const ushort *UB,
                                     global ushort *MOE_ACT,
                                     global const uint *SGW, global const ushort *SGS, global const ushort *SGB,
                                     global const uint *SUW, global const ushort *SUS, global const ushort *SUB,
                                     global ushort *SH_ACT, int sh_w, int has_sh) {
  local float kp[2 * SH_KS * 16];
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int pair_idx = (int)get_group_id(1);

  if (has_sh && pair_idx == (int)get_num_groups(1) - 1) {
    if (nb_col >= sh_w / 16) return;
    const int tgb = nb_col * FN_D_GROUPS;
    const int c0 = sg * 2;
    const int c1 = c0 + 1;
    float gc0, uc0, gc1, uc1;
    xmx_gu_chunk1(X, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c0 * QB, QB, lane, &gc0, &uc0);
    xmx_gu_chunk1(X, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c1 * QB, QB, lane, &gc1, &uc1);
    kp[c0 * 16 + lane] = gc0;
    kp[(SH_KS + c0) * 16 + lane] = uc0;
    kp[c1 * 16 + lane] = gc1;
    kp[(SH_KS + c1) * 16 + lane] = uc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
      SH_ACT[nb_col * 16 + lid] = swiglu(xmx_fold(kp + lid, SH_KS, 16), xmx_fold(kp + SH_KS * 16 + lid, SH_KS, 16));
    }
    return;
  }

  if (nb_col >= FN_MOE_TILES || pair_idx >= N_ACT[1]) return;
  const int pk = ACTIVE[pair_idx];
  const int row_i = (pk >> 14) & 0x3FFF;
  const int le = pk & 0x3FF;
  const int tgb = (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS;
  global const ushort *xr = X + (long)row_i * FN_D;
  float gc, uc;
  xmx_gu_chunk1(xr, GW, GS, GB, UW, US, UB, tgb, sg * (2 * QB), 2 * QB, lane, &gc, &uc);
  kp[sg * 16 + lane] = gc;
  kp[(MU_KS + sg) * 16 + lane] = uc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    MOE_ACT[(long)pair_idx * FN_MOE_W + nb_col * 16 + lid] =
        swiglu(xmx_fold(kp + lid, MU_KS, 16), xmx_fold(kp + MU_KS * 16 + lid, MU_KS, 16));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: High-occupancy 8-way split-K fused routed + shared gate+up+SwiGLU on Xe2 XMX DPAS.
// Grid: (max(FN_MOE_TILES, sh_w / 16), max_groups + has_sh), WG = 128 (MU_KS = 8 sub-groups).
// 8 KiB SLM (100% B70 occupancy), handles R = 1..48 with specialized mm=1, mm=2, mm<=4, mm<=8 DPAS tiles.
KERNEL(128) void fn_moe_xmx_up_all(global const ushort *X, global const int *ACTIVE, global const int *EXP_GRP,
                                   global const int *N_ACT,
                                   global const uint *GW, global const ushort *GS, global const ushort *GB,
                                   global const uint *UW, global const ushort *US, global const ushort *UB,
                                   global ushort *MOE_ACT,
                                   global const uint *SGW, global const ushort *SGS, global const ushort *SGB,
                                   global const uint *SUW, global const ushort *SUS, global const ushort *SUB,
                                   global ushort *SH_ACT, int sh_w, int R, int has_sh) {
  local float kp[2 * MU_KS * 8 * 16]; // 8192 B: [2, 8, 8, 16] for routed OR [2, 16, 4, 16] for shared
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int grp_idx = (int)get_group_id(1);

  if (has_sh && grp_idx == (int)get_num_groups(1) - 1) {
    if (nb_col >= sh_w / 16) return;
    const int tgb = nb_col * FN_D_GROUPS;
    const int c0 = sg * 2;
    const int c1 = c0 + 1;
    for (int j0 = 0; j0 < R; j0 += 4) {
      const int mm = min(4, R - j0);
      if (mm == 1) {
        global const ushort *xr = X + (long)j0 * FN_D;
        float gc0, uc0, gc1, uc1;
        xmx_gu_chunk1(xr, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c0 * QB, QB, lane, &gc0, &uc0);
        xmx_gu_chunk1(xr, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c1 * QB, QB, lane, &gc1, &uc1);
        kp[c0 * 16 + lane] = gc0;
        kp[(SH_KS + c0) * 16 + lane] = uc0;
        kp[c1 * 16 + lane] = gc1;
        kp[(SH_KS + c1) * 16 + lane] = uc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16) {
          SH_ACT[(long)j0 * sh_w + nb_col * 16 + lid] =
              swiglu(xmx_fold(kp + lid, SH_KS, 16), xmx_fold(kp + SH_KS * 16 + lid, SH_KS, 16));
        }
      } else if (mm == 2) {
        float2 gc0, uc0, gc1, uc1;
        xmx_gu_chunk2(X, j0, j0 + 1, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c0 * QB, QB, lane, &gc0, &uc0);
        xmx_gu_chunk2(X, j0, j0 + 1, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c1 * QB, QB, lane, &gc1, &uc1);
        kp_put2(kp + c0 * 32, lane, gc0);
        kp_put2(kp + (SH_KS + c0) * 32, lane, uc0);
        kp_put2(kp + c1 * 32, lane, gc1);
        kp_put2(kp + (SH_KS + c1) * 32, lane, uc1);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 32) {
          const int r = lid >> 4, l = lid & 15;
          SH_ACT[(long)(j0 + r) * sh_w + nb_col * 16 + l] =
              swiglu(xmx_fold(kp + r * 16 + l, SH_KS, 32), xmx_fold(kp + SH_KS * 32 + r * 16 + l, SH_KS, 32));
        }
      } else {
        const int r0 = j0;
        const int r1 = j0 + 1;
        const int r2 = j0 + 2;
        const int r3 = j0 + min(3, mm - 1);
        float4 gc0, uc0, gc1, uc1;
        xmx_gu_chunk4(X, r0, r1, r2, r3, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c0 * QB, QB, lane, &gc0, &uc0);
        xmx_gu_chunk4(X, r0, r1, r2, r3, SGW, SGS, SGB, SUW, SUS, SUB, tgb, c1 * QB, QB, lane, &gc1, &uc1);
        kp_put4(kp + c0 * 64, lane, gc0);
        kp_put4(kp + (SH_KS + c0) * 64, lane, uc0);
        kp_put4(kp + c1 * 64, lane, gc1);
        kp_put4(kp + (SH_KS + c1) * 64, lane, uc1);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < mm * 16) {
          const int r = lid >> 4, l = lid & 15;
          SH_ACT[(long)(j0 + r) * sh_w + nb_col * 16 + l] =
              swiglu(xmx_fold(kp + r * 16 + l, SH_KS, 64), xmx_fold(kp + SH_KS * 64 + r * 16 + l, SH_KS, 64));
        }
      }
      if (j0 + 4 < R) barrier(CLK_LOCAL_MEM_FENCE);
    }
    return;
  }

  if (nb_col >= FN_MOE_TILES || grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu);
  const int m = (int)((grp >> 16) & 0x3Fu);
  const int p0 = (int)(grp & 0xFFFFu);
  const int tgb = (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS;
  const int g0 = sg * (2 * QB);

  for (int j0 = 0; j0 < m; j0 += 8) {
    const int mm = min(8, m - j0);
    const int r0 = (ACTIVE[p0 + j0] >> 14) & 0x3FFF;
    if (mm == 1) {
      global const ushort *xr = X + (long)r0 * FN_D;
      float gc, uc;
      xmx_gu_chunk1(xr, GW, GS, GB, UW, US, UB, tgb, g0, 2 * QB, lane, &gc, &uc);
      kp[sg * 16 + lane] = gc;
      kp[(MU_KS + sg) * 16 + lane] = uc;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < 16) {
        MOE_ACT[(long)(p0 + j0) * FN_MOE_W + nb_col * 16 + lid] =
            swiglu(xmx_fold(kp + lid, MU_KS, 16), xmx_fold(kp + MU_KS * 16 + lid, MU_KS, 16));
      }
    } else if (mm == 2) {
      const int r1 = (ACTIVE[p0 + j0 + 1] >> 14) & 0x3FFF;
      float2 gc, uc;
      xmx_gu_chunk2(X, r0, r1, GW, GS, GB, UW, US, UB, tgb, g0, 2 * QB, lane, &gc, &uc);
      kp_put2(kp + sg * 32, lane, gc);
      kp_put2(kp + (MU_KS + sg) * 32, lane, uc);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < 32) {
        const int r = lid >> 4, l = lid & 15;
        MOE_ACT[(long)(p0 + j0 + r) * FN_MOE_W + nb_col * 16 + l] =
            swiglu(xmx_fold(kp + r * 16 + l, MU_KS, 32), xmx_fold(kp + MU_KS * 32 + r * 16 + l, MU_KS, 32));
      }
    } else if (mm <= 4) {
      const int r1 = (ACTIVE[p0 + j0 + 1] >> 14) & 0x3FFF;
      const int r2 = (ACTIVE[p0 + j0 + 2] >> 14) & 0x3FFF;
      const int r3 = (ACTIVE[p0 + j0 + min(3, mm - 1)] >> 14) & 0x3FFF;
      float4 gc, uc;
      xmx_gu_chunk4(X, r0, r1, r2, r3, GW, GS, GB, UW, US, UB, tgb, g0, 2 * QB, lane, &gc, &uc);
      kp_put4(kp + sg * 64, lane, gc);
      kp_put4(kp + (MU_KS + sg) * 64, lane, uc);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < mm * 16) {
        const int r = lid >> 4, l = lid & 15;
        MOE_ACT[(long)(p0 + j0 + r) * FN_MOE_W + nb_col * 16 + l] =
            swiglu(xmx_fold(kp + r * 16 + l, MU_KS, 64), xmx_fold(kp + MU_KS * 64 + r * 16 + l, MU_KS, 64));
      }
    } else {
      const int r1 = (ACTIVE[p0 + j0 + 1] >> 14) & 0x3FFF;
      const int r2 = (ACTIVE[p0 + j0 + 2] >> 14) & 0x3FFF;
      const int r3 = (ACTIVE[p0 + j0 + 3] >> 14) & 0x3FFF;
      const int r4 = (ACTIVE[p0 + j0 + 4] >> 14) & 0x3FFF;
      const int r5 = (ACTIVE[p0 + j0 + min(5, mm - 1)] >> 14) & 0x3FFF;
      const int r6 = (ACTIVE[p0 + j0 + min(6, mm - 1)] >> 14) & 0x3FFF;
      const int r7 = (ACTIVE[p0 + j0 + min(7, mm - 1)] >> 14) & 0x3FFF;
      float8 gc, uc;
      xmx_gu_chunk8(X, r0, r1, r2, r3, r4, r5, r6, r7, GW, GS, GB, UW, US, UB, tgb, g0, 2 * QB, lane, &gc, &uc);
      kp_put8(kp + sg * 128, lane, gc);
      kp_put8(kp + (MU_KS + sg) * 128, lane, uc);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid < mm * 16) {
        const int r = lid >> 4, l = lid & 15;
        MOE_ACT[(long)(p0 + j0 + r) * FN_MOE_W + nb_col * 16 + l] =
            swiglu(xmx_fold(kp + r * 16 + l, MU_KS, 128), xmx_fold(kp + MU_KS * 128 + r * 16 + l, MU_KS, 128));
      }
    }
    if (j0 + 8 < m) barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Fused routed + shared down projection on Xe2 XMX DPAS.
// Grid: (FN_D_TILES / 4, max_groups + has_sh), WG = 64 (4 sub-groups = 4 N-tiles).
// 0 B SLM, 0 barriers, handles R = 1..48 (routed writes MOE_DOWN [pair, FN_D], shared writes SH_OUT [R, FN_D]).
KERNEL(64) void fn_moe_xmx_down_all(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                                    global const uint *DW, global const ushort *DS, global const ushort *DB,
                                    global float *MOE_DOWN,
                                    global const ushort *SH_ACT,
                                    global const uint *SW, global const ushort *SS, global const ushort *SB,
                                    global float *SH_OUT, int sh_k, int sh_ks, int R, int has_sh) {
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int nb_col = (int)get_group_id(0) * 4 + sg;
  if (nb_col >= FN_D_TILES) return;
  const int col = nb_col * 16 + lane;
  const int grp_idx = (int)get_group_id(1);

  if (has_sh && grp_idx == (int)get_num_groups(1) - 1) {
    const int groups = sh_k >> 5;
    const int gps = groups / sh_ks;
    const int tgb = nb_col * groups;
    for (int j0 = 0; j0 < R; j0 += 8) {
      const int mm = min(8, R - j0);
      global const ushort *xbase = SH_ACT + (long)j0 * sh_k;
      if (mm == 1) {
        float q_tot = 0.0f;
        for (int c = 0; c < sh_ks; c++) {
          const float qc = xmx_down_chunk1(xbase, SW, SS, SB, tgb, c * gps, gps, lane);
          q_tot = (c == 0) ? qc : (q_tot + qc);
        }
        SH_OUT[(long)j0 * FN_D + col] = q_tot;
      } else if (mm == 2) {
        float2 q_tot = (float2)(0.0f);
        for (int c = 0; c < sh_ks; c++) {
          const float2 qc = xmx_down_chunk2(xbase, sh_k, SW, SS, SB, tgb, c * gps, gps, lane);
          q_tot = (c == 0) ? qc : (q_tot + qc);
        }
        SH_OUT[(long)(j0 + 0) * FN_D + col] = q_tot.s0;
        SH_OUT[(long)(j0 + 1) * FN_D + col] = q_tot.s1;
      } else if (mm <= 4) {
        float4 q_tot = (float4)(0.0f);
        for (int c = 0; c < sh_ks; c++) {
          const float4 qc = xmx_down_chunk4(xbase, sh_k, mm, SW, SS, SB, tgb, c * gps, gps, lane);
          q_tot = (c == 0) ? qc : (q_tot + qc);
        }
        SH_OUT[(long)(j0 + 0) * FN_D + col] = q_tot.s0;
        SH_OUT[(long)(j0 + 1) * FN_D + col] = q_tot.s1;
        SH_OUT[(long)(j0 + 2) * FN_D + col] = q_tot.s2;
        if (3 < mm) SH_OUT[(long)(j0 + 3) * FN_D + col] = q_tot.s3;
      } else {
        float8 q_tot = (float8)(0.0f);
        for (int c = 0; c < sh_ks; c++) {
          const float8 qc = xmx_down_chunk8(xbase, sh_k, mm, SW, SS, SB, tgb, c * gps, gps, lane);
          q_tot = (c == 0) ? qc : (q_tot + qc);
        }
        if (0 < mm) SH_OUT[(long)(j0 + 0) * FN_D + col] = q_tot.s0;
        if (1 < mm) SH_OUT[(long)(j0 + 1) * FN_D + col] = q_tot.s1;
        if (2 < mm) SH_OUT[(long)(j0 + 2) * FN_D + col] = q_tot.s2;
        if (3 < mm) SH_OUT[(long)(j0 + 3) * FN_D + col] = q_tot.s3;
        if (4 < mm) SH_OUT[(long)(j0 + 4) * FN_D + col] = q_tot.s4;
        if (5 < mm) SH_OUT[(long)(j0 + 5) * FN_D + col] = q_tot.s5;
        if (6 < mm) SH_OUT[(long)(j0 + 6) * FN_D + col] = q_tot.s6;
        if (7 < mm) SH_OUT[(long)(j0 + 7) * FN_D + col] = q_tot.s7;
      }
    }
    return;
  }

  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu);
  const int m = (int)((grp >> 16) & 0x3Fu);
  const int p0 = (int)(grp & 0xFFFFu);
  const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;

  for (int j0 = 0; j0 < m; j0 += 8) {
    const int mm = min(8, m - j0);
    global const ushort *xbase = MOE_ACT + (long)(p0 + j0) * FN_MOE_W;
    if (mm == 1) {
      float q_tot = 0.0f;
      for (int c = 0; c < MD_KS; c++) {
        const float qc = xmx_down_chunk1(xbase, DW, DS, DB, tgb, c * QB, QB, lane);
        q_tot = (c == 0) ? qc : (q_tot + qc);
      }
      MOE_DOWN[(long)(p0 + j0) * FN_D + col] = q_tot;
    } else if (mm == 2) {
      float2 q_tot = (float2)(0.0f);
      for (int c = 0; c < MD_KS; c++) {
        const float2 qc = xmx_down_chunk2(xbase, FN_MOE_W, DW, DS, DB, tgb, c * QB, QB, lane);
        q_tot = (c == 0) ? qc : (q_tot + qc);
      }
      MOE_DOWN[(long)(p0 + j0 + 0) * FN_D + col] = q_tot.s0;
      MOE_DOWN[(long)(p0 + j0 + 1) * FN_D + col] = q_tot.s1;
    } else if (mm <= 4) {
      float4 q_tot = (float4)(0.0f);
      for (int c = 0; c < MD_KS; c++) {
        const float4 qc = xmx_down_chunk4(xbase, FN_MOE_W, mm, DW, DS, DB, tgb, c * QB, QB, lane);
        q_tot = (c == 0) ? qc : (q_tot + qc);
      }
      MOE_DOWN[(long)(p0 + j0 + 0) * FN_D + col] = q_tot.s0;
      MOE_DOWN[(long)(p0 + j0 + 1) * FN_D + col] = q_tot.s1;
      MOE_DOWN[(long)(p0 + j0 + 2) * FN_D + col] = q_tot.s2;
      if (3 < mm) MOE_DOWN[(long)(p0 + j0 + 3) * FN_D + col] = q_tot.s3;
    } else {
      float8 q_tot = (float8)(0.0f);
      for (int c = 0; c < MD_KS; c++) {
        const float8 qc = xmx_down_chunk8(xbase, FN_MOE_W, mm, DW, DS, DB, tgb, c * QB, QB, lane);
        q_tot = (c == 0) ? qc : (q_tot + qc);
      }
      if (0 < mm) MOE_DOWN[(long)(p0 + j0 + 0) * FN_D + col] = q_tot.s0;
      if (1 < mm) MOE_DOWN[(long)(p0 + j0 + 1) * FN_D + col] = q_tot.s1;
      if (2 < mm) MOE_DOWN[(long)(p0 + j0 + 2) * FN_D + col] = q_tot.s2;
      if (3 < mm) MOE_DOWN[(long)(p0 + j0 + 3) * FN_D + col] = q_tot.s3;
      if (4 < mm) MOE_DOWN[(long)(p0 + j0 + 4) * FN_D + col] = q_tot.s4;
      if (5 < mm) MOE_DOWN[(long)(p0 + j0 + 5) * FN_D + col] = q_tot.s5;
      if (6 < mm) MOE_DOWN[(long)(p0 + j0 + 6) * FN_D + col] = q_tot.s6;
      if (7 < mm) MOE_DOWN[(long)(p0 + j0 + 7) * FN_D + col] = q_tot.s7;
    }
  }
}
