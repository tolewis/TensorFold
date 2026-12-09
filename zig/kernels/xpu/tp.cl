// Level Zero P2P collectives for Intel Xe2: rank-ordered FP32 sums (#pragma OPENCL FP_CONTRACT OFF) for exact bits.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf2f(f2bf(f)); }

// The 16-sub-group reduction of one row: sub-groups sg_base .. sg_base + 15 write red[sg_base .. sg_base + 15] and
// every thread of the row adds them in ascending order. Two rows of one work-group use sg_base 0 and 16, so each row
// keeps the exact reduction order (and bits) of a one-row work-group.
static inline float wg_sum_row(float v, local float *red, int sg_base) {
    const float s = sub_group_reduce_add(v);
    const int sg = get_sub_group_id();
    if (get_sub_group_local_id() == 0) red[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 16; i++) tot += red[sg_base + i];
    barrier(CLK_LOCAL_MEM_FENCE);
    return tot;
}

// 1-shot P2P AllReduce (FP16): out[i] = fp16_rte(p0[i] + p1[i])
KERNEL(256) void tp2_allreduce_f16(
    global const half *p0,
    global const half *p1,
    global half *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const float4 s = convert_float4(vload4(idx, p0)) + convert_float4(vload4(idx, p1));
    vstore4(convert_half4_rte(s), idx, out);
}

// 1-shot P2P AllReduce (FP16): out[i] = fp16_rte(((p0[i] + p1[i]) + p2[i]) + p3[i])
KERNEL(256) void tp4_allreduce_f16(
    global const half *p0,
    global const half *p1,
    global const half *p2,
    global const half *p3,
    global half *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    float4 s = convert_float4(vload4(idx, p0)) + convert_float4(vload4(idx, p1));
    s = s + convert_float4(vload4(idx, p2));
    s = s + convert_float4(vload4(idx, p3));
    vstore4(convert_half4_rte(s), idx, out);
}

// 2-shot P2P ReduceScatter (FP16): sums slice [off4 .. off4 + slice_n4) into rs_out[0 .. slice_n4)
KERNEL(256) void tp2_rs_f16(
    global const half *p0,
    global const half *p1,
    global half *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    const float4 s = convert_float4(vload4(src, p0)) + convert_float4(vload4(src, p1));
    vstore4(convert_half4_rte(s), idx, rs_out);
}

KERNEL(256) void tp4_rs_f16(
    global const half *p0,
    global const half *p1,
    global const half *p2,
    global const half *p3,
    global half *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    float4 s = convert_float4(vload4(src, p0)) + convert_float4(vload4(src, p1));
    s = s + convert_float4(vload4(src, p2));
    s = s + convert_float4(vload4(src, p3));
    vstore4(convert_half4_rte(s), idx, rs_out);
}

// 1-shot P2P AllReduce (BF16) for BF16/FlashNext activations
KERNEL(256) void tp2_allreduce_bf16(
    global const ushort *p0,
    global const ushort *p1,
    global ushort *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const ushort4 a0 = vload4(idx, p0), a1 = vload4(idx, p1);
    ushort4 r;
    r.s0 = f2bf(bf2f(a0.s0) + bf2f(a1.s0));
    r.s1 = f2bf(bf2f(a0.s1) + bf2f(a1.s1));
    r.s2 = f2bf(bf2f(a0.s2) + bf2f(a1.s2));
    r.s3 = f2bf(bf2f(a0.s3) + bf2f(a1.s3));
    vstore4(r, idx, out);
}

KERNEL(256) void tp4_allreduce_bf16(
    global const ushort *p0,
    global const ushort *p1,
    global const ushort *p2,
    global const ushort *p3,
    global ushort *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const ushort4 a0 = vload4(idx, p0), a1 = vload4(idx, p1), a2 = vload4(idx, p2), a3 = vload4(idx, p3);
    ushort4 r;
    r.s0 = f2bf(((bf2f(a0.s0) + bf2f(a1.s0)) + bf2f(a2.s0)) + bf2f(a3.s0));
    r.s1 = f2bf(((bf2f(a0.s1) + bf2f(a1.s1)) + bf2f(a2.s1)) + bf2f(a3.s1));
    r.s2 = f2bf(((bf2f(a0.s2) + bf2f(a1.s2)) + bf2f(a2.s2)) + bf2f(a3.s2));
    r.s3 = f2bf(((bf2f(a0.s3) + bf2f(a1.s3)) + bf2f(a2.s3)) + bf2f(a3.s3));
    vstore4(r, idx, out);
}

// 1-shot P2P AllReduce (FP32) for FlashNext routed MoE / FP32 partials
KERNEL(256) void tp2_allreduce_f32(
    global const float *p0,
    global const float *p1,
    global float *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    vstore4(vload4(idx, p0) + vload4(idx, p1), idx, out);
}

KERNEL(256) void tp4_allreduce_f32(
    global const float *p0,
    global const float *p1,
    global const float *p2,
    global const float *p3,
    global float *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    float4 s = vload4(idx, p0) + vload4(idx, p1);
    s = s + vload4(idx, p2);
    s = s + vload4(idx, p3);
    vstore4(s, idx, out);
}

KERNEL(256) void tp4_rs_f32(
    global const float *p0,
    global const float *p1,
    global const float *p2,
    global const float *p3,
    global float *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    float4 s = vload4(src, p0) + vload4(src, p1);
    s = s + vload4(src, p2);
    s = s + vload4(src, p3);
    vstore4(s, idx, rs_out);
}

// ---------------------------------------------------------------------------------------------------------------
// XPU_TP_SPIN=1: TP=2 FP32 AllReduce with no Level Zero events (peer store + device epoch flags).
// Grid: (ctas, 1, 1), WG = TP_SPIN_WG (1024). ctas = 1 for n4 <= TP_SPIN_CACHE_N4 (4096 float4: rows <= 8 of up
// to 2560), 2 above it (rows 9..48). At most TP_SPIN_MAX_N4 float4 (48 rows of 2560: decode, verify and the
// XPU_MULTISLOT=1 shared verify pass).
//
// Per rank and per CTA: RECV [2][slot_n4] float4 (the peer writes it), FLAG (the peer's arrival epoch, written by the
// peer), EPOCH (this rank's last finished epoch). All three are uncompressed and resident on both GPUs; FLAG and
// EPOCH start at 0. Each CTA owns its own 64B-aligned FLAG/EPOCH slot (stride TP_SPIN_CTA_STRIDE u32), so a ctas=1
// call and a ctas=2 call interleave with zero ABA hazard. Each call: ep = EPOCH + 1, slot = ep & 1.
//   1. store SEND into the peer's RECV[slot] (float4, coalesced), cached in registers when the slice fits
//   2. barrier with a global fence at all-devices scope, then thread 0 release-stores ep to the peer's FLAG
//   3. thread 0 spins (relaxed load) until FLAG >= ep (wrap-safe), or sets ERR after TP_SPIN_WATCHDOG loads
//   4. barrier, ONE acquire fence; every thread sums SEND and RECV[slot] in rank order 0, 1 into OUT
//   5. thread 0 writes EPOCH = ep (the epoch is not a kernel argument, so a recorded list replays unchanged)
//
// The relaxed poll keeps L1 valid on every spin iteration; the single acquire fence after the barrier invalidates it
// once, before the peer's pushed data is read. Two slots are enough (no ABA). Rank A writes the peer's RECV[slot]
// again at ep + 2. A starts ep + 2 only after it finished ep + 1, and ep + 1 finished only after A saw the peer's
// FLAG >= ep + 1. The peer stores ep + 1 in its ep + 1 kernel, which its in-order list starts only after its ep
// kernel finished reading RECV[slot]. So no store of ep + 2 can reach RECV[slot] while the peer still reads ep's
// data there. The reverse direction is the same proof. A FLAG that is already ahead (>= ep + 1) still means the peer
// stored ep's data first (step 1 before step 2).
#define TP_SPIN_MAX_N4 30720
#define TP_SPIN_WATCHDOG 50000000u
#define TP_SPIN_WG 1024
#define TP_SPIN_CACHE_N4 4096
#define TP_SPIN_CACHE_K 5
#define TP_SPIN_CTA_STRIDE 32

KERNEL(TP_SPIN_WG) void tp2_allreduce_f32_spin(
    global const float *send,
    global float *peer_recv,
    global const float *local_recv,
    global uint *peer_flag,
    global uint *local_flag,
    global uint *local_epoch,
    global uint *err,
    global float *out,
    int n4,
    int slot_n4,
    int rank,
    int ctas)
{
    local uint ep_s;
    const int lid = get_local_id(0);
    const int cta = get_group_id(0);
    const int stride = ctas * TP_SPIN_WG;
    const int tid = cta * TP_SPIN_WG + lid;
    global uint *pf = peer_flag + cta * TP_SPIN_CTA_STRIDE;
    global uint *lf = local_flag + cta * TP_SPIN_CTA_STRIDE;
    global uint *le = local_epoch + cta * TP_SPIN_CTA_STRIDE;
    if (lid == 0) ep_s = *le + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_s;
    const int base = (int)(ep & 1u) * slot_n4;
    // Phase 1: push this CTA's slice into the peer's RECV[slot]. The slice fits TP_SPIN_CACHE_K float4 a thread for
    // every eligible call, so keep it in registers and skip the GDDR6 re-read in phase 3.
    float4 cached[TP_SPIN_CACHE_K];
    const bool cache = n4 <= TP_SPIN_CACHE_K * stride;
    if (cache) {
        __attribute__((opencl_unroll_hint)) for (int k = 0; k < TP_SPIN_CACHE_K; k++) {
            const int idx = tid + k * stride;
            if (idx < n4) {
                cached[k] = vload4(idx, send);
                vstore4(cached[k], base + idx, peer_recv);
            }
        }
    } else {
        for (int idx = tid; idx < n4; idx += stride) vstore4(vload4(idx, send), base + idx, peer_recv);
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        atomic_store_explicit((volatile global atomic_uint *)pf, ep, memory_order_release, memory_scope_all_svm_devices);
        uint spins = 0u;
        while ((int)(atomic_load_explicit((volatile global atomic_uint *)lf, memory_order_relaxed, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins >= TP_SPIN_WATCHDOG) {
                *err = 1u;
                break;
            }
        }
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    // Phase 3: 100% local GDDR6 reads in exact rank order 0, 1.
    if (cache) {
        __attribute__((opencl_unroll_hint)) for (int k = 0; k < TP_SPIN_CACHE_K; k++) {
            const int idx = tid + k * stride;
            if (idx < n4) {
                const float4 peer = vload4(base + idx, local_recv);
                vstore4(rank == 0 ? cached[k] + peer : peer + cached[k], idx, out);
            }
        }
    } else {
        for (int idx = tid; idx < n4; idx += stride) {
            const float4 mine = vload4(idx, send);
            const float4 peer = vload4(base + idx, local_recv);
            vstore4(rank == 0 ? mine + peer : peer + mine, idx, out);
        }
    }
    if (lid == 0) *le = ep;
}

// XPU_TP_HC_FUSE=1: Fused TP=2 peer-store spin AllReduce + 4-stream HC writeback + stream RMSNorm.
// Grid: (ctas, 1, 1), WG = 512 (32 sub-groups of SIMD16). ctas = 1 for rows <= 8, 2 above it (rows 1..48). Each CTA
// owns a contiguous subset of rows and runs ONE peer-push + ONE relaxed-poll PCIe flag handshake for all of them, then
// the 4-stream HC writeback + RMSNorm of its rows. Sub-groups 0-15 own the even row of a pair and 16-31 the odd one,
// so every row keeps the exact 256-thread column mapping, FMA chain and 16-sub-group reduction order of the former
// one-row-per-work-group kernel: H and NORM stay bit-identical.
// Per-CTA independent flag/epoch words (stride 16 u32 = 64B cache line) allow arbitrary interleaving of ctas=1 and
// ctas=2 calls with zero ABA hazard and no host epoch argument (XPU_L0_GRAPH=1 safe).
KERNEL(512) void tp2_allreduce_hc_norm_spin(
    global const float *send,
    global float *peer_recv,
    global const float *local_recv,
    global uint *peer_flags,
    global uint *local_flags,
    global uint *local_epochs,
    global uint *err,
    global ushort *H,
    global const ushort *INJ,
    global const float *SCALE,
    global ushort *NORM,
    float eps,
    int D,
    int slot_n4,
    int rank,
    int rows,
    int ctas)
{
    local uint ep_s;
    local float red[32];
    const int cta = get_group_id(0);
    const int lid = get_local_id(0);
    const int hi = lid >> 8;        // 0: the even row of a pair, 1: the odd row
    const int lid8 = lid & 255;     // the row's 256-thread index
    const int sg_base = hi * 16;
    const int row_n4 = D >> 2;
    const int per = (rows + ctas - 1) / ctas;
    const int r_lo = cta * per;
    const int r_hi = min(rows, r_lo + per);
    const int npairs = (r_hi - r_lo + 1) >> 1;
    global uint *pf = peer_flags + cta * 16;
    global uint *lf = local_flags + cta * 16;
    global uint *le = local_epochs + cta * 16;
    if (lid == 0) ep_s = *le + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_s;
    const int base = (int)(ep & 1u) * slot_n4;

    // Phase 1: push every row of this CTA into the peer's RECV[slot].
    for (int i = 0; i < npairs; i++) {
        const int r = r_lo + 2 * i + hi;
        if (r >= r_hi) continue;
        const int row_f4 = r * row_n4;
        vstore4(vload4(row_f4 + lid8, send), base + row_f4 + lid8, peer_recv);
        vstore4(vload4(row_f4 + 256 + lid8, send), base + row_f4 + 256 + lid8, peer_recv);
        if (D > 2048) {
            const float2 mine2 = vload2(lid8, send + (long)r * D + 2048);
            vstore2(mine2, lid8, peer_recv + (long)(base + row_f4) * 4 + 2048);
        }
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        atomic_store_explicit((volatile global atomic_uint *)pf, ep, memory_order_release, memory_scope_all_svm_devices);
        uint spins = 0u;
        while ((int)(atomic_load_explicit((volatile global atomic_uint *)lf, memory_order_relaxed, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins >= TP_SPIN_WATCHDOG) {
                *err = 1u;
                break;
            }
        }
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    for (int i = 0; i < npairs; i++) {
        const int rq = r_lo + 2 * i + hi;
        const bool valid = rq < r_hi;
        const int r = valid ? rq : (r_hi - 1);
        const int row_f4 = r * row_n4;
        const int rb = base + row_f4;
        const float4 mine0 = vload4(row_f4 + lid8, send);
        const float4 mine1 = vload4(row_f4 + 256 + lid8, send);
        float2 mine2 = (float2)(0.0f);
        if (D > 2048) mine2 = vload2(lid8, send + (long)r * D + 2048);

        const float4 peer0 = vload4(rb + lid8, local_recv);
        const float4 peer1 = vload4(rb + 256 + lid8, local_recv);
        const float4 sum0 = (rank == 0) ? (mine0 + peer0) : (peer0 + mine0);
        const float4 sum1 = (rank == 0) ? (mine1 + peer1) : (peer1 + mine1);
        const float4 b0 = (float4)(rbf(sum0.s0), rbf(sum0.s1), rbf(sum0.s2), rbf(sum0.s3));
        const float4 b1 = (float4)(rbf(sum1.s0), rbf(sum1.s1), rbf(sum1.s2), rbf(sum1.s3));
        float2 b2 = (float2)(0.0f);
        if (D > 2048) {
            const float2 peer2 = vload2(lid8, local_recv + (long)rb * 4 + 2048);
            const float2 sum2 = (rank == 0) ? (mine2 + peer2) : (peer2 + mine2);
            b2 = (float2)(rbf(sum2.s0), rbf(sum2.s1));
        }

        #pragma unroll 1
        for (int s = 0; s < 4; s++) {
            global ushort *hrow = H + (long)r * (4 * D) + (long)s * D;
            global ushort *nrow = NORM + (long)r * (4 * D) + (long)s * D;
            global const float *srow = SCALE + (long)s * D;
            const float inj_v = bf2f(INJ[(long)r * 4 + s]);
            const ushort4 h0 = vload4(lid8, hrow);
            const ushort4 h1 = vload4(256 + lid8, hrow);
            const float4 sc0 = vload4(lid8, srow);
            const float4 sc1 = vload4(256 + lid8, srow);
            float4 hv0 = (float4)(bf2f(h0.s0), bf2f(h0.s1), bf2f(h0.s2), bf2f(h0.s3));
            float4 hv1 = (float4)(bf2f(h1.s0), bf2f(h1.s1), bf2f(h1.s2), bf2f(h1.s3));
            const float4 v0 = fma(b0, (float4)(inj_v), hv0);
            const float4 v1 = fma(b1, (float4)(inj_v), hv1);
            hv0 = (float4)(rbf(v0.s0), rbf(v0.s1), rbf(v0.s2), rbf(v0.s3));
            hv1 = (float4)(rbf(v1.s0), rbf(v1.s1), rbf(v1.s2), rbf(v1.s3));
            if (valid) {
                vstore4((ushort4)(f2bf(hv0.s0), f2bf(hv0.s1), f2bf(hv0.s2), f2bf(hv0.s3)), lid8, hrow);
                vstore4((ushort4)(f2bf(hv1.s0), f2bf(hv1.s1), f2bf(hv1.s2), f2bf(hv1.s3)), 256 + lid8, hrow);
            }
            float ss = 0.0f;
            ss = fma(hv0.s0, hv0.s0, ss);
            ss = fma(hv0.s1, hv0.s1, ss);
            ss = fma(hv0.s2, hv0.s2, ss);
            ss = fma(hv0.s3, hv0.s3, ss);
            ss = fma(hv1.s0, hv1.s0, ss);
            ss = fma(hv1.s1, hv1.s1, ss);
            ss = fma(hv1.s2, hv1.s2, ss);
            ss = fma(hv1.s3, hv1.s3, ss);
            float2 hv2 = (float2)(0.0f);
            float2 sc2 = (float2)(0.0f);
            if (D > 2048) {
                const ushort2 h2 = vload2(lid8, hrow + 2048);
                sc2 = vload2(lid8, srow + 2048);
                hv2 = (float2)(bf2f(h2.s0), bf2f(h2.s1));
                const float2 v2 = fma(b2, (float2)(inj_v), hv2);
                hv2 = (float2)(rbf(v2.s0), rbf(v2.s1));
                if (valid) vstore2((ushort2)(f2bf(hv2.s0), f2bf(hv2.s1)), lid8, hrow + 2048);
                ss = fma(hv2.s0, hv2.s0, ss);
                ss = fma(hv2.s1, hv2.s1, ss);
            }
            const float tot = wg_sum_row(ss, red, sg_base);
            const float rinv = rsqrt(tot / (float)D + eps);
            const float4 n0 = (hv0 * rinv) * sc0;
            const float4 n1 = (hv1 * rinv) * sc1;
            if (valid) {
                vstore4((ushort4)(f2bf(n0.s0), f2bf(n0.s1), f2bf(n0.s2), f2bf(n0.s3)), lid8, nrow);
                vstore4((ushort4)(f2bf(n1.s0), f2bf(n1.s1), f2bf(n1.s2), f2bf(n1.s3)), 256 + lid8, nrow);
            }
            if (D > 2048) {
                const float2 n2 = (hv2 * rinv) * sc2;
                if (valid) vstore2((ushort2)(f2bf(n2.s0), f2bf(n2.s1)), lid8, nrow + 2048);
            }
        }
    }

    if (lid == 0) *le = ep;
}
