//! Qwen3.8 Flash Next device sub-block kernels and batched multi-stream verifyMulti on Intel Xe2.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const fwd = @import("xpu_forward.zig");
const ple = @import("xpu_ple.zig");
const q4f = @import("xpu_q4fast.zig");
const moe_xmx = @import("xpu_moe_xmx.zig");
const pf = @import("xpu_prefill.zig");
const graph = @import("xpu_graph.zig");
const multislot = @import("xpu_multislot.zig");

const Runner = fwd.Runner;
const RankSeq = st.RankSeq;
const Seq = st.Seq;
const RankActs = st.RankActs;
const KvRefs = st.KvRefs;
const layers_n = ld.layers_n;
const dims = ld.dims;
const streams = ld.streams;
const wide = ld.wide;
const eps = ld.eps;
const vocab = ld.vocab;
const moe_w = ld.moe_w;
const head_dim = ld.head_dim;
const index_heads = ld.index_heads;
const index_dim = ld.index_dim;
const index_ratio = ld.index_ratio;
const index_idw = ld.index_idw;
const max_attn_slices = ld.max_attn_slices;
const ple_tail_n = ld.ple_tail_n;
const max_tp = ld.max_tp;
const max_verify_rows = ld.max_verify_rows;
const attn_tile_rows = ld.attn_tile_rows;
const Dev = ld.Dev;
const Q4 = ld.Q4;
const HcW = ld.HcW;
const LayerW = ld.LayerW;
const off = ld.off;
const SpSlice = @import("xpu_tp").SpSlice;

pub fn checkIds(ids: []const u32) !void {
    for (ids) |tok| if (tok >= vocab) return error.InvalidTokenId;
}

pub fn linearBf16(d: *Dev, q: Q4, x: *anyopaque, y: *anyopaque, rows: usize) !void {
    if (q.n == 0 or rows == 0) return;
    const k_i: i32 = @intCast(q.k);
    const n_i: i32 = @intCast(q.n);
    const r_i: i32 = @intCast(rows);
    if (d.kf_q4) |kf| if (rows <= q4f.max_rows) {
        const plan = q4f.qmvPlan(q.k, q.n);
        const ks: i32 = @intCast(plan.ks);
        if (rows == 1) {
            try d.launch(kf.qmv1_bf16, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, ks });
        } else {
            try d.launch(kf.qmv16_bf16, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i, ks });
        }
        return;
    };
    const groups = q.k / 32;
    const split4 = (groups >= 16) and ((groups & 3) == 0);
    const nb_total = (q.n + 15) / 16;
    const gx_small: u32 = @intCast(if (split4) nb_total else (nb_total + 3) / 4);
    if (rows == 1) {
        try d.launch(d.k.qmv1_bf16, .{ .x = gx_small }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i });
    } else if (rows <= 16) {
        try d.launch(d.k.qmv16_bf16, .{ .x = gx_small, .y = 1 }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    } else if (d.kf_prefill) |kp| {
        if (kp.w8) |w8| if (w8.layout.denseFits(rows, q.k)) return linearW8(d, w8, q, x, y, rows, false);
        try d.launch(kp.qmm_bf16, .{ .x = pf.qmmX(q.n), .y = pf.rowTiles(rows) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    } else {
        try d.launch(d.k.qmm_bf16, .{ .x = @intCast((q.n + 63) / 64), .y = @intCast((rows + 31) / 32) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    }
}

/// Exact BF16-activation Q4 linear (never quantizes activations to W4A8 int8).
/// Used by packed DFlash2 (`XPU_DF2_PACKED=1`) so C >= 4 batches (`rows > 16`) keep full BF16 draft
/// probabilities and split-K occupancy on narrow projections (`q.n <= 4096`) while reading wide weights
/// (`gate_up`, shortlist/full `lm_head`) once via `fn_qmm_bf16_fast`.
pub fn linearBf16Exact(d: *Dev, q: Q4, x: *anyopaque, y: *anyopaque, rows: usize) !void {
    if (q.n == 0 or rows == 0) return;
    if (rows <= q4f.max_rows) return linearBf16(d, q, x, y, rows);
    const k_i: i32 = @intCast(q.k);
    const n_i: i32 = @intCast(q.n);
    const r_i: i32 = @intCast(rows);
    if (d.kf_q4) |kf| if (q.n <= 4096 or d.kf_prefill == null) {
        const plan = q4f.qmvPlan(q.k, q.n);
        const ks: i32 = @intCast(plan.ks);
        var r0: usize = 0;
        while (r0 < rows) {
            const chunk = @min(q4f.max_rows, rows - r0);
            const xp = off(x, r0 * q.k * 2);
            const yp = off(y, r0 * q.n * 2);
            if (chunk == 1) {
                try d.launch(kf.qmv1_bf16, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, xp, yp, k_i, n_i, ks });
            } else {
                try d.launch(kf.qmv16_bf16, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, xp, yp, k_i, n_i, @as(i32, @intCast(chunk)), ks });
            }
            r0 += chunk;
        }
        return;
    };
    if (d.kf_prefill) |kp| {
        try d.launch(kp.qmm_bf16, .{ .x = pf.qmmX(q.n), .y = pf.rowTiles(rows) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    } else {
        try d.launch(d.k.qmm_bf16, .{ .x = @intCast((q.n + 63) / 64), .y = @intCast((rows + 31) / 32) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    }
}

pub fn linearF32(d: *Dev, q: Q4, x: *anyopaque, y: *anyopaque, rows: usize) !void {
    if (q.n == 0 or rows == 0) return;
    const k_i: i32 = @intCast(q.k);
    const n_i: i32 = @intCast(q.n);
    const r_i: i32 = @intCast(rows);
    if (d.kf_q4) |kf| if (rows <= q4f.max_rows) {
        const plan = q4f.qmvPlan(q.k, q.n);
        const ks: i32 = @intCast(plan.ks);
        if (rows == 1) {
            try d.launch(kf.qmv1_f32, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, ks });
        } else {
            try d.launch(kf.qmv16_f32, .{ .x = plan.x }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i, ks });
        }
        return;
    };
    const groups = q.k / 32;
    const split4 = (groups >= 16) and ((groups & 3) == 0);
    const nb_total = (q.n + 15) / 16;
    const gx_small: u32 = @intCast(if (split4) nb_total else (nb_total + 3) / 4);
    if (rows == 1) {
        try d.launch(d.k.qmv1_f32, .{ .x = gx_small }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i });
    } else if (rows <= 16) {
        try d.launch(d.k.qmv16_f32, .{ .x = gx_small, .y = 1 }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    } else if (d.kf_prefill) |kp| {
        if (kp.w8) |w8| if (w8.layout.denseFits(rows, q.k)) return linearW8(d, w8, q, x, y, rows, true);
        try d.launch(kp.qmm_f32, .{ .x = pf.qmmX(q.n), .y = pf.rowTiles(rows) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    } else {
        try d.launch(d.k.qmm_f32, .{ .x = @intCast((q.n + 63) / 64), .y = @intCast((rows + 31) / 32) }, .{ q.w.?, q.s.?, q.b.?, x, y, k_i, n_i, r_i });
    }
}

/// One quantized activation of the XPU_FAST_PREFILL=2 scratch (pf.Q8 at byte `at` of the base buffer).
const Q8Ptrs = struct { q: *anyopaque, s: *anyopaque, b: *anyopaque, ms: i32 };

fn q8Ptrs(base: *anyopaque, at: usize, q: pf.Q8) Q8Ptrs {
    return .{ .q = off(base, at), .s = off(base, at + q.sOff()), .b = off(base, at + q.bOff()), .ms = @intCast(q.ms) };
}

/// XPU_FAST_PREFILL=2: fn_act_q8_g32 of `rows` x `k` BF16 rows at `x` into the dense scratch (pf.W8Layout.dq).
fn quantDense(d: *Dev, w8: ld.PrefillW8, x: *anyopaque, rows: usize, k: usize) !Q8Ptrs {
    const p = q8Ptrs(w8.base.?, w8.layout.dq_off, .{ .ms = w8.layout.ms_d, .k = k });
    try d.launch(w8.act_q8, .{ .x = pf.actQ8X(k), .y = pf.actQ8Y(rows) }, .{ x, p.q, p.s, p.b, @as(i32, @intCast(rows)), @as(i32, @intCast(k)), p.ms });
    return p;
}

/// XPU_PREFILL_V2=1: the quantized MIXED that fn_hc_upmix_w4a8_v2 left for `rows` rows of `x`, or null.
fn mixedQ8(d: *Dev, x: *anyopaque, rows: usize, k: usize) ?Q8Ptrs {
    const v = d.kf_v2 orelse return null;
    const w = v.w8 orelse return null;
    if (v.mixed_rows == 0 or v.mixed_rows != rows or v.mixed_ptr != x) return null;
    if (k != w.layout.mq_k) return null;
    return q8Ptrs(w.base.?, w.layout.mq_off, w.layout.mq(k));
}

/// XPU_PREFILL_V2=1: forget the quantized MIXED of this rank (a kernel or copy other than hcReadout wrote mixed).
pub fn mixedDirty(d: *Dev) void {
    if (d.kf_v2) |*v| v.mixed_rows = 0;
}

/// XPU_FAST_PREFILL=2 linear for rows > 16: quantize X (or take the quantized MIXED), then the W4A8 GEMM.
fn linearW8(d: *Dev, w8: ld.PrefillW8, q: Q4, x: *anyopaque, y: *anyopaque, rows: usize, f32_out: bool) !void {
    const p = mixedQ8(d, x, rows, q.k) orelse try quantDense(d, w8, x, rows, q.k);
    try linearW8Q(d, w8, q, p, y, rows, f32_out);
}

/// The W4A8 GEMM of an already quantized X: 256 x 256 v2 tiles (XPU_PREFILL_V2=1, rows and N >= 256), else 128-row
/// tiles above 64 rows, else 64-row tiles. Every variant gives the same bits.
fn linearW8Q(d: *Dev, w8: ld.PrefillW8, q: Q4, p: Q8Ptrs, y: *anyopaque, rows: usize, f32_out: bool) !void {
    if (d.kf_v2) |v| if (v.w8) |w| if (pf.qmmV2(rows, q.n)) {
        try d.launch(if (f32_out) w.qmm_f32 else w.qmm_bf16, .{ .x = pf.qmmV2X(q.n), .y = pf.qmmV2Y(rows) }, .{
            q.w.?, q.s.?, q.b.?, p.q, p.s, p.b, p.ms, @as(i32, @intCast(q.k)), @as(i32, @intCast(q.n)), @as(i32, @intCast(rows)), y,
        });
        return;
    };
    // WP-K14d V3: XPU_PF_QMM4 mode 1/2/3 runs both f32/bf16 v3 tiles; mode 4 runs winning f32_128x128 + router_v2 only.
    if (d.kf_qmmv3) |k| if (pf.qmmV3Fits(k.mode, rows, q.n) and (k.mode != 4 or f32_out)) {
        const kern = if (f32_out) switch (k.mode) {
            1 => k.f32_256x128,
            2 => k.f32_128x256,
            3, 4 => k.f32_128x128,
            else => unreachable,
        } else switch (k.mode) {
            1 => k.bf16_256x128,
            2 => k.bf16_128x256,
            3 => k.bf16_128x128,
            else => unreachable,
        };
        try d.launch(kern, .{ .x = pf.qmmV3TileX(k.mode, q.n), .y = pf.qmmV3TileY(k.mode, rows) }, .{
            q.w.?, q.s.?, q.b.?, p.q, p.s, p.b, p.ms, @as(i32, @intCast(q.k)), @as(i32, @intCast(q.n)), @as(i32, @intCast(rows)), y,
        });
        return;
    };
    const big = rows > 64;
    const kern = if (f32_out) (if (big) w8.qmm_f32 else w8.qmm_f32_64) else (if (big) w8.qmm_bf16 else w8.qmm_bf16_64);
    try d.launch(kern, .{ .x = pf.qmmW8X(q.n), .y = pf.qmmW8Y(rows) }, .{
        q.w.?, q.s.?, q.b.?, p.q, p.s, p.b, p.ms, @as(i32, @intCast(q.k)), @as(i32, @intCast(q.n)), @as(i32, @intCast(rows)), y,
    });
}

pub fn hcReadout(d: *Dev, a: *RankActs, hc: HcW, h_ptr: *anyopaque, br_ptr: *anyopaque, inj_in: *anyopaque, has_br: i32, rows: usize) !void {
    mixedDirty(d);
    // XPU_PREFILL_V2=1 on rows > 16: 4 rows a work-group, NORM also quantized for the W4A8 hc_down when it runs
    if (rows > q4f.max_rows) if (d.kf_v2) |v| if (v.hc_pre4 != null) {
        const r_i: i32 = @intCast(rows);
        if (v.w8 != null) if (d.kf_prefill) |kp| if (kp.w8) |w8| if (w8.layout.denseFits(rows, hc.down.k)) {
            const p = q8Ptrs(w8.base.?, w8.layout.dq_off, .{ .ms = w8.layout.ms_d, .k = hc.down.k });
            try d.launch(v.hc_pre4_q8, .{ .x = 4, .y = pf.hcPre4Y(rows) }, .{ h_ptr, br_ptr, inj_in, hc.scale, a.norm, eps, has_br, r_i, p.q, p.s, p.b, p.ms });
            return hcReadoutPost(d, a, hc, rows, p);
        };
        try d.launch(v.hc_pre4, .{ .x = 4, .y = pf.hcPre4Y(rows) }, .{ h_ptr, br_ptr, inj_in, hc.scale, a.norm, eps, has_br, r_i });
        return hcReadoutPost(d, a, hc, rows, null);
    };
    // XPU_PF_HC_Q8=1 on rows > 16 with the dense W4A8 scratch (XPU_FAST_PREFILL=2): fn_hc_writeback_norm_pre8_q8 writes
    // H, NORM and quantized NORM in one 8-row-per-WG (64/80-thread) launch, and hc_down reads that (no fn_act_q8_g32)
    if (rows > q4f.max_rows) if (d.hc_wbn_q8) |k| if (d.kf_prefill) |kp| if (kp.w8) |w8| if (w8.layout.denseFits(rows, hc.down.k)) {
        const p = denseQ8(w8, hc.down.k);
        try d.launch(k, .{ .x = @intCast((rows + 7) / 8), .y = 1 }, .{ h_ptr, br_ptr, inj_in, hc.scale, a.norm, eps, has_br, @as(i32, @intCast(rows)), p.q, p.s, p.b, p.ms });
        return hcReadoutPost(d, a, hc, rows, p);
    };
    const wb_norm = if (d.kf_ctrl) |kf| kf.hc_writeback_norm else d.k.hc_writeback_norm;
    try d.launch(wb_norm, .{ .x = 4, .y = @intCast(rows) }, .{ h_ptr, br_ptr, inj_in, hc.scale, a.norm, eps, has_br });
    try hcReadoutPost(d, a, hc, rows, null);
}

/// The dense W4A8 scratch of a `k`-column activation (where quantDense and fn_hc_writeback_norm_pre8_q8 write).
fn denseQ8(w8: ld.PrefillW8, k: usize) Q8Ptrs {
    return q8Ptrs(w8.base.?, w8.layout.dq_off, .{ .ms = w8.layout.ms_d, .k = k });
}

/// XPU_TP_SP_HC: `a` with its row-indexed HC buffers (h, norm, act, inj, mixed) starting at row `row0`, for the HC
/// readout of a rank's row slice. Every other buffer is shared with `a`.
pub fn spActs(a: *const RankActs, shp: ld.TpShape, row0: usize) RankActs {
    var s = a.*;
    s.h = off(a.h, row0 * shp.ms.wide * 2);
    s.norm = off(a.norm, row0 * shp.ms.wide * 2);
    s.act = off(a.act, row0 * shp.ms.low * 2);
    s.inj = off(a.inj, row0 * streams * 2);
    s.mixed = off(a.mixed, row0 * shp.ms.dims * 2);
    return s;
}

/// XPU_TP_SP_HC: the branch-free HC readout of rows [sl.row0, sl.row0 + sl.n) (Layer 1's attention readout after
/// PLE): H, NORM, ACT, INJ and MIXED of the slice only.
pub fn hcReadoutSp(d: *Dev, a: *RankActs, shp: ld.TpShape, hc: HcW, sl: SpSlice) !void {
    var s = spActs(a, shp, sl.row0);
    try hcReadout(d, &s, hc, s.h, a.dummy, a.dummy, 0, sl.n);
}

/// XPU_TP_SP_HC: the HC readout of rank `rank`'s slice `sl` straight from the TP=2 ReduceScatter: one
/// fn_hc_rs_wbn_q8_{f32,bf16} launch sums the two partials (`mine`, `peer`, both local) in rank order and writes H,
/// NORM and the quantized NORM, then hc_down and the up-mix run on the slice.
pub fn hcReadoutRsSp(d: *Dev, a: *RankActs, shp: ld.TpShape, hc: HcW, sl: SpSlice, mine: *anyopaque, peer: *anyopaque, bf16_peer: bool, rank: usize) !void {
    mixedDirty(d);
    const hck = d.hc_kernels orelse return error.SpHcUnavailable;
    const kp = d.kf_prefill orelse return error.SpHcUnavailable;
    const w8 = kp.w8 orelse return error.SpHcUnavailable;
    if (!w8.layout.denseFits(sl.n, hc.down.k)) return error.SpHcUnavailable;
    var s = spActs(a, shp, sl.row0);
    const p = denseQ8(w8, hc.down.k);
    const k = if (bf16_peer) hck.rs_wbn_q8_bf16 else hck.rs_wbn_q8_f32;
    try d.launch(k, .{ .x = @intCast((sl.n + 7) / 8), .y = 1 }, .{
        s.h, mine, peer, s.inj, hc.scale, s.norm, eps, @as(i32, @intCast(rank)), @as(i32, @intCast(sl.n)), p.q, p.s, p.b, p.ms,
    });
    try hcReadoutPost(d, &s, hc, sl.n, p);
}

/// XPU_TP_SP_HC: the last layer's MoE writeback of rank `rank`'s slice `sl` straight from the TP=2 ReduceScatter
/// (fn_hc_rs_writeback_only_{f32,bf16}: the rank-ordered sum, then fn_hc_writeback_only).
pub fn hcWritebackRsSp(d: *Dev, a: *RankActs, shp: ld.TpShape, sl: SpSlice, mine: *anyopaque, peer: *anyopaque, bf16_peer: bool, rank: usize) !void {
    const hck = d.hc_kernels orelse return error.SpHcUnavailable;
    const k = if (bf16_peer) hck.rs_wb_only_bf16 else hck.rs_wb_only_f32;
    try d.launch(k, .{ .x = @intCast(sl.n), .y = @intCast(shp.ms.dims / 256) }, .{
        off(a.h, sl.row0 * shp.ms.wide * 2), mine, peer, off(a.inj, sl.row0 * streams * 2), @as(i32, @intCast(rank)), @as(i32, @intCast(sl.n)),
    });
}

/// Runs `hc_down` + `hc_upmix` assuming `a.h` and `a.norm` were already produced (e.g. by `allReduceHcNormSpin`).
pub fn hcReadoutPostNorm(d: *Dev, a: *RankActs, hc: HcW, rows: usize) !void {
    mixedDirty(d);
    try hcReadoutPost(d, a, hc, rows, null);
}

/// hcReadoutPostNorm with NORM optionally already quantized (`nq`, fn_hc_writeback_norm_pre8_q8 / pre4_q8 / rs_wbn_q8). XPU_PREFILL_V2=1
/// runs fn_hc_down_w4a8_v2 (ACT also quantized) and fn_hc_upmix_w4a8_v2 (MIXED also quantized, for mixedQ8).
fn hcReadoutPost(d: *Dev, a: *RankActs, hc: HcW, rows: usize, nq: ?Q8Ptrs) !void {
    const ndn_i: i32 = @intCast(hc.n_down);
    const r_i: i32 = @intCast(rows);
    if (d.kf_q4) |kf| if (rows <= q4f.max_rows) {
        const down_args = .{ a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, ndn_i, hc.has_inj };
        const up_args = .{ a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed };
        if (rows == 1) {
            try d.launch(kf.hc_down_1, .{ .x = q4f.hcDownTiles(hc.n_down) }, down_args);
            try d.launch(kf.hc_upmix_1, .{ .x = q4f.hcUpmixTiles(hc.up.n) }, up_args);
        } else {
            try d.launch(kf.hc_down_mr, .{ .x = q4f.hcDownTiles(hc.n_down) }, down_args ++ .{r_i});
            const upmix = if (d.kf_vf) |kv| kv.hc_upmix else kf.hc_upmix_mr; // XPU_VERIFY_FUSE=1: same args, same bits
            try d.launch(upmix, .{ .x = q4f.hcUpmixTiles(hc.up.n) }, up_args ++ .{r_i});
        }
        return;
    };
    if (rows <= 16) {
        try d.launch(d.k.hc_down_1, .{ .x = @intCast((hc.n_down + 15) / 16), .y = @intCast(rows) }, .{
            a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, ndn_i, hc.has_inj,
        });
        try d.launch(d.k.hc_upmix_1, .{ .x = @intCast(hc.up.n / 256), .y = @intCast(rows) }, .{
            a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed,
        });
    } else if (d.kf_prefill) |kp| {
        if (kp.w8) |w8| if (w8.layout.denseFits(rows, hc.down.k)) {
            const xn = nq orelse try quantDense(d, w8, a.norm, rows, hc.down.k);
            if (d.kf_v2) |*v| if (v.w8) |w| if (hc.up.k == w.layout.aq.k and hc.down.k == 4 * w.layout.mq_k and hc.up.n == hc.down.k) {
                const l = w.layout;
                const aq = q8Ptrs(w.base.?, l.aq_off, l.aq);
                const mq = q8Ptrs(w.base.?, l.mq_off, l.mq(l.mq_k));
                try d.launch(w.hc_down, .{ .x = 1, .y = pf.rowTiles(rows) }, .{
                    xn.q, xn.s, xn.b, xn.ms, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj, aq.q, aq.s, aq.b, aq.ms,
                });
                try d.launch(w.hc_upmix, .{ .x = pf.hcUpmixW8X(hc.up.n), .y = pf.rowTiles(rows) }, .{
                    aq.q, aq.s, aq.b, aq.ms, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i, mq.q, mq.s, mq.b, mq.ms,
                });
                v.mixed_rows = rows;
                v.mixed_ptr = a.mixed;
                return;
            };
            if (d.hc_kernels) |hck| {
                const nbt = (hc.n_down + 15) / 16;
                const y32: u32 = @intCast((rows + 31) / 32);
                try d.launch(hck.down, .{ .x = @intCast((nbt + 7) / 8), .y = y32 }, .{
                    xn.q, xn.s, xn.b, xn.ms, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj,
                });
                try d.launch(hck.upmix, .{ .x = @intCast(hc.up.n / 256), .y = y32 }, .{
                    a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i,
                });
                return;
            }
            try d.launch(w8.hc_down, .{ .x = pf.hcDownX(hc.n_down, kp.hcd_tiles), .y = pf.rowTiles(rows) }, .{
                xn.q, xn.s, xn.b, xn.ms, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj,
            });
            const xa = try quantDense(d, w8, a.act, rows, hc.up.k);
            try d.launch(w8.hc_upmix, .{ .x = pf.hcUpmixW8X(hc.up.n), .y = pf.rowTiles(rows) }, .{
                xa.q, xa.s, xa.b, xa.ms, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i,
            });
            return;
        };
        try d.launch(kp.hc_down, .{ .x = pf.hcDownX(hc.n_down, kp.hcd_tiles), .y = pf.rowTiles(rows) }, .{
            a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj,
        });
        try d.launch(kp.hc_upmix, .{ .x = pf.hcUpmixX(hc.up.n), .y = pf.rowTiles(rows) }, .{
            a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i,
        });
    } else {
        try d.launch(d.k.hc_down_wide, .{ .x = @intCast((hc.n_down + 63) / 64), .y = @intCast((rows + 31) / 32) }, .{
            a.norm, hc.down.w.?, hc.down.s.?, hc.down.b.?, a.act, a.inj, r_i, ndn_i, hc.has_inj,
        });
        try d.launch(d.k.hc_upmix_dpas, .{ .x = @intCast(hc.up.n / 256), .y = @intCast((rows + 31) / 32) }, .{
            a.act, a.norm, hc.up.w.?, hc.up.s.?, hc.up.b.?, a.mixed, r_i,
        });
    }
}

pub fn gdnRank(r: *Runner, rk: usize, lw: *const LayerW, li: usize, rs: *RankSeq, rows: usize, inplace: bool, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);
    const r_i: i32 = @intCast(rows);

    const proj_dst = if (inplace) a.proj else rs.saved_proj[li];
    try linearBf16(d, lw.proj, a.mixed, proj_dst, rows);
    const st_out = if (inplace) rs.state[li] else rs.tmp_state[li];

    if (gdnExact(d, shp, rows)) |gx| {
        try gdnStep(d, gx, shp, lw, proj_dst, rs.conv[li], rs.state[li], st_out, a.gout, rows, inplace);
        try linearF32(d, lw.out, a.gout, out_f32, rows);
        return;
    }
    if (r.gdn_fast) if (gdnChunk(d, a, rows)) |kc| {
        // WP-K14b / XPU_PF_GDN4=1: full-range GDN4 keeping the winning kernels on B70 (front_fast, stock prep,
        // scan_v2, norm_fast; prep_v3 regressed +24 ms/8K due to 55 KiB SLM occupancy cap).
        const sc = a.gdn_chunk.?;
        const gx4 = (rows + 15) / 16;
        const gy4 = (2 * shp.nk + shp.nv + 7) / 8;
        try d.launch(kc.front_fast, .{ .x = @intCast(gx4), .y = @intCast(gy4) }, .{
            proj_dst, rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, a.gq, a.gk, a.gv, a.ggb, r_i, nk_i, nv_i,
        });
        try d.launch(kc.prep, .{ .x = @intCast(ld.gdnChunkCount(rows)), .y = @intCast(shp.nv) }, .{
            a.gq, a.gk, a.gv, a.ggb, sc.wt, sc.ut, sc.qkt, sc.dv, r_i, nk_i, nv_i,
        });
        try d.launch(kc.scan_v2, .{ .x = ld.gdn_chunk_vtiles, .y = @intCast(shp.nv) }, .{
            a.gq, a.gk, sc.wt, sc.ut, sc.qkt, sc.dv, rs.state[li], st_out, r_i, a.ys, nk_i, nv_i,
        });
        try d.launch(kc.norm_fast, .{ .x = @intCast((rows + 31) / 32), .y = @intCast(shp.nv) }, .{
            a.ys, proj_dst, lw.norm.?, eps, a.gout, r_i, nk_i, nv_i,
        });
        if (inplace) {
            try d.launch(d.k.shift_window, .{ .x = @intCast((shp.gdn_conv + 255) / 256) }, .{
                rs.conv[li], proj_dst, @as(i64, @intCast(shp.gdn_pw)), r_i, @as(i32, 3), @as(i32, @intCast(shp.gdn_conv)),
            });
        }
        return linearF32(d, lw.out, a.gout, out_f32, rows);
    };
    if (gdnChunk(d, a, rows) != null) if (d.kf_v2) |v| if (v.gdn) |g| {
        const q = try gdnSubRanges(d, a, g, shp, lw, proj_dst, rs.conv[li], rs.state[li], st_out, rows);
        if (inplace) {
            try d.launch(d.k.shift_window, .{ .x = @intCast((shp.gdn_conv + 255) / 256) }, .{
                rs.conv[li], proj_dst, @as(i64, @intCast(shp.gdn_pw)), r_i, @as(i32, 3), @as(i32, @intCast(shp.gdn_conv)),
            });
        }
        if (q) |p| return linearW8Q(d, d.kf_prefill.?.w8.?, lw.out, p, out_f32, rows, true);
        return linearF32(d, lw.out, a.gout, out_f32, rows);
    };
    try d.launch(d.k.gdn_front, .{ .x = @intCast(rows), .y = @intCast(shp.nk + shp.nv) }, .{
        proj_dst, rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, a.gq, a.gk, a.gv, a.ggb, nk_i, nv_i,
    });
    if (gdnChunk(d, a, rows)) |kc| {
        const sc = a.gdn_chunk.?;
        try d.launch(kc.prep, .{ .x = @intCast(ld.gdnChunkCount(rows)), .y = @intCast(shp.nv) }, .{
            a.gq, a.gk, a.gv, a.ggb, sc.wt, sc.ut, sc.qkt, sc.dv, r_i, nk_i, nv_i,
        });
        try d.launch(kc.scan, .{ .x = ld.gdn_chunk_vtiles, .y = @intCast(shp.nv) }, .{
            a.gq, a.gk, sc.wt, sc.ut, sc.qkt, sc.dv, rs.state[li], st_out, r_i, a.ys, nk_i, nv_i,
        });
    } else {
        try d.launch(d.k.gdn_rows, .{ .x = 16, .y = @intCast(shp.nv) }, .{
            a.gq, a.gk, a.gv, a.ggb, rs.state[li], st_out, r_i, a.ys, nk_i, nv_i,
        });
    }
    try d.launch(d.k.gdn_norm, .{ .x = @intCast(rows), .y = @intCast(shp.nv) }, .{
        a.ys, proj_dst, lw.norm.?, eps, a.gout, nk_i, nv_i,
    });
    if (inplace) {
        try d.launch(d.k.shift_window, .{ .x = @intCast((shp.gdn_conv + 255) / 256) }, .{
            rs.conv[li], proj_dst, @as(i64, @intCast(shp.gdn_pw)), r_i, @as(i32, 3), @as(i32, @intCast(shp.gdn_conv)),
        });
    }
    try linearF32(d, lw.out, a.gout, out_f32, rows);
}

/// XPU_PREFILL_V2=1 GDN prefill (XPU_GDN_CHUNK=1, rows >= 64): front, chunk prep (section 4b on all 8 sub-groups),
/// chunk scan and norm on 512-row sub-ranges, so the W, U and QKc scratch of a sub-range stays in L2 from prep to scan.
/// The sub-ranges start at multiples of 64 rows, so their chunks are the chunks of the whole range; the f32 state goes
/// from one sub-range scan to the next through `state_out` (the scan loads and stores the full f32 H), and the front
/// reads the conv taps of the absolute rows: every output has the bits of one pass over `rows`. With the W4A8 scratch
/// the norm also writes the quantized GOUT (dense region) and the function returns it for the out projection.
fn gdnSubRanges(d: *Dev, a: *RankActs, g: ld.GdnSubKernels, shp: ld.TpShape, lw: *const LayerW, p: *anyopaque, conv: *anyopaque, state_in: *anyopaque, state_out: *anyopaque, rows: usize) !?Q8Ptrs {
    const sc = a.gdn_chunk.?;
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);
    const kv = shp.nv * 128;
    var gq: ?Q8Ptrs = null;
    if (d.kf_prefill) |kp| if (kp.w8) |w8| if (w8.layout.denseFits(rows, kv)) {
        gq = q8Ptrs(w8.base.?, w8.layout.dq_off, .{ .ms = w8.layout.ms_d, .k = kv });
    };
    var r0: usize = 0;
    while (r0 < rows) : (r0 += pf.gdn_sub_rows) {
        const len = @min(pf.gdn_sub_rows, rows - r0);
        const len_i: i32 = @intCast(len);
        const r0_i: i32 = @intCast(r0);
        const qk_at = r0 * shp.nk * 128 * 4;
        const v_at = r0 * kv * 4;
        const sin = if (r0 == 0) state_in else state_out;
        try d.launch(g.front_r0, .{ .x = @intCast(len), .y = @intCast(shp.nk + shp.nv) }, .{
            p, conv, lw.cw.?, lw.a_log.?, lw.dt.?, a.gq, a.gk, a.gv, a.ggb, nk_i, nv_i, r0_i,
        });
        try d.launch(g.prep, .{ .x = @intCast(ld.gdnChunkCount(len)), .y = @intCast(shp.nv) }, .{
            off(a.gq, qk_at), off(a.gk, qk_at), off(a.gv, v_at), off(a.ggb, r0 * shp.nv * 2 * 4), sc.wt, sc.ut, sc.qkt, sc.dv, len_i, nk_i, nv_i,
        });
        try d.launch(d.kf_gdnchunk.?.scan, .{ .x = ld.gdn_chunk_vtiles, .y = @intCast(shp.nv) }, .{
            off(a.gq, qk_at), off(a.gk, qk_at), sc.wt, sc.ut, sc.qkt, sc.dv, sin, state_out, len_i, off(a.ys, v_at), nk_i, nv_i,
        });
        if (gq) |q| {
            try d.launch(g.norm_q8, .{ .x = @intCast(len), .y = @intCast(shp.nv) }, .{
                a.ys, p, lw.norm.?, eps, a.gout, nk_i, nv_i, r0_i, q.q, q.s, q.b, q.ms,
            });
        }
    }
    if (gq == null) {
        try d.launch(d.k.gdn_norm, .{ .x = @intCast(rows), .y = @intCast(shp.nv) }, .{
            a.ys, p, lw.norm.?, eps, a.gout, nk_i, nv_i,
        });
    }
    return gq;
}

/// XPU_GDN_CHUNK=1: fn_gdn_chunk_prep + fn_gdn_chunk_scan replace fn_gdn_rows for `rows` >= 64 when the image and
/// the scratch are loaded; fewer rows stay on fn_gdn_rows.
pub fn gdnChunk(d: *const Dev, a: *const RankActs, rows: usize) ?ld.GdnChunkKernels {
    const kc = d.kf_gdnchunk orelse return null;
    if (a.gdn_chunk == null or !gdnChunkRows(rows)) return null;
    return kc;
}

/// The chunked-WY prefill takes `rows` rows: at least one full chunk.
pub fn gdnChunkRows(rows: usize) bool {
    return rows >= ld.gdn_chunk_rows;
}

/// XPU_FUSE_STEP=1: the one-launch exact GDN step for 1..16 rows, when its image's head ratio is this rank's.
pub fn gdnExact(d: *const Dev, shp: ld.TpShape, rows: usize) ?ld.GdnExactKernels {
    const gx = d.kf_gdnx orelse return null;
    if (rows == 0 or rows > q4f.max_rows or shp.nv != shp.nk * gx.ratio) return null;
    return gx;
}

/// fn_gdn_front + fn_gdn_rows + fn_gdn_norm (+ fn_shift_window of `rows` rows when `inplace`) in one launch:
/// `rows` projection rows `p` from window `conv`, `state_in` -> `state_out`, gated output rows to `out`.
pub fn gdnStep(d: *Dev, gx: ld.GdnExactKernels, shp: ld.TpShape, lw: *const LayerW, p: *anyopaque, conv: *anyopaque, state_in: *anyopaque, state_out: *anyopaque, out: *anyopaque, rows: usize, inplace: bool) !void {
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);
    const in_i: i32 = @intFromBool(inplace);
    const head = .{ p, conv, lw.cw.?, lw.a_log.?, lw.dt.?, lw.norm.?, state_in, state_out, out, eps };
    if (rows == 1) {
        try d.launch(gx.step_1, .{ .x = @intCast(shp.nk) }, head ++ .{ in_i, nk_i, nv_i });
    } else {
        try d.launch(gx.step_mr, .{ .x = @intCast(shp.nk) }, head ++ .{ @as(i32, @intCast(rows)), in_i, nk_i, nv_i });
    }
}

/// The int8 sparse attention shares one work-group per KV head when its query heads fit in 8 sub-groups.
pub fn useGqa8(nq: usize, nkv: usize) bool {
    return nkv > 0 and nq % nkv == 0 and nq / nkv <= 8;
}

/// XPU_ATTN_PREFILL=1: the fn_attn_prefill.cl kernels replace fn_qsa_scores_int8 (fn_qsa_scores_xmx_int8) and
/// fn_attn_sparse_gqa8_int8 + fn_attn_merge_gate (fn_attn_prefill_tile8_int8 after fn_qsa_tile8_union, or
/// fn_attn_prefill_gqa8_int8 on a tile of fewer than 8 rows) for more than 16 rows on the int8 cache when the image is
/// loaded and the shard has 8 query heads a KV head (Qwen4-35B-A3B at TP 1 and 2). Everything else stays on the stock
/// kernels.
pub fn attnPrefill(d: *const Dev, kv_int8: bool, nq: usize, nkv: usize, rows: usize) ?ld.AttnPrefillKernels {
    const k = d.kf_attnprefill orelse return null;
    if (!kv_int8 or !attnPrefillShape(nq, nkv) or !attnPrefillRows(rows)) return null;
    return k;
}

/// XPU_PF_QSA4: 0 = off, 1 = tile8_v4 + prep_pf, 2 = tile8_v4s + prep_pf, 3 = prep_pf only.
pub fn pfQsa4Mode(pf_qsa4_raw: u32) u8 {
    return switch (pf_qsa4_raw) {
        1 => ld.PF_QSA4_TILE8_V4,
        2 => ld.PF_QSA4_TILE8_V4S,
        3 => 3,
        else => ld.PF_QSA4_OFF,
    };
}

/// Returns the attention kernel handle for the current QSA4 mode, or null to use the standard tile8.
pub fn pfQsa4Tile8Kernel(k: ld.AttnPrefillKernels, mode: u8) ?ze.H {
    return switch (mode) {
        ld.PF_QSA4_TILE8_V4 => k.tile8_v4,
        ld.PF_QSA4_TILE8_V4S => k.tile8_v4s,
        else => null,
    };
}

/// The prefill kernel's shards: 8 query heads a KV head, the M = 8 of its DPAS.
pub fn attnPrefillShape(nq: usize, nkv: usize) bool {
    return useGqa8(nq, nkv) and nq / nkv == 8;
}

/// The prefill kernel's row counts: prompt chunks of more than 16 rows (verify windows keep the stock kernels).
pub fn attnPrefillRows(rows: usize) bool {
    return rows > max_verify_rows;
}

/// fn_attn_prefill_tile8_int8 takes a tile of at least 8 rows; fewer rows run on fn_attn_prefill_gqa8_int8.
pub fn attnTile8(rows: usize) bool {
    return rows >= ld.attn_tile8_rows;
}

/// The 8-row tiles of `rows` rows (the grid x of fn_qsa_tile8_union and fn_attn_prefill_tile8_int8).
pub fn attnTile8Count(rows: usize) u32 {
    return @intCast((rows + ld.attn_tile8_rows - 1) / ld.attn_tile8_rows);
}

/// The grid of fn_qsa_scores_xmx_int8 over `rows` rows whose last row completes `complete_max` blocks.
pub fn qsaScoresXmxGrid(rows: usize, complete_max: usize) [2]u32 {
    return .{ @intCast((rows + ld.qsa_xmx_rows - 1) / ld.qsa_xmx_rows), @intCast((complete_max + ld.qsa_xmx_blocks - 1) / ld.qsa_xmx_blocks) };
}

/// A chunk at `pos0` whose last row has at most 2051 keys: every row is dense (fn_qsa_select would keep all its keys),
/// so the prefill kernel runs once on the whole chunk without the scores, the select or the sparse tiles.
pub fn attnPrefillDense(pos0: usize, rows: usize) bool {
    return pos0 + rows <= ld.attn_dense_keys;
}

/// For a chunk that crosses the dense/sparse boundary (`pos0 < 2051` and `pos0 + rows > 2051`), return the dense
/// prefix row count `2051 - pos0` when it is wide enough for a dense `tile8` launch (`>= 8` rows), else `0`.
pub fn attnPrefillDensePrefix(pos0: usize, rows: usize) usize {
    if (pos0 >= ld.attn_dense_keys or pos0 + rows <= ld.attn_dense_keys) return 0;
    const dense_rows = ld.attn_dense_keys - pos0;
    return if (attnTile8(dense_rows)) dense_rows else 0;
}

/// Write `m` rows at `pos0` into a layer's caches: Q, K/V and the indexer keys from the projection `p`, then pool the
/// blocks of 4 indexer keys that these rows complete.
fn qsaPrep(r: *Runner, rk: usize, lw: *const LayerW, kv: KvRefs, p: *anyopaque, q: *anyopaque, iq: *anyopaque, pos0: usize, m: usize) !void {
    const d = &r.devs[rk];
    const shp = r.shp;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const pos0_i: i32 = @intCast(pos0);
    const m_i: i32 = @intCast(m);
    const inv = r.weights[rk].inv_freq;
    const pool_groups = (pos0 + m) / index_ratio - pos0 / index_ratio;
    if (d.graph_dpos) |dpos| {
        // XPU_L0_GRAPH=1 recording: pos0 is read on the device, the pool grid covers any pos0 (xpu_graph.zig)
        const kg = d.kf_graph.?;
        try d.launch(kg.attn_prep, .{ .x = @intCast(m), .y = @intCast(shp.nq + shp.nkv + 5) }, .{
            p,      dpos,  lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, inv,
            q,      kv.kc, kv.kc_s.?,    kv.vc,        kv.vc_s.?,    iq,
            kv.ikc, eps,   pw_i,         nq_i,         nkv_i,
        });
        try d.launch(kg.qsa_pool, .{ .x = graph.poolGroups(m) }, .{
            kv.ikc, kv.pooled, kv.pooled_s.?, dpos, lw.ik_scale.?, inv, eps, m_i,
        });
        return;
    }
    if (r.kv_int8) {
        const prep_args = .{
            p,      pos0_i, lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, inv,
            q,      kv.kc,  kv.kc_s.?,    kv.vc,        kv.vc_s.?,    iq,
            kv.ikc, eps,    pw_i,         nq_i,         nkv_i,
        };
        if (r.pf_qsa4 > 0 and m > 16) {
            if (d.kf_attnprefill) |kp| {
                try d.launch(kp.prep_pf, .{ .x = @intCast(m), .y = @intCast((shp.nq + shp.nkv + 5 + 7) / 8) }, prep_args);
            } else {
                try d.launch(d.kf_kv.?.attn_prep_int8, .{ .x = @intCast(m), .y = @intCast(shp.nq + shp.nkv + 5) }, prep_args);
            }
        } else {
            try d.launch(d.kf_kv.?.attn_prep_int8, .{ .x = @intCast(m), .y = @intCast(shp.nq + shp.nkv + 5) }, prep_args);
        }
        if (pool_groups > 0) {
            try d.launch(d.kf_kv.?.qsa_pool_int8, .{ .x = @intCast(pool_groups) }, .{
                kv.ikc, kv.pooled, kv.pooled_s.?, pos0_i, lw.ik_scale.?, inv, eps, m_i,
            });
        }
        return;
    }
    try d.launch(d.k.attn_prep, .{ .x = @intCast(m), .y = @intCast(shp.nq + shp.nkv + 5) }, .{
        p,    pos0_i, lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, inv,
        q,    kv.kc,  kv.vc,        iq,           kv.ikc,       eps,
        pw_i, nq_i,   nkv_i,
    });
    if (pool_groups > 0) {
        try d.launch(d.k.qsa_pool, .{ .x = @intCast(pool_groups) }, .{
            kv.ikc, kv.pooled, pos0_i, lw.ik_scale.?, inv, eps, m_i,
        });
    }
}

/// Top-512 block select of `rows` score rows from `pos0` into `ids`/`nkr`/`spr`. XPU_FAST_CTRL=1 runs the 4-launch
/// 16-partition select (bit-identical output) once a row has more than 512 complete blocks; else fn_qsa_select.
fn qsaSelect(d: *Dev, a: *RankActs, sc: *anyopaque, pos0: usize, rows: usize, ids: *anyopaque, nkr: *anyopaque, spr: *anyopaque, nb_max: i32) !void {
    const pos0_i: i32 = @intCast(pos0);
    const complete_max = (pos0 + rows) / index_ratio;
    if (d.kf_ctrl) |kf| if (a.qsa_fast) |q| if (complete_max > ld.index_top) {
        const parts: u32 = @intCast(ld.qsa_parts);
        const r_u: u32 = @intCast(rows);
        try d.launch(kf.qsa_hist, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.hist, nb_max });
        try d.launch(kf.qsa_collect, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.hist, q.cand, q.cnt, q.win, nb_max });
        try d.launch(kf.qsa_refine, .{ .x = r_u }, .{ pos0_i, q.hist, q.cand, q.cnt, q.win, q.meta, q.offs, nb_max });
        try d.launch(kf.qsa_emit, .{ .x = parts, .y = r_u }, .{ sc, pos0_i, q.meta, q.offs, ids, nkr, spr, nb_max });
        return;
    };
    try d.launch(d.k.qsa_select, .{ .x = @intCast(rows) }, .{ sc, pos0_i, ids, nkr, spr, nb_max });
}

/// One tile of rows after `qsaPrep`: their scratch slices and position.
const QsaTile = struct {
    pos0: usize,
    rows: usize,
    p: *anyopaque, // [rows, attn_pw] bf16 projection (gate inputs)
    q: *anyopaque, // [rows, nq, 256] bf16
    iq: *anyopaque, // [rows, 4, 128] bf16
    sc: *anyopaque, // [rows, nb_max] f32
    ids: *anyopaque, // [rows, 2052] i32
    nkr: *anyopaque, // [rows] i32
    spr: *anyopaque, // [rows] i32
    pm: *anyopaque, // [rows, nq, 65] f32
    pl: *anyopaque, // [rows, nq, 65] f32
    po: *anyopaque, // [rows, nq, 65, 256] f32
    ao: *anyopaque, // [rows, nq, 256] bf16 (bf16 cache only)
    ag: *anyopaque, // [rows, nq * 256] bf16 gated output
    prefill: ?ld.AttnPrefillKernels = null, // XPU_ATTN_PREFILL=1 (attnPrefill): replaces the sparse kernel and the merge
};

/// Score and select each row's blocks, attend over the selected keys in slices of 32, merge the slices and apply the
/// sigmoid gate into `t.ag`.
fn qsaAttend(r: *Runner, rk: usize, kv: KvRefs, t: QsaTile) !void {
    const d = &r.devs[rk];
    const shp = r.shp;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const pos0_i: i32 = @intCast(t.pos0);
    const rows_i: i32 = @intCast(t.rows);
    const nb_max: i32 = @intCast(@max((r.max_len + index_ratio - 1) / index_ratio, 64));
    const complete_max = (t.pos0 + t.rows) / index_ratio;
    const max_nkeys = @min(t.pos0 + t.rows, 2051);
    const ns = @max((max_nkeys + 31) / 32, 1);
    const ns_i: i32 = @intCast(ns);

    if (d.graph_dpos) |dpos| return qsaAttendGraph(r, rk, kv, t, dpos, nb_max);
    if (r.kv_int8) {
        if (complete_max > ld.index_top) {
            const sargs = .{ t.iq, kv.pooled, kv.pooled_s.?, pos0_i, t.sc, nb_max, rows_i };
            if (t.prefill) |kp| {
                const g = qsaScoresXmxGrid(t.rows, complete_max);
                try d.launch(kp.scores, .{ .x = g[0], .y = g[1] }, sargs);
            } else {
                try d.launch(d.kf_kv.?.qsa_scores_int8, .{ .x = @intCast((t.rows + 15) / 16), .y = @intCast((complete_max + 63) / 64) }, sargs);
            }
        }
        if (t.prefill) |kp| {
            // WP-K13d1 QSA v3: single-launch 100% SLM top-512 block selector handles up to 512 rows/tile.
            try d.launch(kp.topk512, .{ .x = @intCast(t.rows) }, .{ t.sc, pos0_i, t.ids, t.nkr, t.spr, nb_max });
            if (attnTile8(t.rows)) {
                // the 8-row block unions, then each key read once for the 8 rows x 8 query heads of a work-group
                const u = r.acts[rk].attn_union.?;
                const tiles = attnTile8Count(t.rows);
                try d.launch(kp.union8, .{ .x = tiles }, .{ t.ids, t.nkr, t.spr, pos0_i, rows_i, u.ids, u.mask, u.cnt });
                const tk8 = pfQsa4Tile8Kernel(kp, r.pf_qsa4) orelse kp.tile8;
                try d.launch(tk8, .{ .x = tiles, .y = @intCast(shp.nkv) }, .{
                    t.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, u.ids, u.mask, u.cnt, t.p, t.ag, pos0_i, @as(i32, 0), rows_i, nq_i, nkv_i, pw_i,
                });
                return;
            }
            try d.launch(kp.gqa8, .{ .x = @intCast(t.rows), .y = @intCast(shp.nkv) }, .{
                t.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, t.ids, t.nkr, t.spr, t.p, t.ag, pos0_i, @as(i32, 0), nq_i, nkv_i, pw_i,
            });
            return;
        }
        try qsaSelect(d, &r.acts[rk], t.sc, t.pos0, t.rows, t.ids, t.nkr, t.spr, nb_max);
        const args = .{ t.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, t.ids, t.nkr, t.spr, t.pm, t.pl, t.po, ns_i, nq_i, nkv_i };
        if (useGqa8(shp.nq, shp.nkv)) {
            try d.launch(d.kf_kv.?.attn_sparse_gqa8_int8, .{ .x = @intCast(ns), .y = @intCast(shp.nkv), .z = @intCast(t.rows) }, args);
        } else {
            try d.launch(d.kf_kv.?.attn_sparse_int8, .{ .x = @intCast(ns), .y = @intCast(shp.nq), .z = @intCast(t.rows) }, args);
        }
        try d.launch(d.kf_kv.?.attn_merge_gate, .{ .x = @intCast(shp.nq), .y = @intCast(t.rows) }, .{
            t.pm, t.pl, t.po, t.nkr, t.p, t.ag, ns_i, nq_i, pw_i,
        });
        return;
    }
    if (complete_max > ld.index_top) {
        try d.launch(d.k.qsa_scores, .{ .x = @intCast((t.rows + 15) / 16), .y = @intCast((complete_max + 63) / 64) }, .{
            t.iq, kv.pooled, pos0_i, t.sc, nb_max, rows_i,
        });
    }
    try qsaSelect(d, &r.acts[rk], t.sc, t.pos0, t.rows, t.ids, t.nkr, t.spr, nb_max);
    try d.launch(d.k.attn_sparse, .{ .x = @intCast(ns), .y = @intCast(shp.nq), .z = @intCast(t.rows) }, .{
        t.q, kv.kc, kv.vc, t.ids, t.nkr, t.spr, t.pm, t.pl, t.po, ns_i, nq_i, nkv_i,
    });
    try d.launch(d.k.attn_merge, .{ .x = @intCast(shp.nq), .y = @intCast(t.rows) }, .{
        t.pm, t.pl, t.po, t.nkr, t.ao, ns_i, nq_i,
    });
    try d.launch(d.k.attn_gate, .{ .x = @intCast(t.rows), .y = @intCast(shp.nq) }, .{
        t.ao, t.p, t.ag, pw_i, nq_i,
    });
}

/// XPU_L0_GRAPH=1 recording of `qsaAttend` (int8 K/V, fast select, 1..16 rows): the `_dpos` scores and select read
/// pos0 from `dpos`, the grids cover every pos0 of the pass's KV bucket, and the stock sparse attention and merge run
/// with NS = 65 slices. Each kernel's output equals the immediate pass's at the same pos0.
fn qsaAttendGraph(r: *Runner, rk: usize, kv: KvRefs, t: QsaTile, dpos: *anyopaque, nb_max: i32) !void {
    const d = &r.devs[rk];
    const shp = r.shp;
    const kg = d.kf_graph.?;
    const qf = r.acts[rk].qsa_fast.?;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const rows_i: i32 = @intCast(t.rows);
    const parts: u32 = @intCast(ld.qsa_parts);
    const r_u: u32 = @intCast(t.rows);
    std.debug.assert(t.prefill == null and t.rows <= max_verify_rows);
    if (d.graph_bucket > 0) {
        try d.launch(kg.qsa_scores, .{ .x = @intCast((t.rows + 15) / 16), .y = graph.scoreColumns(d.graph_bucket, @intCast(nb_max)) }, .{
            t.iq, kv.pooled, kv.pooled_s.?, dpos, t.sc, nb_max, rows_i,
        });
        try d.launch(kg.qsa_hist, .{ .x = parts, .y = r_u }, .{ t.sc, dpos, qf.hist, nb_max });
        try d.launch(kg.qsa_collect, .{ .x = parts, .y = r_u }, .{ t.sc, dpos, qf.hist, qf.cand, qf.cnt, qf.win, nb_max });
        try d.launch(kg.qsa_refine, .{ .x = r_u }, .{ dpos, qf.hist, qf.cand, qf.cnt, qf.win, qf.meta, qf.offs, nb_max });
    }
    // bucket 0: every row is dense, and emit writes NKR = pos0 + r + 1 and SPR = 0 as fn_qsa_select does
    try d.launch(kg.qsa_emit, .{ .x = parts, .y = r_u }, .{ t.sc, dpos, qf.meta, qf.offs, t.ids, t.nkr, t.spr, nb_max });
    const ns_i: i32 = @intCast(graph.slices);
    const args = .{ t.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, t.ids, t.nkr, t.spr, t.pm, t.pl, t.po, ns_i, nq_i, nkv_i };
    if (useGqa8(shp.nq, shp.nkv)) {
        try d.launch(d.kf_kv.?.attn_sparse_gqa8_int8, .{ .x = graph.slices, .y = @intCast(shp.nkv), .z = r_u }, args);
    } else {
        try d.launch(d.kf_kv.?.attn_sparse_int8, .{ .x = graph.slices, .y = @intCast(shp.nq), .z = r_u }, args);
    }
    try d.launch(d.kf_kv.?.attn_merge_gate, .{ .x = @intCast(shp.nq), .y = r_u }, .{
        t.pm, t.pl, t.po, t.nkr, t.p, t.ag, ns_i, nq_i, pw_i,
    });
}

pub fn attnRank(r: *Runner, rk: usize, lw: *const LayerW, kv: KvRefs, pos0: usize, rows: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;

    try linearBf16(d, lw.proj, a.mixed, a.proj, rows);
    try qsaPrep(r, rk, lw, kv, a.proj, a.q, a.iq, pos0, rows);

    const prefill = attnPrefill(d, r.kv_int8, shp.nq, shp.nkv, rows);
    if (prefill) |kp| if (attnPrefillDense(pos0, rows)) {
        // one launch over the whole chunk, 8 rows a work-group: every row attends to keys 0 .. pos0 + r (the union
        // scratch is not read)
        const pos0_i: i32 = @intCast(pos0);
        const rows_i: i32 = @intCast(rows);
        const nq_i: i32 = @intCast(shp.nq);
        const nkv_i: i32 = @intCast(shp.nkv);
        const pw_i: i32 = @intCast(shp.attn_pw);
        const u = a.attn_union.?;
        const tk8 = pfQsa4Tile8Kernel(kp, r.pf_qsa4) orelse kp.tile8;
        try d.launch(tk8, .{ .x = attnTile8Count(rows), .y = @intCast(shp.nkv) }, .{
            a.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, u.ids, u.mask, u.cnt, a.proj, a.agated, pos0_i, @as(i32, 1), rows_i, nq_i, nkv_i, pw_i,
        });
        try linearF32(d, lw.out, a.agated, out_f32, rows);
        return;
    };

    var r0: usize = 0;
    if (prefill) |kp| {
        const dense_rows = attnPrefillDensePrefix(pos0, rows);
        if (dense_rows > 0) {
            const pos0_i: i32 = @intCast(pos0);
            const dense_i: i32 = @intCast(dense_rows);
            const nq_i: i32 = @intCast(shp.nq);
            const nkv_i: i32 = @intCast(shp.nkv);
            const pw_i: i32 = @intCast(shp.attn_pw);
            const u = a.attn_union.?;
            const tk8_d = pfQsa4Tile8Kernel(kp, r.pf_qsa4) orelse kp.tile8;
            try d.launch(tk8_d, .{ .x = attnTile8Count(dense_rows), .y = @intCast(shp.nkv) }, .{
                a.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, u.ids, u.mask, u.cnt, a.proj, a.agated, pos0_i, @as(i32, 1), dense_i, nq_i, nkv_i, pw_i,
            });
            r0 = dense_rows;
        }
    }

    const tile_rows = if (prefill != null) ld.qsaSelRows(r.chunk_cap) else attn_tile_rows;
    while (r0 < rows) : (r0 += tile_rows) {
        try qsaAttend(r, rk, kv, .{
            .pos0 = pos0 + r0,
            .rows = @min(tile_rows, rows - r0),
            .p = off(a.proj, r0 * shp.attn_pw * 2),
            .q = off(a.q, r0 * shp.nq * head_dim * 2),
            .iq = off(a.iq, r0 * index_heads * index_dim * 2),
            .sc = a.qsa_sc,
            .ids = a.qsa_ids,
            .nkr = a.qsa_nkr,
            .spr = a.qsa_spr,
            .pm = a.pm,
            .pl = a.pl,
            .po = a.po,
            .ao = off(a.ao, r0 * shp.nq * head_dim * 2),
            .ag = off(a.agated, r0 * shp.attn_odim * 2),
            .prefill = prefill,
        });
    }
    try linearF32(d, lw.out, a.agated, out_f32, rows);
}

/// The MoE launches of a step of `rows` rows (XPU_FAST_Q4 `fast`, XPU_FUSE_STEP `fuse`, `shared` expert present).
pub const MoePlan = struct {
    /// fn_route_topk_compact_{1,mr}_fast replaces route_topk + moe_compact.
    fused_route: bool,
    /// fn_moe_up_all_{1,mr}_fast runs the routed and the shared SwiGLU up in one launch.
    up_all: bool,
    /// fn_moe_down_combine_1_fast runs routed down + shared down + combine in one launch (1 row only).
    down_combine: bool,
};

/// R = 1 takes every fused kernel. R = 2..16 keeps the fused route and up but runs the fast routed down
/// (fn_moe_down_mr), the shared down and the combine apart: fn_moe_down_combine_mr_fast holds 40 KiB of SLM (one
/// work-group a Xe core) and loops the experts serially, 3.2% slower than the split launches on an 8-row verify.
pub fn moePlan(rows: usize, fast: bool, fuse: bool, shared: bool) MoePlan {
    const fused_route = fuse and rows >= 1 and rows <= q4f.max_rows;
    const up_all = fused_route and fast and shared;
    return .{ .fused_route = fused_route, .up_all = up_all, .down_combine = up_all and rows == 1 };
}

/// XPU_VERIFY_FUSE=1 (fn_verify_fuse.cl) on the fast Q4 math: the router and the route in one launch on 1..16 rows,
/// the routed down + shared down + combine in one launch, and the HC up-mix, on 2..16 rows. Rows above 16 and a
/// missing fast image keep the other plans.
pub const VfPlan = struct {
    /// fn_vf_router_route_mr replaces the router and the route (fn_router_{1,mr} + fn_route_topk_compact_*).
    route: bool,
    /// fn_vf_moe_down_combine_mr replaces fn_moe_down_mr, the shared down (linearF32) and fn_moe_combine_fast.
    down_combine: bool,
    /// fn_vf_hc_upmix_mr_dpas replaces fn_hc_upmix_mr.
    hc_upmix: bool,
};

pub fn vfPlan(rows: usize, fast: bool, vf: bool) VfPlan {
    const on = vf and fast and rows >= 1 and rows <= q4f.max_rows;
    return .{ .route = on, .down_combine = on and rows >= 2, .hc_upmix = on and rows >= 2 };
}

pub fn moeRank(r: *Runner, rk: usize, lw: *const LayerW, rows: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const r_i: i32 = @intCast(rows);
    const first_e: i32 = if (shp.moe_ishard) 0 else @intCast(rk * shp.local_e);
    const local_e: i32 = @intCast(shp.local_e);
    const sh_w_i: i32 = @intCast(shp.sh_w);

    const fast: ?ld.Q4FastKernels = if (rows <= q4f.max_rows) d.kf_q4 else null;
    const vplan = vfPlan(rows, fast != null, d.kf_vf != null);
    if (vplan.route) {
        // XPU_VERIFY_FUSE=1: logits, top-k and compaction in one launch (the completion counter is N_ACT[2])
        try d.launch(d.kf_vf.?.router_route, .{ .x = q4f.routerTiles(shp.ms.experts_n) }, .{
            a.mixed, lw.router, a.router_l, a.picks, a.wts, a.active, a.exp_grp, a.n_act, a.row_list, r_i, first_e, local_e,
        });
    } else if (fast) |kf| {
        if (rows == 1) {
            try d.launch(kf.router_1, .{ .x = q4f.routerTiles(shp.ms.experts_n) }, .{ a.mixed, lw.router, a.router_l });
        } else {
            try d.launch(kf.router_mr, .{ .x = q4f.routerTiles(shp.ms.experts_n) }, .{ a.mixed, lw.router, a.router_l, r_i });
        }
    } else if (rows <= 16) {
        try d.launch(d.k.router_1, .{ .x = @intCast((shp.ms.experts_n + 1 + 15) / 16), .y = @intCast(rows) }, .{ a.mixed, lw.router, a.router_l });
    } else if (d.kf_qmmv3) |kq| {
        try d.launch(kq.router_v2, .{ .x = pf.routerV2X(shp.ms.experts_n), .y = pf.routerV2Y(rows) }, .{ a.mixed, lw.router, a.router_l, r_i });
    } else {
        try d.launch(d.k.router_mm, .{ .x = @intCast((shp.ms.experts_n + 1 + 63) / 64), .y = @intCast((rows + 31) / 32) }, .{ a.mixed, lw.router, a.router_l, r_i });
    }
    const kf_ctrl = d.kf_ctrl;
    const plan = moePlan(rows, fast != null, d.kf_fuse != null, shp.sh_w > 0);
    const fuse: ?ld.FuseKernels = if (plan.fused_route) d.kf_fuse else null;
    const route = .{ a.router_l, a.picks, a.wts, a.active, a.exp_grp, a.n_act, a.row_list };
    const cutoff_on = r.moe_cutoff_active and rows >= 2 and d.kf_moe_cutoff != null and a.d_moe_live_mask != null;
    const cutoff_cap_i: i32 = @intCast(r.moe_cutoff);
    const cutoff_ms_i: i32 = if (r.moe_cutoff_tree) 2 else @intFromBool(r.moe_cutoff_multislot);
    const ms_meta = if (r.moe_cutoff_tree) a.ddtree.?.d_tree else (a.d_ms orelse a.dummy);
    const xmx_on = moe_xmx.active(rows, d.kf_moe_xmx != null) and (rows <= q4f.max_rows or d.kf_prefill == null);
    if (vplan.route) {
        // routed by fn_vf_router_route_mr above
        if (cutoff_on) {
            try d.launch(d.kf_moe_cutoff.?.cutoff_mr, .{ .x = 1 }, .{
                a.picks, a.active, a.exp_grp, a.n_act, a.row_list, a.d_moe_live_mask.?, ms_meta, r_i, first_e, local_e, cutoff_cap_i, cutoff_ms_i, @as(i32, 1),
            });
        }
    } else if (fuse) |kf| {
        if (rows == 1) {
            try d.launch(kf.topk_compact_1, .{ .x = 1 }, route ++ .{ first_e, local_e });
        } else {
            try d.launch(kf.topk_compact_mr, .{ .x = 1 }, route ++ .{ r_i, first_e, local_e });
            if (cutoff_on) {
                try d.launch(d.kf_moe_cutoff.?.cutoff_mr, .{ .x = 1 }, .{
                    a.picks, a.active, a.exp_grp, a.n_act, a.row_list, a.d_moe_live_mask.?, ms_meta, r_i, first_e, local_e, cutoff_cap_i, cutoff_ms_i, @as(i32, 1),
                });
            }
        }
    } else {
        try d.launch(if (kf_ctrl) |f| f.route_topk else d.k.route_topk, .{ .x = @intCast(rows) }, .{ a.router_l, a.picks, a.wts });
        if (rows > 16 and !xmx_on) if (d.kf_prefill) |kp| {
            if (cutoff_on and r.moe_cutoff_multislot and rows <= ld.max_multi_rows) {
                try d.launch(d.kf_moe_cutoff.?.cutoff_multi_picks, .{ .x = 1 }, .{
                    a.picks, a.d_moe_live_mask.?, ms_meta, r_i, cutoff_cap_i, first_e,
                });
            }
            const use_c128 = if (d.kf_moev3) |mv|
                (mv.mode == 1 and d.kf_v2 == null and kp.w8 != null and kp.w8.?.layout.denseFits(rows, shp.ms.dims))
            else
                false;
            try d.launch(if (use_c128) d.kf_moev3.?.compact128 else kp.moe_compact64, .{ .x = 1 }, .{ a.picks, a.active, a.exp_grp, a.n_act, a.row_list, r_i, first_e, local_e });
            return moePrefill(d, a, lw, shp, kp, rows, out_f32);
        };
        if (cutoff_on and rows <= 16) {
            try d.launch(d.kf_moe_cutoff.?.cutoff_mr, .{ .x = 1 }, .{
                a.picks, a.active, a.exp_grp, a.n_act, a.row_list, a.d_moe_live_mask.?, ms_meta, r_i, first_e, local_e, cutoff_cap_i, cutoff_ms_i, @as(i32, 0),
            });
        } else {
            if (cutoff_on and r.moe_cutoff_multislot and rows > 16 and rows <= ld.max_multi_rows) {
                try d.launch(d.kf_moe_cutoff.?.cutoff_multi_picks, .{ .x = 1 }, .{
                    a.picks, a.d_moe_live_mask.?, ms_meta, r_i, cutoff_cap_i, first_e,
                });
            }
            const compact = if (kf_ctrl != null and rows <= 16) kf_ctrl.?.moe_compact else d.k.moe_compact;
            try d.launch(compact, .{ .x = 1 }, .{ a.picks, a.active, a.exp_grp, a.n_act, a.row_list, r_i, first_e, local_e });
        }
    }

    if (xmx_on) return moeXmxDpas(d, a, lw, shp, rows, vplan.down_combine, out_f32);
    if (plan.down_combine) return moeFused(d, a, lw, shp, fuse.?, out_f32);
    if (plan.up_all) try moeUpAll(d, a, lw, shp, fuse.?, rows);

    if (fast) |kf| {
        const gate = lw.routed_gate;
        const up = lw.routed_up;
        const down = lw.routed_down;
        if (plan.up_all) {
            // routed and shared up already ran (moeUpAll): the fast routed down of the 2..16 rows
            const experts = q4f.moeExperts(rows, shp.ms.topk, shp.local_e);
            if (!vplan.down_combine) try d.launch(kf.moe_down_mr, .{ .x = @intCast(shp.ms.dims / 16), .y = experts }, .{
                a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
            });
        } else if (rows == 1) {
            const pairs = q4f.moePairs(rows, shp.ms.topk, shp.local_e);
            try d.launch(kf.moe_up_1, .{ .x = @intCast(shp.local_moe_w / 16), .y = pairs }, .{
                a.mixed, a.active, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
            });
            try d.launch(kf.moe_down_1, .{ .x = @intCast(shp.ms.dims / 16), .y = pairs }, .{
                a.moe_act, a.active, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
            });
        } else {
            const experts = q4f.moeExperts(rows, shp.ms.topk, shp.local_e);
            try d.launch(kf.moe_up_mr, .{ .x = @intCast(shp.local_moe_w / 16), .y = experts }, .{
                a.mixed, a.active, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
            });
            if (!vplan.down_combine) try d.launch(kf.moe_down_mr, .{ .x = @intCast(shp.ms.dims / 16), .y = experts }, .{
                a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
            });
        }
    } else if (rows <= 16) {
        const max_p: u32 = @intCast(rows * @min(@as(usize, shp.ms.topk), shp.local_e));
        try d.launch(d.k.moe_up_1, .{ .x = @intCast(shp.local_moe_w / 16), .y = max_p }, .{
            a.mixed, a.active, a.n_act, lw.routed_gate.w.?, lw.routed_gate.s.?, lw.routed_gate.b.?, lw.routed_up.w.?, lw.routed_up.s.?, lw.routed_up.b.?, a.moe_act,
        });
        try d.launch(d.k.moe_down_1, .{ .x = @intCast(shp.ms.dims / 16), .y = max_p }, .{
            a.moe_act, a.active, a.n_act, lw.routed_down.w.?, lw.routed_down.s.?, lw.routed_down.b.?, a.moe_down,
        });
    } else {
        const max_grp: u32 = @intCast(@min(rows * shp.ms.topk, shp.local_e + (rows * shp.ms.topk) / 32));
        try d.launch(d.k.moe_up_dpas, .{ .x = @intCast(shp.local_moe_w / 64), .y = max_grp }, .{
            a.mixed, a.active, a.exp_grp, a.n_act, lw.routed_gate.w.?, lw.routed_gate.s.?, lw.routed_gate.b.?, lw.routed_up.w.?, lw.routed_up.s.?, lw.routed_up.b.?, a.moe_act,
        });
        try d.launch(d.k.moe_down_dpas, .{ .x = @intCast(shp.ms.dims / 64), .y = max_grp }, .{
            a.moe_act, a.exp_grp, a.n_act, lw.routed_down.w.?, lw.routed_down.s.?, lw.routed_down.b.?, a.moe_down,
        });
    }

    if (shp.sh_w > 0) {
        const sh_args = .{ a.mixed, lw.shared_gate.w.?, lw.shared_gate.s.?, lw.shared_gate.b.?, lw.shared_up.w.?, lw.shared_up.s.?, lw.shared_up.b.?, a.sh_act, sh_w_i };
        if (plan.up_all) {
            // a.sh_act was written by moeUpAll
        } else if (fast) |kf| {
            if (rows == 1) {
                try d.launch(kf.sh_up_1, .{ .x = q4f.shUpTiles(shp.sh_w) }, sh_args);
            } else {
                try d.launch(kf.sh_up_mr, .{ .x = q4f.shUpTiles(shp.sh_w) }, sh_args ++ .{r_i});
            }
        } else if (rows <= 16) {
            try d.launch(d.k.moe_sh_up_1, .{ .x = @intCast(shp.sh_w / 16), .y = @intCast(rows) }, .{
                a.mixed, lw.shared_gate.w.?, lw.shared_gate.s.?, lw.shared_gate.b.?, lw.shared_up.w.?, lw.shared_up.s.?, lw.shared_up.b.?, a.sh_act, sh_w_i,
            });
        } else {
            try d.launch(d.k.moe_sh_up_dpas, .{ .x = @intCast((shp.sh_w + 31) / 32), .y = @intCast((rows + 31) / 32) }, .{
                a.mixed, lw.shared_gate.w.?, lw.shared_gate.s.?, lw.shared_gate.b.?, lw.shared_up.w.?, lw.shared_up.s.?, lw.shared_up.b.?, a.sh_act, sh_w_i, r_i,
            });
        }
        if (!vplan.down_combine) try linearF32(d, lw.shared_down, a.sh_act, a.sh_out, rows);
    }

    if (vplan.down_combine) return moeVerifyDownCombine(d, a, lw, shp, rows, out_f32);
    try d.launch(if (kf_ctrl) |f| f.moe_combine else d.k.moe_combine, .{ .x = @intCast(shp.ms.dims / 256), .y = @intCast(rows) }, .{
        a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(shp.sh_w > 0)), r_i,
    });
}

/// XPU_MOE_XMX_DPAS=1 (DCBD Stage 4): 1..48-row Layer MoE Xe2 XMX DPAS gate+up+SwiGLU and down projections.
/// Fuses routed + shared gate+up+SwiGLU (sharing X loads and `xs = dpas(X, ONES)` across gate and up) and
/// routed + shared down (0 B SLM, 0 barriers), followed by the exact f32 combine (or verify-fused down+combine).
fn moeXmxDpas(d: *Dev, a: *RankActs, lw: *const LayerW, shp: ld.TpShape, rows: usize, vf_down_combine: bool, out_f32: *anyopaque) !void {
    const km = d.kf_moe_xmx.?;
    const has_sh = shp.sh_w > 0;
    const has_sh_i: i32 = @intFromBool(has_sh);
    const r_i: i32 = @intCast(rows);
    const sh_w_i: i32 = @intCast(shp.sh_w);
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const sd = lw.shared_down;
    const sg_w = if (has_sh) sg.w.? else gate.w.?;
    const sg_s = if (has_sh) sg.s.? else gate.s.?;
    const sg_b = if (has_sh) sg.b.? else gate.b.?;
    const su_w = if (has_sh) su.w.? else up.w.?;
    const su_s = if (has_sh) su.s.? else up.s.?;
    const su_b = if (has_sh) su.b.? else up.b.?;

    if (rows == 1) {
        try d.launch(km.up_all_1, .{
            .x = moe_xmx.up1GridX(shp.local_moe_w, shp.sh_w),
            .y = moe_xmx.up1GridY(rows, shp.ms.topk, shp.local_e, has_sh),
        }, .{
            a.mixed,   a.active, a.n_act,
            gate.w.?,  gate.s.?, gate.b.?,
            up.w.?,    up.s.?,   up.b.?,
            a.moe_act, sg_w,     sg_s,
            sg_b,      su_w,     su_s,
            su_b,      a.sh_act, sh_w_i,
            has_sh_i,
        });
    } else {
        try d.launch(km.up_all, .{
            .x = moe_xmx.upGridX(shp.local_moe_w, shp.sh_w),
            .y = moe_xmx.gridY(rows, shp.ms.topk, shp.local_e, has_sh),
        }, .{
            a.mixed,  a.active, a.exp_grp, a.n_act,
            gate.w.?, gate.s.?, gate.b.?,  up.w.?,
            up.s.?,   up.b.?,   a.moe_act, sg_w,
            sg_s,     sg_b,     su_w,      su_s,
            su_b,     a.sh_act, sh_w_i,    r_i,
            has_sh_i,
        });
    }

    if (vf_down_combine) return moeVerifyDownCombine(d, a, lw, shp, rows, out_f32);
    const sh_k: i32 = if (has_sh) @intCast(sd.k) else 0;
    const sh_ks: i32 = if (has_sh) @intCast(q4f.qmvPlan(sd.k, sd.n).ks) else 1;
    if (rows == 1 and has_sh) if (d.kf_fuse) |kf| {
        const d_tiles: u32 = @intCast(shp.ms.dims / 16);
        try d.launch(kf.down_combine_1, .{ .x = d_tiles }, .{
            a.moe_act, a.active, a.n_act, a.row_list, a.wts,   down.w.?, down.s.?, down.b.?,
            a.sh_act,  sd.w.?,   sd.s.?,  sd.b.?,     out_f32, sh_k,     sh_ks,    @as(i32, 1),
        });
        return;
    };
    try d.launch(km.down_all, .{
        .x = moe_xmx.downGridX(shp.ms.dims),
        .y = moe_xmx.gridY(rows, shp.ms.topk, shp.local_e, has_sh),
    }, .{
        a.moe_act, a.exp_grp,                        a.n_act,                          down.w.?,                         down.s.?, down.b.?, a.moe_down,
        a.sh_act,  if (has_sh) sd.w.? else down.w.?, if (has_sh) sd.s.? else down.s.?, if (has_sh) sd.b.? else down.b.?, a.sh_out, sh_k,     sh_ks,
        r_i,       has_sh_i,
    });
    try d.launch(if (d.kf_ctrl) |f| f.moe_combine else d.k.moe_combine, .{ .x = @intCast(shp.ms.dims / 256), .y = @intCast(rows) }, .{
        a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, has_sh_i, r_i,
    });
}

/// XPU_VERIFY_FUSE=1 on 2..16 rows, after the routed and shared up: fn_vf_moe_down_combine_mr runs the routed down, the
/// shared down and the combine into `out_f32` (the shared down keeps the split-K of the generic linear, qmvPlan).
fn moeVerifyDownCombine(d: *Dev, a: *RankActs, lw: *const LayerW, shp: ld.TpShape, rows: usize, out_f32: *anyopaque) !void {
    const down = lw.routed_down;
    const sd = lw.shared_down;
    const has_sh = shp.sh_w > 0;
    const sh_k: i32 = if (has_sh) @intCast(sd.k) else 0;
    const sh_ks: i32 = if (has_sh) @intCast(q4f.qmvPlan(sd.k, sd.n).ks) else 1;
    try d.launch(d.kf_vf.?.down_combine, .{ .x = ld.vfDownTiles(shp.ms.dims) }, .{
        a.moe_act, a.active,                         a.exp_grp,                        a.n_act,                          a.row_list, a.wts, down.w.?, down.s.?,                       down.b.?,
        a.sh_act,  if (has_sh) sd.w.? else down.w.?, if (has_sh) sd.s.? else down.s.?, if (has_sh) sd.b.? else down.b.?, out_f32,    sh_k,  sh_ks,    @as(i32, @intFromBool(has_sh)), @as(i32, @intCast(rows)),
    });
}

/// XPU_FAST_PREFILL=1|2 MoE for rows > 16 after fn_moe_compact64: the pair rows gathered once (BF16 rows, or their
/// int8 quantization for mode 2), routed gate + up + SwiGLU and routed down on 64-pair expert tiles (BF16 routed
/// outputs in moe_down, FP32 under XPU_MOE_ISHARD=1), the shared expert on the row tiles, then the f32 combine. Mode 2
/// quantizes `mixed` once for the gather and the shared gate + up; the routed SwiGLU leaves fn_moe_up_w4a8 already
/// quantized. With I-sharding each rank holds only half of K, so the routed down partials stay FP32 through
/// fn_moe_combine_f32 and the TP=2 AllReduce (a BF16 half-sum drifts every layer).
fn moePrefill(d: *Dev, a: *RankActs, lw: *const LayerW, shp: ld.TpShape, kp: ld.PrefillFastKernels, rows: usize, out_f32: *anyopaque) !void {
    const r_i: i32 = @intCast(rows);
    const sh_w_i: i32 = @intCast(shp.sh_w);
    const f32_down = shp.moe_ishard;
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const groups = pf.moeGroups(rows, shp.ms.topk, shp.local_e);
    const pairs = pf.moePairs(rows, shp.ms.topk, shp.local_e);
    const has_sh = shp.sh_w > 0;
    const w8: ?ld.PrefillW8 = if (kp.w8) |w| (if (w.layout.denseFits(rows, shp.ms.dims)) w else null) else null;
    if (w8) |w| {
        const l = w.layout;
        const v2: ?ld.PrefillV2W8 = if (d.kf_v2) |v| v.w8 else null;
        const from_mq = if (v2 != null) mixedQ8(d, a.mixed, rows, shp.ms.dims) else null;
        const x = from_mq orelse try quantDense(d, w, a.mixed, rows, shp.ms.dims);
        const gq = q8Ptrs(w.base.?, l.gq_off, l.gq);
        const aq = q8Ptrs(w.base.?, l.aq_off, l.aq);
        if (v2 == null) if (d.kf_moev3) |mv| {
            try d.launch(mv.gather_q8_v2, .{ .x = ld.moeGatherV2X(rows, shp.ms.topk, shp.local_e) }, .{
                x.q, x.s, x.b, x.ms, a.active, a.n_act, gq.q, gq.s, gq.b, gq.ms,
            });
            if (mv.mode == 3) {
                // Winning 128-GRF glue subset: gather_q8_v2 + combine_*_128 with stock WG=128 v1 MoE GEMMs.
                try d.launch(w.moe_up, .{ .x = pf.moeUpW8X(shp.local_moe_w), .y = groups }, .{
                    gq.q, gq.s, gq.b, gq.ms, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, aq.q, aq.s, aq.b,
                });
                try d.launch(w.moe_down, .{ .x = pf.moeDownW8X(shp.ms.dims), .y = groups }, .{
                    aq.q, aq.s, aq.b, aq.ms, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
                });
                if (has_sh) {
                    try d.launch(w.sh_up, .{ .x = pf.moeUpW8X(shp.sh_w), .y = pf.rowTiles(rows) }, .{
                        x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, sh_w_i, r_i,
                    });
                    try linearF32(d, lw.shared_down, a.sh_act, a.sh_out, rows);
                }
                try d.launch(if (f32_down) mv.combine_f32_128 else mv.combine_bf16_128, .{ .x = @intCast(shp.ms.dims / 256), .y = @intCast(rows) }, .{
                    a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(has_sh)), r_i,
                });
                return;
            }
            if (mv.mode == 1) {
                const groups128 = ld.moeGroups128(rows, shp.ms.topk, shp.local_e);
                try d.launch(mv.up_128x128, .{ .x = @intCast(((shp.local_moe_w / 32) + 3) / 4), .y = groups128 }, .{
                    gq.q, gq.s, gq.b, gq.ms, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, aq.q, aq.s, aq.b,
                });
                try d.launch(mv.down_v3, .{ .x = @intCast(shp.ms.dims / 256), .y = groups128 }, .{
                    aq.q, aq.s, aq.b, aq.ms, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
                });
            } else {
                try d.launch(mv.up_64x256, .{ .x = @intCast(((shp.local_moe_w / 32) + 7) / 8), .y = groups }, .{
                    gq.q, gq.s, gq.b, gq.ms, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, aq.q, aq.s, aq.b,
                });
                try d.launch(w.moe_down, .{ .x = pf.moeDownW8X(shp.ms.dims), .y = groups }, .{
                    aq.q, aq.s, aq.b, aq.ms, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
                });
            }
            const sq_meta: pf.Q8 = .{ .ms = l.ms_d, .k = shp.sh_w };
            if (has_sh and l.denseFits(rows, shp.sh_w) and sq_meta.bytes() <= l.aq.bytes()) {
                // aq is dead after routed down and never overlaps a.moe_down or x (dq_off); reuse l.aq_off for sq
                const sq = q8Ptrs(w.base.?, l.aq_off, sq_meta);
                try d.launch(mv.sh_up_q8_v2, .{ .x = @intCast(((shp.sh_w / 32) + 3) / 4), .y = @intCast((rows + 127) / 128) }, .{
                    x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, sh_w_i, r_i, sq.q, sq.s, sq.b, sq.ms,
                });
                try linearW8Q(d, w, lw.shared_down, sq, a.sh_out, rows, true);
            } else if (has_sh) {
                try d.launch(w.sh_up, .{ .x = pf.moeUpW8X(shp.sh_w), .y = pf.rowTiles(rows) }, .{
                    x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, sh_w_i, r_i,
                });
                try linearF32(d, lw.shared_down, a.sh_act, a.sh_out, rows);
            }
            try d.launch(if (f32_down) mv.combine_f32_128 else mv.combine_bf16_128, .{ .x = @intCast(shp.ms.dims / 256), .y = @intCast(rows) }, .{
                a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(has_sh)), r_i,
            });
            return;
        };
        try d.launch(w.gather_q8, .{ .x = pairs }, .{ x.q, x.s, x.b, x.ms, a.active, a.n_act, gq.q, gq.s, gq.b, gq.ms });
        if (v2) |v| {
            // XPU_PREFILL_V2=1: wider routed tiles, the shared SwiGLU quantized in its gate + up, the combine through
            // ROW_LIST with 8 columns a thread
            try d.launch(v.moe_up, .{ .x = pf.moeUpV2X(shp.local_moe_w), .y = groups }, .{
                gq.q, gq.s, gq.b, gq.ms, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, aq.q, aq.s, aq.b,
            });
            try d.launch(v.moe_down, .{ .x = pf.moeDownW8X(shp.ms.dims), .y = pf.moeDownV2Y(groups) }, .{
                aq.q, aq.s, aq.b, aq.ms, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
            });
            if (has_sh and l.denseFits(rows, shp.sh_w)) {
                // the quantized SwiGLU goes to the region X does not use: dq when X is the quantized MIXED, else mq
                const sq = if (from_mq != null)
                    q8Ptrs(w.base.?, l.dq_off, .{ .ms = l.ms_d, .k = shp.sh_w })
                else
                    q8Ptrs(v.base.?, v.layout.mq_off, v.layout.mq(shp.sh_w));
                try d.launch(v.sh_up_q8, .{ .x = pf.moeUpW8X(shp.sh_w), .y = pf.rowTiles(rows) }, .{
                    x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, sh_w_i, r_i, sq.q, sq.s, sq.b, sq.ms,
                });
                mixedDirty(d);
                try linearW8Q(d, w, lw.shared_down, sq, a.sh_out, rows, true);
            } else if (has_sh) {
                try d.launch(w.sh_up, .{ .x = pf.moeUpW8X(shp.sh_w), .y = pf.rowTiles(rows) }, .{
                    x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, sh_w_i, r_i,
                });
                try linearF32(d, lw.shared_down, a.sh_act, a.sh_out, rows);
            }
            try d.launch(if (f32_down) v.combine_inv_f32 else v.combine_inv, .{ .x = pf.combineInvX(shp.ms.dims), .y = @intCast(rows) }, .{
                a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(has_sh)), r_i,
            });
            return;
        }
        try d.launch(w.moe_up, .{ .x = pf.moeUpW8X(shp.local_moe_w), .y = groups }, .{
            gq.q, gq.s, gq.b, gq.ms, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, aq.q, aq.s, aq.b,
        });
        try d.launch(w.moe_down, .{ .x = pf.moeDownW8X(shp.ms.dims), .y = groups }, .{
            aq.q, aq.s, aq.b, aq.ms, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
        });
        if (has_sh) try d.launch(w.sh_up, .{ .x = pf.moeUpW8X(shp.sh_w), .y = pf.rowTiles(rows) }, .{
            x.q, x.s, x.b, x.ms, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, sh_w_i, r_i,
        });
    } else {
        // the gathered BF16 pair rows sit in moe_down until fn_moe_down_dpas_fast overwrites them with its outputs
        try d.launch(kp.moe_gather_bf16, .{ .x = pairs }, .{ a.mixed, a.active, a.n_act, a.moe_down });
        try d.launch(kp.moe_up, .{ .x = pf.moeUpX(shp.local_moe_w), .y = groups }, .{
            a.moe_down, a.exp_grp, a.n_act, gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act,
        });
        try d.launch(kp.moe_down, .{ .x = pf.moeDownX(shp.ms.dims), .y = groups }, .{
            a.moe_act, a.exp_grp, a.n_act, down.w.?, down.s.?, down.b.?, a.moe_down,
        });
        if (has_sh) try d.launch(kp.sh_up, .{ .x = pf.shUpX(shp.sh_w), .y = pf.rowTiles(rows) }, .{
            a.mixed, sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, sh_w_i, r_i,
        });
    }
    if (has_sh) try linearF32(d, lw.shared_down, a.sh_act, a.sh_out, rows);
    try d.launch(if (f32_down) kp.moe_combine_f32 else kp.moe_combine_bf16, .{ .x = @intCast(shp.ms.dims / 256), .y = @intCast(rows) }, .{
        a.moe_down, a.sh_out, a.active, a.row_list, a.wts, out_f32, @as(i32, @intFromBool(has_sh)), r_i,
    });
}

/// XPU_FUSE_STEP=1 MoE of one row after the fused top-k + compaction, on the fast Q4 math: routed + shared SwiGLU
/// up in one launch, then routed down + shared down + combine into `out_f32` in one launch (5 launches -> 2).
fn moeFused(d: *Dev, a: *RankActs, lw: *const LayerW, shp: ld.TpShape, kf: ld.FuseKernels, out_f32: *anyopaque) !void {
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const down = lw.routed_down;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const sd = lw.shared_down;
    const plan = q4f.qmvPlan(sd.k, sd.n);
    const sh_up = .{ sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, @as(i32, @intCast(shp.sh_w)) };
    const sh_down = .{ a.sh_act, sd.w.?, sd.s.?, sd.b.?, out_f32, @as(i32, @intCast(sd.k)), @as(i32, @intCast(plan.ks)), @as(i32, 1) };
    const routed_up = .{ gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act };
    const routed_down = .{ a.row_list, a.wts, down.w.?, down.s.?, down.b.? };
    const up_tiles: u32 = @intCast(@max(shp.local_moe_w, shp.sh_w) / 16);
    const d_tiles: u32 = @intCast(shp.ms.dims / 16);
    const pairs = q4f.moePairs(1, shp.ms.topk, shp.local_e);
    try d.launch(kf.up_all_1, .{ .x = up_tiles, .y = pairs + 1 }, .{ a.mixed, a.active, a.n_act } ++ routed_up ++ sh_up);
    try d.launch(kf.down_combine_1, .{ .x = d_tiles }, .{ a.moe_act, a.active, a.n_act } ++ routed_down ++ sh_down);
}

/// XPU_FUSE_STEP=1 on 2..16 rows: routed + shared SwiGLU up in one launch (fn_moe_up_all_mr_fast writes a.moe_act
/// like fn_moe_up_mr and a.sh_act like fn_moe_sh_up_mr); the caller runs the downs and the combine.
fn moeUpAll(d: *Dev, a: *RankActs, lw: *const LayerW, shp: ld.TpShape, kf: ld.FuseKernels, rows: usize) !void {
    const gate = lw.routed_gate;
    const up = lw.routed_up;
    const sg = lw.shared_gate;
    const su = lw.shared_up;
    const sh_up = .{ sg.w.?, sg.s.?, sg.b.?, su.w.?, su.s.?, su.b.?, a.sh_act, @as(i32, @intCast(shp.sh_w)) };
    const routed_up = .{ gate.w.?, gate.s.?, gate.b.?, up.w.?, up.s.?, up.b.?, a.moe_act };
    const up_tiles: u32 = @intCast(@max(shp.local_moe_w, shp.sh_w) / 16);
    const experts = q4f.moeExperts(rows, shp.ms.topk, shp.local_e);
    try d.launch(kf.up_all_mr, .{ .x = up_tiles, .y = experts + 1 }, .{ a.mixed, a.active, a.exp_grp, a.n_act } ++ routed_up ++ sh_up ++ .{@as(i32, @intCast(rows))});
}

pub fn pleRank(r: *Runner, rk: usize, lw: *const LayerW, rs: *RankSeq, rows: usize, inplace: bool) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const r_i: i32 = @intCast(rows);
    try linearBf16(d, lw.ple_key, a.ple_emb, a.ple_keys, rows);
    try linearBf16(d, lw.ple_val, a.ple_emb, a.ple_vals, rows);
    try d.launch(d.k.ple_gate, .{ .x = @intCast(rows) }, .{
        a.ple_keys, a.ple_vals, a.h, lw.ple_nk.?, lw.ple_nq.?, a.ple_gated, a.ple_pss, eps,
    });
    const nrow_dst = if (inplace) a.ple_nrow else rs.saved_ple_nrow;
    try d.launch(d.k.ple_conv, .{ .x = @intCast(rows), .y = @intCast(shp.ms.wide / 512) }, .{
        a.ple_gated, a.ple_pss, lw.ple_nc.?, rs.ple_tail, lw.ple_cw.?, a.h, nrow_dst, eps,
    });
    if (inplace) {
        try d.launch(d.k.shift_window, .{ .x = @intCast((r.shp.ms.wide + 255) / 256) }, .{
            rs.ple_tail, nrow_dst, @as(i64, @intCast(r.shp.ms.wide)), r_i, @as(i32, @intCast(ple_tail_n)), @as(i32, @intCast(r.shp.ms.wide)),
        });
    }
}

/// XPU_DDTREE=1 Layer 1 PLE along tree ancestors (`fn_ple_conv_tree`). Never mutates `rs.ple_tail` in place.
pub fn pleRankTree(r: *Runner, rk: usize, lw: *const LayerW, rs: *RankSeq, rows: usize) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const kd = d.kf_ddtree.?;
    const dt = a.ddtree.?;
    const shp = r.shp;
    try linearBf16(d, lw.ple_key, a.ple_emb, a.ple_keys, rows);
    try linearBf16(d, lw.ple_val, a.ple_emb, a.ple_vals, rows);
    try d.launch(d.k.ple_gate, .{ .x = @intCast(rows) }, .{
        a.ple_keys, a.ple_vals, a.h, lw.ple_nk.?, lw.ple_nq.?, a.ple_gated, a.ple_pss, eps,
    });
    try d.launch(kd.ple_conv_tree, .{ .x = @intCast(rows), .y = @intCast(shp.ms.wide / 512) }, .{
        a.ple_gated, a.ple_pss, lw.ple_nc.?, rs.ple_tail, lw.ple_cw.?, dt.d_tree, a.h, rs.saved_ple_nrow, eps,
    });
}

/// XPU_DDTREE=1 single-read SLM tree GDN step (`fn_gdn_tree_front` + `fn_gdn_tree_rec_1read` + `gdn_norm`,
/// FP_CONTRACT OFF, no -cl-mad-enable). Reads `rs.state[li]` once across 512 work-groups, keeps all 8 branch
/// slots in 16 KiB on-chip SLM, and saves `first_leaf` state into `rs.tmp_state[li]`.
pub fn gdnRankTree(r: *Runner, rk: usize, lw: *const LayerW, li: usize, rs: *RankSeq, rows: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const kd = d.kf_ddtree.?;
    const dt = a.ddtree.?;
    const shp = r.shp;
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);

    try linearBf16(d, lw.proj, a.mixed, rs.saved_proj[li], rows);
    try d.launch(kd.gdn_tree_front, .{ .x = @intCast(rows), .y = @intCast(shp.nk) }, .{
        rs.saved_proj[li], rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, dt.d_tree, a.gq, a.gk, a.gv, a.ggb, nk_i, nv_i,
    });
    try d.launch(kd.gdn_tree_rec, .{ .x = 16, .y = @intCast(shp.nv) }, .{
        a.gq, a.gk, a.gv, a.ggb, rs.state[li], rs.tmp_state[li], dt.d_tree, a.ys, nk_i, nv_i,
    });
    try d.launch(d.k.gdn_norm, .{ .x = @intCast(rows), .y = @intCast(shp.nv) }, .{
        a.ys, rs.saved_proj[li], lw.norm.?, eps, a.gout, nk_i, nv_i,
    });
    try linearF32(d, lw.out, a.gout, out_f32, rows);
}

/// XPU_DDTREE=1 tree QSA attention (RoPE at `pos0 + depth[r]`, ancestor-masked verify block, no QSA pooling).
pub fn attnRankTree(r: *Runner, rk: usize, lw: *const LayerW, kv: KvRefs, pos0: usize, rows: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const kd = d.kf_ddtree.?;
    const dt = a.ddtree.?;
    const shp = r.shp;
    const dpos = d.graph_dpos orelse a.d_pos.?;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const r_u: u32 = @intCast(rows);
    const rows_i: i32 = @intCast(rows);
    const nb_max: i32 = @intCast(r.cur.cap / ld.index_ratio);

    try linearBf16(d, lw.proj, a.mixed, a.proj, rows);
    try d.launch(kd.attn_prep_tree, .{ .x = r_u, .y = @intCast(shp.nq + shp.nkv + index_heads + 1) }, .{
        a.proj, dpos,   dt.d_tree, lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, r.weights[rk].inv_freq, a.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?,
        a.iq,   kv.ikc, eps,       pw_i,         nq_i,         nkv_i,
    });

    const max_keys = @min(pos0 + rows, 2048 + 3);
    const ns: usize = if (d.graph_dpos != null)
        @max(graph.slices, (2048 + 3 + 31) / 32)
    else
        (max_keys + 31) / 32;
    const ns_i: i32 = @intCast(ns);

    if (d.graph_dpos != null) {
        const kg = d.kf_graph.?;
        const qf = a.qsa_fast.?;
        const parts: u32 = @intCast(ld.qsa_parts);
        if (d.graph_bucket > 0) {
            try d.launch(kg.qsa_scores, .{ .x = @intCast((rows + 15) / 16), .y = graph.scoreColumns(d.graph_bucket, @intCast(nb_max)) }, .{
                a.iq, kv.pooled, kv.pooled_s.?, dpos, a.qsa_sc, nb_max, rows_i,
            });
            try d.launch(kd.qsa_tail_scores, .{ .x = r_u, .y = 4 }, .{
                a.iq, kv.ikc, lw.ik_scale.?, r.weights[rk].inv_freq, dpos, dt.d_tree, a.qsa_sc, eps, nb_max, rows_i,
            });
            try d.launch(kg.qsa_hist, .{ .x = parts, .y = r_u }, .{ a.qsa_sc, dpos, qf.hist, nb_max });
            try d.launch(kg.qsa_collect, .{ .x = parts, .y = r_u }, .{ a.qsa_sc, dpos, qf.hist, qf.cand, qf.cnt, qf.win, nb_max });
            try d.launch(kg.qsa_refine, .{ .x = r_u }, .{ dpos, qf.hist, qf.cand, qf.cnt, qf.win, qf.meta, qf.offs, nb_max });
        }
        try d.launch(kg.qsa_emit, .{ .x = parts, .y = r_u }, .{ a.qsa_sc, dpos, qf.meta, qf.offs, a.qsa_ids, a.qsa_nkr, a.qsa_spr, nb_max });
        try d.launch(kd.qsa_fix_nkr, .{ .x = 1 }, .{ a.qsa_nkr, a.qsa_spr, dpos, dt.d_tree, rows_i });
    } else {
        const complete_max = pos0 / ld.index_ratio;
        const need_sparse = (pos0 + rows) / ld.index_ratio > ld.index_top;
        if (need_sparse) {
            if (complete_max > 0) {
                try d.launch(d.kf_kv.?.qsa_scores_int8, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((complete_max + 63) / 64) }, .{
                    a.iq, kv.pooled, kv.pooled_s.?, @as(i32, @intCast(pos0)), a.qsa_sc, nb_max, rows_i,
                });
            }
            try d.launch(kd.qsa_tail_scores, .{ .x = r_u, .y = 4 }, .{
                a.iq, kv.ikc, lw.ik_scale.?, r.weights[rk].inv_freq, dpos, dt.d_tree, a.qsa_sc, eps, nb_max, rows_i,
            });
        }
        try qsaSelect(d, a, a.qsa_sc, pos0, rows, a.qsa_ids, a.qsa_nkr, a.qsa_spr, nb_max);
        try d.launch(kd.qsa_fix_nkr, .{ .x = 1 }, .{ a.qsa_nkr, a.qsa_spr, dpos, dt.d_tree, rows_i });
    }

    const args = .{ a.q, kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, a.qsa_ids, a.qsa_nkr, a.qsa_spr, dpos, dt.d_tree, a.pm, a.pl, a.po, ns_i, nq_i, nkv_i };
    if (useGqa8(shp.nq, shp.nkv)) {
        try d.launch(kd.attn_sparse_gqa8_tree, .{ .x = @intCast(ns), .y = @intCast(shp.nkv), .z = r_u }, args);
    } else {
        try d.launch(kd.attn_sparse_tree, .{ .x = @intCast(ns), .y = @intCast(shp.nq), .z = r_u }, args);
    }
    try d.launch(d.kf_kv.?.attn_merge_gate, .{ .x = @intCast(shp.nq), .y = r_u }, .{
        a.pm, a.pl, a.po, a.qsa_nkr, a.proj, a.agated, ns_i, nq_i, pw_i,
    });
    try linearF32(d, lw.out, a.agated, out_f32, rows);
}

// Full 48-Layer Forward Pass (Prompt Chunks, Single Step, Verify Windows)

pub fn gdnMultiRank(r: *Runner, rk: usize, lw: *const LayerW, li: usize, seqs: []*Seq, wins: []const []const u32, total: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);

    try linearBf16(d, lw.proj, a.mixed, a.proj, total);

    var row0: usize = 0;
    for (seqs, wins) |sq, w| {
        try checkIds(w);
        const m = w.len;
        const m_i: i32 = @intCast(m);
        const rs = &sq.ranks[rk];
        const p_s = off(a.proj, row0 * shp.gdn_pw * 2);
        try d.copy(rs.saved_proj[li], p_s, m * shp.gdn_pw * 2);
        const gq_s = off(a.gq, row0 * shp.nk * 128 * 4);
        const gk_s = off(a.gk, row0 * shp.nk * 128 * 4);
        const gv_s = off(a.gv, row0 * shp.nv * 128 * 4);
        const ggb_s = off(a.ggb, row0 * shp.nv * 2 * 4);
        const ys_s = off(a.ys, row0 * shp.nv * 128 * 4);
        const gout_s = off(a.gout, row0 * shp.gdn_vdim * 2);
        if (gdnExact(d, shp, m)) |gx| {
            try gdnStep(d, gx, shp, lw, p_s, rs.conv[li], rs.state[li], rs.tmp_state[li], gout_s, m, false);
            row0 += m;
            continue;
        }
        try d.launch(d.k.gdn_front, .{ .x = @intCast(m), .y = @intCast(shp.nk + shp.nv) }, .{
            p_s, rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, gq_s, gk_s, gv_s, ggb_s, nk_i, nv_i,
        });
        try d.launch(d.k.gdn_rows, .{ .x = 16, .y = @intCast(shp.nv) }, .{
            gq_s, gk_s, gv_s, ggb_s, rs.state[li], rs.tmp_state[li], m_i, ys_s, nk_i, nv_i,
        });
        try d.launch(d.k.gdn_norm, .{ .x = @intCast(m), .y = @intCast(shp.nv) }, .{
            ys_s, p_s, lw.norm.?, eps, gout_s, nk_i, nv_i,
        });
        row0 += m;
    }
    try linearF32(d, lw.out, a.gout, out_f32, total);
}

pub fn attnMultiRank(r: *Runner, rk: usize, lw: *const LayerW, ai: usize, seqs: []*Seq, wins: []const []const u32, total: usize, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const nb_max = @max((r.max_len + index_ratio - 1) / index_ratio, 64);

    try linearBf16(d, lw.proj, a.mixed, a.proj, total);

    var row0: usize = 0;
    for (seqs, wins) |sq, w| {
        const m = w.len;
        const pos0: usize = sq.pos;
        const kv = sq.ranks[rk].layerKv(ai);
        const p_s = off(a.proj, row0 * shp.attn_pw * 2);
        const q_s = off(a.q, row0 * shp.nq * head_dim * 2);
        const iq_s = off(a.iq, row0 * index_heads * index_dim * 2);
        try qsaPrep(r, rk, lw, kv, p_s, q_s, iq_s, pos0, m);
        try qsaAttend(r, rk, kv, .{
            .pos0 = pos0,
            .rows = m,
            .p = p_s,
            .q = q_s,
            .iq = iq_s,
            .sc = off(a.qsa_sc, row0 * nb_max * 4),
            .ids = off(a.qsa_ids, row0 * index_idw * 4),
            .nkr = off(a.qsa_nkr, row0 * 4),
            .spr = off(a.qsa_spr, row0 * 4),
            .pm = off(a.pm, row0 * shp.nq * max_attn_slices * 4),
            .pl = off(a.pl, row0 * shp.nq * max_attn_slices * 4),
            .po = off(a.po, row0 * shp.nq * max_attn_slices * head_dim * 4),
            .ao = off(a.ao, row0 * shp.nq * head_dim * 2),
            .ag = off(a.agated, row0 * shp.attn_odim * 2),
        });
        row0 += m;
    }
    try linearF32(d, lw.out, a.agated, out_f32, total);
}

pub fn verifyMulti(r: *Runner, seqs: []*Seq, wins: []const []const u32) !void {
    return verifyMultiOpts(r, seqs, wins, .{});
}

pub fn verifyMultiOpts(r: *Runner, seqs: []*Seq, wins: []const []const u32, opts: multislot.VerifyOpts) !void {
    // XPU_MULTISLOT=1: up to 48 rows on the pointer-table kernels, one launch a layer for every slot
    if (multislot.usable(r)) return multislot.verifyOpts(r, seqs, wins, opts);
    if (r.host_moe_live_mask.len > 0) {
        r.host_moe_live_mask[0] = std.math.maxInt(u64);
    }
    var total: usize = 0;
    for (seqs, wins) |sq, w| {
        if (sq.win_open) try r.keepRowsSeq(sq, sq.win_rows);
        if (w.len == 0 or w.len > max_verify_rows) return error.WindowTooWide;
        if (@as(usize, sq.pos) + w.len > sq.cap) return error.PromptTooLong;
        sq.win_pos0 = sq.pos;
        sq.win_rows = @intCast(w.len);
        sq.win_history = sq.history;
        @memcpy(sq.win_ids[0..w.len], w);
        for (w, 0..) |tok, j| r.host_ids[total + j] = @intCast(tok);
        total += w.len;
    }
    if (total == 0 or total > max_verify_rows) return error.WindowTooWide;

    var br_dst: [max_tp]*anyopaque = undefined;
    for (0..r.tp) |rk| {
        br_dst[rk] = r.acts[rk].branch;
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        try d.copy(a.ids, r.host_ids.ptr, total * 4);
        const ew = r.weights[rk].embed;
        if (ew.dense) {
            try d.launch(d.k.embed_bf16, .{ .x = @intCast(total) }, .{ a.ids, ew.w, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
        } else {
            try d.launch(d.k.embed_q4, .{ .x = @intCast(total) }, .{ a.ids, ew.w, ew.s.?, ew.b.?, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
        }
    }

    // Layer 0 across all streams at once!
    {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[0];
            try hcReadout(d, a, lw.attn_hc, a.h, a.dummy, a.dummy, 0, total);
            const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            try r.gdnMultiRank(rk, lw, 0, seqs, wins, total, out_dst);
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * r.shp.ms.dims);
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[0];
            try hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, total);
            const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            try r.moeRank(rk, lw, total, moe_dst);
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * r.shp.ms.dims);
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(total), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
        }
    }

    // Gather Layer 1 PLE rows per stream (GPU VRAM when XPU_PLE_VRAM=1, else CPU while GPUs run Layer 0)
    {
        if (r.ple_vram_on) {
            const heads = r.ngram.hash.heads;
            var row0: usize = 0;
            for (seqs, wins) |sq, w| {
                for (w) |tok| {
                    try ple.lastIds(r.ngram.hash, &sq.history, @intCast(tok), r.host_ple_ids[row0 * heads ..][0..heads]);
                    for (0..sq.history.len - 1) |hi| sq.history[hi] = sq.history[hi + 1];
                    sq.history[sq.history.len - 1] = @intCast(tok);
                    row0 += 1;
                }
            }
            for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].d_ple_ids.?, r.host_ple_ids.ptr, total * heads * 8);
            try fwd.ple_vram.gatherIds(r.devs[0..r.tp], r.gpus[0..r.tp], r.lists[0..r.tp], r.acts[0..r.tp], r.ple_vram_tables[0..r.tp], &r.comm, heads, r.shp.ms.dims, total);
        } else {
            var row0: usize = 0;
            for (seqs, wins) |sq, w| {
                try r.ngram.rows(&sq.history, w, r.host_ple[row0 * r.shp.ms.dims ..][0 .. w.len * r.shp.ms.dims]);
                row0 += w.len;
            }
            for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].ple_emb, r.host_ple.ptr, total * r.shp.ms.dims * 2);
        }
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw1 = &r.weights[rk].layers[1];
            try linearBf16(d, lw1.ple_key, a.ple_emb, a.ple_keys, total);
            try linearBf16(d, lw1.ple_val, a.ple_emb, a.ple_vals, total);
            try d.launch(d.k.ple_gate, .{ .x = @intCast(total) }, .{
                a.ple_keys, a.ple_vals, a.h, lw1.ple_nk.?, lw1.ple_nq.?, a.ple_gated, a.ple_pss, eps,
            });
            var r_at: usize = 0;
            for (seqs, wins) |sq, w| {
                const m = w.len;
                const rs = &sq.ranks[rk];
                try d.launch(d.k.ple_conv, .{ .x = @intCast(m), .y = @intCast(r.shp.ms.wide / 512) }, .{
                    off(a.ple_gated, r_at * r.shp.ms.wide * 2),
                    off(a.ple_pss, r_at * streams * 4),
                    lw1.ple_nc.?,
                    rs.ple_tail,
                    lw1.ple_cw.?,
                    off(a.h, r_at * r.shp.ms.wide * 2),
                    rs.saved_ple_nrow,
                    eps,
                });
                r_at += m;
            }
        }
    }

    // Layers 1..47 across all streams in ONE weight pass!
    var pending_br: i32 = 0;
    for (1..r.shp.ms.layers_n) |l| {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[l];
            try hcReadout(d, a, lw.attn_hc, a.h, a.branch, a.inj, pending_br, total);
            // --drafter: rank 0's taps of every window row (copied to each stream's buffer at the end)
            if (rk == 0) if (r.df) |df| if (df.tapSlotForNextLayer(l)) |tap_idx| {
                try r.captureDFlashTap(0, a.h, a.mixed, df.taps, total, tap_idx, 0);
            };
            const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            if (lw.linear) {
                try r.gdnMultiRank(rk, lw, ld.linearIndex(l), seqs, wins, total, out_dst);
            } else {
                try r.attnMultiRank(rk, lw, ld.attnIndex(l), seqs, wins, total, out_dst);
            }
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * r.shp.ms.dims);
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[l];
            try hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, total);
            const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            try r.moeRank(rk, lw, total, moe_dst);
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * r.shp.ms.dims);
        pending_br = 1;
    }

    // Final writeback, per-stream stream saving, and `total`-row logits head + argmax!
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(total), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
        var r_at: usize = 0;
        for (seqs, wins) |sq, w| {
            const m = w.len;
            try d.copy(sq.ranks[rk].verify_streams, off(a.h, r_at * r.shp.ms.wide * 2), m * r.shp.ms.wide * 2);
            try d.copy(sq.ranks[rk].last_streams, off(a.h, (r_at + m - 1) * r.shp.ms.wide * 2), r.shp.ms.wide * 2);
            if (rk == 0) if (r.df) |df| {
                const tw = df.cfg.ntaps * df.cfg.hidden * 2;
                try d.copy(sq.df.vtaps.?, off(df.taps, r_at * tw), m * tw);
            };
            r_at += m;
        }
        try hcReadout(d, a, r.weights[rk].mixer, a.h, a.dummy, a.dummy, 0, total);
        if (!(opts.greedy and r.tp == 1 and r.lazy_head_on and fwd.lazy_head.eligible(r.weights[0].head.k, r.weights[0].head.n, total, r.lazy_head_bufs.?.max_rows))) {
            try linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, total);
        }
    }
    if (opts.greedy and r.tp == 1 and r.lazy_head_on and fwd.lazy_head.eligible(r.weights[0].head.k, r.weights[0].head.n, total, r.lazy_head_bufs.?.max_rows)) {
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        try r.lazy_head_bufs.?.launchGreedyArgmax(d0, d0.kf_lazy_head.?, r.weights[0].head, a0.mixed, total, a0.out_tok.?);
        try d0.copy(r.host_tok.ptr, a0.out_tok.?, total * 4);
        try d0.sync();
        r.last_rows = @intCast(total);
        for (seqs) |sq| {
            sq.win_open = true;
            sq.win_is_tree = false;
        }
        return;
    }
    try r.syncAll();

    if (r.tp > 1) {
        const d0 = &r.devs[0];
        const dst_base = r.acts[0].logits_bf16.?;
        const vp = r.shp.vocab_per;
        for (0..total) |row_i| {
            for (0..r.tp) |src_rk| {
                const dst = off(dst_base, (row_i * vocab + src_rk * vp) * 2);
                const src = off(r.acts[src_rk].shard_logits, row_i * vp * 2);
                try d0.copy(dst, src, vp * 2);
            }
        }
    }
    const d0 = &r.devs[0];
    const a0 = &r.acts[0];
    try d0.launch(d0.k.logits_part, .{ .x = 256, .y = @intCast(total) }, .{
        a0.logits_bf16.?, @as(i32, vocab), a0.part_v.?, a0.part_i.?, a0.part_s.?,
    });
    try d0.launch(d0.k.logits_best, .{ .x = @intCast(total) }, .{
        a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.?,
    });
    try d0.copy(r.host_tok.ptr, a0.out_tok.?, total * 4);
    try d0.sync();
    r.last_rows = @intCast(total);
    for (seqs) |sq| {
        sq.win_open = true;
        sq.win_is_tree = false;
    }
}
