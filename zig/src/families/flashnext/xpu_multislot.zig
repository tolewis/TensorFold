//! XPU_MULTISLOT=1: the pointer-table shared verify pass of Flash Next (fn_multislot.cl).
//!
//! The shared verify pass (`verifyMulti`) runs the windows of up to `max_slots` streams as one batch of up to
//! `max_rows` rows: one weight pass for all of them. Each stream (slot) keeps its own position, Gated DeltaNet window
//! and state, K/V caches and PLE tail. The stock pass launches the per-sequence kernels once a slot. Here the pass
//! fills one table, `Meta`, in pinned host memory: each slot's position, rows and buffer addresses, and the slot and
//! window row of each batch row. One copy moves it to the device, and one launch a layer covers every slot.
//!
//! Because the table carries every address that differs between streams, a recorded pass (XPU_L0_GRAPH=1) depends
//! only on `GraphKey`: the rows, the slots, the longest window, the KV bucket and the DFlash2 taps. It replays for any
//! set of streams of that shape.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const graph = @import("xpu_graph.zig");

pub const max_slots: usize = ld.max_multi_slots;
pub const max_rows: usize = ld.max_multi_rows;
/// Table capacity for the per-layer address tables (35B: 30 GDN, 10 attention layers; 125B: 36 and 12).
pub const max_linear: usize = 48;
pub const max_attn: usize = 16;

/// The device table of one rank (fn_multislot.cl MS_OFF_*). Addresses are device virtual addresses (0: none).
pub const Meta = extern struct {
    pos0: [max_slots]i32 = @splat(0),
    row_start: [max_slots]i32 = @splat(0),
    row_len: [max_slots]i32 = @splat(0),
    header: [8]i32 = @splat(0), // 0: slots, 1: total rows, 2: longest window, 3: last position end
    row_slot: [max_rows]i32 = @splat(0),
    row_local: [max_rows]i32 = @splat(0),
    row_pos: [max_rows]i32 = @splat(0),
    _pad: [16]i32 = @splat(0),
    conv: [max_linear][max_slots]u64 = @splat(@splat(0)),
    state: [max_linear][max_slots]u64 = @splat(@splat(0)),
    tmp_state: [max_linear][max_slots]u64 = @splat(@splat(0)),
    saved_proj: [max_linear][max_slots]u64 = @splat(@splat(0)),
    kc: [max_attn][max_slots]u64 = @splat(@splat(0)),
    kc_s: [max_attn][max_slots]u64 = @splat(@splat(0)),
    vc: [max_attn][max_slots]u64 = @splat(@splat(0)),
    vc_s: [max_attn][max_slots]u64 = @splat(@splat(0)),
    pooled: [max_attn][max_slots]u64 = @splat(@splat(0)),
    pooled_s: [max_attn][max_slots]u64 = @splat(@splat(0)),
    ikc: [max_attn][max_slots]u64 = @splat(@splat(0)),
    ple_tail: [max_slots]u64 = @splat(0),
    saved_ple_nrow: [max_slots]u64 = @splat(0),
    verify_streams: [max_slots]u64 = @splat(0),
    last_streams: [max_slots]u64 = @splat(0),
    vtaps: [max_slots]u64 = @splat(0),
};

/// The batch shape that `pack` derives from the slots' windows.
pub const Layout = struct {
    slots: usize,
    total: usize,
    max_len: usize, // the longest window: the per-slot grids' rows
    pos_end: usize, // the largest pos0 + rows of any slot: the KV bucket's key
};

/// One slot of a shared pass: its position and its window's rows.
pub const SlotIn = struct { pos0: usize, rows: usize };

/// The rows of a shared pass at most: `max_rows` with XPU_MULTISLOT=1, else the stock `max_verify_rows`.
pub fn cap(multislot: bool) usize {
    return if (multislot) max_rows else ld.max_verify_rows;
}

/// Fills the position and row tables of `m` for `slots` in batch order (slot s's rows follow slot s - 1's).
/// A window has 1..max_verify_rows rows; the batch has at most max_slots slots and max_rows rows.
pub fn pack(m: *Meta, slots: []const SlotIn) !Layout {
    if (slots.len == 0 or slots.len > max_slots) return error.WindowTooWide;
    var lay: Layout = .{ .slots = slots.len, .total = 0, .max_len = 0, .pos_end = 0 };
    m.row_slot = @splat(0);
    m.row_local = @splat(0);
    m.row_pos = @splat(0);
    m.pos0 = @splat(0);
    m.row_start = @splat(0);
    m.row_len = @splat(0);
    for (slots, 0..) |sl, s| {
        if (sl.rows == 0 or sl.rows > ld.max_verify_rows) return error.WindowTooWide;
        if (lay.total + sl.rows > max_rows) return error.WindowTooWide;
        if (sl.pos0 + sl.rows > std.math.maxInt(i32)) return error.PromptTooLong;
        m.pos0[s] = @intCast(sl.pos0);
        m.row_start[s] = @intCast(lay.total);
        m.row_len[s] = @intCast(sl.rows);
        for (0..sl.rows) |j| {
            const rg = lay.total + j;
            m.row_slot[rg] = @intCast(s);
            m.row_local[rg] = @intCast(j);
            m.row_pos[rg] = @intCast(sl.pos0 + j);
        }
        lay.total += sl.rows;
        lay.max_len = @max(lay.max_len, sl.rows);
        lay.pos_end = @max(lay.pos_end, sl.pos0 + sl.rows);
    }
    m.header = .{ @intCast(lay.slots), @intCast(lay.total), @intCast(lay.max_len), @intCast(lay.pos_end), 0, 0, 0, 0 };
    return lay;
}

/// A device address as a table entry.
pub fn addr(p: ?*anyopaque) u64 {
    return if (p) |q| @intFromPtr(q) else 0;
}

/// Per-pass options for DCBD greedy lazy-head and prefix-safe MoE cutoff on shared verify passes.
pub const VerifyOpts = struct {
    greedy: bool = false,
    moe_cutoff: bool = false,
};

/// What a recorded shared pass depends on beyond the table, the ids and the PLE rows.
pub const GraphKey = struct {
    total: u8,
    slots: u8,
    max_len: u8,
    bucket: u8,
    has_df_taps: bool,
    fuse_hc: bool,
    moe_cutoff: bool = false,
    lazy_head: bool = false,
};

/// Bucketed per-slot window grid height for recorded L0 graphs: 8 for windows <= 8 (all DFlash-2 depth<=7 rounds),
/// else 16. Every per-slot kernel in fn_multislot.cl guards `r >= row_len[s]`, so bucketing eliminates graph-cache
/// thrashing when shared draft allocation varies per-stream lengths across rounds.
pub fn graphMaxLen(max_len: usize) usize {
    return if (max_len <= 8) 8 else ld.max_verify_rows;
}

/// The key of a pass of layout `lay`, or null past the last KV bucket (the pass then runs on the immediate lists).
pub fn graphKey(lay: Layout, has_df_taps: bool, fuse_hc: bool) ?GraphKey {
    return graphKeyOpts(lay, has_df_taps, fuse_hc, false, false);
}

pub fn graphKeyOpts(lay: Layout, has_df_taps: bool, fuse_hc: bool, moe_cutoff: bool, lazy_head: bool) ?GraphKey {
    const bucket = graph.kvBucket(lay.pos_end) orelse return null;
    return .{
        .total = @intCast(lay.total),
        .slots = @intCast(lay.slots),
        .max_len = @intCast(graphMaxLen(lay.max_len)),
        .bucket = bucket,
        .has_df_taps = has_df_taps,
        .fuse_hc = fuse_hc,
        .moe_cutoff = moe_cutoff,
        .lazy_head = lazy_head,
    };
}

/// The QSA score columns (grid y of fn_ms_qsa_scores_int8) of a pass: the recorded pass covers its whole KV bucket,
/// the immediate pass the blocks its last position completes. 0: every row is dense (no scores, no select).
pub fn scoreColumns(pos_end: usize, bucket: ?u8, nb_max: usize) u32 {
    if (pos_end <= ld.attn_dense_keys) return 0;
    if (bucket) |b| return graph.scoreColumns(b, nb_max);
    return @intCast((@min(pos_end / ld.index_ratio, nb_max) + 63) / 64);
}

/// Recorded shared passes, at most `capacity`; the least recently used one goes first. The lists hold no stream's
/// address (the table does), so freeing a stream leaves them valid.
pub const GraphCache = struct {
    pub const capacity: usize = 64;
    pub const Entry = struct { key: GraphKey, lists: [ld.max_tp]ze.H, last_used: u64 };

    entries: [capacity]Entry = undefined,
    len: usize = 0,
    clock: u64 = 0,

    pub fn get(c: *GraphCache, key: GraphKey) ?[ld.max_tp]ze.H {
        for (c.entries[0..c.len]) |*e| if (std.meta.eql(e.key, key)) {
            c.clock += 1;
            e.last_used = c.clock;
            return e.lists;
        };
        return null;
    }

    /// Adds `key` (not in the cache). When full, the least recently used entry leaves and is returned.
    pub fn put(c: *GraphCache, key: GraphKey, lists: [ld.max_tp]ze.H) ?Entry {
        c.clock += 1;
        const fresh: Entry = .{ .key = key, .lists = lists, .last_used = c.clock };
        if (c.len < capacity) {
            c.entries[c.len] = fresh;
            c.len += 1;
            return null;
        }
        var lru: usize = 0;
        for (c.entries[0..c.len], 0..) |e, i| if (e.last_used < c.entries[lru].last_used) {
            lru = i;
        };
        const old = c.entries[lru];
        c.entries[lru] = fresh;
        return old;
    }

    pub fn deinit(c: *GraphCache, dropper: anytype) void {
        for (c.entries[0..c.len]) |e| dropper.drop(e.lists);
        c.len = 0;
    }
};

/// Work-groups of fn_ms_save_streams in x (each slot copies its rows with a grid-stride loop).
pub const save_groups: u32 = 64;

/// Fills the address tables of rank `rk` for `seqs` (batch order). `vtaps`: rank 0's DFlash2 window taps of each
/// stream (null: none). Every stream buffer lives on the rank's device.
pub fn fillAddrs(m: *Meta, seqs: anytype, rk: usize, linear_n: usize, attn_n: usize, with_vtaps: bool) !void {
    if (linear_n > max_linear or attn_n > max_attn) return error.UnsupportedShape;
    for (seqs, 0..) |sq, s| {
        const rs = &sq.ranks[rk];
        for (0..linear_n) |li| {
            m.conv[li][s] = addr(rs.conv[li]);
            m.state[li][s] = addr(rs.state[li]);
            m.tmp_state[li][s] = addr(rs.tmp_state[li]);
            m.saved_proj[li][s] = addr(rs.saved_proj[li]);
        }
        for (0..attn_n) |ai| {
            const kv = rs.layerKv(ai);
            m.kc[ai][s] = addr(kv.kc);
            m.kc_s[ai][s] = addr(kv.kc_s);
            m.vc[ai][s] = addr(kv.vc);
            m.vc_s[ai][s] = addr(kv.vc_s);
            m.pooled[ai][s] = addr(kv.pooled);
            m.pooled_s[ai][s] = addr(kv.pooled_s);
            m.ikc[ai][s] = addr(kv.ikc);
        }
        m.ple_tail[s] = addr(rs.ple_tail);
        m.saved_ple_nrow[s] = addr(rs.saved_ple_nrow);
        m.verify_streams[s] = addr(rs.verify_streams);
        m.last_streams[s] = addr(rs.last_streams);
        m.vtaps[s] = if (with_vtaps) addr(sq.df.vtaps) else 0;
    }
    for (seqs.len..max_slots) |s| {
        m.ple_tail[s] = 0;
        m.saved_ple_nrow[s] = 0;
        m.verify_streams[s] = 0;
        m.last_streams[s] = 0;
        m.vtaps[s] = 0;
    }
}

// ---- the device pass (XPU_MULTISLOT=1) ----

const fwd = @import("xpu_forward.zig");
const st = @import("xpu_state.zig");
const ops = @import("xpu_ops.zig");
const ple = @import("xpu_ple.zig");

const Runner = fwd.Runner;
const Seq = st.Seq;
const eps = ld.eps;
const vocab = ld.vocab;
const streams = ld.streams;
const off = ld.off;

/// The conditions of the pointer-table pass: XPU_MULTISLOT=1 and its images, the int8 K/V cache and the fast select
/// (the kernels copy the `_dpos` int8 ones), the GQA-8 sparse attention, the exact GDN step's head ratio, and a model
/// whose layers fit the table. Otherwise shared passes keep the stock 16-row verifyMulti.
pub fn usable(r: *const Runner) bool {
    const kms = r.devs[0].kf_ms orelse return false;
    return r.multislot and r.kv_int8 and r.devs[0].kf_ctrl != null and r.acts[0].qsa_fast != null and
        ops.useGqa8(r.shp.nq, r.shp.nkv) and r.shp.nv == r.shp.nk * kms.ratio and
        r.shp.ms.linear_n <= max_linear and r.shp.ms.attn_n <= max_attn and r.chunk_cap >= max_rows;
}

/// The shared verify pass of `seqs` (windows `wins`, batch order) in one weight pass of up to `max_rows` rows.
/// The row tokens land in r.host_tok[0 .. total] as in the stock pass.
pub fn verify(r: *Runner, seqs: []*Seq, wins: []const []const u32) !void {
    return verifyOpts(r, seqs, wins, .{});
}

pub fn verifyOpts(r: *Runner, seqs: []*Seq, wins: []const []const u32, opts: VerifyOpts) !void {
    if (seqs.len != wins.len or seqs.len == 0 or seqs.len > max_slots) return error.WindowTooWide;
    var ins: [max_slots]SlotIn = undefined;
    for (seqs, wins, 0..) |sq, w, s| {
        if (sq.win_open) try r.keepRowsSeq(sq, sq.win_rows);
        try ops.checkIds(w);
        if (w.len == 0 or w.len > ld.max_verify_rows) return error.WindowTooWide;
        if (@as(usize, sq.pos) + w.len > sq.cap) return error.PromptTooLong;
        sq.win_pos0 = sq.pos;
        sq.win_rows = @intCast(w.len);
        sq.win_history = sq.history;
        @memcpy(sq.win_ids[0..w.len], w);
        ins[s] = .{ .pos0 = sq.pos, .rows = w.len };
    }
    var lay: Layout = undefined;
    for (0..r.tp) |rk| {
        lay = try pack(&r.host_ms[rk], ins[0..seqs.len]);
        try fillAddrs(&r.host_ms[rk], seqs, rk, r.shp.ms.linear_n, r.shp.ms.attn_n, rk == 0 and r.df != null);
    }
    if (lay.total > r.chunk_cap) return error.WindowTooWide;
    var row0: usize = 0;
    for (wins) |w| {
        for (w, 0..) |tok, j| r.host_ids[row0 + j] = @intCast(tok);
        row0 += w.len;
    }
    const use_cutoff = opts.moe_cutoff and lay.total >= 2 and r.moe_cutoff > 0 and r.devs[0].kf_moe_cutoff != null and r.acts[0].d_moe_live_mask != null;
    const use_lazy = opts.greedy and r.tp == 1 and r.lazy_head_on and r.lazy_head_bufs != null and
        fwd.lazy_head.eligible(r.weights[0].head.k, r.weights[0].head.n, lay.total, r.lazy_head_bufs.?.max_rows);
    r.moe_cutoff_active = use_cutoff;
    r.moe_cutoff_multislot = use_cutoff;
    r.lazy_head_greedy = use_lazy;
    defer {
        r.moe_cutoff_active = false;
        r.moe_cutoff_multislot = false;
        r.lazy_head_greedy = false;
    }
    if (use_cutoff) {
        r.host_moe_live_mask[0] = if (lay.total >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(lay.total)) - 1;
    } else if (r.host_moe_live_mask.len > 0) {
        r.host_moe_live_mask[0] = std.math.maxInt(u64);
    }
    const fuse_hc = r.tp_hc_fuse and lay.total > 1 and r.comm.spinHcNormEligible(lay.total, r.shp.ms.dims);
    const graphed = graphUsable(r, lay.total) and try graphPass(r, seqs, wins, lay, fuse_hc);
    if (!graphed) try body(r, seqs, wins, lay, fuse_hc, false);
    r.last_rows = @intCast(lay.total);
    for (seqs) |sq| {
        sq.win_open = true;
        sq.win_is_tree = false;
    }
}

/// The host side of the Layer 1 PLE rows: the hashed ids (XPU_PLE_VRAM=1) or the gathered rows, and each stream's
/// history moved past its window.
fn stagePle(r: *Runner, seqs: []*Seq, wins: []const []const u32) !void {
    var row0: usize = 0;
    if (r.ple_vram_on) {
        const heads = r.ngram.hash.heads;
        for (seqs, wins) |sq, w| {
            for (w) |tok| {
                try ple.lastIds(r.ngram.hash, &sq.history, @intCast(tok), r.host_ple_ids[row0 * heads ..][0..heads]);
                for (0..sq.history.len - 1) |hi| sq.history[hi] = sq.history[hi + 1];
                sq.history[sq.history.len - 1] = @intCast(tok);
                row0 += 1;
            }
        }
        return;
    }
    for (seqs, wins) |sq, w| {
        try r.ngram.rows(&sq.history, w, r.host_ple[row0 * r.shp.ms.dims ..][0 .. w.len * r.shp.ms.dims]);
        row0 += w.len;
    }
}

fn gdnLayer(r: *Runner, rk: usize, lw: *const ld.LayerW, li: usize, lay: Layout, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const kms = d.kf_ms.?;
    try ops.linearBf16(d, lw.proj, a.mixed, a.proj, lay.total);
    try d.launch(kms.gdn_step, .{ .x = @intCast(r.shp.nk), .y = @intCast(lay.slots) }, .{
        a.proj, lw.cw.?, lw.a_log.?, lw.dt.?, lw.norm.?, a.gout, eps, @as(i32, @intCast(r.shp.nk)), @as(i32, @intCast(r.shp.nv)), a.d_ms.?, @as(i32, @intCast(li)),
    });
    try ops.linearF32(d, lw.out, a.gout, out_f32, lay.total);
}

fn attnLayer(r: *Runner, rk: usize, lw: *const ld.LayerW, ai: usize, lay: Layout, bucket: ?u8, out_f32: *anyopaque) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const kms = d.kf_ms.?;
    const qf = a.qsa_fast.?;
    const ms_buf = a.d_ms.?; // also the placeholder of the K/V arguments the prologues replace
    const ai_i: i32 = @intCast(ai);
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const nb_max = @max((r.max_len + ld.index_ratio - 1) / ld.index_ratio, 64);
    const nb_i: i32 = @intCast(nb_max);
    const s_u: u32 = @intCast(lay.slots);
    const ml_u: u32 = @intCast(if (bucket != null) graphMaxLen(lay.max_len) else lay.max_len);
    const t_u: u32 = @intCast(lay.total);
    const parts: u32 = @intCast(ld.qsa_parts);
    const inv = r.weights[rk].inv_freq;

    try ops.linearBf16(d, lw.proj, a.mixed, a.proj, lay.total);
    try d.launch(kms.attn_prep, .{ .x = ml_u, .y = @intCast(shp.nq + shp.nkv + 5), .z = s_u }, .{
        a.proj, ms_buf, ai_i,   lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, inv,
        a.q,    ms_buf, ms_buf, ms_buf,       ms_buf,       a.iq,         ms_buf,
        eps,    pw_i,   nq_i,   nkv_i,
    });
    try d.launch(kms.qsa_pool, .{ .x = graph.poolGroups(@intCast(ml_u)), .z = s_u }, .{
        ms_buf, ms_buf, ms_buf, ms_buf, ai_i, lw.ik_scale.?, inv, eps, @as(i32, 0),
    });
    const cols = scoreColumns(lay.pos_end, bucket, nb_max);
    if (cols > 0) {
        try d.launch(kms.qsa_scores, .{ .x = (ml_u + 15) / 16, .y = cols, .z = s_u }, .{ a.iq, ms_buf, ms_buf, ms_buf, ai_i, a.qsa_sc, nb_i, @as(i32, 0) });
        try d.launch(kms.qsa_hist, .{ .x = parts, .y = ml_u, .z = s_u }, .{ a.qsa_sc, ms_buf, ai_i, qf.hist, nb_i });
        try d.launch(kms.qsa_collect, .{ .x = parts, .y = ml_u, .z = s_u }, .{ a.qsa_sc, ms_buf, ai_i, qf.hist, qf.cand, qf.cnt, qf.win, nb_i });
        try d.launch(kms.qsa_refine, .{ .x = ml_u, .z = s_u }, .{ ms_buf, ai_i, qf.hist, qf.cand, qf.cnt, qf.win, qf.meta, qf.offs, nb_i });
    }
    // dense rows: emit writes NKR = pos0 + r + 1 and SPR = 0 as fn_qsa_select does
    try d.launch(kms.qsa_emit, .{ .x = parts, .y = ml_u, .z = s_u }, .{ a.qsa_sc, ms_buf, ai_i, qf.meta, qf.offs, a.qsa_ids, a.qsa_nkr, a.qsa_spr, nb_i });
    const ns_i: i32 = @intCast(graph.slices);
    try d.launch(kms.attn_sparse_gqa8, .{ .x = graph.slices, .y = @intCast(shp.nkv), .z = t_u }, .{
        a.q, ms_buf, ms_buf, ms_buf, ms_buf, a.qsa_ids, a.qsa_nkr, a.qsa_spr, a.pm, a.pl, a.po, ns_i, nq_i, nkv_i, ms_buf, ai_i,
    });
    try d.launch(d.kf_kv.?.attn_merge_gate, .{ .x = @intCast(shp.nq), .y = t_u }, .{
        a.pm, a.pl, a.po, a.qsa_nkr, a.proj, a.agated, ns_i, nq_i, pw_i,
    });
    try ops.linearF32(d, lw.out, a.agated, out_f32, lay.total);
}

/// The device work of one shared pass. `rec`: recording (the caller stages the ids, the tables and the PLE rows in
/// pinned host memory before each replay; nothing waits on the host).
fn body(r: *Runner, seqs: []*Seq, wins: []const []const u32, lay: Layout, fuse_hc: bool, comptime rec: bool) !void {
    const total = lay.total;
    const dims_n = r.shp.ms.dims;
    const bucket: ?u8 = if (rec) graph.kvBucket(lay.pos_end) else null;
    var br_dst: [ld.max_tp]*anyopaque = undefined;
    var h_ptrs: [ld.max_tp]*anyopaque = undefined;
    var inj_ptrs: [ld.max_tp]*anyopaque = undefined;
    var norm_ptrs: [ld.max_tp]*anyopaque = undefined;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        br_dst[rk] = a.branch;
        h_ptrs[rk] = a.h;
        inj_ptrs[rk] = a.inj;
        norm_ptrs[rk] = a.norm;
        try d.copy(a.d_ms.?, @ptrCast(&r.host_ms[rk]), @sizeOf(Meta));
        try d.copy(a.ids, r.host_ids.ptr, total * 4);
        const ew = r.weights[rk].embed;
        if (ew.dense) {
            try d.launch(d.k.embed_bf16, .{ .x = @intCast(total) }, .{ a.ids, ew.w, a.h, @as(i32, @intCast(dims_n)), @as(i32, @intCast(streams)) });
        } else {
            try d.launch(d.k.embed_q4, .{ .x = @intCast(total) }, .{ a.ids, ew.w, ew.s.?, ew.b.?, a.h, @as(i32, @intCast(dims_n)), @as(i32, @intCast(streams)) });
        }
        if (r.moe_cutoff_active) {
            try d.launch(d.kf_moe_cutoff.?.init, .{ .x = 1 }, .{ a.d_moe_live_mask.?, @as(i32, @intCast(total)) });
        }
    }

    // Layer 0 of every slot, queued before the host PLE work so the GPUs run it meanwhile
    for (0..r.tp) |rk| {
        const a = &r.acts[rk];
        const lw = &r.weights[rk].layers[0];
        try ops.hcReadout(&r.devs[rk], a, lw.attn_hc, a.h, a.dummy, a.dummy, 0, total);
        try gdnLayer(r, rk, lw, 0, lay, if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch);
    }
    try mlpHalf(r, 0, total, fuse_hc, &br_dst, &h_ptrs, &inj_ptrs, &norm_ptrs);
    try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * dims_n);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(total), .y = @intCast(dims_n / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
    }

    // Layer 1 PLE rows of every slot, then the per-slot conv in one launch
    if (!rec) try stagePle(r, seqs, wins);
    if (r.ple_vram_on) {
        const heads = r.ngram.hash.heads;
        for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].d_ple_ids.?, r.host_ple_ids.ptr, total * heads * 8);
        try fwd.ple_vram.gatherIds(r.devs[0..r.tp], r.gpus[0..r.tp], r.lists[0..r.tp], r.acts[0..r.tp], r.ple_vram_tables[0..r.tp], &r.comm, heads, dims_n, total);
    } else {
        for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].ple_emb, r.host_ple.ptr, total * dims_n * 2);
    }
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        const lw1 = &r.weights[rk].layers[1];
        try ops.linearBf16(d, lw1.ple_key, a.ple_emb, a.ple_keys, total);
        try ops.linearBf16(d, lw1.ple_val, a.ple_emb, a.ple_vals, total);
        try d.launch(d.k.ple_gate, .{ .x = @intCast(total) }, .{ a.ple_keys, a.ple_vals, a.h, lw1.ple_nk.?, lw1.ple_nq.?, a.ple_gated, a.ple_pss, eps });
        try d.launch(d.kf_ms.?.ple_conv, .{ .x = @intCast(total), .y = @intCast(r.shp.ms.wide / 512) }, .{
            a.ple_gated, a.ple_pss, lw1.ple_nc.?, a.d_ms.?, lw1.ple_cw.?, a.h, a.d_ms.?, eps, a.d_ms.?,
        });
    }

    // Layers 1 .. L - 1 of every slot in one weight pass each
    var pending_br: i32 = 0;
    var attn_norm_ready = false;
    for (1..r.shp.ms.layers_n) |l| {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[l];
            if (attn_norm_ready) {
                try ops.hcReadoutPostNorm(d, a, lw.attn_hc, total);
            } else {
                try ops.hcReadout(d, a, lw.attn_hc, a.h, a.branch, a.inj, pending_br, total);
            }
        }
        attn_norm_ready = false;
        if (r.df) |df| if (r.dflashTapSlotForNextLayer(l)) |tap_idx| {
            try r.captureDFlashTap(0, r.acts[0].h, r.acts[0].mixed, df.taps, total, tap_idx, 0);
        };
        for (0..r.tp) |rk| {
            const a = &r.acts[rk];
            const lw = &r.weights[rk].layers[l];
            const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            if (lw.linear) {
                try gdnLayer(r, rk, lw, ld.linearIndex(l), lay, out_dst);
            } else {
                try attnLayer(r, rk, lw, ld.attnIndex(l), lay, bucket, out_dst);
            }
        }
        try mlpHalf(r, l, total, fuse_hc, &br_dst, &h_ptrs, &inj_ptrs, &norm_ptrs);
        if (fuse_hc and l + 1 < r.shp.ms.layers_n) {
            var scale_ptrs: [ld.max_tp]*anyopaque = undefined;
            for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l + 1].attn_hc.scale;
            try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, total, dims_n);
            attn_norm_ready = true;
            pending_br = 0;
        } else {
            try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * dims_n);
            pending_br = 1;
        }
    }

    // The last writeback, every slot's kept-row copies in one launch, the head over all rows
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const a = &r.acts[rk];
        try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(total), .y = @intCast(dims_n / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
        const df_taps: ?*anyopaque = if (rk == 0) (if (r.df) |df| df.taps else null) else null;
        const tap_b: usize = if (df_taps != null) r.df.?.cfg.ntaps * r.df.?.cfg.hidden * 2 else 0;
        try d.launch(d.kf_ms.?.save_streams, .{ .x = save_groups, .y = @intCast(lay.slots) }, .{
            a.h, df_taps orelse a.d_ms.?, @as(i32, @intCast(r.shp.ms.wide * 2)), @as(i32, @intCast(tap_b)), a.d_ms.?,
        });
        try ops.hcReadout(d, a, r.weights[rk].mixer, a.h, a.dummy, a.dummy, 0, total);
        if (!r.lazy_head_greedy) try ops.linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, total);
    }
    const d0 = &r.devs[0];
    const a0 = &r.acts[0];
    if (r.lazy_head_greedy) {
        try r.lazy_head_bufs.?.launchGreedyArgmax(d0, d0.kf_lazy_head.?, r.weights[0].head, a0.mixed, total, a0.out_tok.?);
        if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
        try d0.copy(r.host_tok.ptr, a0.out_tok.?, total * 4);
        if (!rec) try d0.sync();
        return;
    }
    if (!rec) {
        try r.syncAll();
    } else if (r.tp > 1) {
        try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
    }
    if (r.tp > 1) {
        const vp = r.shp.vocab_per;
        for (0..total) |row_i| {
            for (0..r.tp) |src_rk| {
                try d0.copy(off(a0.logits_bf16.?, (row_i * vocab + src_rk * vp) * 2), off(r.acts[src_rk].shard_logits, row_i * vp * 2), vp * 2);
            }
        }
    }
    try d0.launch(d0.k.logits_part, .{ .x = 256, .y = @intCast(total) }, .{ a0.logits_bf16.?, @as(i32, vocab), a0.part_v.?, a0.part_i.?, a0.part_s.? });
    try d0.launch(d0.k.logits_best, .{ .x = @intCast(total) }, .{ a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.? });
    if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
    try d0.copy(r.host_tok.ptr, a0.out_tok.?, total * 4);
    if (!rec) try d0.sync();
}

/// Layer l's MoE half: the readout of the attention branch (fused with its AllReduce under XPU_TP_HC_FUSE=1) and the
/// routed + shared experts of every row.
fn mlpHalf(r: *Runner, l: usize, total: usize, fuse_hc: bool, br_dst: *[ld.max_tp]*anyopaque, h_ptrs: *[ld.max_tp]*anyopaque, inj_ptrs: *[ld.max_tp]*anyopaque, norm_ptrs: *[ld.max_tp]*anyopaque) !void {
    if (fuse_hc) {
        var scale_ptrs: [ld.max_tp]*anyopaque = undefined;
        for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l].mlp_hc.scale;
        try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, total, r.shp.ms.dims);
        for (0..r.tp) |rk| try ops.hcReadoutPostNorm(&r.devs[rk], &r.acts[rk], r.weights[rk].layers[l].mlp_hc, total);
    } else {
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], total * r.shp.ms.dims);
        for (0..r.tp) |rk| {
            const a = &r.acts[rk];
            try ops.hcReadout(&r.devs[rk], a, r.weights[rk].layers[l].mlp_hc, a.h, a.branch, a.inj, 1, total);
        }
    }
    for (0..r.tp) |rk| {
        const a = &r.acts[rk];
        try r.moeRank(rk, &r.weights[rk].layers[l], total, if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch);
    }
}

fn graphUsable(r: *const Runner, total: usize) bool {
    return r.l0_graph and !r.ms_graph_off and !r.devs[0].prof.on and r.comm.isGraphSafeFor(total * r.shp.ms.dims);
}

/// XPU_L0_GRAPH=1: the shared pass as a replay of its recorded lists (recorded first when the cache has no entry).
/// False past the last KV bucket or when recording failed (shared passes then stay on the immediate lists).
fn graphPass(r: *Runner, seqs: []*Seq, wins: []const []const u32, lay: Layout, fuse_hc: bool) !bool {
    const key = graphKeyOpts(lay, r.df != null, fuse_hc, r.moe_cutoff_active, r.lazy_head_greedy) orelse return false;
    const lists = r.ms_graphs.get(key) orelse record(r, seqs, wins, lay, key, fuse_hc) catch |err| {
        std.log.warn("XPU_MULTISLOT: recording a {d}-row {d}-slot pass failed ({s}); shared passes run on the immediate lists from now on", .{ lay.total, lay.slots, @errorName(err) });
        r.ms_graph_off = true;
        r.ms_graphs.deinit(r.graphDropper());
        return false;
    };
    // the replay runs on each rank's regular queue: immediate work it reads (window keeps, drafter absorbs) first
    for (r.devs[0..r.tp]) |*d| if (d.imm_dirty) {
        try r.syncAll();
        break;
    };
    try stagePle(r, seqs, wins);
    for (0..r.tp) |rk| try r.devs[rk].g.execList(r.devs[rk].reg_queue, lists[rk]);
    for (0..r.tp) |rk| try r.devs[rk].g.syncQueue(r.devs[rk].reg_queue);
    if (r.tp > 1) try r.comm.checkSpinErr();
    return true;
}

/// Records the shared pass of `key` into one closed regular list a rank and adds it to the cache. Nothing runs.
fn record(r: *Runner, seqs: []*Seq, wins: []const []const u32, lay: Layout, key: GraphKey, fuse_hc: bool) ![ld.max_tp]ze.H {
    if (r.tp > 1) try r.syncAll(); // comm.step == 0, so the recorded ring slots start at 0
    var lists: [ld.max_tp]ze.H = @splat(null);
    errdefer r.graphDropper().drop(lists);
    for (0..r.tp) |rk| {
        lists[rk] = try r.devs[rk].g.regularList(0);
        r.gpus[rk] = r.devs[rk].g;
    }
    const saved_step = r.comm.step;
    const saved_spin_used = r.comm.spin_used;
    for (0..r.tp) |rk| {
        r.devs[rk].list = lists[rk];
        r.lists[rk] = lists[rk];
    }
    defer {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            d.list = d.imm_list;
            r.lists[rk] = d.imm_list;
        }
        r.comm.step = saved_step;
        r.comm.spin_used = saved_spin_used;
    }
    try body(r, seqs, wins, lay, fuse_hc, true);
    for (0..r.tp) |rk| try r.devs[rk].g.closeList(lists[rk]);
    if (r.ms_graphs.put(key, lists)) |old| r.graphDropper().drop(old.lists);
    return lists;
}

// ---- batched DFlash-2 propose (XPU_MULTISLOT=1) ----

const dflash2 = @import("xpu_dflash2.zig");

/// One stream's draft request of a batched propose: its sequence, anchor token, committed position and draft count.
pub const DraftJob = struct { seq: *Seq, anchor: u32, committed: usize, want: usize };

/// Batched propose runs at TP=1, or TP=2 with XPU_TP_SPIN=1 (the rank hand-offs become spin barriers, so no host
/// event reset sits between streams). Supports both full-vocab gather and TP top-k merge (XPU_DF2_TP_TOPK=1 +
/// optional XPU_DF2_SHORTLIST=1). DDTree solo rounds keep the per-stream tree path; concurrent rounds batch here.
pub fn batchDraftUsable(r: *const Runner) bool {
    const df = r.df orelse return false;
    if (!(r.multislot or r.df2_packed_on) or df.host_id_ms.len < max_slots * dflash2.max_block) return false;
    return r.tp == 1 or (r.tp == 2 and r.comm.spin_mode);
}

/// TP=2: one stream's propose into pinned slot `slot` with spin barriers in place of the draft events: rank 1 copies
/// the drafts' hidden rows after the first barrier and projects its vocabulary slice; rank 0 gathers the slices (or
/// local top-16 runs when XPU_DF2_TP_TOPK=1) after the second. Both ranks queue the same barriers, so epochs stay paired.
fn proposeTpSubmitSlot(r: *Runner, df: *dflash2.Drafter, ss: *dflash2.SeqState, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
    const d0 = &r.devs[0];
    const nd = try df.proposeHidden(d0, ss, r.weights[0].embed, anchor, committed, @min(want, dflash2.max_block - 1));
    if (nd == 0) return 0;
    try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
    const d1 = &r.devs[1];
    const vp = r.shp.vocab_per;
    if (df.tp_topk_enabled) {
        const c = df.cfg;
        const ndu: u32 = @intCast(nd);
        const mult: f32 = @floatCast(c.out_mult);
        const softcap: f32 = @floatCast(c.softcap);
        const use_narrow = df.isNarrow(ss) and dflash2.shortlist.tpShortlistSupported(vocab, r.tp);
        const tk1 = r.df_rk_topk[1].?;
        const k1 = d1.kf_df2.?;
        ops.mixedDirty(d1);
        try d1.copy(r.acts[1].mixed, df.drafts(), nd * dflash2.hidden * 2);
        const head_slice1 = if (use_narrow) blk: {
            const sl = dflash2.shortlist.rankShortlistSlice(1, vp).?;
            break :blk dflash2.rowView(r.weights[1].head, sl.local_lo, sl.len);
        } else r.weights[1].head;
        const n_cols1: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(1, vp).?.len else vp;
        const id_offset1: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(1, vp).?.global_lo else vp;
        try ops.linearBf16(d1, head_slice1, r.acts[1].mixed, r.acts[1].shard_logits, nd);
        try d1.launch(k1.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
            r.acts[1].shard_logits, @as(i32, @intCast(n_cols1)), @as(i32, @intCast(id_offset1)), mult, softcap, tk1.pv, tk1.pi,
        });
        try d1.launch(k1.topk_2, .{ .x = ndu }, .{ tk1.pv, tk1.pi, tk1.tv, tk1.ti });

        const head_slice0 = if (use_narrow) blk: {
            const sl = dflash2.shortlist.rankShortlistSlice(0, vp).?;
            break :blk dflash2.rowView(r.weights[0].head, sl.local_lo, sl.len);
        } else r.weights[0].head;
        const n_cols0: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(0, vp).?.len else vp;
        const id_offset0: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(0, vp).?.global_lo else 0;
        try ops.linearBf16(d0, head_slice0, df.drafts(), r.acts[0].shard_logits, nd);
        const k0 = d0.kf_df2.?;
        try d0.launch(k0.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
            r.acts[0].shard_logits, @as(i32, @intCast(n_cols0)), @as(i32, @intCast(id_offset0)), mult, softcap, df.pv, df.pi,
        });
        try d0.launch(k0.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(0), df.mergeSourceI(0) });
        try df.proposeSelector(d0, nd);

        try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
        const tk_b = nd * dflash2.top_k * 4;
        try d0.copy(df.mergeSourceV(1), tk1.tv, tk_b);
        try d0.copy(df.mergeSourceI(1), tk1.ti, tk_b);
        try d0.launch(k0.topk_merge, .{ .x = ndu }, .{
            df.merge_v, df.merge_i, @as(i32, @intCast(r.tp)), @as(i32, @intCast(dflash2.max_block)), df.tv, df.ti,
        });
        try df.proposeWalkSubmitSlot(d0, anchor, nd, slot);
        return nd;
    }
    ops.mixedDirty(d1);
    try d1.copy(r.acts[1].mixed, df.drafts(), nd * dflash2.hidden * 2);
    try ops.linearBf16(d1, r.weights[1].head, r.acts[1].mixed, r.acts[1].shard_logits, nd);
    try ops.linearBf16(d0, r.weights[0].head, df.drafts(), r.acts[0].shard_logits, nd);
    try df.proposeSelector(d0, nd);
    try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
    for (0..nd) |row| for (0..r.tp) |src_rk| {
        const cp = dflash2.shardCopy(row, src_rk, vocab, vp);
        try d0.copy(off(df.logits, cp.dst), off(r.acts[src_rk].shard_logits, cp.src), cp.len);
    };
    try df.proposeFinishSubmitSlot(d0, anchor, nd, slot);
    return nd;
}

/// Every job's DFlash-2 drafts with one host wait: each stream's propose is queued in order (the drafter's scratch
/// passes from stream to stream on the in-order lists), its drafts copied to its pinned slot, then one wait and the
/// read-back. `counts[i]`: job i's drafts in outs[i] / probs[i].
pub fn draftMany(r: *Runner, jobs: []const DraftJob, outs: []const []u32, probs: []const []f64, counts: []usize) !void {
    const df = r.df orelse return error.NoDraftHead;
    if (jobs.len > max_slots) return error.WindowTooWide;
    if (r.tp == 1 and r.df2_packed_on and jobs.len > 1 and r.weights[0].head.w != null) {
        if (r.df2_packed_scratch) |*sc| if (r.devs[0].kf_df2_packed) |pk| {
            var capped: [max_slots]DraftJob = undefined;
            for (jobs, 0..) |j, i| {
                capped[i] = j;
                capped[i].want = @min(j.want, @min(outs[i].len, probs[i].len));
            }
            _ = try fwd.df2_packed.proposePackedMany(df, &r.devs[0], sc, pk, r.weights[0].embed, r.weights[0].head, capped[0..jobs.len], counts, dflash2.attend_chunk);
            try r.devs[0].sync();
            for (jobs, 0..) |_, i| df.readSlot(i, counts[i], outs[i], probs[i]);
            return;
        };
    }
    for (jobs, 0..) |j, i| {
        try ops.checkIds(&.{j.anchor});
        j.seq.df.widen.observe(j.anchor);
        const want = @min(j.want, @min(outs[i].len, probs[i].len));
        counts[i] = if (r.tp == 1)
            try df.proposeSubmitSlot(&r.devs[0], &j.seq.df, r.weights[0].embed, r.weights[0].head, j.anchor, j.committed, want, i)
        else
            try proposeTpSubmitSlot(r, df, &j.seq.df, j.anchor, j.committed, want, i);
    }
    if (r.tp > 1) {
        try r.syncAll();
        try r.comm.checkSpinErr();
    } else try r.devs[0].sync();
    for (jobs, 0..) |_, i| df.readSlot(i, counts[i], outs[i], probs[i]);
}
