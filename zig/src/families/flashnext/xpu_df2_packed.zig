//! WP-K15 DCBD Stage 3: Packed multi-stream DFlash2 proposal (XPU_DF2_PACKED=1, TP=1).
//!
//! draftMany used to propose each stream on its own (C x C Q4 reads plus C lm_head reads per round). Here the
//! S <= 8 streams' blocks pack into M_total <= max_packed_rows rows: one pass covers all of them, with
//! per-session conv/RoPE/KV-ring isolation from a Meta table. N_draft <= max_packed_drafts draft rows feed one
//! selector + top-16 + multi-session walk, and each stream's drafts land at its out slot's pinned arrays.
//!
//! Pure helpers (Df2PackedMeta, buildPackedMeta, splitPackedBatches, cpuConvPackedRef, cpuWalkPackedRef) need no
//! device: xpu_df2_packed_test.zig runs them with `zig test`. The GPU path takes its kernel handles through the
//! PackedKernels struct (the lead wires d.kf_df2_packed in xpu_store.zig, not here).
const std = @import("std");
const dflash2 = @import("xpu_dflash2.zig");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const shortlist = @import("xpu_df2_shortlist.zig");
const multislot = @import("xpu_multislot.zig");

const Dev = ld.Dev;
const Q4 = ld.Q4;
const Drafter = dflash2.Drafter;

/// Packed headroom: slots, rows and draft rows of one sub-batch (spec: S <= 8, M_total <= 64, N_draft <= 60).
pub const max_packed_slots: usize = 8;
pub const max_packed_rows: usize = 64;
pub const max_packed_drafts: usize = 60;

/// The device table of one packed sub-batch (fn_df2_packed.cl PK_OFF_* in i32 word offsets). header:
/// [0] = num_slots, [1] = total_rows, [2] = total_drafts, [3] = max_chunks, [4] = fast_span, rest 0.
pub const Df2PackedMeta = extern struct {
    header: [8]i32 = @splat(0),
    row_tok: [max_packed_rows]i32 = @splat(0),
    row_slot: [max_packed_rows]i32 = @splat(0),
    row_local: [max_packed_rows]i32 = @splat(0),
    row_pos: [max_packed_rows]i32 = @splat(0),
    draft_src_row: [max_packed_drafts]i32 = @splat(0),
    _pad0: [4]i32 = @splat(0),
    slot_row_start: [max_packed_slots]i32 = @splat(0),
    slot_rows: [max_packed_slots]i32 = @splat(0),
    slot_nd: [max_packed_slots]i32 = @splat(0),
    slot_draft_start: [max_packed_slots]i32 = @splat(0),
    slot_committed: [max_packed_slots]i32 = @splat(0),
    slot_first: [max_packed_slots]i32 = @splat(0),
    slot_anchor: [max_packed_slots]i32 = @splat(0),
    slot_out_slot: [max_packed_slots]i32 = @splat(0),
    slot_ring: [max_packed_slots]u64 = @splat(0),
};

comptime {
    // The u64 table stays 8-aligned, and the struct stays exactly 1632 bytes.
    if (@offsetOf(Df2PackedMeta, "slot_ring") % 8 != 0) @compileError("slot_ring misaligned");
    if (@sizeOf(Df2PackedMeta) != 1632) @compileError("Df2PackedMeta grew: update the .cl PK_OFF_* offsets");
}

/// fn_df2_packed.cl PK_OFF_* values, each @offsetOf(Df2PackedMeta, field) / 4. The test re-reads the .cl.
pub const pk_off = struct {
    pub const header: i32 = 0;
    pub const row_tok: i32 = 8;
    pub const row_slot: i32 = 72;
    pub const row_local: i32 = 136;
    pub const row_pos: i32 = 200;
    pub const draft_src_row: i32 = 264;
    pub const slot_row_start: i32 = 328;
    pub const slot_rows: i32 = 336;
    pub const slot_nd: i32 = 344;
    pub const slot_draft_start: i32 = 352;
    pub const slot_committed: i32 = 360;
    pub const slot_first: i32 = 368;
    pub const slot_anchor: i32 = 376;
    pub const slot_out_slot: i32 = 384;
    pub const slot_ring: i32 = 392;
};

/// One packed stream's input to a sub-batch: the block's rows, its draft count, and its ring's device address.
pub const PackedStream = struct {
    anchor: u32,
    mask_id: u32,
    committed: usize,
    first: usize,
    rows: usize, // block rows: nd + 1 (causal) or the model block
    nd: usize, // drafts after the anchor
    out_slot: usize,
    ring_addr: u64,
};

/// Fills `m` for `streams` (in order): per-row and per-slot tables, draft source rows, and header totals.
pub fn buildPackedMeta(m: *Df2PackedMeta, streams: []const PackedStream) error{ TooManySlots, TooManyRows, TooManyDrafts }!void {
    if (streams.len == 0 or streams.len > max_packed_slots) return error.TooManySlots;
    var total_rows: usize = 0;
    var total_drafts: usize = 0;
    for (streams) |st| {
        if (st.rows == 0 or st.rows > dflash2.max_block) return error.TooManyRows;
        if (st.nd > st.rows) return error.TooManyDrafts;
        total_rows += st.rows;
        total_drafts += st.nd;
    }
    if (total_rows > max_packed_rows) return error.TooManyRows;
    if (total_drafts > max_packed_drafts) return error.TooManyDrafts;
    m.* = .{};
    var row_idx: usize = 0;
    var draft_idx: usize = 0;
    for (streams, 0..) |st, s| {
        m.slot_row_start[s] = @intCast(row_idx);
        m.slot_rows[s] = @intCast(st.rows);
        m.slot_nd[s] = @intCast(st.nd);
        m.slot_draft_start[s] = @intCast(draft_idx);
        m.slot_committed[s] = @intCast(st.committed);
        m.slot_first[s] = @intCast(st.first);
        m.slot_anchor[s] = @intCast(st.anchor);
        m.slot_out_slot[s] = @intCast(st.out_slot);
        m.slot_ring[s] = st.ring_addr;
        for (0..st.rows) |j| {
            m.row_tok[row_idx] = @intCast(if (j == 0) st.anchor else st.mask_id);
            m.row_slot[row_idx] = @intCast(s);
            m.row_local[row_idx] = @intCast(j);
            m.row_pos[row_idx] = @intCast(st.committed + j);
            row_idx += 1;
        }
        for (0..st.nd) |j| {
            m.draft_src_row[draft_idx] = @intCast(row_idx - st.rows + 1 + j);
            draft_idx += 1;
        }
    }
    m.header = .{ @intCast(streams.len), @intCast(total_rows), @intCast(total_drafts), 0, 0, 0, 0, 0 };
}

/// One sub-batch of packed streams: its slots in [lo, hi) and the batch totals.
pub const SubBatch = struct {
    lo: usize,
    hi: usize,
    total_rows: usize,
    total_drafts: usize,
};

/// Splits jobs into sub-batches whose summed rows fit max_packed_rows and summed drafts fit max_packed_drafts
/// (greedy, in order; one stream always fits: max_block (16) <= max_packed_rows (64)).
pub fn splitPackedBatches(alloc: std.mem.Allocator, rows: []const usize, nd: []const usize) ![]SubBatch {
    std.debug.assert(rows.len == nd.len and rows.len > 0);
    var out = try std.ArrayList(SubBatch).initCapacity(alloc, rows.len);
    var start: usize = 0;
    var sum_rows: usize = 0;
    var sum_drafts: usize = 0;
    for (rows, nd, 0..) |r, n, i| {
        if (sum_rows + r > max_packed_rows or sum_drafts + n > max_packed_drafts) {
            try out.append(std.heap.page_allocator, .{ .lo = start, .hi = i, .total_rows = sum_rows, .total_drafts = sum_drafts });
            start = i;
            sum_rows = 0;
            sum_drafts = 0;
        }
        sum_rows += r;
        sum_drafts += n;
    }
    if (start < rows.len) try out.append(std.heap.page_allocator, .{ .lo = start, .hi = rows.len, .total_rows = sum_rows, .total_drafts = sum_drafts });
    return out.toOwnedSlice(alloc);
}

/// The packed kernel handles of `d.kf_df2_packed`: the eight kernels fn_df2_packed.cl builds.
pub const PackedKernels = struct {
    embed_norm_bf16: *anyopaque,
    embed_norm_q4: *anyopaque,
    conv0: *anyopaque,
    conv_res_norm: *anyopaque,
    block_qkv: *anyopaque,
    attend_fast: *anyopaque,
    gather_drafts: *anyopaque,
    walk: *anyopaque,
};

// ---------------------------------------------------------------------------------------------------------------
// CPU references: conv and walk computed exactly as the packed kernels read them.

/// Session-isolated 2-tap packed conv, tap 1 gated by local_r >= 1 (no bleed across session boundaries).
pub fn cpuConvPackedRef(x: []const u16, dyn: []const u16, base: []const u16, y: []u16, row_local: []const i32, rows: usize, which: usize) void {
    const df = dflash2;
    const DF_D: usize = dflash2.hidden;
    const DF_DYN: usize = 512;
    const groups: usize = 128;
    const conv_g: usize = 16;
    for (0..rows) |r| {
        for (0..DF_D) |c| {
            const g = c / conv_g;
            var o: f32 = 0;
            const v = df.bfVal(x[r * DF_D + c]);
            const k = df.bfVal(base[(which * 2 + 0) * DF_D + c]);
            o = df.rbf(o + df.rbf(k * v));
            const dy = df.bfVal(dyn[r * DF_DYN + which * (2 * groups) + g]);
            o = df.rbf(@mulAdd(f32, dy, v, o));
            if (row_local[r] >= 1) {
                const v1 = df.bfVal(x[(r - 1) * DF_D + c]);
                const k1 = df.bfVal(base[(which * 2 + 1) * DF_D + c]);
                o = df.rbf(o + df.rbf(k1 * v1));
                const dy1 = df.bfVal(dyn[r * DF_DYN + which * (2 * groups) + groups + g]);
                o = df.rbf(@mulAdd(f32, dy1, v1, o));
            }
            y[r * DF_D + c] = df.toBf(o);
        }
    }
}

/// One session's greedy walk, exactly the fn_df2_walk math (unary_k + (pred CB . hid) * succ CB), top score is
/// the draft and out.prob the softmax over the 16 live candidates. Writes out.id[e] / out.prob[e].
pub fn cpuWalkPackedRef(
    tv: []const f32,
    ti: []const i32,
    hid: []const u16,
    pcb: []const u16,
    scb: []const u16,
    d_start: usize,
    nd: usize,
    anchor: u32,
    vocab: usize,
    out: struct { id: []i32, prob: []f32 },
) void {
    const df = dflash2;
    const rank: usize = 256; // candidate selector rank
    const topk: usize = dflash2.top_k;
    var prev: i32 = @intCast(anchor);
    for (0..nd) |e| {
        var sc: [topk]f32 = undefined;
        for (0..topk) |k| {
            const cand = ti[(d_start + e) * topk + k];
            const un = tv[(d_start + e) * topk + k];
            const valid = cand >= 0 and cand < @as(i32, @intCast(vocab));
            if (!valid) {
                sc[k] = -std.math.inf(f32);
                continue;
            }
            var acc: f32 = 0;
            for (0..rank) |j| {
                const p = df.bfVal(pcb[(prev & 0x7fffffff) * rank + j]);
                const h = df.bfVal(hid[(d_start + e) * rank + j]);
                const s = df.bfVal(scb[(cand & 0x7fffffff) * rank + j]);
                acc = @mulAdd(f32, df.rbf(p * h), s, acc);
            }
            sc[k] = df.rbf(un + df.rbf(acc));
        }
        var best: f32 = -std.math.inf(f32);
        var bk: usize = 0;
        for (0..topk) |k| {
            if (sc[k] > best) {
                best = sc[k];
                bk = k;
            }
        }
        var den: f32 = 0;
        for (0..topk) |k| {
            if (sc[k] != -std.math.inf(f32)) den += std.math.exp(sc[k] - best);
        }
        const tok = ti[(d_start + e) * topk + bk];
        out.id[e] = tok;
        out.prob[e] = 1.0 / den;
        prev = tok;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The GPU packed scratch (rank 0, TP=1): one trunk pass, one gather, one selector, one walk per sub-batch.
// Sized for one full sub-batch (64 rows, 60 drafts). `alloc` is called once at rank 0 by the lead.

pub const PackedScratch = struct {
    meta_dev: *anyopaque = undefined,
    meta_host: []Df2PackedMeta = undefined,
    x: *anyopaque = undefined, // [max_packed_rows, 2048] bf16 residual
    h: *anyopaque = undefined, // [max_packed_rows, 2048] bf16 layer-normed
    h2: *anyopaque = undefined, // [max_packed_rows, 2048] bf16 conv side
    ao: *anyopaque = undefined, // [max_packed_rows, 2048] bf16 attention out
    o: *anyopaque = undefined, // [max_packed_rows, 2048] bf16 output proj / mlp out
    dyn: *anyopaque = undefined, // [max_packed_rows, 512] bf16
    qkv: *anyopaque = undefined, // [max_packed_rows, 2560] bf16
    qb: *anyopaque = undefined, // [max_packed_rows, 2048] bf16
    kb: *anyopaque = undefined, // [max_packed_rows, 256] bf16
    vb: *anyopaque = undefined, // [max_packed_rows, 256] bf16
    gu: *anyopaque = undefined, // [max_packed_rows, 2 * inter] bf16
    act: *anyopaque = undefined, // [max_packed_rows, inter] bf16
    part: *anyopaque = undefined, // [max_packed_rows, 16, max_chunks, 136] f32
    draft_h: *anyopaque = undefined, // [max_packed_drafts, 2048] bf16
    logits: *anyopaque = undefined, // [max_packed_drafts, vocab] bf16
    logits_tail: *anyopaque = undefined, // [max_packed_drafts, shortlist total rows] bf16
    pv: *anyopaque = undefined, // [max_packed_drafts, 32, 16] f32
    pi: *anyopaque = undefined, // [max_packed_drafts, 32, 16] i32
    tv: *anyopaque = undefined, // [max_packed_drafts, 16] f32
    ti: *anyopaque = undefined, // [max_packed_drafts, 16] i32
    merge_v: *anyopaque = undefined, // [2, max_packed_drafts, 16] f32
    merge_i: *anyopaque = undefined, // [2, max_packed_drafts, 16] i32
    hid: *anyopaque = undefined, // [max_packed_drafts, 256] bf16

    pub fn alloc(df: *Drafter, d: *Dev) !*PackedScratch {
        const ptr: *PackedScratch = @ptrCast(@alignCast(try d.allocZero(@sizeOf(PackedScratch))));
        const rows = max_packed_rows;
        ptr.meta_dev = try d.allocZero(@sizeOf(Df2PackedMeta));
        ptr.x = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.h = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.h2 = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.ao = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.o = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.dyn = try d.allocZero(rows * 512 * 2);
        ptr.qkv = try d.allocZero(rows * dflash2.qkv_width * 2);
        ptr.qb = try d.allocZero(rows * dflash2.hidden * 2);
        ptr.kb = try d.allocZero(rows * dflash2.kv_width * 2);
        ptr.vb = try d.allocZero(rows * dflash2.kv_width * 2);
        ptr.gu = try d.allocZero(rows * 2 * df.cfg.inter * 2);
        ptr.act = try d.allocZero(rows * df.cfg.inter * 2);
        ptr.part = try d.allocZero(rows * dflash2.q_heads * df.maxChunks() * dflash2.part_floats * 4);
        ptr.draft_h = try d.allocZero(max_packed_drafts * dflash2.hidden * 2);
        ptr.logits = try d.allocZero(max_packed_drafts * df.vocab * 2);
        ptr.logits_tail = if (df.shortlist_enabled) try d.allocZero(max_packed_drafts * shortlist.total_rows * 2) else try d.allocZero(2);
        ptr.pv = try d.allocZero(max_packed_drafts * dflash2.topk_groups * dflash2.top_k * 4);
        ptr.pi = try d.allocZero(max_packed_drafts * dflash2.topk_groups * dflash2.top_k * 4);
        ptr.tv = try d.allocZero(max_packed_drafts * dflash2.top_k * 4);
        ptr.ti = try d.allocZero(max_packed_drafts * dflash2.top_k * 4);
        ptr.merge_v = try d.allocZero(2 * max_packed_drafts * dflash2.top_k * 4);
        ptr.merge_i = try d.allocZero(2 * max_packed_drafts * dflash2.top_k * 4);
        ptr.hid = try d.allocZero(max_packed_drafts * 256 * 2);
        return ptr;
    }

    /// XPU_DF2_PACKED=1: packs `streams` into sub-batches (each M_total <= max_packed_rows, N_draft <=
    /// max_packed_drafts), fills one Meta per batch, then queues the embed + trunk + gather + top-16 +
    /// selector + walk per batch on the in-order lists, no host wait. Returns the batches queued. Caller resets
    /// and reads out_slots; use `finalize` after the sync to host-read the drafts.
    pub fn submit(df: *Drafter, d: *Dev, sc: *PackedScratch, pk: PackedKernels, ew: ld.EmbedW, head: Q4, streams: []const PackedStream, fast_span: usize) ![]const SubBatch {
        std.debug.assert(streams.len > 0 and streams.len <= max_packed_slots);
        const c = df.cfg;
        std.debug.assert(head.n == df.vocab);
        var rows = try std.ArrayList(usize).initCapacity(std.heap.page_allocator, streams.len);
        var nds = try std.ArrayList(usize).initCapacity(std.heap.page_allocator, streams.len);
        for (streams) |st| {
            try rows.append(st.rows);
            try nds.append(st.nd);
        }
        const batches = try splitPackedBatches(std.heap.page_allocator, rows.items, nds.items);
        std.heap.page_allocator.free(rows.items);
        std.heap.page_allocator.free(nds.items);
        const k = d.kf_df2.?;
        for (batches) |b| {
            const total_rows = b.total_rows;
            const total_drafts = b.total_drafts;
            if (total_drafts == 0) continue;
            var m: Df2PackedMeta = .{};
            try buildPackedMeta(&m, streams[b.lo..b.hi]);
            m.header[3] = @intCast(df.maxChunks());
            m.header[4] = @intCast(fast_span);
            try d.copy(sc.meta_dev, @ptrCast(&m), @sizeOf(Df2PackedMeta));
            const rows_u: u32 = @intCast(total_rows);
            const max_chunks: u32 = @intCast(df.maxChunks());
            if (ew.dense) {
                try d.launch(pk.embed_norm_bf16, .{ .x = rows_u }, .{ ew.w, df.layers[0].in_ln, sc.meta_dev, sc.x, sc.h, @as(f32, @floatCast(c.eps)) });
            } else {
                try d.launch(pk.embed_norm_q4, .{ .x = rows_u }, .{ ew.w, ew.s.?, ew.b.?, df.layers[0].in_ln, sc.meta_dev, sc.x, sc.h, @as(f32, @floatCast(c.eps)) });
            }
            for (0..c.layers) |l| {
                const lw = &df.layers[l];
                const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln else df.norm;
                try ops.linearBf16(d, lw.a_dyn, sc.h, sc.dyn, total_rows);
                try d.launch(pk.conv0, .{ .x = rows_u }, .{ sc.h, sc.dyn, lw.a_base, sc.meta_dev, sc.h2 });
                try ops.linearBf16(d, lw.qkv, sc.h2, sc.qkv, total_rows);
                try d.launch(pk.block_qkv, .{ .x = rows_u, .y = @intCast(dflash2.q_heads + c.kv_heads) }, .{ sc.qkv, lw.q_norm, lw.k_norm, df.inv_freq, sc.meta_dev, sc.qb, sc.kb, sc.vb, @as(f32, @floatCast(c.eps)) });
                try d.launch(pk.attend_fast, .{ .x = @intCast(c.kv_heads), .y = rows_u, .z = max_chunks }, .{ sc.qb, sc.kb, sc.vb, sc.meta_dev, sc.ao, sc.part, @as(i32, @intCast(l)), @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intFromBool(c.causal)), @as(i32, @intCast(fast_span)) });
                if (max_chunks > 1) try d.launch(k.attend_merge, .{ .x = dflash2.q_heads, .y = rows_u }, .{ sc.part, sc.ao, @as(i32, @intCast(max_chunks)) });
                try ops.linearBf16(d, lw.o, sc.ao, sc.o, total_rows);
                try d.launch(pk.conv_res_norm, .{ .x = rows_u }, .{ sc.o, sc.dyn, lw.a_base, sc.meta_dev, sc.x, lw.post_ln, sc.h, @as(f32, @floatCast(c.eps)) });
                try ops.linearBf16(d, lw.m_dyn, sc.h, sc.dyn, total_rows);
                try d.launch(pk.conv0, .{ .x = rows_u }, .{ sc.h, sc.dyn, lw.m_base, sc.meta_dev, sc.h2 });
                try ops.linearBf16(d, lw.gate_up, sc.h2, sc.gu, total_rows);
                try d.launch(k.silu_mul, .{ .x = rows_u, .y = @intCast(c.inter / 256) }, .{ sc.gu, sc.act, @as(i32, @intCast(c.inter)) });
                try ops.linearBf16(d, lw.down, sc.act, sc.o, total_rows);
                try d.launch(pk.conv_res_norm, .{ .x = rows_u }, .{ sc.o, sc.dyn, lw.m_base, sc.meta_dev, sc.x, next_norm, sc.h, @as(f32, @floatCast(c.eps)) });
            }
            try d.launch(pk.gather_drafts, .{ .x = @intCast(total_drafts) }, .{ sc.h, sc.meta_dev, sc.draft_h });
            // Selector top-16 over the draft rows, then hp projects them for the walk.
            try d.launch(k.topk_1, .{ .x = dflash2.topk_groups, .y = @intCast(total_drafts) }, .{ sc.logits, @as(i32, @intCast(df.vocab)), @as(f32, @floatCast(c.out_mult)), @as(f32, @floatCast(c.softcap)), sc.pv, sc.pi });
            try d.launch(k.topk_2, .{ .x = @intCast(total_drafts) }, .{ sc.pv, sc.pi, sc.tv, sc.ti });
            try ops.linearBf16(d, df.hp, sc.draft_h, sc.hid, total_drafts);
            if (total_rows > 16 or total_drafts > 16) ops.mixedDirty(d);
            // One walk per job, then its pinned outputs copied in (no host wait: the caller reads after one sync).
            for (streams[b.lo..b.hi]) |st| {
                const slot_idx: u32 = @intCast(st.out_slot);
                const nd_u: u32 = @intCast(st.nd);
                try d.launch(pk.walk, .{ .x = 1 }, .{ sc.tv, sc.ti, sc.hid, df.pcb, df.scb, sc.meta_dev, @as(i32, @intCast(df.vocab)), df.out_id, df.out_p });
                try d.copy(df.host_id_ms[slot_idx * dflash2.max_block ..].ptr, df.out_id, nd_u * 4);
                try d.copy(df.host_p_ms[slot_idx * dflash2.max_block ..].ptr, df.out_p, nd_u * 4);
            }
        }
        return batches;
    }
};

/// XPU_DF2_PACKED=1: draftMany's batched propose. jobs[i] packs into a sub-batch whose ring must end at
/// `committed` (a stale ring skips: count[i] = 0); each stream queues nd drafts after the anchor into pinned
/// out slot i. Rows split over max_packed_rows and drafts over max_packed_drafts. Returns the batches queued.
/// Caller calls d.sync() then df.readSlot(i, counts[i], ...) like draftMany does.
pub fn proposePackedMany(df: *Drafter, d: *Dev, sc: *PackedScratch, pk: PackedKernels, ew: ld.EmbedW, head: Q4, jobs: []const multislot.DraftJob, counts: []usize, fast_span: usize) ![]const SubBatch {
    const c = df.cfg;
    if (jobs.len != counts.len or jobs.len == 0 or jobs.len > max_packed_slots) return error.WindowTooWide;
    if (head.n != df.vocab) {
        for (counts) |*ct| ct.* = 0;
        return error.DrafterVocabMismatch;
    }
    const rows_l = try std.ArrayList(usize).initCapacity(std.heap.page_allocator, jobs.len);
    const nd_l = try std.ArrayList(usize).initCapacity(std.heap.page_allocator, jobs.len);
    var rows = rows_l;
    var nds = nd_l;
    var kept = std.ArrayList(PackedStream).init(std.heap.page_allocator);
    for (jobs, 0..) |j, i| {
        counts[i] = 0;
        const nd = @min(j.want, dflash2.max_block - 1);
        if (nd == 0) continue;
        ops.checkIds(&.{j.anchor}) catch return error.InvalidTokenId;
        const ss = &j.seq.df;
        ss.widen.observe(j.anchor);
        if (ss.cur.end != j.committed) continue; // stale ring: skip like proposeHidden
        counts[i] = nd;
        rows.append(if (c.causal) nd + 1 else dflash2.max_block) catch return error.OutOfMemory;
        nds.append(nd) catch return error.OutOfMemory;
        try kept.append(.{
            .anchor = j.anchor,
            .mask_id = c.mask_id,
            .committed = j.committed,
            .first = ss.cur.first(j.committed, c.window),
            .rows = if (c.causal) nd + 1 else dflash2.max_block,
            .nd = nd,
            .out_slot = i,
            .ring_addr = multinoff(ss.ring),
        });
    }
    std.heap.page_allocator.free(rows.items);
    std.heap.page_allocator.free(nds.items);
    const batches = try PackedScratch.submit(df, d, sc, pk, ew, head, kept.items, fast_span);
    // drop the zero-count streams from the kept list matches submit's view
    kept.deinit();
    return batches;
}

fn multinoff(p: ?*anyopaque) u64 {
    return if (p) |q| @intFromPtr(q) else 0;
}
