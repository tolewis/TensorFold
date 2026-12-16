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
    narrow: bool = false,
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

pub fn splitPackedBatchesBuf(rows: []const usize, nd: []const usize, out_buf: []SubBatch) usize {
    std.debug.assert(rows.len == nd.len and rows.len > 0 and out_buf.len >= rows.len);
    var count: usize = 0;
    var start: usize = 0;
    var sum_rows: usize = 0;
    var sum_drafts: usize = 0;
    for (rows, nd, 0..) |r, n, i| {
        if ((sum_rows > 0 or sum_drafts > 0) and (sum_rows + r > max_packed_rows or sum_drafts + n > max_packed_drafts)) {
            out_buf[count] = .{ .lo = start, .hi = i, .total_rows = sum_rows, .total_drafts = sum_drafts };
            count += 1;
            start = i;
            sum_rows = 0;
            sum_drafts = 0;
        }
        sum_rows += r;
        sum_drafts += n;
    }
    if (start < rows.len) {
        out_buf[count] = .{ .lo = start, .hi = rows.len, .total_rows = sum_rows, .total_drafts = sum_drafts };
        count += 1;
    }
    return count;
}

/// Splits jobs into sub-batches whose summed rows fit max_packed_rows and summed drafts fit max_packed_drafts
/// (greedy, in order; one stream always fits: max_block (16) <= max_packed_rows (64)).
pub fn splitPackedBatches(alloc: std.mem.Allocator, rows: []const usize, nd: []const usize) ![]SubBatch {
    std.debug.assert(rows.len == nd.len and rows.len > 0);
    var out: std.ArrayList(SubBatch) = .empty;
    errdefer out.deinit(alloc);
    var start: usize = 0;
    var sum_rows: usize = 0;
    var sum_drafts: usize = 0;
    for (rows, nd, 0..) |r, n, i| {
        if ((sum_rows > 0 or sum_drafts > 0) and (sum_rows + r > max_packed_rows or sum_drafts + n > max_packed_drafts)) {
            try out.append(alloc, .{ .lo = start, .hi = i, .total_rows = sum_rows, .total_drafts = sum_drafts });
            start = i;
            sum_rows = 0;
            sum_drafts = 0;
        }
        sum_rows += r;
        sum_drafts += n;
    }
    if (start < rows.len) try out.append(alloc, .{ .lo = start, .hi = rows.len, .total_rows = sum_rows, .total_drafts = sum_drafts });
    return out.toOwnedSlice(alloc);
}

/// The packed kernel handles of `d.kf_df2_packed`: the eight kernels fn_df2_packed.cl builds.
pub const PackedKernels = struct {
    embed_norm_bf16: ?*anyopaque,
    embed_norm_q4: ?*anyopaque,
    conv0: ?*anyopaque,
    conv_res_norm: ?*anyopaque,
    block_qkv: ?*anyopaque,
    attend_fast: ?*anyopaque,
    gather_drafts: ?*anyopaque,
    walk: ?*anyopaque,
};

// ---------------------------------------------------------------------------------------------------------------
// CPU references: conv and walk computed exactly as the packed kernels read them.

/// Session-isolated 2-tap packed conv, tap 1 gated by r >= 1 and local_r >= 1 (no bleed across session boundaries).
pub fn cpuConvPackedRef(x: []const u16, dyn: []const u16, base: []const u16, y: []u16, row_local: []const i32, rows: usize, which: usize) void {
    const df = dflash2;
    const DF_D: usize = dflash2.hidden;
    const DF_DYN: usize = 512;
    const groups: usize = 128;
    const conv_g: usize = 16;
    for (0..rows) |r| {
        for (0..DF_D) |c| {
            const g = c / conv_g;
            const v = df.bfVal(x[r * DF_D + c]);
            const k = df.bfVal(base[(which * 2 + 0) * DF_D + c]);
            var o: f32 = df.rbf(k * v);
            const dy = df.bfVal(dyn[r * DF_DYN + which * (2 * groups) + g]);
            o = df.rbf(@mulAdd(f32, dy, v, o));
            if (r >= 1 and row_local[r] >= 1) {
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

/// CPU mirror of `fn_df2_conv_res_norm_packed`: subgroup-coalesced conv(side=1) + residual add + RMSNorm.
/// Subgroup sg owns channels sg*128 .. sg*128+127 (lane l holds sg*128 + j*16 + l, j=0..7).
pub fn cpuConvResNormPackedRef(
    ao: []const u16,
    dyn: []const u16,
    base: []const u16,
    row_local: []const i32,
    x: []u16,
    nw: []const u16,
    h: []u16,
    rows: usize,
    eps: f32,
) void {
    const df = dflash2;
    const DF_D: usize = dflash2.hidden;
    const DF_DYN: usize = 512;
    const groups: usize = 128;
    for (0..rows) |r| {
        var xv_row: [DF_D]f32 = undefined;
        var red: [16]f32 = @splat(0);
        for (0..16) |sg| {
            const b = sg * 128;
            const g0 = sg * 8;
            var sg_sum: f32 = 0;
            for (0..16) |lane| {
                var sq: [8]f32 = undefined;
                for (0..8) |j| {
                    const c = b + j * 16 + lane;
                    const v0 = df.bfVal(ao[r * DF_D + c]);
                    const k0 = df.bfVal(base[2 * DF_D + c]);
                    const dy0 = df.bfVal(dyn[r * DF_DYN + 2 * groups + g0 + j]);
                    var o = df.rbf(k0 * v0);
                    o = df.rbf(@mulAdd(f32, dy0, v0, o));
                    if (r >= 1 and row_local[r] >= 1) {
                        const v1 = df.bfVal(ao[(r - 1) * DF_D + c]);
                        const k1 = df.bfVal(base[3 * DF_D + c]);
                        const dy1 = df.bfVal(dyn[r * DF_DYN + 3 * groups + g0 + j]);
                        o = df.rbf(o + df.rbf(k1 * v1));
                        o = df.rbf(@mulAdd(f32, dy1, v1, o));
                    }
                    const xv = df.rbf(df.bfVal(x[r * DF_D + c]) + o);
                    x[r * DF_D + c] = df.toBf(xv);
                    xv_row[c] = xv;
                    sq[j] = xv * xv;
                }
                const ss = ((sq[0] + sq[1]) + (sq[2] + sq[3])) + ((sq[4] + sq[5]) + (sq[6] + sq[7]));
                sg_sum += ss;
            }
            red[sg] = sg_sum;
        }
        var tot: f32 = 0;
        for (red) |s| tot += s;
        const inv = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(DF_D)) + eps);
        for (0..DF_D) |c| {
            h[r * DF_D + c] = df.toBf(df.bfVal(nw[c]) * df.rbf(xv_row[c] * inv));
        }
    }
}

/// One session's greedy walk, matching `fn_df2_walk_packed` (unary_k + (pred CB . hid) * succ CB), top score is
/// the draft (ties broken by lowest token id) and out.prob the softmax over live candidates. Writes out.id / out.prob.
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
    const vocab_i: i32 = @intCast(vocab);
    var prev: i32 = @intCast(anchor);
    for (0..nd) |e| {
        if (prev < 0 or prev >= vocab_i) {
            out.id[e] = prev;
            out.prob[e] = 0.0;
            continue;
        }
        const prev_u: usize = @intCast(prev);
        var ph: [rank]f32 = undefined;
        for (0..rank) |r| {
            ph[r] = df.rbf(df.bfVal(pcb[prev_u * rank + r]) * df.bfVal(hid[(d_start + e) * rank + r]));
        }
        var sc: [topk]f32 = undefined;
        var cand_s: [topk]i32 = undefined;
        for (0..topk) |k| {
            const cand = ti[(d_start + e) * topk + k];
            const un = tv[(d_start + e) * topk + k];
            cand_s[k] = cand;
            const valid = cand >= 0 and cand < vocab_i and std.math.isFinite(un);
            if (!valid) {
                sc[k] = -std.math.inf(f32);
                continue;
            }
            const cand_u: usize = @intCast(cand);
            var lane_acc: [16]f32 = @splat(0);
            for (0..16) |lane| {
                var acc: f32 = 0;
                for (0..16) |j| {
                    const r = lane + 16 * j;
                    acc = @mulAdd(f32, ph[r], df.bfVal(scb[cand_u * rank + r]), acc);
                }
                lane_acc[lane] = acc;
            }
            var dot: f32 = 0;
            for (lane_acc) |a| dot += a;
            const tot = df.rbf(un + df.rbf(dot));
            sc[k] = if (std.math.isFinite(tot)) tot else -std.math.inf(f32);
        }
        var best: f32 = -std.math.inf(f32);
        var best_id: i32 = -1;
        var bk: ?usize = null;
        for (0..topk) |k| {
            const v = sc[k];
            const id = cand_s[k];
            if (id >= 0 and id < vocab_i and std.math.isFinite(v)) {
                if (bk == null or v > best or (v == best and id < best_id)) {
                    best = v;
                    best_id = id;
                    bk = k;
                }
            }
        }
        var tok = prev;
        var prob: f32 = 0.0;
        if (bk != null) {
            var den: f32 = 0;
            for (0..topk) |k| {
                if (cand_s[k] >= 0 and cand_s[k] < vocab_i and std.math.isFinite(sc[k])) {
                    den += std.math.exp(sc[k] - best);
                }
            }
            tok = best_id;
            prob = if (den > 0.0) 1.0 / den else 0.0;
        }
        out.id[e] = tok;
        out.prob[e] = prob;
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
    out_id: *anyopaque = undefined, // [max_packed_slots, 16] i32
    out_p: *anyopaque = undefined, // [max_packed_slots, 16] f32

    pub fn alloc(df: *const Drafter, d: *Dev) !PackedScratch {
        var sc: PackedScratch = .{};
        const rows = max_packed_rows;
        const meta_bytes = max_packed_slots * @sizeOf(Df2PackedMeta);
        const meta_ptr = try d.g.hostAlloc(meta_bytes);
        try d.g.makeResident(meta_ptr, meta_bytes);
        sc.meta_host = @as([*]Df2PackedMeta, @ptrCast(@alignCast(meta_ptr)))[0..max_packed_slots];
        @memset(sc.meta_host, .{});
        sc.meta_dev = try d.allocZero(@sizeOf(Df2PackedMeta));
        sc.x = try d.allocZero(rows * dflash2.hidden * 2);
        sc.h = try d.allocZero(rows * dflash2.hidden * 2);
        sc.h2 = try d.allocZero(rows * dflash2.hidden * 2);
        sc.ao = try d.allocZero(rows * dflash2.hidden * 2);
        sc.o = try d.allocZero(rows * dflash2.hidden * 2);
        sc.dyn = try d.allocZero(rows * 512 * 2);
        sc.qkv = try d.allocZero(rows * dflash2.qkv_width * 2);
        sc.qb = try d.allocZero(rows * dflash2.hidden * 2);
        sc.kb = try d.allocZero(rows * dflash2.kv_width * 2);
        sc.vb = try d.allocZero(rows * dflash2.kv_width * 2);
        sc.gu = try d.allocZero(rows * 2 * df.cfg.inter * 2);
        sc.act = try d.allocZero(rows * df.cfg.inter * 2);
        sc.part = try d.allocZero(rows * dflash2.q_heads * df.maxChunks() * dflash2.part_floats * 4);
        sc.draft_h = try d.allocZero(max_packed_drafts * dflash2.hidden * 2);
        sc.logits = try d.allocZero(max_packed_drafts * df.vocab * 2);
        sc.logits_tail = try d.allocZero(max_packed_drafts * shortlist.tail_rows * 2);
        sc.pv = try d.allocZero(max_packed_drafts * dflash2.topk_groups * dflash2.top_k * 4);
        sc.pi = try d.allocZero(max_packed_drafts * dflash2.topk_groups * dflash2.top_k * 4);
        sc.tv = try d.allocZero(max_packed_drafts * dflash2.top_k * 4);
        sc.ti = try d.allocZero(max_packed_drafts * dflash2.top_k * 4);
        sc.merge_v = try d.allocZero(2 * max_packed_drafts * dflash2.top_k * 4);
        sc.merge_i = try d.allocZero(2 * max_packed_drafts * dflash2.top_k * 4);
        sc.hid = try d.allocZero(max_packed_drafts * 256 * 2);
        sc.out_id = try d.allocZero(max_packed_slots * dflash2.max_block * 4);
        sc.out_p = try d.allocZero(max_packed_slots * dflash2.max_block * 4);
        return sc;
    }

    /// XPU_DF2_PACKED=1: packs `streams` into sub-batches (each M_total <= max_packed_rows, N_draft <=
    /// max_packed_drafts), fills one pinned Meta per sub-batch, then queues embed + 5-layer trunk + gather +
    /// LM-head (or TP=1 shortlist) + top-16 + selector + multi-slot walk on the in-order list with zero host syncs.
    pub fn submit(df: *Drafter, d: *Dev, sc: *PackedScratch, pk: PackedKernels, ew: ld.EmbedW, head: Q4, streams: []const PackedStream, fast_span: usize) !usize {
        if (streams.len == 0) return 0;
        std.debug.assert(streams.len <= max_packed_slots);
        const c = df.cfg;
        std.debug.assert(head.n == df.vocab);
        var rows_buf: [max_packed_slots]usize = undefined;
        var nds_buf: [max_packed_slots]usize = undefined;
        for (streams, 0..) |st, idx| {
            rows_buf[idx] = st.rows;
            nds_buf[idx] = st.nd;
        }
        var batch_buf: [max_packed_slots]SubBatch = undefined;
        const n_batches = splitPackedBatchesBuf(rows_buf[0..streams.len], nds_buf[0..streams.len], batch_buf[0..streams.len]);
        const batches = batch_buf[0..n_batches];
        const k = d.kf_df2.?;
        const eps: f32 = @floatCast(c.eps);
        const mult: f32 = @floatCast(c.out_mult);
        const softcap: f32 = @floatCast(c.softcap);

        for (batches, 0..) |b, bi| {
            const total_rows = b.total_rows;
            const total_drafts = b.total_drafts;
            if (total_drafts == 0) continue;
            const m = &sc.meta_host[bi];
            try buildPackedMeta(m, streams[b.lo..b.hi]);
            var max_nk: usize = 1;
            for (streams[b.lo..b.hi]) |st| {
                max_nk = @max(max_nk, (st.committed - st.first) + st.rows);
            }
            const batch_span: usize = if (max_nk <= 256) 256 else @max(fast_span, dflash2.attend_chunk);
            const batch_chunks: u32 = @intCast(@max(@as(usize, 1), (max_nk + batch_span - 1) / batch_span));
            m.header[3] = @intCast(batch_chunks);
            m.header[4] = @intCast(batch_span);
            try d.copy(sc.meta_dev, @ptrCast(m), @sizeOf(Df2PackedMeta));
            const rows_u: u32 = @intCast(total_rows);
            const drafts_u: u32 = @intCast(total_drafts);
            if (ew.dense) {
                try d.launch(pk.embed_norm_bf16, .{ .x = rows_u }, .{ ew.w, df.layers[0].in_ln, sc.meta_dev, sc.x, sc.h, eps });
            } else {
                try d.launch(pk.embed_norm_q4, .{ .x = rows_u }, .{ ew.w, ew.s.?, ew.b.?, df.layers[0].in_ln, sc.meta_dev, sc.x, sc.h, eps });
            }
            for (0..c.layers) |l| {
                const lw = &df.layers[l];
                const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln else df.norm;
                try ops.linearBf16(d, lw.a_dyn, sc.h, sc.dyn, total_rows);
                try d.launch(pk.conv0, .{ .x = rows_u }, .{ sc.h, sc.dyn, lw.a_base, sc.meta_dev, sc.h2 });
                try ops.linearBf16(d, lw.qkv, sc.h2, sc.qkv, total_rows);
                try d.launch(pk.block_qkv, .{ .x = rows_u, .y = @intCast(dflash2.q_heads + c.kv_heads) }, .{ sc.qkv, lw.q_norm, lw.k_norm, df.inv_freq, sc.meta_dev, sc.qb, sc.kb, sc.vb, eps });
                try d.launch(pk.attend_fast, .{ .x = @intCast(c.kv_heads), .y = rows_u, .z = batch_chunks }, .{ sc.qb, sc.kb, sc.vb, sc.meta_dev, sc.ao, sc.part, @as(i32, @intCast(l)), @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intFromBool(c.causal)) });
                if (batch_chunks > 1) try d.launch(k.attend_merge, .{ .x = dflash2.q_heads, .y = rows_u }, .{ sc.part, sc.ao, @as(i32, @intCast(batch_chunks)) });
                try ops.linearBf16(d, lw.o, sc.ao, sc.o, total_rows);
                try d.launch(pk.conv_res_norm, .{ .x = rows_u }, .{ sc.o, sc.dyn, lw.a_base, sc.meta_dev, sc.x, lw.post_ln, sc.h, eps });
                try ops.linearBf16(d, lw.m_dyn, sc.h, sc.dyn, total_rows);
                try d.launch(pk.conv0, .{ .x = rows_u }, .{ sc.h, sc.dyn, lw.m_base, sc.meta_dev, sc.h2 });
                try ops.linearBf16(d, lw.gate_up, sc.h2, sc.gu, total_rows);
                try d.launch(k.silu_mul, .{ .x = rows_u, .y = @intCast(c.inter / 256) }, .{ sc.gu, sc.act, @as(i32, @intCast(c.inter)) });
                try ops.linearBf16(d, lw.down, sc.act, sc.o, total_rows);
                try d.launch(pk.conv_res_norm, .{ .x = rows_u }, .{ sc.o, sc.dyn, lw.m_base, sc.meta_dev, sc.x, next_norm, sc.h, eps });
            }
            try d.launch(pk.gather_drafts, .{ .x = drafts_u }, .{ sc.h, sc.meta_dev, sc.draft_h });

            var all_narrow = df.shortlist_enabled and df.vocab == shortlist.vocab_qwen4;
            for (streams[b.lo..b.hi]) |st| {
                if (!st.narrow) all_narrow = false;
            }
            if (all_narrow) {
                const src1_bytes = max_packed_drafts * dflash2.top_k * 4;
                const head_slice = dflash2.rowView(head, 0, shortlist.head_rows);
                try ops.linearBf16(d, head_slice, sc.draft_h, sc.logits, total_drafts);
                try d.launch(k.topk_1_off, .{ .x = dflash2.topk_groups, .y = drafts_u }, .{
                    sc.logits, @as(i32, @intCast(shortlist.head_rows)), @as(i32, 0), mult, softcap, sc.pv, sc.pi,
                });
                try d.launch(k.topk_2, .{ .x = drafts_u }, .{ sc.pv, sc.pi, sc.merge_v, sc.merge_i });

                const tail_slice = dflash2.rowView(head, shortlist.tail_lo, shortlist.tail_rows);
                try ops.linearBf16(d, tail_slice, sc.draft_h, sc.logits_tail, total_drafts);
                try d.launch(k.topk_1_off, .{ .x = dflash2.topk_groups, .y = drafts_u }, .{
                    sc.logits_tail, @as(i32, @intCast(shortlist.tail_rows)), @as(i32, @intCast(shortlist.tail_lo)), mult, softcap, sc.pv, sc.pi,
                });
                try d.launch(k.topk_2, .{ .x = drafts_u }, .{ sc.pv, sc.pi, ld.off(sc.merge_v, src1_bytes), ld.off(sc.merge_i, src1_bytes) });

                try d.launch(k.topk_merge, .{ .x = drafts_u }, .{
                    sc.merge_v, sc.merge_i, @as(i32, 2), @as(i32, @intCast(max_packed_drafts)), sc.tv, sc.ti,
                });
            } else {
                try ops.linearBf16(d, head, sc.draft_h, sc.logits, total_drafts);
                try d.launch(k.topk_1, .{ .x = dflash2.topk_groups, .y = drafts_u }, .{ sc.logits, @as(i32, @intCast(df.vocab)), mult, softcap, sc.pv, sc.pi });
                try d.launch(k.topk_2, .{ .x = drafts_u }, .{ sc.pv, sc.pi, sc.tv, sc.ti });
            }

            try ops.linearBf16(d, df.hp, sc.draft_h, sc.hid, total_drafts);
            if (total_rows > 16 or total_drafts > 16) ops.mixedDirty(d);

            // Launch all sessions' greedy candidate walks in parallel (`num_slots` work-groups), then DMA each slot to pinned host memory.
            const num_slots_u: u32 = @intCast(b.hi - b.lo);
            try d.launch(pk.walk, .{ .x = num_slots_u }, .{ sc.tv, sc.ti, sc.hid, df.pcb, df.scb, sc.meta_dev, @as(i32, @intCast(df.vocab)), sc.out_id, sc.out_p });
            for (streams[b.lo..b.hi]) |st| {
                const slot_off = st.out_slot * dflash2.max_block;
                const dev_off = slot_off * 4;
                try d.copy(df.host_id_ms[slot_off..].ptr, ld.off(sc.out_id, dev_off), st.nd * 4);
                try d.copy(df.host_p_ms[slot_off..].ptr, ld.off(sc.out_p, dev_off), st.nd * 4);
            }
        }
        return n_batches;
    }
};

/// XPU_DF2_PACKED=1: draftMany's batched propose. jobs[i] packs into a sub-batch whose ring must end at
/// `committed` (a stale ring skips: count[i] = 0); each stream queues nd drafts after the anchor into pinned
/// out slot i. Rows split over max_packed_rows and drafts over max_packed_drafts. Returns sub-batches queued.
/// Caller calls d.sync() then reads df.host_id_ms / df.host_p_ms like draftMany does.
pub fn proposePackedMany(df: *Drafter, d: *Dev, sc: *PackedScratch, pk: PackedKernels, ew: ld.EmbedW, head: Q4, jobs: []const multislot.DraftJob, counts: []usize, fast_span: usize) !usize {
    const c = df.cfg;
    if (jobs.len != counts.len or jobs.len == 0 or jobs.len > max_packed_slots) return error.WindowTooWide;
    if (head.n != df.vocab) {
        for (counts) |*ct| ct.* = 0;
        return error.DrafterVocabMismatch;
    }
    var kept_buf: [max_packed_slots]PackedStream = undefined;
    var kept_n: usize = 0;
    for (jobs, 0..) |j, i| {
        counts[i] = 0;
        const nd = @min(j.want, c.block - 1);
        if (nd == 0) continue;
        try ops.checkIds(&.{j.anchor});
        const ss = &j.seq.df;
        ss.widen.observe(j.anchor);
        if (ss.cur.end != j.committed) continue; // stale ring: skip like proposeHidden
        counts[i] = nd;
        kept_buf[kept_n] = .{
            .anchor = j.anchor,
            .mask_id = @intCast(c.mask_id),
            .committed = j.committed,
            .first = ss.cur.first(j.committed, c.window),
            .rows = if (c.causal) nd + 1 else c.block,
            .nd = nd,
            .out_slot = i,
            .ring_addr = multinoff(ss.ring),
            .narrow = df.isNarrow(ss),
        };
        kept_n += 1;
    }
    if (kept_n == 0) return 0;
    return PackedScratch.submit(df, d, sc, pk, ew, head, kept_buf[0..kept_n], fast_span);
}

fn multinoff(p: ?*anyopaque) u64 {
    return if (p) |q| @intFromPtr(q) else 0;
}
