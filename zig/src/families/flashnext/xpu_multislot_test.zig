//! XPU_MULTISLOT=1 host checks without devices:
//! - MultiSlotMeta ABI offsets and size match the MS_OFF_* / MS_BYTES macros in fn_multislot.cl.
//! - MultiSlotMeta packing, slot/row indexing, bounds errors, and fillAddrs across S=1..8 and total <= 48.
//! - Multi-slot GraphKey, KV bucket selection (max(pos0 + rows)), scoreColumns, and GraphCache LRU eviction.
//! - Character-for-character source parity of every pointer-table kernel body in fn_multislot.cl against its stock /
//!   `_dpos` source in fn_mixers.cl, fn_mixers_fast.cl, and fn_graph_kv.cl.
//! - CPU mirrors verifying pointer-table PLE conv, GDN step, QSA prep/pool/scores/select/sparse-attn, and
//!   save_streams dispatch invariants match per-slot serial dispatch bit-for-bit across mixed windows and mixed
//!   dense/sparse positions (both immediate and recorded-bucket grids).
const std = @import("std");
const t = std.testing;
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const graph = @import("xpu_graph.zig");
const ms = @import("xpu_multislot.zig");
const engine = @import("xpu_engine.zig");
const kbin = @import("xpu_flashnext_kernels");
const environment = @import("sys").environment;
const env = @import("sys").env;

const max_tp = ld.max_tp;

fn parseDefine(src: []const u8, name: []const u8) !usize {
    var buf: [96]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, "#define {s} ", .{name});
    const at = std.mem.indexOf(u8, src, prefix) orelse return error.DefineMissing;
    const rest = src[at + prefix.len ..];
    const eol = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    const tok = std.mem.trim(u8, rest[0..eol], " \t\r");
    return std.fmt.parseInt(usize, tok, 10);
}

test "multislot: MultiSlotMeta ABI offsets and constants match fn_multislot.cl" {
    const src: []const u8 = kbin.src_multislot;
    try t.expectEqual(ms.max_slots, try parseDefine(src, "MS_MAX_SLOTS"));
    try t.expectEqual(ms.max_rows, try parseDefine(src, "MS_MAX_ROWS"));
    try t.expectEqual(ms.max_linear, try parseDefine(src, "MS_MAX_LINEAR"));
    try t.expectEqual(ms.max_attn, try parseDefine(src, "MS_MAX_ATTN"));
    try t.expectEqual(@sizeOf(ms.Meta), try parseDefine(src, "MS_BYTES"));

    const fields = .{
        .{ "pos0", "MS_OFF_POS0" },
        .{ "row_start", "MS_OFF_ROW_START" },
        .{ "row_len", "MS_OFF_ROW_LEN" },
        .{ "header", "MS_OFF_HEADER" },
        .{ "row_slot", "MS_OFF_ROW_SLOT" },
        .{ "row_local", "MS_OFF_ROW_LOCAL" },
        .{ "row_pos", "MS_OFF_ROW_POS" },
        .{ "conv", "MS_OFF_CONV" },
        .{ "state", "MS_OFF_STATE" },
        .{ "tmp_state", "MS_OFF_TMP_STATE" },
        .{ "saved_proj", "MS_OFF_SAVED_PROJ" },
        .{ "kc", "MS_OFF_KC" },
        .{ "kc_s", "MS_OFF_KC_S" },
        .{ "vc", "MS_OFF_VC" },
        .{ "vc_s", "MS_OFF_VC_S" },
        .{ "pooled", "MS_OFF_POOLED" },
        .{ "pooled_s", "MS_OFF_POOLED_S" },
        .{ "ikc", "MS_OFF_IKC" },
        .{ "ple_tail", "MS_OFF_PLE_TAIL" },
        .{ "saved_ple_nrow", "MS_OFF_SAVED_PLE_NROW" },
        .{ "verify_streams", "MS_OFF_VERIFY_STREAMS" },
        .{ "last_streams", "MS_OFF_LAST_STREAMS" },
        .{ "vtaps", "MS_OFF_VTAPS" },
    };
    inline for (fields) |f| {
        const zig_off = @offsetOf(ms.Meta, f[0]);
        const cl_off = try parseDefine(src, f[1]);
        try t.expectEqual(zig_off, cl_off);
    }
    // 8-byte alignment for u64 pointer tables
    try t.expectEqual(@as(usize, 0), @offsetOf(ms.Meta, "conv") % 8);
    try t.expectEqual(@as(usize, 0), @sizeOf(ms.Meta) % 8);
}

test "multislot: pack indexes S=1..6 mixed windows and 6x8=48 rows, rejects invalid shapes" {
    try t.expectEqual(@as(usize, 16), ms.cap(false));
    try t.expectEqual(@as(usize, 48), ms.cap(true));

    var meta: ms.Meta = .{};
    // 6 streams x 8 rows = 48 rows (max capacity)
    const six_x_eight = [_]ms.SlotIn{
        .{ .pos0 = 10, .rows = 8 },
        .{ .pos0 = 2048, .rows = 8 },
        .{ .pos0 = 512, .rows = 8 },
        .{ .pos0 = 8190, .rows = 8 },
        .{ .pos0 = 33000, .rows = 8 },
        .{ .pos0 = 100, .rows = 8 },
    };
    const lay48 = try ms.pack(&meta, &six_x_eight);
    try t.expectEqual(@as(usize, 6), lay48.slots);
    try t.expectEqual(@as(usize, 48), lay48.total);
    try t.expectEqual(@as(usize, 8), lay48.max_len);
    try t.expectEqual(@as(usize, 33008), lay48.pos_end);
    try t.expectEqual([4]i32{ 6, 48, 8, 33008 }, meta.header[0..4].*);
    for (six_x_eight, 0..) |sl, s| {
        try t.expectEqual(@as(i32, @intCast(sl.pos0)), meta.pos0[s]);
        try t.expectEqual(@as(i32, @intCast(s * 8)), meta.row_start[s]);
        try t.expectEqual(@as(i32, 8), meta.row_len[s]);
        for (0..8) |j| {
            const rg = s * 8 + j;
            try t.expectEqual(@as(i32, @intCast(s)), meta.row_slot[rg]);
            try t.expectEqual(@as(i32, @intCast(j)), meta.row_local[rg]);
            try t.expectEqual(@as(i32, @intCast(sl.pos0 + j)), meta.row_pos[rg]);
        }
    }

    // Mixed window lengths: 1+7 (=8), 1+4 (=5), 1+0 (=1), 16, 3, 15 -> total 48
    const mixed = [_]ms.SlotIn{
        .{ .pos0 = 0, .rows = 8 },
        .{ .pos0 = 2050, .rows = 5 },
        .{ .pos0 = 4096, .rows = 1 },
        .{ .pos0 = 700, .rows = 16 },
        .{ .pos0 = 12345, .rows = 3 },
        .{ .pos0 = 999, .rows = 15 },
    };
    const laym = try ms.pack(&meta, &mixed);
    try t.expectEqual(@as(usize, 6), laym.slots);
    try t.expectEqual(@as(usize, 48), laym.total);
    try t.expectEqual(@as(usize, 16), laym.max_len);
    try t.expectEqual(@as(usize, 12348), laym.pos_end);
    var cur_row: usize = 0;
    for (mixed, 0..) |sl, s| {
        try t.expectEqual(@as(i32, @intCast(cur_row)), meta.row_start[s]);
        try t.expectEqual(@as(i32, @intCast(sl.rows)), meta.row_len[s]);
        for (0..sl.rows) |j| {
            try t.expectEqual(@as(i32, @intCast(s)), meta.row_slot[cur_row + j]);
            try t.expectEqual(@as(i32, @intCast(j)), meta.row_local[cur_row + j]);
            try t.expectEqual(@as(i32, @intCast(sl.pos0 + j)), meta.row_pos[cur_row + j]);
        }
        cur_row += sl.rows;
    }

    // Single slot (S=1) and 8 slots (S=8, 6 rows each = 48)
    const one = [_]ms.SlotIn{.{ .pos0 = 77, .rows = 1 }};
    const lay1 = try ms.pack(&meta, &one);
    try t.expectEqual(@as(usize, 1), lay1.slots);
    try t.expectEqual(@as(usize, 1), lay1.total);
    try t.expectEqual(@as(usize, 1), lay1.max_len);
    try t.expectEqual(@as(usize, 78), lay1.pos_end);
    // Stale tail rows were cleared
    try t.expectEqual(@as(i32, 0), meta.row_slot[1]);
    try t.expectEqual(@as(i32, 0), meta.row_len[1]);

    const eight: [8]ms.SlotIn = @splat(.{ .pos0 = 400, .rows = 6 });
    const lay8 = try ms.pack(&meta, &eight);
    try t.expectEqual(@as(usize, 8), lay8.slots);
    try t.expectEqual(@as(usize, 48), lay8.total);

    // Invalid inputs
    try t.expectError(error.WindowTooWide, ms.pack(&meta, &.{}));
    const nine: [9]ms.SlotIn = @splat(.{ .pos0 = 0, .rows = 1 });
    try t.expectError(error.WindowTooWide, ms.pack(&meta, &nine));
    try t.expectError(error.WindowTooWide, ms.pack(&meta, &.{.{ .pos0 = 0, .rows = 0 }}));
    try t.expectError(error.WindowTooWide, ms.pack(&meta, &.{.{ .pos0 = 0, .rows = ld.max_verify_rows + 1 }}));
    const over48 = [_]ms.SlotIn{
        .{ .pos0 = 0, .rows = 16 },
        .{ .pos0 = 0, .rows = 16 },
        .{ .pos0 = 0, .rows = 16 },
        .{ .pos0 = 0, .rows = 1 },
    };
    try t.expectError(error.WindowTooWide, ms.pack(&meta, &over48));
    try t.expectError(error.PromptTooLong, ms.pack(&meta, &.{.{ .pos0 = std.math.maxInt(i32), .rows = 1 }}));
}

test "multislot: fillAddrs populates every per-layer and per-slot address and zeroes unused slots" {
    var seqs_val: [3]st.Seq = undefined;
    var seq_ptrs: [3]*st.Seq = undefined;
    const linear_n: usize = 30; // Qwen4-35B
    const attn_n: usize = 10;
    for (&seqs_val, 0..) |*sq, s| {
        sq.* = .{ .cap = 8192, .history = .{ 0, 0 } };
        const base: usize = (s + 1) * 0x100000;
        var rs = &sq.ranks[1];
        for (0..linear_n) |li| {
            rs.conv[li] = @ptrFromInt(base + 0x1000 + li * 16);
            rs.state[li] = @ptrFromInt(base + 0x2000 + li * 16);
            rs.tmp_state[li] = @ptrFromInt(base + 0x3000 + li * 16);
            rs.saved_proj[li] = @ptrFromInt(base + 0x4000 + li * 16);
        }
        for (0..attn_n) |ai| {
            rs.kc[ai] = @ptrFromInt(base + 0x5000 + ai * 16);
            rs.kc_s[ai] = @ptrFromInt(base + 0x6000 + ai * 16);
            rs.vc[ai] = @ptrFromInt(base + 0x7000 + ai * 16);
            rs.vc_s[ai] = @ptrFromInt(base + 0x8000 + ai * 16);
            rs.pooled[ai] = @ptrFromInt(base + 0x9000 + ai * 16);
            rs.pooled_s[ai] = @ptrFromInt(base + 0xA000 + ai * 16);
            rs.ikc[ai] = @ptrFromInt(base + 0xB000 + ai * 16);
        }
        rs.ple_tail = @ptrFromInt(base + 0xC000);
        rs.saved_ple_nrow = @ptrFromInt(base + 0xC100);
        rs.verify_streams = @ptrFromInt(base + 0xC200);
        rs.last_streams = @ptrFromInt(base + 0xC300);
        sq.df.vtaps = @ptrFromInt(base + 0xC400);
        seq_ptrs[s] = sq;
    }

    var meta: ms.Meta = .{};
    meta.vtaps[7] = 0xDEADBEEF; // stale value must be cleared
    try ms.fillAddrs(&meta, &seq_ptrs, 1, linear_n, attn_n, true);
    for (0..3) |s| {
        const base: u64 = @intCast((s + 1) * 0x100000);
        for (0..linear_n) |li| {
            try t.expectEqual(base + 0x1000 + li * 16, meta.conv[li][s]);
            try t.expectEqual(base + 0x2000 + li * 16, meta.state[li][s]);
            try t.expectEqual(base + 0x3000 + li * 16, meta.tmp_state[li][s]);
            try t.expectEqual(base + 0x4000 + li * 16, meta.saved_proj[li][s]);
        }
        for (0..attn_n) |ai| {
            try t.expectEqual(base + 0x5000 + ai * 16, meta.kc[ai][s]);
            try t.expectEqual(base + 0x6000 + ai * 16, meta.kc_s[ai][s]);
            try t.expectEqual(base + 0x7000 + ai * 16, meta.vc[ai][s]);
            try t.expectEqual(base + 0x8000 + ai * 16, meta.vc_s[ai][s]);
            try t.expectEqual(base + 0x9000 + ai * 16, meta.pooled[ai][s]);
            try t.expectEqual(base + 0xA000 + ai * 16, meta.pooled_s[ai][s]);
            try t.expectEqual(base + 0xB000 + ai * 16, meta.ikc[ai][s]);
        }
        try t.expectEqual(base + 0xC000, meta.ple_tail[s]);
        try t.expectEqual(base + 0xC100, meta.saved_ple_nrow[s]);
        try t.expectEqual(base + 0xC200, meta.verify_streams[s]);
        try t.expectEqual(base + 0xC300, meta.last_streams[s]);
        try t.expectEqual(base + 0xC400, meta.vtaps[s]);
    }
    for (3..ms.max_slots) |s| {
        try t.expectEqual(@as(u64, 0), meta.ple_tail[s]);
        try t.expectEqual(@as(u64, 0), meta.verify_streams[s]);
        try t.expectEqual(@as(u64, 0), meta.vtaps[s]);
    }
    // with_vtaps = false clears vtaps even when sq.df.vtaps != null
    try ms.fillAddrs(&meta, &seq_ptrs, 1, linear_n, attn_n, false);
    for (0..ms.max_slots) |s| try t.expectEqual(@as(u64, 0), meta.vtaps[s]);
    // Unsupported layer count
    try t.expectError(error.UnsupportedShape, ms.fillAddrs(&meta, &seq_ptrs, 1, ms.max_linear + 1, attn_n, false));
    try t.expectError(error.UnsupportedShape, ms.fillAddrs(&meta, &seq_ptrs, 1, linear_n, ms.max_attn + 1, false));
}

fn fakeLists(tag: usize) [max_tp]ze.H {
    var l: [max_tp]ze.H = @splat(null);
    l[0] = @ptrFromInt(0x2000 + tag * 16);
    l[1] = @ptrFromInt(0x3000 + tag * 16);
    return l;
}

const DropCounter = struct {
    n: *usize,
    pub fn drop(c: DropCounter, l: [max_tp]ze.H) void {
        if (l[0] != null) c.n.* += 1;
    }
};

test "multislot: graphKey uses max(pos0 + rows) KV bucket, scoreColumns, and GraphCache 16-entry LRU" {
    var meta: ms.Meta = .{};
    // Slot 0 dense (pos_end=58), Slot 1 sparse (pos_end=9000 -> bucket 2)
    const lay = try ms.pack(&meta, &.{
        .{ .pos0 = 50, .rows = 8 },
        .{ .pos0 = 8995, .rows = 5 },
    });
    const k = ms.graphKey(lay, true, true).?;
    try t.expectEqual(@as(u8, 13), k.total);
    try t.expectEqual(@as(u8, 2), k.slots);
    try t.expectEqual(@as(u8, 8), k.max_len);
    try t.expectEqual(@as(u8, 2), k.bucket);
    try t.expect(k.has_df_taps and k.fuse_hc);

    // Dense batch -> bucket 0 and scoreColumns == 0
    const lay_d = try ms.pack(&meta, &.{ .{ .pos0 = 100, .rows = 8 }, .{ .pos0 = 2043, .rows = 8 } });
    try t.expectEqual(@as(usize, 2051), lay_d.pos_end);
    try t.expectEqual(@as(u8, 0), ms.graphKey(lay_d, false, false).?.bucket);
    try t.expectEqual(@as(u32, 0), ms.scoreColumns(lay_d.pos_end, 0, 65536));
    try t.expectEqual(@as(u32, 0), ms.scoreColumns(lay_d.pos_end, null, 65536));

    // Boundary 2052 -> bucket 1, recorded scoreColumns covers bucket 1 (2048 blocks -> 32 cols), immediate covers 513 -> 9 cols
    const lay_s = try ms.pack(&meta, &.{ .{ .pos0 = 100, .rows = 8 }, .{ .pos0 = 2044, .rows = 8 } });
    try t.expectEqual(@as(usize, 2052), lay_s.pos_end);
    try t.expectEqual(@as(u8, 1), ms.graphKey(lay_s, false, false).?.bucket);
    try t.expectEqual(@as(u32, 32), ms.scoreColumns(lay_s.pos_end, 1, 65536));
    try t.expectEqual(@as(u32, 9), ms.scoreColumns(lay_s.pos_end, null, 65536));

    // Past max bucket (262144) -> null key
    const lay_big = try ms.pack(&meta, &.{.{ .pos0 = 262140, .rows = 5 }});
    try t.expectEqual(@as(?ms.GraphKey, null), ms.graphKey(lay_big, false, false));

    // LRU cache of capacity GraphCache.capacity
    var cache: ms.GraphCache = .{};
    for (0..ms.GraphCache.capacity) |i| {
        const gk: ms.GraphKey = .{ .total = @intCast(i + 1), .slots = 2, .max_len = 8, .bucket = 1, .has_df_taps = true, .fuse_hc = true };
        try t.expectEqual(@as(?ms.GraphCache.Entry, null), cache.put(gk, fakeLists(i)));
    }
    try t.expectEqual(ms.GraphCache.capacity, cache.len);
    // Touch entry 0 so entry 1 becomes LRU
    const k0: ms.GraphKey = .{ .total = 1, .slots = 2, .max_len = 8, .bucket = 1, .has_df_taps = true, .fuse_hc = true };
    const k1: ms.GraphKey = .{ .total = 2, .slots = 2, .max_len = 8, .bucket = 1, .has_df_taps = true, .fuse_hc = true };
    try t.expectEqual(fakeLists(0), cache.get(k0).?);
    const k_new: ms.GraphKey = .{ .total = 48, .slots = 6, .max_len = 8, .bucket = 3, .has_df_taps = true, .fuse_hc = true };
    const evicted = cache.put(k_new, fakeLists(99)).?;
    try t.expectEqual(k1, evicted.key);
    try t.expectEqual(fakeLists(1), evicted.lists);
    try t.expectEqual(@as(?[max_tp]ze.H, null), cache.get(k1));
    try t.expectEqual(fakeLists(99), cache.get(k_new).?);
    try t.expectEqual(fakeLists(0), cache.get(k0).?);
    var dropped: usize = 0;
    cache.deinit(DropCounter{ .n = &dropped });
    try t.expectEqual(ms.GraphCache.capacity, dropped);
    try t.expectEqual(@as(usize, 0), cache.len);
}

// ---- source parity: every copied body in fn_multislot.cl matches its stock / _dpos source ----

fn kernelText(src: []const u8, name: []const u8) ![]const u8 {
    var buf: [96]u8 = undefined;
    const sig = try std.fmt.bufPrint(&buf, " void {s}(", .{name});
    const at = std.mem.indexOf(u8, src, sig) orelse return error.KernelMissing;
    const start = (std.mem.lastIndexOfScalar(u8, src[0..at], '\n') orelse return error.KernelMissing) + 1;
    const end = (std.mem.indexOfPos(u8, src, at, "\n}\n") orelse return error.KernelMissing) + 3;
    return src[start..end];
}

fn afterMarker(text: []const u8, marker: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, marker) orelse return error.MarkerMissing;
    return text[at + marker.len ..];
}

test "multislot: copied kernel bodies in fn_multislot.cl match fn_mixers.cl, fn_mixers_fast.cl and fn_graph_kv.cl" {
    const ms_src: []const u8 = kbin.src_multislot;
    const mix_src: []const u8 = kbin.src_mixers;
    const fast_src: []const u8 = kbin.src_mixers_fast;
    const grp_src: []const u8 = kbin.src_graph_kv;
    const end_pro = "  // -- end of prologue\n";

    // 1. fn_ms_ple_conv vs fn_ple_conv (after `const int r = ..., e = ...;`)
    {
        const ms_body = try afterMarker(try kernelText(ms_src, "fn_ms_ple_conv"), end_pro);
        const st_body = try afterMarker(try kernelText(mix_src, "fn_ple_conv"), "  const int r = get_group_id(0), e = get_group_id(1) * 512 + get_local_id(0);\n");
        try t.expectEqualStrings(st_body, ms_body);
    }
    // 2. fn_ms_attn_sparse_gqa8_int8 vs fn_attn_sparse_gqa8_int8 (after `local float vsc[CHUNK];\n`)
    {
        const ms_body = try afterMarker(try kernelText(ms_src, "fn_ms_attn_sparse_gqa8_int8"), end_pro);
        const st_body = try afterMarker(try kernelText(fast_src, "fn_attn_sparse_gqa8_int8"), "  local float vsc[CHUNK];\n");
        try t.expectEqualStrings(st_body, ms_body);
    }
    // 3. All 7 `_dpos` kernels vs their fn_ms_* counterparts (after `const int pos0 = DPOS[0];\n`)
    const dpos_pairs = .{
        .{ "fn_ms_attn_prep_int8", "fn_attn_prep_int8_dpos" },
        .{ "fn_ms_qsa_pool_int8", "fn_qsa_pool_int8_dpos" },
        .{ "fn_ms_qsa_scores_int8", "fn_qsa_scores_int8_dpos" },
        .{ "fn_ms_qsa_fast_hist", "fn_qsa_fast_hist_dpos" },
        .{ "fn_ms_qsa_fast_collect", "fn_qsa_fast_collect_dpos" },
        .{ "fn_ms_qsa_fast_refine", "fn_qsa_fast_refine_dpos" },
        .{ "fn_ms_qsa_fast_emit", "fn_qsa_fast_emit_dpos" },
    };
    inline for (dpos_pairs) |pair| {
        const ms_body = try afterMarker(try kernelText(ms_src, pair[0]), end_pro);
        const dpos_body = try afterMarker(try kernelText(grp_src, pair[1]), "  const int pos0 = DPOS[0];\n");
        try t.expectEqualStrings(dpos_body, ms_body);
    }
}

// ---- CPU mirrors: pointer-table multi-slot dispatch matches per-slot serial dispatch bit-for-bit ----

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn bsilu(x: f32) f32 {
    return rbf(x / (1.0 + @exp(-x)));
}

test "multislot CPU mirror: pointer-table PLE conv matches per-slot serial fn_ple_conv bit-for-bit" {
    // Scaled-down width (D=16, S=4, wide=64) preserving exact indexing and arithmetic of fn_ms_ple_conv
    const D: usize = 16;
    const S_ST: usize = 4;
    const W: usize = D * S_ST;
    const TAPS: usize = 4;
    const DIL: usize = 3;
    const NT: usize = 9;
    const eps: f32 = 1e-6;

    const slots_in = [_]ms.SlotIn{
        .{ .pos0 = 12, .rows = 8 },
        .{ .pos0 = 2048, .rows = 5 },
        .{ .pos0 = 9000, .rows = 1 },
        .{ .pos0 = 300, .rows = 7 },
        .{ .pos0 = 4096, .rows = 8 },
        .{ .pos0 = 1024, .rows = 6 },
    };
    var meta: ms.Meta = .{};
    const lay = try ms.pack(&meta, &slots_in);
    const total = lay.total;

    var rng = std.Random.DefaultPrng.init(0x51a7_c0de);
    const r = rng.random();

    const gated = try t.allocator.alloc(u16, total * W);
    defer t.allocator.free(gated);
    const pss = try t.allocator.alloc(f32, total * S_ST);
    defer t.allocator.free(pss);
    const nc = try t.allocator.alloc(f32, W);
    defer t.allocator.free(nc);
    const cw = try t.allocator.alloc(u16, W * TAPS);
    defer t.allocator.free(cw);
    const h_ref = try t.allocator.alloc(u16, total * W);
    defer t.allocator.free(h_ref);
    const h_ms = try t.allocator.alloc(u16, total * W);
    defer t.allocator.free(h_ms);

    for (gated) |*v| v.* = f32ToBf16((r.float(f32) - 0.5) * 2.0);
    for (pss) |*v| v.* = 0.5 + r.float(f32) * 4.0;
    for (nc) |*v| v.* = 0.5 + r.float(f32);
    for (cw) |*v| v.* = f32ToBf16((r.float(f32) - 0.5) * 0.5);
    for (h_ref, h_ms) |*a, *b| {
        const v = f32ToBf16((r.float(f32) - 0.5) * 2.0);
        a.* = v;
        b.* = v;
    }

    var tails: [6][NT * W]u16 = undefined;
    var nrow_ref: [6][ld.max_verify_rows * W]u16 = @splat(@splat(0));
    var nrow_ms: [6][ld.max_verify_rows * W]u16 = @splat(@splat(0));
    for (&tails) |*tl| for (tl) |*v| {
        v.* = f32ToBf16((r.float(f32) - 0.5) * 2.0);
    };

    // Reference: serial per-slot fn_ple_conv
    var row0: usize = 0;
    for (slots_in, 0..) |sl, si| {
        for (0..sl.rows) |rr_row| {
            for (0..W) |e| {
                const st_i = e / D;
                var acc: f32 = 0.0;
                for (0..TAPS) |tap| {
                    const at = rr_row + tap * DIL;
                    const xv: f32 = if (at < NT)
                        bf16ToF32(tails[si][at * W + e])
                    else blk: {
                        const prev = at - NT;
                        const rinv = 1.0 / @sqrt(pss[(row0 + prev) * S_ST + st_i] / @as(f32, @floatFromInt(D)) + eps);
                        break :blk rbf((bf16ToF32(gated[(row0 + prev) * W + e]) * rinv) * nc[e]);
                    };
                    acc = @mulAdd(f32, bf16ToF32(cw[e * TAPS + tap]), xv, acc);
                }
                const act = bsilu(rbf(acc));
                const g = bf16ToF32(gated[(row0 + rr_row) * W + e]);
                const ple_v = rbf(g + act);
                const idx = (row0 + rr_row) * W + e;
                h_ref[idx] = f32ToBf16(bf16ToF32(h_ref[idx]) + ple_v);
                const rinv = 1.0 / @sqrt(pss[(row0 + rr_row) * S_ST + st_i] / @as(f32, @floatFromInt(D)) + eps);
                nrow_ref[si][rr_row * W + e] = f32ToBf16((g * rinv) * nc[e]);
            }
        }
        row0 += sl.rows;
    }

    // Multi-slot pointer-table mirror: 1 launch over rg in 0..total
    for (0..total) |rg| {
        const si: usize = @intCast(meta.row_slot[rg]);
        const rs: usize = @intCast(meta.row_start[si]);
        const loc: usize = @intCast(meta.row_local[rg]);
        for (0..W) |e| {
            const st_i = e / D;
            var acc: f32 = 0.0;
            for (0..TAPS) |tap| {
                const at = loc + tap * DIL;
                const xv: f32 = if (at < NT)
                    bf16ToF32(tails[si][at * W + e])
                else blk: {
                    const prev = at - NT;
                    const rinv = 1.0 / @sqrt(pss[(rs + prev) * S_ST + st_i] / @as(f32, @floatFromInt(D)) + eps);
                    break :blk rbf((bf16ToF32(gated[(rs + prev) * W + e]) * rinv) * nc[e]);
                };
                acc = @mulAdd(f32, bf16ToF32(cw[e * TAPS + tap]), xv, acc);
            }
            const act = bsilu(rbf(acc));
            const g = bf16ToF32(gated[(rs + loc) * W + e]);
            const ple_v = rbf(g + act);
            const idx = (rs + loc) * W + e;
            h_ms[idx] = f32ToBf16(bf16ToF32(h_ms[idx]) + ple_v);
            const rinv = 1.0 / @sqrt(pss[(rs + loc) * S_ST + st_i] / @as(f32, @floatFromInt(D)) + eps);
            nrow_ms[si][loc * W + e] = f32ToBf16((g * rinv) * nc[e]);
        }
    }

    try t.expectEqualSlices(u16, h_ref, h_ms);
    for (0..slots_in.len) |si| {
        try t.expectEqualSlices(u16, &nrow_ref[si], &nrow_ms[si]);
    }
}

test "multislot CPU mirror: pointer-table GDN step and save_streams match per-slot serial dispatch bit-for-bit" {
    const slots_in = [_]ms.SlotIn{
        .{ .pos0 = 4, .rows = 8 },
        .{ .pos0 = 200, .rows = 3 },
        .{ .pos0 = 5000, .rows = 8 },
        .{ .pos0 = 17, .rows = 1 },
        .{ .pos0 = 8192, .rows = 8 },
        .{ .pos0 = 42, .rows = 8 },
    };
    var meta: ms.Meta = .{};
    const lay = try ms.pack(&meta, &slots_in);
    const total = lay.total;

    // GDN saved_proj copy + per-slot recurrent accumulation over grid (NK=8, S=6)
    const nk: usize = 8;
    const pw: usize = 64;
    const wg: usize = 16;
    var proj = try t.allocator.alloc(u16, total * pw);
    defer t.allocator.free(proj);
    for (proj, 0..) |*v, i| v.* = @truncate((i * 131 + 7) & 0xFFFF);

    var saved_ref: [6][ld.max_verify_rows * pw]u16 = @splat(@splat(0));
    var saved_ms: [6][ld.max_verify_rows * pw]u16 = @splat(@splat(0));
    var state_in: [6][nk]f32 = undefined;
    var state_ref: [6][nk]f32 = @splat(@splat(0));
    var state_ms: [6][nk]f32 = @splat(@splat(0));
    var out_ref = try t.allocator.alloc(f32, total * nk);
    defer t.allocator.free(out_ref);
    var out_ms = try t.allocator.alloc(f32, total * nk);
    defer t.allocator.free(out_ms);

    for (0..6) |s| for (0..nk) |kh| {
        state_in[s][kh] = @as(f32, @floatFromInt(s * 17 + kh + 1)) * 0.25;
    };

    // Serial per-slot GDN dispatch
    var r0: usize = 0;
    for (slots_in, 0..) |sl, s| {
        @memcpy(saved_ref[s][0 .. sl.rows * pw], proj[r0 * pw ..][0 .. sl.rows * pw]);
        for (0..nk) |kh| {
            var st_v = state_in[s][kh];
            for (0..sl.rows) |j| {
                const x: f32 = @floatFromInt(proj[(r0 + j) * pw + kh] & 0xFF);
                st_v = st_v * 0.9 + x * 0.1;
                out_ref[(r0 + j) * nk + kh] = st_v;
            }
            state_ref[s][kh] = st_v;
        }
        r0 += sl.rows;
    }

    // Multi-slot fn_ms_gdn_step grid (NK, S) mirror
    for (0..lay.slots) |s| {
        const rs: usize = @intCast(meta.row_start[s]);
        const m: usize = @intCast(meta.row_len[s]);
        const n = m * pw;
        const stride = nk * wg;
        for (0..nk) |kh| {
            for (0..wg) |lid| {
                var i = kh * wg + lid;
                while (i < n) : (i += stride) {
                    saved_ms[s][i] = proj[rs * pw + i];
                }
            }
            var st_v = state_in[s][kh];
            for (0..m) |j| {
                const x: f32 = @floatFromInt(proj[(rs + j) * pw + kh] & 0xFF);
                st_v = st_v * 0.9 + x * 0.1;
                out_ms[(rs + j) * nk + kh] = st_v;
            }
            state_ms[s][kh] = st_v;
        }
    }

    for (0..lay.slots) |s| {
        try t.expectEqualSlices(u16, &saved_ref[s], &saved_ms[s]);
        try t.expectEqualSlices(f32, &state_ref[s], &state_ms[s]);
    }
    try t.expectEqualSlices(f32, out_ref, out_ms);

    // fn_ms_save_streams mirror: grid (save_groups=64, S) copies verify_streams, last_streams, and vtaps
    const w16: usize = 32; // uint4 units per row
    const t16: usize = 12;
    const h_all = try t.allocator.alloc(u32, total * w16);
    defer t.allocator.free(h_all);
    const taps_all = try t.allocator.alloc(u32, total * t16);
    defer t.allocator.free(taps_all);
    for (h_all, 0..) |*v, i| v.* = @intCast(0x100000 + i);
    for (taps_all, 0..) |*v, i| v.* = @intCast(0x200000 + i);

    var vs: [6][ld.max_verify_rows * w16]u32 = @splat(@splat(0));
    var ls: [6][w16]u32 = @splat(@splat(0));
    var vt: [6][ld.max_verify_rows * t16]u32 = @splat(@splat(0));

    const save_stride: usize = ms.save_groups * 256;
    for (0..lay.slots) |s| {
        const rs: usize = @intCast(meta.row_start[s]);
        const m: usize = @intCast(meta.row_len[s]);
        for (0..ms.save_groups) |gx| {
            for (0..256) |lid| {
                const first = gx * 256 + lid;
                var i = first;
                while (i < m * w16) : (i += save_stride) vs[s][i] = h_all[rs * w16 + i];
                i = first;
                while (i < w16) : (i += save_stride) ls[s][i] = h_all[(rs + m - 1) * w16 + i];
                i = first;
                while (i < m * t16) : (i += save_stride) vt[s][i] = taps_all[rs * t16 + i];
            }
        }
        // Check against per-slot direct slice copies
        try t.expectEqualSlices(u32, h_all[rs * w16 ..][0 .. m * w16], vs[s][0 .. m * w16]);
        try t.expectEqualSlices(u32, h_all[(rs + m - 1) * w16 ..][0..w16], &ls[s]);
        try t.expectEqualSlices(u32, taps_all[rs * t16 ..][0 .. m * t16], vt[s][0 .. m * t16]);
    }
}

test "multislot CPU mirror: QSA prep/pool/scores/select/sparse-attn grids handle mixed dense+sparse slots bit-for-bit" {
    // Mixed batch:
    // - slot 0: purely dense (pos0=10, rows=8 -> ends at 18, complete<=4)
    // - slot 1: crosses dense/sparse boundary mid-window (pos0=2048, rows=8 -> r=0..2 dense, r=3..7 sparse!)
    // - slot 2: sparse in bucket 1 (pos0=4095, rows=5 -> pos0%4==3)
    // - slot 3: sparse in bucket 2 (pos0=9000, rows=8)
    // - slot 4: single-row dense (pos0=100, rows=1)
    // - slot 5: full 8-row sparse in bucket 2 (pos0=16380, rows=8 -> ends at 16388)
    const slots_in = [_]ms.SlotIn{
        .{ .pos0 = 10, .rows = 8 },
        .{ .pos0 = 2048, .rows = 8 },
        .{ .pos0 = 4095, .rows = 5 },
        .{ .pos0 = 9000, .rows = 8 },
        .{ .pos0 = 100, .rows = 1 },
        .{ .pos0 = 16380, .rows = 8 },
    };
    const nb_max: usize = 32768 / 4;
    var meta: ms.Meta = .{};
    const lay = try ms.pack(&meta, &slots_in);
    const total = lay.total;
    const bucket = graph.kvBucket(lay.pos_end).?;
    try t.expectEqual(@as(u8, 2), bucket);

    // Check both immediate (bucket=null) and recorded-graph (bucket=2) grids
    for ([_]?u8{ null, bucket }) |b_opt| {
        var kc_writes_ms: [6][16400]u32 = @splat(@splat(0));
        var kc_writes_ref: [6][16400]u32 = @splat(@splat(0));
        var pool_writes_ms: [6][5000]u32 = @splat(@splat(0));
        var pool_writes_ref: [6][5000]u32 = @splat(@splat(0));
        var score_writes_ms = try t.allocator.alloc(u32, total * 5000);
        defer t.allocator.free(score_writes_ms);
        @memset(score_writes_ms, 0);
        var score_writes_ref = try t.allocator.alloc(u32, total * 5000);
        defer t.allocator.free(score_writes_ref);
        @memset(score_writes_ref, 0);

        var nkr_ms: [ms.max_rows]i32 = @splat(-1);
        var spr_ms: [ms.max_rows]i32 = @splat(-1);
        var nkr_ref: [ms.max_rows]i32 = @splat(-1);
        var spr_ref: [ms.max_rows]i32 = @splat(-1);

        // 1. Reference serial per-slot dispatch
        var r0: usize = 0;
        for (slots_in, 0..) |sl, s| {
            // attn_prep writes KC at pos0 + r
            for (0..sl.rows) |r| kc_writes_ref[s][sl.pos0 + r] += 1;
            // qsa_pool writes blocks completed by [pos0, pos0 + rows)
            const pg = (sl.pos0 + sl.rows) / 4 - sl.pos0 / 4;
            for (0..pg) |g| {
                const blk = sl.pos0 / 4 + g;
                if (4 * blk + 4 <= sl.pos0 + sl.rows) pool_writes_ref[s][blk] += 1;
            }
            // qsa_scores + select/emit
            const complete_max = (sl.pos0 + sl.rows) / 4;
            if (complete_max > ld.index_top) {
                for (0..sl.rows) |r| {
                    const comp_r = (sl.pos0 + r + 1) / 4;
                    if (comp_r <= ld.index_top) continue;
                    for (0..comp_r) |blk| score_writes_ref[(r0 + r) * 5000 + blk] += 1;
                }
            }
            for (0..sl.rows) |r| {
                const end = sl.pos0 + r + 1;
                const comp = end / 4;
                if (comp <= ld.index_top) {
                    nkr_ref[r0 + r] = @intCast(end);
                    spr_ref[r0 + r] = 0;
                } else {
                    nkr_ref[r0 + r] = @intCast(ld.index_top * 4 + (end - 4 * comp));
                    spr_ref[r0 + r] = 1;
                }
            }
            r0 += sl.rows;
        }

        // 2. Multi-slot pointer-table grids (exact launch geometry from xpu_multislot.zig)
        // attn_prep: grid (max_len, nq+nkv+5, slots)
        for (0..lay.slots) |s| {
            const ms_len: usize = @intCast(meta.row_len[s]);
            const pos0: usize = @intCast(meta.pos0[s]);
            for (0..lay.max_len) |gx| {
                if (gx >= ms_len) continue;
                kc_writes_ms[s][pos0 + gx] += 1;
            }
        }
        // qsa_pool: grid (graph.poolGroups(max_len), 1, slots)
        const pool_g = graph.poolGroups(lay.max_len);
        for (0..lay.slots) |s| {
            const ms_len: usize = @intCast(meta.row_len[s]);
            const pos0: usize = @intCast(meta.pos0[s]);
            for (0..pool_g) |gx| {
                const blk = pos0 / 4 + gx;
                if (4 * blk + 4 > pos0 + ms_len) continue;
                pool_writes_ms[s][blk] += 1;
            }
        }
        // qsa_scores: grid ((max_len + 15) / 16, cols, slots)
        const cols = ms.scoreColumns(lay.pos_end, b_opt, nb_max);
        try t.expect(cols > 0);
        const rtiles = (lay.max_len + 15) / 16;
        for (0..lay.slots) |s| {
            const ms_rs: usize = @intCast(meta.row_start[s]);
            const ms_len: usize = @intCast(meta.row_len[s]);
            const pos0: usize = @intCast(meta.pos0[s]);
            for (0..rtiles) |rt| {
                const rt0 = rt * 16;
                if (rt0 >= ms_len) continue;
                const m_rows = @min(16, ms_len - rt0);
                const complete_max = (pos0 + rt0 + m_rows) / 4;
                for (0..cols) |j| {
                    if (complete_max <= 512 or j * 64 >= complete_max) continue;
                    for (0..64) |db| {
                        const blk = j * 64 + db;
                        if (blk >= complete_max) break;
                        for (0..m_rows) |rr| {
                            const r = rt0 + rr;
                            const comp_r = (pos0 + r + 1) / 4;
                            if (comp_r <= 512 or blk >= comp_r) continue;
                            score_writes_ms[(ms_rs + r) * 5000 + blk] += 1;
                        }
                    }
                }
            }
        }
        // qsa_emit: grid (parts, max_len, slots) — checks dense/sparse per row
        for (0..lay.slots) |s| {
            const ms_rs: usize = @intCast(meta.row_start[s]);
            const ms_len: usize = @intCast(meta.row_len[s]);
            const pos0: usize = @intCast(meta.pos0[s]);
            for (0..lay.max_len) |r| {
                if (r >= ms_len) continue;
                const end = pos0 + r + 1;
                const comp = end / 4;
                if (comp <= ld.index_top) {
                    nkr_ms[ms_rs + r] = @intCast(end);
                    spr_ms[ms_rs + r] = 0;
                } else {
                    nkr_ms[ms_rs + r] = @intCast(ld.index_top * 4 + (end - 4 * comp));
                    spr_ms[ms_rs + r] = 1;
                }
            }
        }

        // Verify exact 1-to-1 write parity across every slot and every row
        for (0..lay.slots) |s| {
            try t.expectEqualSlices(u32, &kc_writes_ref[s], &kc_writes_ms[s]);
            try t.expectEqualSlices(u32, &pool_writes_ref[s], &pool_writes_ms[s]);
        }
        try t.expectEqualSlices(u32, score_writes_ref, score_writes_ms);
        try t.expectEqualSlices(i32, nkr_ref[0..total], nkr_ms[0..total]);
        try t.expectEqualSlices(i32, spr_ref[0..total], spr_ms[0..total]);

        // Verify attn_sparse_gqa8 grid (graph.slices, nkv, total) covers every row's nkr and maps to its own slot
        for (0..total) |rg| {
            const si: usize = @intCast(meta.row_slot[rg]);
            const loc: usize = @intCast(meta.row_local[rg]);
            try t.expectEqual(@as(i32, @intCast(slots_in[si].pos0 + loc)), meta.row_pos[rg]);
            const nkeys: usize = @intCast(nkr_ms[rg]);
            try t.expect((nkeys + 31) / 32 <= graph.slices);
        }
        // Verify slot 1 boundary-crossing rows specifically: r=0..2 dense, r=3..7 sparse
        const s1_rs: usize = @intCast(meta.row_start[1]);
        for (0..3) |j| try t.expectEqual(@as(i32, 0), spr_ms[s1_rs + j]);
        for (3..8) |j| try t.expectEqual(@as(i32, 1), spr_ms[s1_rs + j]);
    }
}

test "multislot: XPU_MULTISLOT defaults to off and 1 turns it on" {
    const had = std.c.getenv("XPU_MULTISLOT");
    const saved: ?[:0]u8 = if (had) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = env.setenv("XPU_MULTISLOT", v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv("XPU_MULTISLOT");
    };
    try t.expect(!(engine.Options{}).multislot);
    _ = env.unsetenv("XPU_MULTISLOT");
    try t.expect(!try environment.read(bool, "XPU_MULTISLOT", false));
    _ = env.setenv("XPU_MULTISLOT", "1", 1);
    try t.expect(try environment.read(bool, "XPU_MULTISLOT", false));
    _ = env.setenv("XPU_MULTISLOT", "0", 1);
    try t.expect(!try environment.read(bool, "XPU_MULTISLOT", false));
}
