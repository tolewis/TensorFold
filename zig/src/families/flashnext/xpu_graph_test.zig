//! XPU_L0_GRAPH=1 host checks without devices: the KV buckets, the recorded-pass cache, the immediate-list dirty
//! state, the replay conditions, the default, and the parity of the `_dpos` kernels with the stock ones. A replay
//! gives the immediate pass's bits when (1) each `_dpos` kernel is its stock kernel with pos0 read on the device
//! (source parity below; the ISA of both was compared with ocloc) and (2) the fixed grids of a recorded pass do the
//! same work as the immediate grids at every pos0 of its bucket (grid parity below).
const std = @import("std");
const t = std.testing;
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const graph = @import("xpu_graph.zig");
const engine = @import("xpu_engine.zig");
const kbin = @import("xpu_flashnext_kernels");
const environment = @import("sys").environment;
const env = @import("sys").env;

const max_tp = ld.max_tp;

test "l0 graph: KV buckets split at 2051, 8192, 32768, 65536, 131072 and 262144 positions" {
    try t.expectEqual(@as(?u8, 0), graph.kvBucket(1));
    try t.expectEqual(@as(?u8, 0), graph.kvBucket(2051));
    try t.expectEqual(@as(?u8, 1), graph.kvBucket(2052));
    try t.expectEqual(@as(?u8, 1), graph.kvBucket(8192));
    try t.expectEqual(@as(?u8, 2), graph.kvBucket(8193));
    try t.expectEqual(@as(?u8, 2), graph.kvBucket(32768));
    try t.expectEqual(@as(?u8, 3), graph.kvBucket(32769));
    try t.expectEqual(@as(?u8, 3), graph.kvBucket(65536));
    try t.expectEqual(@as(?u8, 4), graph.kvBucket(65537));
    try t.expectEqual(@as(?u8, 4), graph.kvBucket(131072));
    try t.expectEqual(@as(?u8, 5), graph.kvBucket(131073));
    try t.expectEqual(@as(?u8, 5), graph.kvBucket(262144));
    try t.expectEqual(@as(?u8, null), graph.kvBucket(262145));
    // the dense bucket ends where the immediate pass stops scoring: complete_max = pos_end / 4 > 512 from 2052
    try t.expectEqual(ld.attn_dense_keys, graph.bucket_end[0]);
    try t.expectEqual(@as(usize, 512), graph.bucket_end[0] / ld.index_ratio);
    try t.expectEqual(@as(usize, 513), (graph.bucket_end[0] + 1) / ld.index_ratio);
    const blocks = [_]usize{ 0, 2048, 8192, 16384, 32768, 65536 };
    for (blocks, 0..) |n, b| try t.expectEqual(n, graph.bucketBlocks(@intCast(b)));
    try t.expectEqual(@as(u32, 1024), graph.scoreColumns(5, 65536));
    try t.expectEqual(@as(u32, 32), graph.scoreColumns(1, 65536));
    try t.expectEqual(@as(u32, 16), graph.scoreColumns(1, 1024)); // a 4096-position context has 1024 blocks a row
}

fn key(seq: usize, rows: u8) graph.Key {
    return .{ .seq_ptr = seq, .rows = rows, .inplace = true, .logits_mode = 1, .bucket = 0, .has_df_taps = false };
}

fn lists(tag: usize) [max_tp]ze.H {
    var l: [max_tp]ze.H = @splat(null);
    l[0] = @ptrFromInt(0x1000 + tag * 16);
    return l;
}

const Counter = struct {
    n: *usize,
    pub fn drop(c: Counter, l: [max_tp]ze.H) void {
        if (l[0] != null) c.n.* += 1;
    }
};

test "l0 graph: the cache holds 64 recorded passes and evicts the least recently used one" {
    var c: graph.GraphCache = .{};
    for (0..graph.GraphCache.capacity) |i| try t.expectEqual(@as(?graph.Entry, null), c.put(key(i, 1), lists(i)));
    try t.expectEqual(@as(usize, 64), c.len);
    // pass 0 replays again, so pass 1 is now the least recently used one
    try t.expectEqual(lists(0), c.get(key(0, 1)).?);
    try t.expectEqual(@as(?[max_tp]ze.H, null), c.get(key(0, 2))); // another row count is another key
    const out = c.put(key(100, 1), lists(100)).?;
    try t.expectEqual(key(1, 1), out.key);
    try t.expectEqual(lists(1), out.lists);
    try t.expectEqual(@as(?[max_tp]ze.H, null), c.get(key(1, 1)));
    try t.expectEqual(lists(100), c.get(key(100, 1)).?);
    try t.expectEqual(lists(0), c.get(key(0, 1)).?);
    // then pass 2 goes, then pass 3
    try t.expectEqual(key(2, 1), c.put(key(101, 1), lists(101)).?.key);
    try t.expectEqual(key(3, 1), c.put(key(102, 1), lists(102)).?.key);
    var dropped: usize = 0;
    c.deinit(Counter{ .n = &dropped });
    try t.expectEqual(@as(usize, 64), dropped);
    try t.expectEqual(@as(usize, 0), c.len);
}

test "l0 graph: freeing a stream drops every pass recorded on it and no other" {
    var c: graph.GraphCache = .{};
    _ = c.put(key(7, 1), lists(1));
    _ = c.put(key(9, 1), lists(2));
    _ = c.put(key(7, 4), lists(3));
    _ = c.put(.{ .seq_ptr = 7, .rows = 1, .inplace = false, .logits_mode = 2, .bucket = 3, .has_df_taps = true }, lists(4));
    _ = c.put(key(9, 16), lists(5));
    var dropped: usize = 0;
    c.invalidateSeq(7, Counter{ .n = &dropped });
    try t.expectEqual(@as(usize, 3), dropped);
    try t.expectEqual(@as(usize, 2), c.len);
    try t.expectEqual(@as(?[max_tp]ze.H, null), c.get(key(7, 1)));
    try t.expectEqual(@as(?[max_tp]ze.H, null), c.get(key(7, 4)));
    try t.expectEqual(lists(2), c.get(key(9, 1)).?);
    try t.expectEqual(lists(5), c.get(key(9, 16)).?);
    c.invalidateSeq(42, Counter{ .n = &dropped });
    try t.expectEqual(@as(usize, 3), dropped);
}

test "l0 graph: a pass replays only on tp 1 with the int8 cache and the fast select, unprofiled, at 1..16 rows" {
    const ok: graph.Conditions = .{ .enabled = true, .kv_int8 = true, .fast_ctrl = true, .profiling = false, .rows = 1, .save_prompt_streams = false, .graph_safe_comm = true, .df_row0 = 0 };
    try t.expect(ok.usable());
    var c = ok;
    c.rows = 16;
    try t.expect(c.usable());
    inline for (.{ "enabled", "kv_int8", "fast_ctrl", "graph_safe_comm" }) |f| {
        c = ok;
        @field(c, f) = false;
        try t.expect(!c.usable());
    }
    c = ok;
    c.profiling = true;
    try t.expect(!c.usable());
    c = ok;
    c.save_prompt_streams = true;
    try t.expect(!c.usable());
    for ([_]usize{ 0, 17, 2048 }) |rows| {
        c = ok;
        c.rows = rows;
        try t.expect(!c.usable());
    }
    c = ok;
    c.df_row0 = 1;
    try t.expect(!c.usable());
}

test "l0 graph: XPU_L0_GRAPH defaults to off and 1 turns it on" {
    const had = std.c.getenv("XPU_L0_GRAPH");
    const saved: ?[:0]u8 = if (had) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = env.setenv("XPU_L0_GRAPH", v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv("XPU_L0_GRAPH");
    };
    try t.expect(!(engine.Options{}).l0_graph);
    _ = env.unsetenv("XPU_L0_GRAPH");
    try t.expect(!try environment.read(bool, "XPU_L0_GRAPH", false));
    _ = env.setenv("XPU_L0_GRAPH", "1", 1);
    try t.expect(try environment.read(bool, "XPU_L0_GRAPH", false));
    _ = env.setenv("XPU_L0_GRAPH", "0", 1);
    try t.expect(!try environment.read(bool, "XPU_L0_GRAPH", false));
}

const FakeZe = struct {
    var appends: usize = 0;
    var waits: usize = 0;
    fn setArg(_: ze.H, _: u32, _: usize, _: ?*const anyopaque) callconv(.c) u32 {
        return 0;
    }
    fn launch(_: ze.H, _: ze.H, _: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        appends += 1;
        return 0;
    }
    fn copy(_: ze.H, _: ?*anyopaque, _: ?*const anyopaque, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        appends += 1;
        return 0;
    }
    fn hostSync(_: ze.H, _: u64) callconv(.c) u32 {
        waits += 1;
        return 0;
    }
};

test "l0 graph: immediate work marks the rank dirty until a host wait, and a recording neither marks nor waits" {
    var g: ze.Gpu = undefined;
    g.owned = .{};
    g.api.zeKernelSetArgumentValue = FakeZe.setArg;
    g.api.zeCommandListAppendLaunchKernel = FakeZe.launch;
    g.api.zeCommandListAppendMemoryCopy = FakeZe.copy;
    g.api.zeCommandListHostSynchronize = FakeZe.hostSync;
    const imm: ze.H = @ptrFromInt(0x10);
    const reg: ze.H = @ptrFromInt(0x20);
    var d: ld.Dev = .{ .g = g, .list = imm, .imm_list = imm, .k = undefined };
    var src: [8]u8 = @splat(0);
    var dst: [8]u8 = @splat(0);
    try t.expect(!d.imm_dirty and !d.recording());
    try d.launch(@ptrFromInt(0x99), .{ .x = 1 }, .{@as(i32, 3)});
    try t.expect(d.imm_dirty);
    try d.sync();
    try t.expect(!d.imm_dirty);
    try d.copy(&dst, &src, 8);
    try t.expect(d.imm_dirty);
    try d.sync();
    try t.expectEqual(@as(usize, 2), FakeZe.waits);
    // recording: appends go to the regular list, the immediate list stays clean, and a mid-pass wait is refused
    d.list = reg;
    try t.expect(d.recording());
    try d.launch(@ptrFromInt(0x99), .{ .x = 1 }, .{@as(i32, 3)});
    try d.copy(&dst, &src, 8);
    try t.expect(!d.imm_dirty);
    try t.expectError(error.SyncWhileRecording, d.sync());
    try t.expectEqual(@as(usize, 2), FakeZe.waits);
    d.list = d.imm_list;
    try d.copy(&dst, &src, 8);
    try t.expect(d.imm_dirty);
    try t.expectEqual(@as(usize, 5), FakeZe.appends);
}

// ---- source parity: each `_dpos` kernel is its stock kernel with pos0 read from DPOS[0] ----

fn kernelText(src: []const u8, name: []const u8) ![]const u8 {
    var buf: [96]u8 = undefined;
    const sig = try std.fmt.bufPrint(&buf, " void {s}(", .{name});
    const at = std.mem.indexOf(u8, src, sig) orelse return error.KernelMissing;
    const start = (std.mem.lastIndexOfScalar(u8, src[0..at], '\n') orelse return error.KernelMissing) + 1;
    const end = (std.mem.indexOfPos(u8, src, at, "\n}\n") orelse return error.KernelMissing) + 3;
    return src[start..end];
}

fn helperText(src: []const u8, name: []const u8) ![]const u8 {
    var buf: [96]u8 = undefined;
    const sig = try std.fmt.bufPrint(&buf, " {s}(", .{name});
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, src, from, sig)) |at| : (from = at + 1) {
        const start = (std.mem.lastIndexOfScalar(u8, src[0..at], '\n') orelse continue) + 1;
        if (!std.mem.startsWith(u8, src[start..], "static inline ")) continue;
        const eol = std.mem.indexOfScalarPos(u8, src, at, '\n') orelse return error.HelperMissing;
        if (src[eol - 1] == '}') return src[start .. eol + 1];
        const end = (std.mem.indexOfPos(u8, src, at, "\n}\n") orelse return error.HelperMissing) + 3;
        return src[start..end];
    }
    return error.HelperMissing;
}

/// `text` without whitespace (the `_dpos` signatures wrap at other columns).
fn squeeze(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (text) |ch| if (!std.ascii.isWhitespace(ch)) try out.append(a, ch);
    return out.toOwnedSlice(a);
}

fn replaceOnce(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, old));
    return std.mem.replaceOwned(u8, a, text, old, new);
}

fn expectDposParity(a: std.mem.Allocator, graph_src: []const u8, stock_src: []const u8, comptime name: []const u8) !void {
    const dpos = try kernelText(graph_src, name ++ "_dpos");
    const stock = try kernelText(stock_src, name);
    // back from the `_dpos` form: the name, the argument, and the one added line
    const a1 = try replaceOnce(a, dpos, name ++ "_dpos(", name ++ "(");
    const a2 = try replaceOnce(a, a1, "global const int *DPOS", "int pos0");
    const a3 = try replaceOnce(a, a2, "  const int pos0 = DPOS[0];\n", "");
    try t.expectEqualStrings(try squeeze(a, stock), try squeeze(a, a3));
    // the position is read once, before any other use of pos0
    const first_use = std.mem.indexOf(u8, dpos, "pos0").?;
    try t.expect(std.mem.startsWith(u8, dpos[first_use - "const int ".len ..], "const int pos0 = DPOS[0];"));
}

test "l0 graph: each _dpos kernel and helper matches fn_mixers_fast.cl and fn_ctrl_fast.cl apart from DPOS" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g: []const u8 = kbin.src_graph_kv;
    const mix: []const u8 = kbin.src_mixers_fast;
    const ctl: []const u8 = kbin.src_ctrl_fast;
    // the prep image and the select image are apart, as the stock kernels are (fn_graph_kv.cl header)
    const split = std.mem.indexOf(u8, g, "#else // FN_GRAPH_CTRL").?;
    inline for (.{ "fn_attn_prep_int8", "fn_qsa_pool_int8", "fn_qsa_scores_int8" }) |k| {
        try expectDposParity(a, g, mix, k);
        try t.expect(std.mem.indexOf(u8, g, k ++ "_dpos(").? < split);
    }
    inline for (.{ "fn_qsa_fast_hist", "fn_qsa_fast_collect", "fn_qsa_fast_refine", "fn_qsa_fast_emit" }) |k| {
        try expectDposParity(a, g, ctl, k);
        try t.expect(std.mem.indexOf(u8, g, k ++ "_dpos(").? > split);
    }
    inline for (.{ "bf", "to_bf", "rbf", "wg_sum", "wg_max", "q8", "q8_scale", "q8_inv", "partner_dim", "apply_rope" }) |h|
        try t.expectEqualStrings(try helperText(mix, h), try helperText(g[0..split], h));
    inline for (.{ "qsa_order_key", "qsa_bin", "qsa_hist_add", "qsa_chunk_of" }) |h|
        try t.expectEqualStrings(try helperText(ctl, h), try helperText(g[split..], h));
    const ikc_mask_line = std.fmt.comptimePrint("#define IKC_MASK {d}\n", .{@import("xpu_state.zig").ikc_ring - 1});
    inline for (.{ ikc_mask_line, "#define UNROLL __attribute__((opencl_unroll_hint))\n" }) |line| {
        try t.expect(std.mem.indexOf(u8, mix, line) != null);
        try t.expect(std.mem.indexOf(u8, g, line) != null);
    }
    inline for (.{ "#define QSA_P 16\n", "#define QSA_NB 2048\n", "#define QSA_TOP 512\n", "#define QSA_IDW 2052\n", "#define QSA_SEG 4096\n" }) |line| {
        try t.expect(std.mem.indexOf(u8, ctl, line) != null);
        try t.expect(std.mem.indexOf(u8, g[split..], line) != null);
    }
    // no contraction pragma in either: the build options (-cl-mad-enable, GRF 128) decide, as for the stock images
    try t.expect(std.mem.indexOf(u8, g, "#pragma OPENCL FP_CONTRACT") == null);
    try t.expectEqual(std.mem.indexOf(u8, mix, "#pragma OPENCL FP_CONTRACT"), null);
}

// ---- grid parity: the fixed grids of a recorded pass do the immediate pass's work at every pos0 of its bucket ----

/// Work-groups (or columns) that do work, by index from the first.
const Bits = [1 << 11]bool;
const none: Bits = @splat(false);

/// Blocks fn_qsa_pool_int8(_dpos) writes with `groups` work-groups (its exit: RATIO * b + RATIO > pos0 + R).
fn poolWrites(pos0: usize, rows: usize, groups: usize) Bits {
    var out = none;
    for (0..groups) |g| {
        const b = pos0 / 4 + g;
        if (4 * b + 4 > pos0 + rows) continue;
        out[g] = true;
    }
    return out;
}

/// Score columns j fn_qsa_scores_int8(_dpos) works on with `cols` columns (one 16-row tile; its exits).
fn scoreCols(pos0: usize, rows: usize, cols: usize) Bits {
    var out = none;
    const complete_max = (pos0 + rows) / 4;
    for (0..cols) |j| {
        if (complete_max <= 512 or j * 64 >= complete_max) continue;
        out[j] = true;
    }
    return out;
}

fn checkPass(pos0: usize, rows: usize, nb_max: usize) !void {
    const bucket = graph.kvBucket(pos0 + rows).?;
    // pool: the immediate grid is (pos0 + rows) / 4 - pos0 / 4 groups, skipped at 0
    const stock_pool = (pos0 + rows) / 4 - pos0 / 4;
    try t.expect(graph.poolGroups(rows) >= stock_pool);
    try t.expectEqualSlices(bool, &poolWrites(pos0, rows, stock_pool), &poolWrites(pos0, rows, graph.poolGroups(rows)));
    // scores and select: the immediate pass scores and runs the fast select only past 512 complete blocks
    const complete_max = (pos0 + rows) / 4;
    const stock_sparse = complete_max > ld.index_top;
    try t.expectEqual(stock_sparse, bucket > 0);
    if (stock_sparse) {
        try t.expect(complete_max <= nb_max);
        const cols = graph.scoreColumns(bucket, nb_max);
        try t.expect(cols >= (complete_max + 63) / 64);
        try t.expectEqualSlices(bool, &scoreCols(pos0, rows, (complete_max + 63) / 64), &scoreCols(pos0, rows, cols));
    } else {
        // bucket 0: every row is dense, so emit's dense branch (NKR = pos0 + r + 1, SPR = 0) is fn_qsa_select's
        for (0..rows) |r| try t.expect((pos0 + r + 1) / 4 <= ld.index_top);
    }
    // sparse attention and merge: NS = 65 covers every slice of every row; the immediate NS did too
    const stock_ns = @max((@min(pos0 + rows, 2051) + 31) / 32, 1);
    try t.expect(stock_ns <= graph.slices and graph.slices == ld.max_attn_slices);
    for (0..rows) |r| {
        const end = pos0 + r + 1;
        const nkr = if (end / 4 <= ld.index_top) end else ld.index_idw; // a sparse row has at most 2052 keys
        const used = (nkr + 31) / 32;
        try t.expect(used <= stock_ns and used <= graph.slices);
    }
    // the partials of NS = 65 fit the tile scratch (attn_tile_rows * nq * 65)
    try t.expect(rows <= ld.attn_tile_rows);
}

test "l0 graph: the recorded grids do the immediate work in all 6 buckets, at pos0 % 4 = 0..3 and pos0 2048..2055" {
    const nb_full: usize = 262144 / 4;
    var covered: [graph.buckets][4]bool = @splat(@splat(false));
    for (1..ld.max_verify_rows + 1) |rows| {
        for (0..graph.buckets) |b| {
            const lo_end: usize = if (b == 0) rows else graph.bucket_end[b - 1] + 1;
            const hi_end: usize = graph.bucket_end[b];
            for (0..8) |k| for ([_]usize{ lo_end + k, hi_end -| k }) |pos_end| {
                if (pos_end < rows or graph.kvBucket(pos_end) != @as(u8, @intCast(b))) continue;
                const pos0 = pos_end - rows;
                try checkPass(pos0, rows, nb_full);
                covered[b][pos0 % 4] = true;
            };
        }
        for (2048..2056) |pos0| try checkPass(pos0, rows, nb_full);
        // a 16384-position context: its scratch rows hold 4096 blocks, fewer than bucket 2's 8192
        for (8180..8200) |pos0| if (pos0 + rows <= 16384) try checkPass(pos0, rows, 16384 / 4);
    }
    for (covered) |row| for (row) |seen| try t.expect(seen);
}
