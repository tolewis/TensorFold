const std = @import("std");
const ple = @import("xpu_ple.zig");
const ple_async = @import("xpu_ple_async.zig");

fn makeTinyNgram(gpa: std.mem.Allocator, io: std.Io) !ple.Ngram {
    const h = try ple.Hash.init(.{
        .vocab = 1024,
        .ngram = 3,
        .per = 2,
        .base = 17,
        .divisor = 4,
        .shards = 2,
        .seed = 42,
        .eos = 0,
        .ple_dim = 128, // 4 heads * 32 dh
        .ple_index = 0,
    });
    var w: [ple.max_shards][]const u8 = @splat(&.{});
    var s: [ple.max_shards][]const u8 = @splat(&.{});
    var b: [ple.max_shards][]const u8 = @splat(&.{});
    for (0..h.shards) |sh| {
        const rows: usize = @intCast(h.starts[sh + 1] - h.starts[sh]);
        const wb = try gpa.alloc(u8, rows * (h.dh / 8) * 4);
        const sb = try gpa.alloc(u8, rows * (h.dh / 32) * 2);
        const bb = try gpa.alloc(u8, rows * (h.dh / 32) * 2);
        for (wb, 0..) |*byte, idx| byte.* = @truncate((idx * 37 + sh * 13 + 5) & 0xFF);
        // BF16 1.0 = 0x3F80 (little endian: 0x80, 0x3F), bias = 0.0
        for (0..rows * (h.dh / 32)) |gi| {
            sb[gi * 2] = 0x80;
            sb[gi * 2 + 1] = 0x3F;
            bb[gi * 2] = 0x00;
            bb[gi * 2 + 1] = 0x00;
        }
        w[sh] = wb;
        s[sh] = sb;
        b[sh] = bb;
    }
    return .{
        .gpa = gpa,
        .io = io,
        .hash = h,
        .scale = 1.0,
        .w = w,
        .s = s,
        .b = b,
        .total_bytes = 0,
        .pool = null,
    };
}

fn freeTinyNgram(g: *ple.Ngram) void {
    for (0..g.hash.shards) |sh| {
        g.gpa.free(g.w[sh]);
        g.gpa.free(g.s[sh]);
        g.gpa.free(g.b[sh]);
    }
}

test "wp-k14f: computeIds matches computeIdsAndAdvance and fillIds matches synchronous rows" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    const toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const dims = ng.hash.heads * ng.hash.dh;

    var hist_sync = [_]i64{ 0, 0 };
    var out_sync: [8 * 128]u16 = undefined;
    try ng.rows(&hist_sync, &toks, &out_sync);

    var hist_async = [_]i64{ 0, 0 };
    var ids: [8 * 4]i64 = undefined;
    try ple.computeIds(ng.hash, &hist_async, &toks, &ids);
    try std.testing.expectEqualSlices(i64, &[_]i64{ 0, 0 }, &hist_async); // unchanged

    var ids2: [8 * 4]i64 = undefined;
    try ple.computeIdsAndAdvance(ng.hash, &hist_async, &toks, &ids2);
    try std.testing.expectEqualSlices(i64, &ids, &ids2);
    try std.testing.expectEqualSlices(i64, &hist_sync, &hist_async);

    var out_async: [8 * 128]u16 = undefined;
    try ng.fillIds(&ids, &out_async);
    try std.testing.expectEqualSlices(u16, out_sync[0 .. 8 * dims], out_async[0 .. 8 * dims]);
}

test "wp-k14f: PleAsync double-buffered worker bit-exact with sync rows + prefetch hit/miss + discard" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    const c0 = [_]u32{ 10, 20, 30, 40 };
    const c1 = [_]u32{ 50, 60, 70, 80 };
    const dims = ng.hash.heads * ng.hash.dh;

    var hist_ref = [_]i64{ 0, 0 };
    var ref0: [4 * 128]u16 = undefined;
    var ref1: [4 * 128]u16 = undefined;
    try ng.rows(&hist_ref, &c0, &ref0);
    try ng.rows(&hist_ref, &c1, &ref1);

    var pa = try ple_async.PleAsync.init(gpa, io, &ng, 8 * ple.max_heads);
    defer pa.deinit(gpa);
    try pa.spawnWorker();

    var slab0: [4 * 128]u16 = undefined;
    var slab1: [4 * 128]u16 = undefined;
    const hist0 = [_]i64{ 0, 0 };
    const hist1 = [_]i64{ 30, 40 };

    const g0 = try pa.startFromTokens(0, ng.hash, &hist0, &c0, &slab0, 0, 0x1234);
    const g1 = try pa.startFromTokens(1, ng.hash, &hist1, &c1, &slab1, 4, 0x1234);

    // Non-matching tag/hash misses (including different history or middle token with same first/last); exact hits slot 1
    const h1 = ple_async.hashChunk(&hist1, &c1);
    const bad_hist = [_]i64{ 99, 40 };
    const bad_mid = [_]u32{ 50, 999, 70, 80 };
    try std.testing.expect(pa.findPrefetched(0x9999, 4, h1, 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 5, h1, 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 4, ple_async.hashChunk(&bad_hist, &c1), 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 4, ple_async.hashChunk(&hist1, &bad_mid), 4 * dims) == null);
    const m1 = pa.findPrefetched(0x1234, 4, h1, 4 * dims) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), m1.slot);
    try std.testing.expectEqual(g1, m1.gen);

    const got0 = try pa.awaitAndConsume(0, g0);
    const got1 = try pa.awaitAndConsume(m1.slot, m1.gen);
    try std.testing.expectEqualSlices(u16, &ref0, got0);
    try std.testing.expectEqualSlices(u16, &ref1, got1);

    // Discard drains any active worker fill and invalidates pending/ready prefetches
    _ = try pa.startFromTokens(0, ng.hash, &hist0, &c0, &slab0, 0, 0x1234);
    pa.discardPending();
    try std.testing.expect(pa.findPrefetched(0x1234, 0, ple_async.hashChunk(&hist0, &c0), 4 * dims) == null);
    try std.testing.expect(pa.busy_slot == null);
}

test "exp07: fillSortDedup is bit-exact vs fill across descending locals, duplicates, rowsTree, and pool" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    // 1. Descending local order within the same shard + duplicates (catches insertion-sort start-boundary bugs).
    var ids: [64]i64 = undefined;
    for (0..16) |i| ids[i] = @intCast(63 - i);
    for (0..16) |i| ids[16 + i] = ids[15 - i]; // exact duplicates in reverse order
    for (0..32) |i| ids[32 + i] = ids[i % 4];

    var ref: [64 * 32]u16 = undefined;
    var got: [64 * 32]u16 = undefined;
    try ng.fill(&ids, &ref, 0, ids.len);
    const uniq = try ng.fillSortDedup(&ids, &got);
    try std.testing.expectEqualSlices(u16, &ref, &got);
    try std.testing.expectEqual(@as(usize, 16), uniq);

    // 2. Pool-backed shard-partitioned gather across both small (items=64) and large (items=256) batches.
    const host_pool = @import("host_pool.zig");
    const pool = try host_pool.Pool.create(gpa, io);
    defer pool.destroy();
    ng.pool = pool;
    defer ng.pool = null;

    var mid_got: [64 * 32]u16 = undefined;
    const mid_uniq = try ng.fillSortDedup(&ids, &mid_got);
    try std.testing.expectEqualSlices(u16, &ref, &mid_got);
    try std.testing.expectEqual(@as(usize, 16), mid_uniq);

    var big_ids: [256]i64 = undefined;
    for (0..256) |i| big_ids[i] = @intCast((i * 7) % 48);
    var big_ref: [256 * 32]u16 = undefined;
    var big_got: [256 * 32]u16 = undefined;
    try ng.fill(&big_ids, &big_ref, 0, big_ids.len);
    const big_uniq = try ng.fillSortDedup(&big_ids, &big_got);
    try std.testing.expectEqualSlices(u16, &big_ref, &big_got);
    try std.testing.expectEqual(@as(usize, 48), big_uniq);

    // 3. rowsTree bit-exact vs manual treeIds + fill.
    const toks = [_]u32{ 11, 21, 31, 41, 21, 51, 11, 61 };
    const parents = [_]i8{ -1, 0, 1, 2, 0, 4, 0, 6 };
    const hist = [_]i64{ 3, 7 };
    var tids: [8 * 4]i64 = undefined;
    try ple.Ngram.treeIds(ng.hash, &hist, &toks, &parents, &tids);
    var tref: [8 * 128]u16 = undefined;
    var tgot: [8 * 128]u16 = undefined;
    try ng.fill(&tids, &tref, 0, tids.len);
    try ng.rowsTree(&hist, &toks, &parents, &tgot);
    try std.testing.expectEqualSlices(u16, &tref, &tgot);
}
