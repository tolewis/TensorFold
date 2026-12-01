//! Inkling 2's attention plan without a GPU: tiles, chunks, rings, scratch and the launches a fake driver records.
const std = @import("std");
const cuda = @import("cuda");
const k = @import("kernels.zig");
const t = std.testing;

test "inkling2 kernels: tiles cover each segment's (row, head) pairs, a tile never spans two streams" {
    var out: [16]k.Tile = undefined;
    const segs = [_]k.Seg{ .{ .row0 = 0, .n = 11, .p0 = 0, .off = 0 }, .{ .row0 = 11, .n = 1, .p0 = 900, .off = 1 << 20 } };
    const n = try k.tiles(&segs, 6, &out);
    try t.expectEqual(@as(usize, 3), n);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 0 }, out[0]);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 64 }, out[1]);
    try t.expectEqual(k.Tile{ .seg = 1, .m0 = 0 }, out[2]);
    try t.expectError(error.TooManyTiles, k.tiles(&segs, 6, out[0..2]));
    try t.expectEqual(@as(usize, 192), k.tileCount(2048, 6));
}

test "inkling2 kernels: chunks and scratch at the context targets (1M x 1 and 8 x 128K)" {
    try t.expectEqual(@as(u32, 64), k.chunks(1048575, k.global_chunk));
    try t.expectEqual(@as(u32, 8), k.chunks(131071, k.global_chunk));
    try t.expectEqual(@as(u32, 4), k.chunks(1023, k.sliding_chunk));
    // one decode row at 1M on a rank of 24 heads: 64 chunks of partials, 3.2 MiB
    try t.expectEqual(@as(usize, 24 * 64 * 520), k.partialBytes(1, 24, 64));
    // a 2,048-row prompt chunk at 1M depth: 1.6 GB of partials, 100 MiB of table
    try t.expectEqual(@as(usize, 1635778560), k.partialBytes(2048, 24, 64));
    try t.expectEqual(@as(usize, 100663296), k.tableBytes(2048, 24));
    const s = k.Layer.sliding(1024, 2048);
    try t.expectEqual(@as(u32, 3072), s.ring);
    try t.expect(s.ring % k.tile_keys == 0 and s.ring >= 1024 + 2048 - 1);
    try t.expectEqual(@as(u32, 1048576), k.Layer.global(1048576).ring);
    try t.expectEqual(@as(u32, 131136), k.Layer.global(131073).ring);
}

test "inkling2 kernels: the loader type-checks in a build with kernels" {
    _ = &k.Kernels.load;
    _ = &k.Kernels.unload;
}

const Fake = struct {
    var grids: [8][3]u32 = undefined;
    var blocks: [8]u32 = undefined;
    var shared: [8]u32 = undefined;
    var count: usize = 0;
    /// The merge's (heads, window, chunk, c0, chunks, subs) and tf_ink2_attn8_mw's (heads, kv_heads, ring, window,
    /// chunk, chunks, scale bits, split, pgs): their last launch's integer arguments.
    var merge: [6]i32 = undefined;
    var mw: [9]i32 = undefined;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sh: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        const i = @intFromPtr(f) - 1;
        grids[i] = .{ gx, gy, gz };
        blocks[i] = bx;
        shared[i] = sh;
        count += 1;
        const p = params.?;
        if (i + 1 == merge_fn) for (&merge, 6..) |*v, j| {
            v.* = @as(*const i32, @ptrCast(@alignCast(p[j].?))).*;
        };
        if (i + 1 == mw_fn) for (&mw, 8..) |*v, j| {
            v.* = @as(*const i32, @ptrCast(@alignCast(p[j].?))).*;
        };
        return 0;
    }
};

/// Fake function handles: the launch records by handle (1-based).
const merge_fn = 4;
const mw_fn = 6;
const attn8_fn = 7;
const db8_fn = 5;

fn fakeKernels(d: *cuda.Driver) k.Kernels {
    const of = struct {
        fn f(drv: *const cuda.Driver, i: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(i) };
        }
    }.f;
    return .{ .mod = .{ .d = d, .handle = null }, .pmod = .{ .d = d, .handle = null }, .prep = of(d, 1), .rel_table = of(d, 2), .attn = of(d, 3), .attn_fold = of(d, 3), .attn_prompt = of(d, 3), .merge = of(d, merge_fn), .attn8_db = of(d, db8_fn), .attn8_mw = of(d, mw_fn), .attn8 = of(d, attn8_fn), .prep8 = of(d, 1), .attn_fold8 = of(d, 8), .attn_prompt8 = of(d, 8), .attn_slide = of(d, 8), .attn_slide8 = of(d, 8), .attn_db = of(d, 8) };
}

test "inkling2 kernels: one decode row at 1M splits 64 chunks into sub-chunks for each of a rank's 4 key heads" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const kern = fakeKernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const r: k.Rows = .{ .rows = 1, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 1048575 };
    const l = k.Layer.global(1048576);
    try k.prep(&kern, s, r, l, .{ .qk_clip = 22.6, .rel_clip = 8, .floor = 128000, .alpha = 0.1, .eps = 1e-6 }, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, .{ .k = 0, .v = 0 });
    try k.relTable(&kern, s, r, 0, 0, 0);
    const all = 24 * 64 * k.subs;
    try k.attend(&kern, s, r, l, 64, all, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0);
    try t.expectError(error.Inkling2Partials, k.attend(&kern, s, r, l, 63, all, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0));
    try t.expectEqual(@as(usize, 4), Fake.count);
    try t.expectEqual([3]u32{ 1, 32, 1 }, Fake.grids[0]);
    try t.expectEqual([3]u32{ 24, 1, 1 }, Fake.grids[1]);
    // bf16 caches split through tf_ink2_attn_db (TF_INKLING2_ATTN_DB unset: on), z blocks about two waves of the
    // call's 4 (tile, key head) pairs (TF_INKLING2_GLOBAL_ZCAP unset): each takes every 48th of the 1,024 sub-chunks
    try t.expectEqual([3]u32{ 1, 4, 48 }, Fake.grids[7]);
    try t.expectEqual([3]u32{ 24, 1, 1 }, Fake.grids[3]);
    try t.expectEqual([4]u32{ 32, 128, 128, 128 }, .{ Fake.blocks[0], Fake.blocks[1], Fake.blocks[7], Fake.blocks[3] });
    try t.expectEqual([4]u32{ 0, 0, 2 * 2 * 64 * 136 * 2, 0 }, .{ Fake.shared[0], Fake.shared[1], Fake.shared[7], Fake.shared[3] });
    // too few partials for every sub-chunk: one block a chunk, its sub-chunks folded inside
    try k.attend(&kern, s, r, l, 64, all - 1, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 1, 4, 64 }, Fake.grids[2]);
    try t.expectEqual(@as(u32, k.prompt_threads), Fake.blocks[2]);
    try t.expectEqual(@as(u32, 98304), Fake.shared[2]);
    // two streams' rows keep the fold kernel; a 2,048-row prompt call takes 96 blocks of 128 pairs a key head
    var two = r;
    two.streams = 2;
    try k.attend(&kern, s, two, l, 64, all - 1, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0);
    try t.expectEqual(@as(u32, 128), Fake.blocks[2]);
    try t.expectEqual(@as(u32, 0), Fake.shared[2]);
    var prompt = r;
    prompt.rows = 2048;
    try k.attend(&kern, s, prompt, l, 64, 2048 * 24 * 64, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 96, 4, 64 }, Fake.grids[2]);
    try t.expect(!k.split(.{ .rows = 65, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 7, .last_pos = 100 }, 1, 1 << 30));
}

test "inkling2 kernels: a stream's caches are 256 bytes a key head and token" {
    try t.expectEqual(@as(usize, 1048576 * 4 * 256), k.Layer.global(1048576).cacheBytes(4));
    try t.expectEqual(k.Layer.sliding(1024, 2048).cacheBytes(4), 3072 * 4 * 256);
}

test "inkling2 kernels: sliding partials are a row's window at any depth, a tile's launch a fixed chunk count" {
    const sl = k.Layer.sliding(1024, 1);
    try t.expectEqual(@as(u32, 5), k.slotsFor(sl, 1048576)); // keys pos-1023..pos touch at most 5 chunks of 256
    try t.expectEqual(@as(u32, 6), k.tileChunks(6, sl)); // a tile's 12 rows and their windows: 6 chunks
    try t.expectEqual(@as(u32, 64), k.slotsFor(k.Layer.global(1048576), 1048576));
    try t.expectEqual(@as(u32, 8), k.slotsFor(k.Layer.global(131072), 131072));
}

/// A call's sliding stores as tf_ink2_attn makes them: each slot the merge reads once; returns the old strays.
fn slidingStores(a: std.mem.Allocator, p0: usize, n: usize, group: u32) !usize {
    const l = k.Layer.sliding(1024, 2048);
    const stride: usize = k.slotsFor(l, 1); // 5 below 81,920: a stray store lands on a neighbour (row, head)'s slots
    const count = try a.alloc(u8, n * group * stride);
    defer a.free(count);
    @memset(count, 0);
    var tl: [256]k.Tile = undefined;
    const segs = [_]k.Seg{.{ .row0 = 0, .n = @intCast(n), .p0 = @intCast(p0), .off = 0 }};
    var stray: usize = 0;
    for (tl[0..try k.tiles(&segs, group, &tl)]) |tile| {
        const m0: usize = @intCast(tile.m0);
        const m_last = @min(m0 + 63, n * group - 1);
        const first = p0 + m0 / group;
        const hi = p0 + m_last / group;
        for (0..k.tileChunks(group, l)) |z| {
            const c = k.tileChunk(l, first, z);
            if (c * l.chunk > hi or c * l.chunk + l.chunk - 1 < (first + 1) -| l.window) continue;
            for (m0..m_last + 1) |mr| {
                const pos = p0 + mr / group;
                const raw = @as(isize, @intCast(c)) - @as(isize, @intCast(((pos + 1) -| l.window) / l.chunk));
                if (raw < 0 or raw >= stride) stray += 1;
                const s = k.partialSlot(l, c, pos) orelse continue;
                try t.expect(s < stride);
                count[mr * stride + s] += 1;
            }
        }
    }
    for (0..n * group) |mr| {
        const pos = p0 + mr / group;
        const read = pos / l.chunk - ((pos + 1) -| l.window) / l.chunk + 1; // the merge folds slots 0..read-1
        for (0..stride) |s| try t.expectEqual(@as(u8, @intFromBool(s < read)), count[mr * stride + s]);
    }
    return stray;
}

test "inkling2 kernels: sliding stores stay in their own slots for windows that straddle a chunk edge" {
    const a = t.allocator;
    // the drafted check's long text: 8-row windows at 2,296..2,302 (a window's first keys cross chunk 5's edge)
    try t.expectEqual(@as(usize, 0), try slidingStores(a, 2295, 8, 6));
    try t.expect(try slidingStores(a, 2300, 8, 6) > 0);
    try t.expect(try slidingStores(a, 2296, 8, 6) > 0);
    // Small's 6 query heads a key head at TP=2, Mini's 3 (24 over 8 key heads)
    for ([_]u32{ 6, 3 }) |group| {
        var p0: usize = 0;
        while (p0 < 4400) : (p0 += 1) for (1..9) |n| {
            _ = try slidingStores(a, p0, n, group);
        };
        for ([_]usize{ 0, 2048, 4096 }) |at| _ = try slidingStores(a, at, 2048, group);
    }
}

test "inkling2 kernels: Mini's 8 key heads launch a group of 3; heads that do not split are refused, nothing launched" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const kern = fakeKernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const cfg: k.Prep = .{ .qk_clip = 22.6, .rel_clip = 8, .floor = 8192, .alpha = 0.1, .eps = 1e-6 };
    const l = k.Layer.global(1048576);
    var r: k.Rows = .{ .rows = 2048, .heads = 24, .kv_heads = 8, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 0, .last_pos = 1048575 };
    Fake.count = 0;
    try k.prep(&kern, s, r, l, cfg, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, .{ .k = 0, .v = 0 });
    try t.expectEqual([3]u32{ 2048, 40, 1 }, Fake.grids[0]); // 24 q heads, 8 k and 8 v heads a row
    // a 2,048-row prompt call: 2,048 x 3 pairs a key head in blocks of 128
    try k.attend(&kern, s, r, l, 64, 0, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 48, 8, 64 }, Fake.grids[2]);
    try t.expectEqual(@as(u32, 6), k.tileChunks(3, k.Layer.sliding(1024, 1))); // a tile's 21 rows and their windows
    try t.expectEqual(@as(usize, 96), k.tileCount(2048, 3));
    const counted = Fake.count;
    for ([_][2]u32{ .{ 24, 5 }, .{ 24, 0 }, .{ 0, 8 } }) |h| {
        r.heads = h[0];
        r.kv_heads = h[1];
        try t.expectError(error.Inkling2Heads, k.prep(&kern, s, r, l, cfg, .{ 0, 0, 0, 0 }, .{ 0, 0 }, 0, 0, .{ .k = 0, .v = 0 }));
        try t.expectError(error.Inkling2Heads, k.attend(&kern, s, r, l, 64, 0, 0, .{ .k = 0, .v = 0 }, 0, 0, 0, 0, 0, 0));
    }
    try t.expectEqual(counted, Fake.count);
}

test "inkling2 kernels: TF_INKLING2_ATTN8_FAST reads 0..3, anything else is off" {
    try t.expectEqual(@as(u8, 0), k.parseFast(null));
    for ([_][*:0]const u8{ "0", "1", "2", "3" }, 0..) |e, i| try t.expectEqual(@as(u8, @intCast(i)), k.parseFast(e));
    for ([_][*:0]const u8{ "4", "9", "-1", "", "x", "256" }) |e| try t.expectEqual(@as(u8, 0), k.parseFast(e));
}

test "inkling2 kernels: tf_ink2_attn8_mw's geometry for Mini (24 heads over 8 key heads)" {
    try t.expectEqual(@as(u32, 14592), k.fast_shared); // under 16 KiB: no K/V tile
    const slide = k.Layer.sliding(1024, 4096);
    try t.expectEqual(@as(u32, 5120), slide.ring);
    try t.expectEqual(@as(u32, 17), k.slotsFor(k.fastSliding(slide), 1)); // a row's 1,024 keys touch 17 chunks of 64
    try t.expectEqual(@as(u32, 18), k.fastSlideZ(3, slide)); // 8 pairs: 3 rows apart at most, so 18 chunks
    try t.expectEqual(@as(u32, 18), k.fastSlideZ(6, slide));
    try t.expectEqual(@as(u32, 16384), k.fastSliding(k.Layer.global(262144)).chunk); // global layers keep their chunks
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }, [_]u32{ 1, 1, 2, 2, 2, 3, 3, 3 }) |rows, pgs| try t.expectEqual(pgs, k.fastPairBlocks(rows, 3));
    try t.expectEqual(@as(u32, 6), k.fastPairBlocks(8, 6));
    try t.expectEqual(@as(u32, 8), k.fastPairBlocks(64, 3)); // never past a tile's 64 pairs
}

fn resetFake() void {
    Fake.count = 0;
    for (&Fake.grids) |*g| g.* = .{ 0, 0, 0 };
    Fake.merge = @splat(-1);
    Fake.mw = @splat(-1);
}

test "inkling2 kernels: TF_INKLING2_ATTN8_FAST takes fp8 decode calls of 1..8 rows to tf_ink2_attn8_mw by mode" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const kern = fakeKernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const saved = k.fast_mode;
    defer k.fast_mode = saved;
    const fp8: k.Cache = .{ .k = 1, .v = 2, .ks = 3, .vs = 4 };
    const glob = k.Layer.global(263168); // Popeye's context (P0 audit: 17 chunks)
    const slide = k.Layer.sliding(1024, 4096);
    // Mini's partials at 263,168 (mini_model.scratch): a 4,096-row prompt's chunks or 64 split rows' sub-chunks
    const stride_full = k.slotsFor(glob, 263168);
    try t.expectEqual(@as(u32, 17), stride_full);
    const entries = @max(4096 * 24 * @max(k.slotsFor(slide, 263168), stride_full), k.split_rows * 24 * stride_full * k.subs);
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }) |rows| for (0..4) |mode| {
        k.fast_mode = @intCast(mode);
        const pgs = k.fastPairBlocks(rows, 3);
        const r: k.Rows = .{ .rows = rows, .heads = 24, .kv_heads = 8, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 125000 + rows - 1 };
        // global: a split call (272 sub-chunk slots a row and head), z blocks as tf_ink2_attn8's (GLOBAL_ZCAP unset: 24)
        resetFake();
        try k.attend(&kern, s, r, glob, stride_full, entries, 0, fp8, 0, 0, 0, 0, 0, 0);
        try t.expectEqual(@as(usize, 2), Fake.count);
        try t.expectEqual([6]i32{ 24, 0, 16384, 0, 272, 16 }, Fake.merge);
        if (rows <= 8 and (mode == 1 or mode == 2)) {
            try t.expectEqual([3]u32{ pgs, 8, 24 }, Fake.grids[mw_fn - 1]);
            try t.expectEqual(@as(u32, 128), Fake.blocks[mw_fn - 1]);
            try t.expectEqual(@as(u32, 0), Fake.shared[mw_fn - 1]); // static shared memory only
            try t.expectEqual([6]i32{ 24, 8, 263168, 0, 16384, 272 }, Fake.mw[0..6].*);
            try t.expectEqual([2]i32{ 1, @intCast(pgs) }, Fake.mw[7..9].*);
        } else {
            try t.expectEqual([3]u32{ 1, 8, 24 }, Fake.grids[attn8_fn - 1]);
        }
        // sliding: 64-key chunks, 17 slots a row and head, 18 z blocks
        resetFake();
        try k.attend(&kern, s, r, slide, k.slotsFor(slide, 263168), entries, 0, fp8, 0, 0, 0, 0, 0, 0);
        try t.expectEqual(@as(usize, 2), Fake.count);
        if (rows <= 8 and (mode == 1 or mode == 3)) {
            try t.expectEqual([3]u32{ pgs, 8, 18 }, Fake.grids[mw_fn - 1]);
            try t.expectEqual([6]i32{ 24, 8, 5120, 1024, 64, 17 }, Fake.mw[0..6].*);
            try t.expectEqual([2]i32{ 0, @intCast(pgs) }, Fake.mw[7..9].*);
            try t.expectEqual([6]i32{ 24, 1024, 64, 0, 17, 1 }, Fake.merge);
        } else {
            try t.expectEqual([3]u32{ 1, 8, 6 }, Fake.grids[attn8_fn - 1]);
            try t.expectEqual([6]i32{ 24, 1024, 256, 0, 5, 1 }, Fake.merge);
        }
    };
    k.fast_mode = 1;
    const one: k.Rows = .{ .rows = 1, .heads = 24, .kv_heads = 8, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 40000 };
    // bf16 caches never take it
    resetFake();
    try k.attend(&kern, s, one, slide, 5, entries, 0, .{ .k = 1, .v = 2 }, 0, 0, 0, 0, 0, 0);
    try k.attend(&kern, s, one, glob, stride_full, entries, 0, .{ .k = 1, .v = 2 }, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 0, 0, 0 }, Fake.grids[mw_fn - 1]);
    // a sliding call without 17 slots a row and head keeps tf_ink2_attn8 and its 5
    resetFake();
    try k.attend(&kern, s, one, slide, 5, 24 * 16, 0, fp8, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 0, 0, 0 }, Fake.grids[mw_fn - 1]);
    try t.expectEqual([3]u32{ 1, 8, 6 }, Fake.grids[attn8_fn - 1]);
    try t.expectEqual([6]i32{ 24, 1024, 256, 0, 5, 1 }, Fake.merge);
    // too few partials for a split global call: the prompt kernel, as before
    resetFake();
    try k.attend(&kern, s, one, glob, stride_full, 24 * 272 - 1, 0, fp8, 0, 0, 0, 0, 0, 0);
    try t.expectEqual([3]u32{ 0, 0, 0 }, Fake.grids[mw_fn - 1]);
}

/// The blocks of a fast call over one stream's `n` rows at p0.. as tf_ink2_attn8_mw runs them (8 pairs a block,
/// fastSlideZ chunks or every sub-chunk slot), each pair's stores counted at its slots; returns the slots a row and head.
fn fastStores(a: std.mem.Allocator, l: k.Layer, p0: usize, n: usize, group: u32) !void {
    const sliding = l.window > 0;
    const slots_rh: usize = if (sliding) k.slotsFor(k.fastSliding(l), 1) else k.slotsFor(l, p0 + n) * k.subs;
    const count = try a.alloc(u8, n * group * slots_rh);
    defer a.free(count);
    @memset(count, 0);
    var tl: [8]k.Tile = undefined;
    const segs = [_]k.Seg{.{ .row0 = 0, .n = @intCast(n), .p0 = @intCast(p0), .off = 0 }};
    const fl = k.fastSliding(l);
    const zn: usize = if (sliding) k.fastSlideZ(group, l) else slots_rh;
    for (tl[0..try k.tiles(&segs, group, &tl)]) |tile| for (0..k.fastPairBlocks(@intCast(n), group)) |pg| {
        const end = @min(n * group, @as(usize, @intCast(tile.m0)) + k.tile_pairs);
        const m0 = @as(usize, @intCast(tile.m0)) + pg * k.fast_pairs;
        if (m0 >= end) continue;
        const np = @min(k.fast_pairs, end - m0);
        const tile_hi = p0 + (m0 + np - 1) / group;
        const tile_lo = if (sliding) (p0 + m0 / group + 1) -| l.window else 0;
        for (0..zn) |zb| {
            const c = if (sliding) tile_lo / fl.chunk + zb else zb / k.subs;
            const sub = if (sliding) 0 else zb % k.subs;
            const b_lo = c * fl.chunk + sub * k.global_sub;
            const b_hi = b_lo + (if (sliding) fl.chunk else k.global_sub) - 1;
            if (b_lo > tile_hi or b_hi < tile_lo) continue;
            for (m0..m0 + np) |mp| {
                const slot = k.fastSlot(l, c, sub, p0 + mp / group) orelse continue;
                try t.expect(slot < slots_rh); // never past the row and head's slots, so never past part_o
                count[mp * slots_rh + slot] += 1;
            }
        }
    };
    // every slot tf_ink2_merge folds holds exactly one store, every other none
    for (0..n * group) |mp| {
        const pos = p0 + mp / group;
        for (0..slots_rh) |slot| {
            const read = if (sliding) slot < pos / fl.chunk - ((pos + 1) -| l.window) / fl.chunk + 1 else blk: {
                const c = slot / k.subs;
                break :blk c <= pos / l.chunk and slot % k.subs <= @min(k.subs - 1, (pos - c * l.chunk) / k.global_sub);
            };
            try t.expectEqual(@as(u8, @intFromBool(read)), count[mp * slots_rh + slot]);
        }
    }
}

test "inkling2 kernels: tf_ink2_attn8_mw's sliding chunks store each slot the merge reads once, inside 17" {
    const a = t.allocator;
    const slide = k.Layer.sliding(1024, 4096);
    for ([_]u32{ 3, 6 }) |group| {
        var p0: usize = 0;
        while (p0 < 11000) : (p0 += 1) for (1..9) |n| try fastStores(a, slide, p0, n, group); // short rows, two ring wraps
        for ([_]usize{ 40000, 125000, 262143 - 8 }) |at| for (1..9) |n| try fastStores(a, slide, at, n, group);
    }
}

test "inkling2 kernels: tf_ink2_attn8_mw's split global sub-chunks store each slot the merge reads once" {
    const a = t.allocator;
    const glob = k.Layer.global(262144);
    for ([_]u32{ 3, 6 }) |group| {
        for ([_]usize{ 0, 1, 62, 63, 64, 1023, 1024, 16383, 16384, 39999, 40000, 124999, 125000, 262143 - 8 }) |at|
            for (1..9) |n| try fastStores(a, glob, at, n, group);
    }
}
