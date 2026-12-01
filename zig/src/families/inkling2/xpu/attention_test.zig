//! Host-only Mini window, ring and dispatch geometry checks for the XPU attention; no Level Zero import.
const std = @import("std");
const p = @import("attention_plan.zig");
const t = std.testing;

test "inkling2 xpu int8 cache refuses a segment offset" {
    const segs = [_]p.Seg{ .{ .row0 = 0, .n = 4, .p0 = 0, .off = 0 }, .{ .row0 = 0, .n = 4, .p0 = 4, .off = 128 } };
    try p.checkSegs(segs[0..1], true);
    try p.checkSegs(&segs, false);
    try t.expectError(error.Inkling2Int8SegmentOffset, p.checkSegs(&segs, true));
}

test "inkling2 xpu ring and window boundaries" {
    try t.expectEqual(@as(usize, 24), @sizeOf(p.Seg));
    try t.expectEqual(@as(u32, 1024), p.ringFor(1024, 1));
    try t.expectEqual(@as(u32, 1088), p.ringFor(1024, 2));
    try t.expectEqual(@as(u32, 3072), p.Layer.sliding(1024, 2048).ring);
    const l = p.Layer.sliding(1024, 1);
    try t.expectEqual(@as(u32, 17), p.slotsFor(l, 1048576));
    try t.expectEqual(@as(?usize, 15), p.partialSlot(l, 15, 1023));
    try t.expectEqual(@as(?usize, null), p.partialSlot(l, 16, 1023));
    try t.expectEqual(@as(?usize, 16), p.partialSlot(l, 16, 1024));
    try t.expectEqual(@as(?usize, 15), p.partialSlot(l, 31, 2047));
}

test "inkling2 xpu decode and prompt dispatch geometry" {
    p.flash_splits = 0;
    const sl = p.Layer.sliding(1024, 8);
    const sr = p.Rows{ .rows = 8, .last_pos = 4095, .streams = 2 };
    const sd = try p.attend(sr, sl, 17);
    try t.expectEqual(p.Path.decode, sd.path);
    try t.expectEqual([3]u32{ 64, 17, 1 }, sd.grid);
    try t.expectEqual([3]u32{ 192, 1, 1 }, sd.merge_grid);
    try t.expectEqual(@as(u32, 16), sd.threads);
    try t.expectEqual(@as(u32, 64), sd.chunk);
    const gl = p.Layer.global(1048576);
    const one = p.Rows{ .rows = 1, .last_pos = 1048575 };
    const gd = try p.attend(one, gl, 4096);
    try t.expectEqual(p.Path.decode, gd.path);
    try t.expectEqual([3]u32{ 8, 4096, 1 }, gd.grid);
    try t.expectError(error.Inkling2Partials, p.attend(one, gl, 4095));
    try t.expectError(error.Inkling2Heads, p.attend(.{ .rows = 1, .last_pos = 5, .heads = 16 }, gl, 4096));
    const prompt = try p.attend(.{ .rows = 130, .last_pos = 20000 }, gl, 79);
    try t.expectEqual(p.Path.prompt, prompt.path);
    try t.expectEqual([3]u32{ 25, 8, 20 }, prompt.grid); // ceil(130 * 3 / 16) pair tiles, 20 chunks of 1024
    try t.expectEqual(@as(u32, 1024), prompt.chunk);
    try t.expectEqual(@as(u32, 16), prompt.threads);
    try t.expectError(error.Inkling2Path, p.attendAs(.{ .rows = 4, .last_pos = 99, .streams = 2 }, gl, 4096, .prompt));
    try t.expectError(error.Inkling2Path, p.attendAs(.{ .rows = 4, .last_pos = 99 }, sl, 17, .prompt));
}

test "inkling2 xpu int8 K tile bytes: a sliding ring and a global ring" {
    // one head's ring: 128 bytes a position, 2,048 a tile of 16 positions
    try t.expectEqual(@as(usize, 2048), p.kv_tile_bytes);
    for ([_]usize{ 1088, 65536 }) |ring| {
        // head 0, tile 0: dim 0 of position 0 is the first byte, dim 127 of position 15 the last
        try t.expectEqual(@as(usize, 0), p.kCodeOffset(0, 0, 0, ring));
        try t.expectEqual(@as(usize, 2047), p.kCodeOffset(0, 15, 127, ring));
        // dim d of a position sits at (d / 4) * 64 + (p % 16) * 4 + d % 4 inside its tile
        try t.expectEqual(@as(usize, 2048 + 3 * 64 + 5 * 4 + 2), p.kCodeOffset(0, 21, 14, ring));
        try t.expectEqual(@as(usize, 2048 + 7 * 64 + 0 * 4 + 1), p.kCodeOffset(0, 16, 29, ring));
        // head 3 starts after three head rings, and the position wraps at the ring
        try t.expectEqual(@as(usize, 3 * ring * 128 + 2048 + 2 * 64 + 9 * 4 + 3), p.kCodeOffset(3, ring + 25, 11, ring));
        // whole tiles a head: 100 live positions take 112
        try t.expectEqual(@as(usize, 112 * 128), p.kCodeBytes(100));
        try t.expectEqual(@as(usize, 128 * 128), p.kCodeBytes(128));
    }
    // V codes are row-major and scales head-major
    try t.expectEqual(@as(usize, 5 * 1088 * 128 + 7 * 128 + 96), p.vCodeOffset(5, 1088 + 7, 96, 1088));
    try t.expectEqual(@as(usize, (5 * 1088 + 7) * 4), p.kvScaleOffset(5, 1088 + 7, 1088));
}

test "WP-3A: the shared-KV verify grid covers every row's chunks and stays inside the partial slots" {
    // global visits: chunk 256, positions 254..258 (rows 5) straddle the chunk boundary
    const gl = p.Layer.global(1048576);
    const g = try p.sharedGrid(.{ .rows = 5, .last_pos = 258 }, gl, 256);
    try t.expectEqual(p.SharedGrid{ .grid_y = 2, .c_first_min = 0 }, g);
    // a sliding visit: window 1024, chunk 64, positions 1085..1091 (rows 7): the earliest row's first chunk is 0
    const sl = p.Layer.sliding(1024, 8);
    const s = try p.sharedGrid(.{ .rows = 7, .last_pos = 1091 }, sl, 64);
    try t.expectEqual(p.SharedGrid{ .grid_y = 18, .c_first_min = 0 }, s);
    // two rows at 1090..1091: the earliest row's lo is 67, so its first chunk is 1
    const s2 = try p.sharedGrid(.{ .rows = 2, .last_pos = 1091 }, sl, 64);
    try t.expectEqual(p.SharedGrid{ .grid_y = 17, .c_first_min = 1 }, s2);
    // every row's own chunk range lies inside [c_first_min, c_first_min + grid_y - 1], and its slots inside slotsFor
    for ([_]p.Layer{ gl, sl }) |l| {
        const chunk: u32 = l.chunk;
        for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |rows| {
            for ([_]u32{ 0, 1, 63, 64, 254, 255, 256, 1023, 1085, 1091, 4095, 20000 }) |last| {
                if (last + 1 < rows) continue;
                const g2 = try p.sharedGrid(.{ .rows = rows, .last_pos = last }, l, chunk);
                const first_pos = last + 1 - rows;
                const lo_min: u32 = if (l.window > 0 and first_pos + 1 > l.window) first_pos + 1 - l.window else 0;
                try t.expectEqual(@as(u32, if (l.window > 0) lo_min / chunk else 0), g2.c_first_min);
                try t.expectEqual(@as(u32, last / chunk - g2.c_first_min + 1), g2.grid_y);
                try t.expect(g2.grid_y >= 1);
                var r: u32 = 0;
                while (r < rows) : (r += 1) {
                    const pos = first_pos + r;
                    const lo: u32 = if (l.window > 0 and pos + 1 > l.window) pos + 1 - l.window else 0;
                    const first: u32 = if (l.window > 0) lo / chunk else 0;
                    try t.expect(first >= g2.c_first_min);
                    try t.expect(pos / chunk <= g2.c_first_min + g2.grid_y - 1);
                    try t.expect(pos / chunk + 1 - first <= p.slotsFor(l, @as(usize, last) + 1));
                }
            }
        }
    }
    // rows 2..8 at consecutive positions: the shared grid is never wider than the stock row count times the slots
    try t.expectError(error.Inkling2Path, p.sharedGrid(.{ .rows = 1, .last_pos = 9 }, gl, 256));
    try t.expectError(error.Inkling2Path, p.sharedGrid(.{ .rows = 9, .last_pos = 9 }, gl, 256));
}
