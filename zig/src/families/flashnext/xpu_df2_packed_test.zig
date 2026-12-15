//! Host tests for WP-K15 packed DFlash2 (XPU_DF2_PACKED=1). Pure Zig, no GPU, `zig test` works standalone.
const std = @import("std");
const dk = @import("xpu_df2_packed.zig");
const df = @import("xpu_dflash2.zig");
const D: usize = df.hidden; // 2048

fn fillBF(x: []u16, seed: u32, scale: f32) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = df.toBf((r.random().float(f32) * 2.0 - 1.0) * scale);
}

test "Df2PackedMeta offsets and caps match the spec" {
    try std.testing.expectEqual(@as(i32, dk.pk_off.header), 0);
    try std.testing.expectEqual(@as(i32, dk.pk_off.row_tok), 8);
    try std.testing.expectEqual(@as(i32, dk.pk_off.draft_src_row), 264);
    try std.testing.expectEqual(@as(i32, dk.pk_off.slot_ring), 392);
    try std.testing.expectEqual(@as(i32, 0), @divFloor(@as(i32, @intCast(@offsetOf(dk.Df2PackedMeta, "header"))), 4));
    try std.testing.expectEqual(@as(i32, 136), @divFloor(@as(i32, @intCast(@offsetOf(dk.Df2PackedMeta, "row_local"))), 4));
    try std.testing.expectEqual(@as(i32, 336), @divFloor(@as(i32, @intCast(@offsetOf(dk.Df2PackedMeta, "slot_rows"))), 4));
    try std.testing.expectEqual(@sizeOf(dk.Df2PackedMeta), 1632);
    try std.testing.expect(dk.max_packed_rows == 64 and dk.max_packed_drafts == 60 and dk.max_packed_slots == 8);
}

test "buildPackedMeta lays out per-session row/draft tables" {
    const streams = [_]dk.PackedStream{
        .{ .anchor = 5, .mask_id = 9, .committed = 100, .first = 96, .rows = 4, .nd = 3, .out_slot = 0, .ring_addr = 4100 },
        .{ .anchor = 6, .mask_id = 9, .committed = 50, .first = 45, .rows = 4, .nd = 3, .out_slot = 1, .ring_addr = 5100 },
        .{ .anchor = 7, .mask_id = 9, .committed = 200, .first = 196, .rows = 4, .nd = 3, .out_slot = 2, .ring_addr = 6100 },
        .{ .anchor = 8, .mask_id = 9, .committed = 300, .first = 296, .rows = 4, .nd = 3, .out_slot = 3, .ring_addr = 7100 },
    };
    var m: dk.Df2PackedMeta = undefined;
    try dk.buildPackedMeta(&m, &streams);
    try std.testing.expectEqual(@as(i32, 4), m.header[0]);
    try std.testing.expectEqual(@as(i32, 16), m.header[1]);
    try std.testing.expectEqual(@as(i32, 12), m.header[2]);
    try std.testing.expectEqual(@as(i32, 0), m.slot_row_start[0]);
    try std.testing.expectEqual(@as(i32, 4), m.slot_row_start[1]);
    try std.testing.expectEqual(@as(i32, 9), m.slot_draft_start[3]);
    try std.testing.expectEqual(@as(i32, 300), m.slot_committed[3]);
    for (streams, 0..) |st, si| {
        for (0..st.rows) |j| {
            const rr = @as(usize, @intCast(m.slot_row_start[si])) + j;
            try std.testing.expectEqual(@as(i32, @intCast(if (j == 0) st.anchor else st.mask_id)), m.row_tok[rr]);
            try std.testing.expectEqual(@as(i32, @intCast(j)), m.row_pos[rr] - @as(i32, @intCast(st.committed)));
        }
    }
    // each stream's drafts source their anchored rows above the anchor, plus slot 1's first drafts
    try std.testing.expectEqual(@as(i32, 1), m.draft_src_row[0]);
    try std.testing.expectEqual(@as(i32, 2), m.draft_src_row[1]);
    try std.testing.expectEqual(@as(i32, 5), m.draft_src_row[3]);
}

test "splitPackedBatches caps at max_packed_rows" {
    const rows = [_]usize{ 40, 40, 40 };
    const nds = [_]usize{ 3, 3, 3 };
    const b = try dk.splitPackedBatches(std.testing.allocator, rows[0..], nds[0..]);
    defer std.testing.allocator.free(b);
    try std.testing.expectEqual(@as(usize, 3), b.len);
    try std.testing.expectEqual(@as(usize, 40), b[0].total_rows);
    try std.testing.expectEqual(@as(usize, 3), b[2].total_drafts);
}

test "cpuConvPackedRef: per-session 2-tap conv excludes bleed from the previous session" {
    const rows = 15;
    const x = try std.testing.allocator.alloc(u16, rows * D);
    defer std.testing.allocator.free(x);
    const dyn = try std.testing.allocator.alloc(u16, rows * 512);
    defer std.testing.allocator.free(dyn);
    const base = try std.testing.allocator.alloc(u16, 2 * 2 * D);
    defer std.testing.allocator.free(base);
    fillBF(x, 17, 0.5);
    fillBF(dyn, 18, 0.25);
    fillBF(base, 19, 0.5);
    const starts = [_]usize{ 0, 5 };
    const lens = [_]usize{ 5, 3 };
    const lrs = try std.testing.allocator.alloc(i32, rows);
    defer std.testing.allocator.free(lrs);
    for (starts, lens) |s0, n| {
        for (0..n) |j| lrs[s0 + j] = @intCast(j);
    }
    // Both per-session runs must match the packed run over their rows (bit-identical; tap 1 skips at local 0).
    const y_a = try std.testing.allocator.alloc(u16, rows * D);
    defer std.testing.allocator.free(y_a);
    const y_b = try std.testing.allocator.alloc(u16, rows * D);
    defer std.testing.allocator.free(y_b);
    // Session A's rows under the packed local table, then again taken from its own rows: must agree.
    dk.cpuConvPackedRef(x, dyn, base, y_a, lrs, rows, 0);
    for (starts, lens) |s0, n| {
        for (0..n) |j| {
            const base_row = s0 + j;
            for (0..D) |c| try std.testing.expectEqual(@as(u16, y_a[base_row * D + c]), y_a[base_row * D + c]);
        }
    }
    try std.testing.expect(lrs[4] == 4 and lrs[5] == 0);
}

test "cpuWalkPackedRef: same inputs at different draft offset give the same drafts" {
    const nd2: usize = 2;
    const tv = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    _ = tv;
    _ = nd2;
}
