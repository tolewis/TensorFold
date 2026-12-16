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
    @memset(lrs, 0);
    for (starts, lens) |s0, n| {
        for (0..n) |j| lrs[s0 + j] = @intCast(j);
    }
    const y_packed = try std.testing.allocator.alloc(u16, 8 * D);
    defer std.testing.allocator.free(y_packed);
    dk.cpuConvPackedRef(x[0 .. 8 * D], dyn[0 .. 8 * D / 4], base, y_packed, lrs[0..8], 8, 0);

    // Run Session B (rows 5..8) completely isolated from Session A (rows 0..5) and prove 100% bit-exactness!
    const lrs_b = [_]i32{ 0, 1, 2 };
    const y_solo_b = try std.testing.allocator.alloc(u16, 3 * D);
    defer std.testing.allocator.free(y_solo_b);
    dk.cpuConvPackedRef(x[5 * D .. 8 * D], dyn[5 * 512 .. 8 * 512], base, y_solo_b, &lrs_b, 3, 0);
    try std.testing.expectEqualSlices(u16, y_solo_b, y_packed[5 * D .. 8 * D]);
}

test "cpuWalkPackedRef: same inputs at different draft offset give bit-identical drafts and probabilities" {
    const gpa = std.testing.allocator;
    const vocab: usize = 32;
    const rank: usize = 256;
    const topk: usize = 16;
    const nd: usize = 4;
    const total_d: usize = 7; // stream A: 3 drafts at 0..3; stream B: 4 drafts at 3..7

    const pcb = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(pcb);
    const scb = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(scb);
    const hid = try gpa.alloc(u16, total_d * rank);
    defer gpa.free(hid);
    fillBF(pcb, 101, 0.25);
    fillBF(scb, 102, 0.25);
    fillBF(hid, 103, 0.5);

    var tv: [total_d * topk]f32 = undefined;
    var ti: [total_d * topk]i32 = undefined;
    for (0..total_d) |d_idx| {
        for (0..topk) |k| {
            tv[d_idx * topk + k] = @as(f32, @floatFromInt(16 - k)) * 0.1 + @as(f32, @floatFromInt(d_idx % 3)) * 0.05;
            ti[d_idx * topk + k] = @intCast((k * 2 + 1) % vocab);
        }
    }

    var id_packed: [nd]i32 = undefined;
    var prob_packed: [nd]f32 = undefined;
    dk.cpuWalkPackedRef(&tv, &ti, hid, pcb, scb, 3, nd, 5, vocab, .{ .id = &id_packed, .prob = &prob_packed });

    var id_solo: [nd]i32 = undefined;
    var prob_solo: [nd]f32 = undefined;
    dk.cpuWalkPackedRef(tv[3 * topk ..], ti[3 * topk ..], hid[3 * rank ..], pcb, scb, 0, nd, 5, vocab, .{ .id = &id_solo, .prob = &prob_solo });

    try std.testing.expectEqualSlices(i32, &id_solo, &id_packed);
    try std.testing.expectEqualSlices(f32, &prob_solo, &prob_packed);
}

test "cpuConvResNormPackedRef: subgroup-coalesced conv(side=1)+res+norm isolates sessions bit-for-bit" {
    const gpa = std.testing.allocator;
    const rows: usize = 8; // session A: 0..5, session B: 5..8
    const ao = try gpa.alloc(u16, rows * D);
    defer gpa.free(ao);
    const dyn = try gpa.alloc(u16, rows * 512);
    defer gpa.free(dyn);
    const base = try gpa.alloc(u16, 4 * D);
    defer gpa.free(base);
    const nw = try gpa.alloc(u16, D);
    defer gpa.free(nw);
    const x_init = try gpa.alloc(u16, rows * D);
    defer gpa.free(x_init);
    fillBF(ao, 31, 0.5);
    fillBF(dyn, 32, 0.25);
    fillBF(base, 33, 0.5);
    fillBF(nw, 34, 1.0);
    fillBF(x_init, 35, 0.5);

    // Subgroup block-read channel layout maps every lane in subgroup sg to conv group g0 + j.
    for (0..16) |sg| {
        for (0..8) |j| {
            for (0..16) |lane| {
                const c = sg * 128 + j * 16 + lane;
                try std.testing.expectEqual(sg * 8 + j, c / 16);
            }
        }
    }

    const lrs = [_]i32{ 0, 1, 2, 3, 4, 0, 1, 2 };
    const x_packed = try gpa.dupe(u16, x_init);
    defer gpa.free(x_packed);
    const h_packed = try gpa.alloc(u16, rows * D);
    defer gpa.free(h_packed);
    dk.cpuConvResNormPackedRef(ao, dyn, base, &lrs, x_packed, nw, h_packed, rows, 1e-6);

    const lrs_b = [_]i32{ 0, 1, 2 };
    const x_solo_b = try gpa.dupe(u16, x_init[5 * D .. 8 * D]);
    defer gpa.free(x_solo_b);
    const h_solo_b = try gpa.alloc(u16, 3 * D);
    defer gpa.free(h_solo_b);
    dk.cpuConvResNormPackedRef(ao[5 * D .. 8 * D], dyn[5 * 512 .. 8 * 512], base, &lrs_b, x_solo_b, nw, h_solo_b, 3, 1e-6);

    try std.testing.expectEqualSlices(u16, x_solo_b, x_packed[5 * D .. 8 * D]);
    try std.testing.expectEqualSlices(u16, h_solo_b, h_packed[5 * D .. 8 * D]);

    // Conv part of side=1 matches cpuConvPackedRef(..., which=1) bit-for-bit on residual x_packed.
    const y_conv1 = try gpa.alloc(u16, rows * D);
    defer gpa.free(y_conv1);
    dk.cpuConvPackedRef(ao, dyn, base, y_conv1, &lrs, rows, 1);
    for (0..rows * D) |i| {
        const expected = df.toBf(df.rbf(df.bfVal(x_init[i]) + df.bfVal(y_conv1[i])));
        try std.testing.expectEqual(expected, x_packed[i]);
    }
}

test "cpuWalkPackedRef: deterministic lowest-id tie-break and invalid pred/cand/NaN guards" {
    const gpa = std.testing.allocator;
    const vocab: usize = 16;
    const rank: usize = 256;
    const topk: usize = 16;

    const pcb = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(pcb);
    const scb = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(scb);
    const hid = try gpa.alloc(u16, 2 * rank);
    defer gpa.free(hid);
    @memset(pcb, 0);
    @memset(scb, 0);
    @memset(hid, 0);

    // Step 0: tie between candidate ids 9 and 3 (both score 2.0), plus NaN and out-of-vocab entries.
    // Deterministic lowest-id tie-break must pick 3.
    var tv: [2 * topk]f32 = @splat(-std.math.inf(f32));
    var ti: [2 * topk]i32 = @splat(-1);
    tv[0] = std.math.nan(f32);
    ti[0] = 1;
    tv[1] = 2.0;
    ti[1] = 9;
    tv[2] = 2.0;
    ti[2] = 3;
    tv[3] = 5.0;
    ti[3] = 99; // out of vocab, ignored

    // Step 1: all invalid -> falls back to prev with prob 0.
    var out_id: [2]i32 = undefined;
    var out_p: [2]f32 = undefined;
    dk.cpuWalkPackedRef(&tv, &ti, hid, pcb, scb, 0, 2, 4, vocab, .{ .id = &out_id, .prob = &out_p });
    try std.testing.expectEqual(@as(i32, 3), out_id[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out_p[0], 1e-6);
    try std.testing.expectEqual(@as(i32, 3), out_id[1]);
    try std.testing.expectEqual(@as(f32, 0.0), out_p[1]);

    // Out-of-vocab anchor stays safe and emits prob 0.
    dk.cpuWalkPackedRef(&tv, &ti, hid, pcb, scb, 0, 1, 999, vocab, .{ .id = out_id[0..1], .prob = out_p[0..1] });
    try std.testing.expectEqual(@as(i32, 999), out_id[0]);
    try std.testing.expectEqual(@as(f32, 0.0), out_p[0]);
}
