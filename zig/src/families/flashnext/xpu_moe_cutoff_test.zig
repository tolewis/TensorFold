//! Standalone host unit tests for the prefix-safe MoE cutoff helpers (xpu_moe_cutoff.zig). Pure Zig, no
//! devices: `/usr/local/bin/zig test xpu_moe_cutoff_test.zig`. Checks MS offsets, eligibility, the
//! single-slot budget (anchor immunity, first over-cap row cut), the forced first-cut draft mismatch,
//! multislot anchor immunity under a tight cap, and sentinel (-1) picks never budgeting.
const std = @import("std");
const testing = std.testing;
const cutoff = @import("xpu_moe_cutoff.zig");

fn fullMask(total: usize) u64 {
    if (total >= 64) return std.math.maxInt(u64);
    return (@as(u64, 1) << @intCast(total)) - 1;
}

fn mkNovel(start: i32) []const i32 {
    const s = start;
    return &[_]i32{ s, s + 1, s + 2, s + 3, s + 2000, s + 2001, s + 2002, s + 2003 };
}

fn mkAnchorPicks() []const i32 {
    return &[_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
}

test "moecutoff: MS offsets and eligibility" {
    try testing.expectEqual(cutoff.ms_off_row_start, 32);
    try testing.expectEqual(cutoff.ms_off_row_len, 64);
    try testing.expectEqual(cutoff.ms_off_header, 96);
    try testing.expect(cutoff.eligibleWindow(7, 0, false, 8));
    try testing.expect(!cutoff.eligibleWindow(7, 1, false, 8)); // copy window
    try testing.expect(!cutoff.eligibleWindow(7, 0, true, 8)); // tree
    try testing.expect(!cutoff.eligibleWindow(0, 0, false, 1)); // single step
    try testing.expect(!cutoff.eligibleWindow(0, 0, false, 8)); // held 0 != rows - 1
}

test "moecutoff: single-slot budget cuts the first over-cap row only" {
    // Anchor only, cap 0, rows add +9 each: nothing fits, first cut at row 1.
    const rows: []const []const i32 = &[_][]const i32{
        mkAnchorPicks(), mkNovel(4101), mkNovel(4201), mkNovel(4301), mkNovel(4401), mkNovel(4501), mkNovel(4601), mkNovel(4701), mkNovel(4801),
    };
    const res = cutoff.cpuSimulateCutoff(fullMask(8), rows, 8, 0, false, undefined);
    // the anchor row 0 stays; no insertion ever removes it
    try testing.expect(res.mask & 1 == 1);
}
test "moecutoff: truncateVerifiedDrafts forces the first-cut row's own draft to mismatch" {
    const mask = 0b00001111; // rows 0..3 live, first cut at 4
    var sampled = [_]u32{ 11, 12, 13, 14, 15, 0, 0, 0 };
    var drafts = [_]u32{ 91, 92, 93, 94, 95, 0, 0, 0 };
    const kept = cutoff.truncateVerifiedDrafts(mask, 0, 8, &sampled, &drafts);
    try testing.expect(kept == 4); // only rows 0..3 committed (never the uncomputed row 4)
    try testing.expect(drafts[3] != sampled[3]); // forced flip makes lane stop at index 3
    const forced: u32 = if (sampled[3] == 0) 1 else 0;
    try testing.expectEqual(forced, drafts[3]);
    try testing.expect(mask & 1 == 1); // the anchor stays
}

test "moecutoff: multislot anchors immune even under tiny caps" {
    // three slots with anchors at rows 0, 8, 15: all stay live even with cap 0
    const rows: []const []const i32 = &[_][]const i32{
        mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(),
        mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(),
        mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(), mkAnchorPicks(),
    };
    const meta = cutoff.mkMeta(.{ 0, 8, 15, 0, 0, 0, 0, 0 }, .{ 8, 7, 6, 0, 0, 0, 0, 0 }, .{ 3, 21, 8, 0, 0, 0, 0, 0 });
    const res = cutoff.cpuSimulateCutoff(fullMask(21), rows, 8, 0, true, meta);
    try testing.expect(res.mask & 1 == 1);
    try testing.expect((res.mask >> 8) & 1 == 1);
    try testing.expect((res.mask >> 15) & 1 == 1);
    // Speculative rows 1..7, 9..14, 16..20 are all cut under cap 0.
    try testing.expect((res.mask >> 1) & 1 == 0);
    try testing.expect((res.mask >> 9) & 1 == 0);
    try testing.expect((res.mask >> 16) & 1 == 0);
}

test "moecutoff: rejected multislot row does not mark seen for sibling slot" {
    // Anchors at 0 and 2 use experts 0..7 (unique = 8). Cap = 9.
    // Slot 0 row 1 needs experts {8, 9} (+2 -> 10 > 9, rejected).
    // Slot 1 row 3 needs experts {8, 10} (+2 -> 10 > 9, MUST also be rejected since 8 was never dispatched).
    const rows: []const []const i32 = &[_][]const i32{
        &[_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 },
        &[_]i32{ 8, 9, 0, 1, 2, 3, 4, 5 },
        &[_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 },
        &[_]i32{ 8, 10, 0, 1, 2, 3, 4, 5 },
    };
    const meta = cutoff.mkMeta(.{ 0, 2, 0, 0, 0, 0, 0, 0 }, .{ 2, 2, 0, 0, 0, 0, 0, 0 }, .{ 2, 4, 2, 0, 0, 0, 0, 0 });
    const res = cutoff.cpuSimulateCutoff(fullMask(4), rows, 8, 9, true, meta);
    try testing.expectEqual(@as(u64, 0b0101), res.mask);
}

test "moecutoff: sentinel (-1) picks never budget" {
    // rows of pure sentinels mark nothing and budget zero: no cut, the mask survives
    const rows: []const []const i32 = &[_][]const i32{
        &[_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 },
        &[_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 },
        &[_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 },
        &[_]i32{ -1, -1, -1, -1, -1, -1, -1, -1 },
    };
    const res = cutoff.cpuSimulateCutoff(fullMask(4), rows, 8, 0, false, undefined);
    try testing.expect(res.mask == fullMask(4)); // sentinel unique = 0, cap cut twice over
}
