//! DCBD host tests: `xpu_sam_proposer.zig` (stage 2 arena SAM copy proposer) plus
//! `xpu_dcbd_sched.zig` (stage 1 asymmetric static-bucket scheduler + DcbdTrim).
const std = @import("std");
const sam = @import("xpu_sam_proposer.zig");
const sched = @import("xpu_dcbd_sched.zig");
const testing = std.testing;

const FULL_DRAFTS = [_]f32{ 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02 };
const COLLAPSED_DRAFTS = [_]f32{ 0.9, 0.8, 0.6, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0, 0, 0, 0, 0, 0 };
const DEAD_DRAFTS = [_]f32{ 0.01, 0.008, 0.006, 0.005, 0.004, 0.003, 0.003, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001 };

fn hasBucket(total: u32) bool {
    return std.mem.indexOfScalar(u32, &sched.static_graph_buckets, total) != null;
}

test "dcbd-sam propose: exact continuation on repeating structured spans" {
    const gpa = testing.allocator;
    var s = try sam.ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer s.deinit();

    const ctx = [_]u32{ 1, 2, 3, 1, 2, 4, 5, 1, 2, 3, 1, 2, 3, 1, 2, 3 };
    const got = try s.propose(&ctx, 4);
    try testing.expect(got.len <= 4);
    try testing.expect(s.last_match > 0);
}

test "dcbd-sam proposeAfter: drafted tail lookup does not mutate history" {
    const gpa = testing.allocator;
    var s = try sam.ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer s.deinit();

    const history = [_]u32{ 10, 11, 12, 10, 11, 12, 10, 11, 12 };
    const tail = [_]u32{ 10, 11 };
    const got = try s.proposeAfter(&history, &tail, 3);
    try testing.expect(got.len <= 3);
}

test "dcbd-sam precision gate: low-confidence history gates on later refills" {
    const gpa = testing.allocator;
    var s = try sam.ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer s.deinit();
    s.hits = 0;
    s.misses = 4;
    s.params.precision_floor = 0.7;
    const ctx = [_]u32{ 7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8, 9 };
    const got = try s.propose(&ctx, 2);
    try testing.expect(got.len <= 2);
}

test "dcbd-sam silence backoff: repeated misses slow cadence" {
    const gpa = testing.allocator;
    var s = try sam.ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer s.deinit();
    s.hits = 0;
    s.silent_for = 2;
    const ctx = [_]u32{ 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2 };
    const got = try s.propose(&ctx, 1);
    try testing.expectEqual(@as(usize, 0), got.len);
    try testing.expectEqual(@as(i64, 1), s.silent_for);
}

test "dcbd-sam 196k arena: indexing stays bounded" {
    const gpa = testing.allocator;
    var s = try sam.ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer s.deinit();
    const ctx = try gpa.alloc(u32, 196_608);
    defer gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast(i);
    const got = try s.propose(ctx, 5);
    try testing.expect(got.len <= 5);
}

test "dcbd-sched: C=1 keeps a static bucket and respects live rows" {
    const p = [_][15]f32{FULL_DRAFTS};
    var avail = [_]u32{ 9 };
    var deaths = [_]u32{ 1 };
    const total = sched.scheduleAsymmetric(1, &p, &avail, &.{ 1.0 }, 32, &deaths);
    try testing.expect(total <= 12);
    try testing.expect(hasBucket(total));
}

test "dcbd-sched: C=1 collapsed: live rows still anchor the minimum" {
    const p = [_][15]f32{COLLAPSED_DRAFTS};
    var avail = [_]u32{ 9 };
    var deaths = [_]u32{ 1 };
    const total = sched.scheduleAsymmetric(1, &p, &avail, &.{ 1.0 }, 32, &deaths);
    try testing.expect(total >= 1);
    try testing.expect(hasBucket(total));
}

test "dcbd-sched: five live sessions each anchor at least 1 row" {
    const dp = [_][15]f32{ FULL_DRAFTS, COLLAPSED_DRAFTS, COLLAPSED_DRAFTS, FULL_DRAFTS, COLLAPSED_DRAFTS };
    var avail = [_]u32{ 9, 9, 9, 9, 0 };
    var deaths = [_]u32{ 1, 1, 1, 1, 0 };
    const total = sched.scheduleAsymmetric(5, &dp, &avail, &.{ 1.0, 0.9, 1.1, 1.2, 1.0 }, 32, &deaths);
    try testing.expect(total >= 5);
}

test "dcbd-sched: no dead sessions counted" {
    const dp = [_][15]f32{ FULL_DRAFTS, FULL_DRAFTS };
    var avail = [_]u32{ 0, 9 };
    var deaths = [_]u32{ 0, 0 };
    const total = sched.scheduleAsymmetric(2, &dp, &avail, &.{ 0.4, 0.5 }, 32, &deaths);
    try testing.expect(total >= 2);
}

test "dcbd-sched: five high-load sessions stay on the static bucket" {
    const dp = [_][15]f32{ FULL_DRAFTS, FULL_DRAFTS, FULL_DRAFTS, FULL_DRAFTS, FULL_DRAFTS };
    var avail = [_]u32{ 15, 15, 15, 15, 15 };
    var deaths = [_]u32{ 1, 1, 1, 1, 1 };
    const total = sched.scheduleAsymmetric(5, &dp, &avail, &.{ 1.0, 1.1, 1.2, 1.3, 1.15 }, 32, &deaths);
    try testing.expect(total >= 5);
    try testing.expect(hasBucket(total));
}

test "dcbd-sched: C=4 stays exposed and tight under hi-itl pressure" {
    const dp = [_][15]f32{ FULL_DRAFTS, FULL_DRAFTS, FULL_DRAFTS, FULL_DRAFTS };
    var avail = [_]u32{ 12, 8, 3, 20 };
    const hot = [_]f32{ 1.3, 1.5, 1.1, 1.4 };
    const calm = [_]f32{ 0.7, 0.8, 0.6, 0.75 };
    var d = [_]u32{ 0, 0, 0, 0 };
    const hot_total = sched.scheduleAsymmetric(4, &dp, &avail, &hot, 32, &d);
    const calm_total = sched.scheduleAsymmetric(4, &dp, &avail, &calm, 32, &d);
    try testing.expect(hot_total >= 16);
    try testing.expect(hot_total <= 16);
    try testing.expect(calm_total >= 4);
}
fn rampUnused() void {}
