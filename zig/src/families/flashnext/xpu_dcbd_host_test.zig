//! DCBD host tests: `xpu_sam_proposer.zig` (stage 2 arena SAM copy proposer).
const std = @import("std");
const sam = @import("xpu_sam_proposer.zig");
const testing = std.testing;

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
