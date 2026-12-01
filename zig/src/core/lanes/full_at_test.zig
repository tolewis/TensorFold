//! TF_DS_T25_FULL_AT: a lone head plan whose stream keeps most of its drafts verifies every held draft.
const std = @import("std");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const win = @import("windows.zig");
const fake = @import("fake.zig");

const gpa = std.testing.allocator;

fn warmShare(s: *Stream, granted: u32, kept: usize, rounds: usize) void {
    for (0..rounds) |_| s.observeShare(granted, kept);
}

fn lowChances(_: *anyopaque, _: *Stream, out: []f64) anyerror!bool {
    for (out) |*o| o.* = 0.1;
    return true;
}

/// A drafted model of 16 rows whose head says every draft has chance 0.1 (the rule alone grants few or none).
const Rig = struct {
    costs: [16]Cost,
    cfg: Config,
    target: fake.Fake,
    vtable: @import("backend.zig").Backend.VTable,
    clock: fake.FixedClock,
    engine: Engine,

    fn init(r: *Rig, full_at: ?f64, fix_k: ?u32) !void {
        for (&r.costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 2.0 * @as(f64, @floatFromInt(w)) };
        r.cfg = try Config.init(gpa, .{ .exact_width = 16, .mtp = true, .speculate = true, .drafts = 4, .window_costs = &r.costs, .mtp_step_ms = 0.5, .draft_probabilities = true, .full_at = full_at, .fix_k = fix_k }, 16, 15);
        r.target = .{ .gpa = gpa };
        r.vtable = r.target.backend().vtable.*;
        r.vtable.probabilities = lowChances;
        r.clock = .{};
        r.engine = Engine.init(gpa, &r.cfg, .{ .ptr = &r.target, .vtable = &r.vtable }, r.clock.clock());
    }

    fn deinit(r: *Rig) void {
        r.engine.deinit();
        r.target.deinit();
        r.cfg.deinit(gpa);
    }
};

test "a stream that keeps 9 of 10 drafts gets every held draft at x = 0.8 after 8 verifies" {
    var s = try Stream.init(gpa, .{ .id = "hot", .prompt = &.{ 1, 2, 3 }, .max_new = 8 });
    defer s.deinit(gpa);
    warmShare(&s, 10, 9, 7);
    try std.testing.expect(!s.fullGrant(0.8)); // (cold: 7 verifies)
    warmShare(&s, 10, 9, 1);
    try std.testing.expect(s.fullGrant(0.8));
    var r: Rig = undefined;
    try r.init(0.8, null);
    defer r.deinit();
    var plan = [_]win.Plan{.{ .stream = &s, .position = 0, .kind = .head, .held = 4 }};
    try win.allocate(&r.engine, &plan);
    try std.testing.expectEqual(@as(u32, 4), s.granted.?);
}

test "unset, the same stream keeps the rule's grant" {
    var s = try Stream.init(gpa, .{ .id = "hot", .prompt = &.{1}, .max_new = 8 });
    defer s.deinit(gpa);
    warmShare(&s, 10, 9, 8);
    var r: Rig = undefined;
    try r.init(null, null);
    defer r.deinit();
    var plan = [_]win.Plan{.{ .stream = &s, .position = 0, .kind = .head, .held = 4 }};
    try win.allocate(&r.engine, &plan);
    try std.testing.expect(s.granted.? < 4);
}

test "a stream that keeps 6 of 10 drafts does not get full grants at x = 0.8, and one that falls under x reverts" {
    var cold = try Stream.init(gpa, .{ .id = "cold", .prompt = &.{1}, .max_new = 8 });
    defer cold.deinit(gpa);
    warmShare(&cold, 10, 6, 8);
    try std.testing.expect(!cold.fullGrant(0.8));
    var drop = try Stream.init(gpa, .{ .id = "drop", .prompt = &.{1}, .max_new = 8 });
    defer drop.deinit(gpa);
    warmShare(&drop, 10, 9, 8);
    try std.testing.expect(drop.fullGrant(0.8));
    warmShare(&drop, 10, 5, 12);
    try std.testing.expect(!drop.fullGrant(0.8));
    // a verify of nothing granted and nothing kept does not count
    var idle = try Stream.init(gpa, .{ .id = "idle", .prompt = &.{1}, .max_new = 8 });
    defer idle.deinit(gpa);
    warmShare(&idle, 0, 0, 20);
    try std.testing.expectEqual(@as(?f64, null), idle.keptShare());
}

test "full_at applies only when one plan is in the round" {
    var s0 = try Stream.init(gpa, .{ .id = "a", .prompt = &.{1}, .max_new = 8 });
    defer s0.deinit(gpa);
    var s1 = try Stream.init(gpa, .{ .id = "b", .prompt = &.{2}, .max_new = 8 });
    defer s1.deinit(gpa);
    warmShare(&s0, 10, 9, 8);
    warmShare(&s1, 10, 9, 8);
    var r: Rig = undefined;
    try r.init(0.8, null);
    defer r.deinit();
    var pair = [_]win.Plan{
        .{ .stream = &s0, .position = 0, .kind = .head, .held = 4 },
        .{ .stream = &s1, .position = 0, .kind = .head, .held = 4 },
    };
    try win.allocate(&r.engine, &pair);
    try std.testing.expect((s0.granted orelse 0) < 4);
    try std.testing.expect((s1.granted orelse 0) < 4);
}

test "fix_k wins over full_at" {
    var s = try Stream.init(gpa, .{ .id = "s", .prompt = &.{1}, .max_new = 8 });
    defer s.deinit(gpa);
    warmShare(&s, 10, 9, 8);
    var r: Rig = undefined;
    try r.init(0.8, 1);
    defer r.deinit();
    var plan = [_]win.Plan{.{ .stream = &s, .position = 0, .kind = .head, .held = 4 }};
    try win.allocate(&r.engine, &plan);
    try std.testing.expect((s.granted orelse 0) < 4);
}
