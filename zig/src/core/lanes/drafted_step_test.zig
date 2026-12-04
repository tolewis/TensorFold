//! A stepping target's prompt through the drafter wrapper: a step at a time, each step's rows absorbed.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const Drafted = @import("drafted.zig").Drafted;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const dt = @import("drafted_test.zig");

const gpa = std.testing.allocator;
const Case = dt.Case;
const run = dt.run;
const freeOut = dt.freeOut;
const base = dt.base;
const FakeDrafter = dt.FakeDrafter;
const long = dt.long;
const p1 = dt.p1;
const sampled = dt.sampled;

// FakeDrafter's open, counting opens that found the stream's target lane already open (its cache, a pool lane's run)
var lane_target: *const fake.Fake = undefined;
var opened_on_lane: u32 = 0;
var fake_open: *const fn (*anyopaque, *sm.Stream) anyerror!void = undefined;
fn countedOpen(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
    opened_on_lane += @intFromBool(lane_target.lanes.contains(s));
    return fake_open(ptr, s);
}

test "a stepping target's prompt goes in a step at a time through the wrapper: the drafter absorbs each step's rows, the reply is the whole prefill's" {
    const cases = [_]Case{ .{ .prompt = &long }, .{ .prompt = &p1, .sampling = sampled } };
    const whole = try run(&cases, .wrapped, false);
    defer freeOut(whole);
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var hd = head.drafter();
    var vt = hd.vtable.*;
    fake_open, vt.open, lane_target, opened_on_lane = .{ vt.open, countedOpen, &target, 0 };
    hd.vtable = &vt;
    var wrapped = try Drafted.init(gpa, target.stepped(), hd);
    defer wrapped.deinit();
    try std.testing.expect(wrapped.backend().vtable.prefill_step != null and wrapped.backend().vtable.reports_fill);
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var streams: [cases.len]sm.Stream = undefined;
    var proposers: [cases.len]SuffixLookup = undefined;
    for (cases, &streams, &proposers) |c, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .proposer = p.proposer() });
    }
    defer for (&streams, &proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (&streams) |*s| {
        var steps: usize = 0;
        while (!try engine.fillStream(s, steps == 0)) steps += 1;
        try std.testing.expectEqual(@as(usize, 2), steps); // three steps: two not done, then the open
    }
    try std.testing.expectEqual(@as(u32, 2), head.opens);
    // each opened after the target's first step: its lane (a pool lane's run, which the drafter borrows) exists
    try std.testing.expectEqual(@as(u32, 2), opened_on_lane);
    while (engine.activeCount() > 0) try engine.step();
    for (whole.tokens, &streams) |want, *s| try std.testing.expectEqualSlices(u32, want, s.emitted());
}

const Stop = struct {
    flag: bool = false,
    fn check(ptr: *anyopaque) bool {
        const x: *Stop = @ptrCast(@alignCast(ptr));
        return x.flag;
    }
};

/// A restored prompt of `restored` rows stepped through the wrapper; with `cancel`, cancelled after its second step.
fn restoredSteps(restored: u32, cancel: bool) !void {
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.stepped(), head.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var early = try sm.Stream.init(gpa, .{ .id = "early", .prompt = long[0..restored], .max_new = 1, .eos = &.{96} });
    defer early.deinit(gpa);
    try target.backend().prefill(&early);
    const saved = try target.save(&early, restored);
    defer target.drop(saved);
    target.backend().release(&early);
    var stop: Stop = .{};
    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &long, .max_new = 8, .eos = &.{96}, .proposer = p.proposer(), .reuse = .{ .saved = saved, .at = restored }, .cancel_check = .{ .ptr = &stop, .check = Stop.check } });
    defer s.deinit(gpa);
    var steps: usize = 0;
    while (true) : (steps += 1) {
        if (cancel and steps == 2) {
            stop.flag = true;
            try std.testing.expectError(error.Cancelled, engine.fillStream(&s, false));
            return;
        }
        if (try engine.fillStream(&s, steps == 0)) break;
    }
    try std.testing.expectEqual(@as(usize, 3), steps);
    while (engine.activeCount() > 0) try engine.step();
}

test "a restored prompt stepped through the wrapper: partial and whole restores finish, a cancel after step 2 ends cleanly" {
    try restoredSteps(8, false);
    try restoredSteps(long.len, false);
    try restoredSteps(8, true);
    try restoredSteps(long.len, true);
}

test "a drafted backend forwards optional prompt cancellation and its failure before release" {
    const Cancel = struct {
        calls: usize = 0,
        fn call(ptr: *anyopaque, _: *sm.Stream) !void {
            const target: *fake.Fake = @ptrCast(@alignCast(ptr));
            const x: *@This() = @ptrCast(@alignCast(target.prefill_hook_ctx.?));
            x.calls += 1;
            return error.PeerFailed;
        }
    };
    for ([_]bool{ false, true }) |stepped| for ([_]bool{ false, true }) |enabled| {
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var cancel: Cancel = .{};
        target.prefill_hook_ctx = &cancel;
        var table = (if (stepped) target.stepped() else target.backend()).vtable.*;
        table.cancel_prefill = if (enabled) Cancel.call else null;
        var head: FakeDrafter = .{};
        defer head.deinit();
        var wrapped = try Drafted.init(gpa, .{ .ptr = &target, .vtable = &table }, head.drafter());
        defer wrapped.deinit();
        const backend = wrapped.backend();
        try std.testing.expectEqual(enabled, backend.vtable.cancel_prefill != null);
        var s = try sm.Stream.init(gpa, .{ .id = "cancel", .prompt = &p1, .max_new = 8 });
        defer s.deinit(gpa);
        if (enabled) try std.testing.expectError(error.PeerFailed, backend.vtable.cancel_prefill.?(backend.ptr, &s));
        try std.testing.expectEqual(@as(usize, @intFromBool(enabled)), cancel.calls);
        try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
        try std.testing.expectEqual(@as(u32, 0), head.releases);
    };
}

test "a cached-resume stream waiting on KV-pool mapping returns false without UnknownStream, handles cancel, then completes" {
    const WaitWrap = struct {
        inner: @import("backend.zig").Backend,
        waits: usize = 2,
        feature_calls: usize = 0,
        fn prefillStep(ptr: *anyopaque, s: *sm.Stream, max_rows: u32) anyerror!bool {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            if (w.waits > 0) {
                w.waits -= 1;
                return false; // simulate cuda_lanes kv.waits(): target lane NOT open yet
            }
            return w.inner.vtable.prefill_step.?(w.inner.ptr, s, max_rows);
        }
        fn features(ptr: *anyopaque, s: *sm.Stream, taps: []const u32, from: u64, count: u32) anyerror!@import("backend.zig").Features {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            w.feature_calls += 1;
            return w.inner.vtable.features.?(w.inner.ptr, s, taps, from, count);
        }
        fn prefill(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.prefill(w.inner.ptr, s);
        }
        fn first(ptr: *anyopaque, s: *sm.Stream, pos: u64) anyerror!u64 {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.first(w.inner.ptr, s, pos);
        }
        fn queue(ptr: *anyopaque, s: *sm.Stream, feed: @import("backend.zig").Feed, pos: u64) anyerror!u64 {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.queue(w.inner.ptr, s, feed, pos);
        }
        fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.read(w.inner.ptr, h);
        }
        fn verify(ptr: *anyopaque, ws: []const @import("backend.zig").Window, out: []@import("backend.zig").Verified) anyerror!void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.verify(w.inner.ptr, ws, out);
        }
        fn keep(ptr: *anyopaque, ws: []const @import("backend.zig").Window, paths: []const []const u32) anyerror!void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.keep(w.inner.ptr, ws, paths);
        }
        fn draft(ptr: *anyopaque, reqs: []const @import("backend.zig").DraftRequest) anyerror!void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            return w.inner.vtable.draft(w.inner.ptr, reqs);
        }
        fn release(ptr: *anyopaque, s: *sm.Stream) void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            w.inner.vtable.release(w.inner.ptr, s);
        }
    };
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
    defer target.deinit();
    var early = try sm.Stream.init(gpa, .{ .id = "early", .prompt = long[0..8], .max_new = 1, .eos = &.{96} });
    defer early.deinit(gpa);
    try target.backend().prefill(&early);
    const saved = try target.save(&early, 8);
    defer target.drop(saved);
    target.backend().release(&early);

    var wait: WaitWrap = .{ .inner = target.stepped(), .waits = 2 };
    var vt = wait.inner.vtable.*;
    vt.prefill = WaitWrap.prefill;
    vt.prefill_step = WaitWrap.prefillStep;
    vt.features = WaitWrap.features;
    vt.first = WaitWrap.first;
    vt.queue = WaitWrap.queue;
    vt.read = WaitWrap.read;
    vt.verify = WaitWrap.verify;
    vt.keep = WaitWrap.keep;
    vt.draft = WaitWrap.draft;
    vt.release = WaitWrap.release;

    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, .{ .ptr = &wait, .vtable = &vt }, head.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    // Stream.init sets fill_at = reuse.at (8) while cached = 0; two KV-pool wait calls must not open drafter or call features()
    var s = try sm.Stream.init(gpa, .{ .id = "resumed", .prompt = &long, .max_new = 4, .eos = &.{96}, .proposer = p.proposer(), .reuse = .{ .saved = saved, .at = 8 } });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 8), s.fill_at.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 0), s.cached);
    try std.testing.expect(!try engine.fillStream(&s, true));
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    try std.testing.expectEqual(@as(usize, 0), wait.feature_calls);
    try std.testing.expect(!try engine.fillStream(&s, false));
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    try std.testing.expectEqual(@as(usize, 0), wait.feature_calls);
    // Once the wait clears, target opens, restores cached=8, drafter opens, and stream completes normally
    while (!try engine.fillStream(&s, false)) {}
    try std.testing.expectEqual(@as(u32, 1), head.opens);
    try std.testing.expectEqual(@as(u32, 8), s.cached);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expectEqual(@as(usize, 4), s.emitted().len);
}

test "a max_new == 0 warm pass through Drafted.prefill skips opening the drafter and calling features" {
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "warm", .prompt = &long, .max_new = 0, .drafts = true });
    defer s.deinit(gpa);
    try wrapped.backend().prefill(&s);
    defer wrapped.backend().release(&s);
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    try std.testing.expectEqual(@as(u32, 0), head.absorbs);
}

test "shared_costs from drafter facts prevents width-8 extrapolation cliff at c=2" {
    const win_costs = [_]@import("config.zig").Cost{
        .{ .width = 1, .ms = 7.4 },
        .{ .width = 8, .ms = 8.9 },
    };
    const shared_costs = [_]@import("config.zig").Cost{
        .{ .width = 1, .ms = 7.4 },
        .{ .width = 8, .ms = 8.9 },
        .{ .width = 16, .ms = 10.5 },
        .{ .width = 32, .ms = 13.5 },
    };
    const prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{
        .fixed_block = true,
        .depth = 7,
        .step_ms = 2.4 / 7.0,
        .prior = &prior,
        .plain_guard = false,
        .window_costs = &win_costs,
        .lane_costs = &shared_costs,
        .shared_costs = &shared_costs,
    } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    var m = wrapped.facts(.{ .exact_width = 8, .hidden_rows = true, .batch_rows = 64 });
    m.allocate_shared_drafts = true;
    var cfg = try Config.init(gpa, m, 8, 7);
    defer cfg.deinit(gpa);
    // Without shared_costs, extendCosts extrapolates width=16 to 17.8 ms (+1.11 ms/row), capping c=2 at 3 drafts.
    try std.testing.expectEqual(@as(?f64, 10.5), cfg.shared_costs.get(16));
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var s1 = try sm.Stream.init(gpa, .{ .id = "s1", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 64 });
    defer s1.deinit(gpa);
    var s2 = try sm.Stream.init(gpa, .{ .id = "s2", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 64 });
    defer s2.deinit(gpa);
    const plans = [_]@import("windows.zig").Plan{
        .{ .stream = &s1, .position = 4, .kind = .none },
        .{ .stream = &s2, .position = 4, .kind = .none },
    };
    var out: [2]i64 = undefined;
    try @import("shared_drafts.zig").budgets(&engine, &plans, &.{ 0, 1 }, &out);
    try std.testing.expectEqual(@as(i64, 6), out[0]);
    try std.testing.expectEqual(@as(i64, 6), out[1]);

    // Contrast: without shared_costs, extendCosts extrapolates past width=8 at 8.9/8 = 1.1125 ms/row, capping c=2 at 3.
    var cliff_head: FakeDrafter = .{ .facts_ = .{
        .fixed_block = true,
        .depth = 7,
        .step_ms = 2.4 / 7.0,
        .prior = &prior,
        .plain_guard = false,
        .window_costs = &win_costs,
        .lane_costs = &shared_costs,
    } };
    defer cliff_head.deinit();
    var cliff_wrapped = try Drafted.init(gpa, target.backend(), cliff_head.drafter());
    defer cliff_wrapped.deinit();
    var cliff_m = cliff_wrapped.facts(.{ .exact_width = 8, .hidden_rows = true, .batch_rows = 64 });
    cliff_m.allocate_shared_drafts = true;
    var cliff_cfg = try Config.init(gpa, cliff_m, 8, 7);
    defer cliff_cfg.deinit(gpa);
    try std.testing.expectApproxEqAbs(@as(f64, 17.8), cliff_cfg.shared_costs.get(16).?, 1e-6);
    var cliff_engine = Engine.init(gpa, &cliff_cfg, cliff_wrapped.backend(), clock.clock());
    defer cliff_engine.deinit();
    var cliff_out: [2]i64 = undefined;
    try @import("shared_drafts.zig").budgets(&cliff_engine, &plans, &.{ 0, 1 }, &cliff_out);
    try std.testing.expectEqual(@as(i64, 3), cliff_out[0]);
    try std.testing.expectEqual(@as(i64, 3), cliff_out[1]);
}
