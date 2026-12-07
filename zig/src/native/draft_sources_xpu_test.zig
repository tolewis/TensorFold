//! XPU family facts through the lane-host API, with inert objects and no Level Zero calls.
const check = @import("draft_sources_check.zig").check;
const present = @import("draft_sources_check.zig").present;

comptime {
    _ = @import("xpu_sampled_topk_test.zig"); // and so do these
    _ = @import("xpu_dflash2_test.zig"); // its tests run under this file's "draft sources:" filter
    _ = @import("xpu_dflash2_depth_test.zig"); // the core depth sweep on the XPU adapter
    _ = @import("xpu_logrow.zig"); // the logprob row's own test
}

test "draft sources: XPU Qwen27 copies and actual DFlash2 attachment" {
    var b: @import("xpu_lanes.zig").Lanes = undefined;
    b.drafter = null;
    b.block = 8;
    b.timed = 0;
    b.slots = 4;
    try check(b.facts(), null, true, false);
    b.drafter = present(@TypeOf(b.drafter.?));
    try check(b.facts(), .{ .kind = "DFlash2", .name = "example/draft" }, true, false);
    _ = &@TypeOf(b).backend; // the lane backend's operations compile on hosts without Level Zero
}

test "draft sources: XPU Qwen27 declares logprobs for the lanes, the lone driver and the wrapped drafter" {
    const native = @import("xpu.zig");
    const info = native.laneInfo(2, 4096, null);
    try std.testing.expect(info.logprobs and info.structures);
    try std.testing.expect(!info.prompt_logprobs); // prompt logprobs stay refused
    var b: @import("xpu_lanes.zig").Lanes = undefined;
    try std.testing.expect(native.loneDriver(&b).logprobs and native.loneDriver(&b).sampled);
    try std.testing.expect(b.backend().vtable.first_row != null);
    var w = try native.wrapDrafter(std.testing.allocator, b.backend(), .{ .ptr = &b, .vtable = undefined });
    defer w.deinit();
    try std.testing.expect(w.backend().vtable.first_row != null); // a drafted request keeps its first token's row
}

test "draft sources: XPU Nemotron follows the checkpoint head, with no copy window when absent" {
    const n = @import("nemotron_xpu");
    var e: n.Engine = undefined;
    var b: @import("xpu_lane.zig").Xpu(@import("xpu_nemotron.zig")) = undefined;
    b.e = &e;
    b.streams = 4;
    b.costs = @splat(.{ .width = 1, .ms = 0 });
    b.mtp_ms = 0;
    e.head = null;
    try check(b.facts(), null, false, false);
    e.head = present(@TypeOf(e.head.?));
    try check(b.facts(), null, true, true);
}

test "slide admission: XPU refuses every family before device access" {
    const native = @import("xpu.zig");
    for (native.families) |f| try @import("slide_open_test.zig").check(native.open, "XPU", &.{f.model_type});
    try @import("slide_open_test.zig").check(@import("xpu_nem.zig").open, "XPU", &.{ "nemotron_h", "gemma4" });
}

test "capability audit: XPU unknown-model refusal names every listed family" {
    const native = @import("xpu.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "unknown-test-model" }, &problem) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "unknown-test-model") != null);
    for (native.families) |f| try std.testing.expect(std.mem.indexOf(u8, problem, f.model_type) != null);
    if (@import("xpu_engine_options").gemma4) {
        try std.testing.expect(std.mem.indexOf(u8, problem, "Gemma 4 E4B (gemma4, MLX 4/64)") != null);
    } else {
        try std.testing.expect(std.mem.indexOf(u8, problem, "Gemma 4 E4B need DPAS") != null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "(gemma4,") == null);
    }
}

test "draft sources: XPU verify gives each window row the logprob row of its own place in the block" {
    const Src = struct {
        buf: [8][10]f32 = undefined,
        pub fn rowLogits(src: *@This(), row: u32) ![]const f32 {
            @memset(&src.buf[row], 0);
            src.buf[row][row] = 9; // row n's best id is n
            return &src.buf[row];
        }
    };
    var src: Src = .{};
    var a = try lanes.Stream.init(gpa, .{ .id = "a", .prompt = &.{1}, .max_new = 4, .logprobs = 1 });
    defer a.deinit(gpa);
    var b = try lanes.Stream.init(gpa, .{ .id = "b", .prompt = &.{1}, .max_new = 4 }); // no logprobs
    defer b.deinit(gpa);
    var c = try lanes.Stream.init(gpa, .{ .id = "c", .prompt = &.{1}, .max_new = 4, .logprobs = 2 });
    defer c.deinit(gpa);
    const win = [_]lanes.backend.Window{
        .{ .stream = &a, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
        .{ .stream = &b, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
        .{ .stream = &c, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
    };
    var sa = [_]u32{ 0, 1 };
    var sb = [_]u32{ 2, 3, 4 };
    var sc = [_]u32{ 5, 6 };
    var ra: [2]lanes.LogprobRow = undefined;
    var rc: [2]lanes.LogprobRow = undefined;
    const out = [_]lanes.backend.Verified{
        .{ .sampled = &sa, .drafts = &.{}, .rows = &ra },
        .{ .sampled = &sb, .drafts = &.{} },
        .{ .sampled = &sc, .drafts = &.{}, .rows = &rc },
    };
    try @import("xpu_logrow.zig").windowRows(&src, &win, &out, &.{ 2, 3, 2 });
    for (ra, 0..) |r, i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[0]);
    for (rc, 5..) |r, i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[0]); // after the others' 5 rows
    try std.testing.expectEqual(@as(u8, 1), ra[0].count);
    try std.testing.expectEqual(@as(u8, 2), rc[1].count);
    try std.testing.expectEqual(@as(u32, 6), rc[1].token);
}

// ------------------------------------------------------------------ WP-K7b: DFlash2 c=2
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const gpa = std.testing.allocator;

/// A stub engine namespace for the facts() tests: the flashnext Engine's decls, inert.
const StubEngine = struct {
    df: bool = false,
    mtp_drafts: u32 = 6,
    head: ?u8 = 1,
    pub const Sequence = void;

    pub fn freeSeq(e: *@This(), s: *Sequence) void {
        _ = e;
        _ = s;
    }

    pub fn maxDrafts(e: *const @This()) u32 {
        if (e.df) return 7;
        return e.mtp_drafts;
    }
    pub fn fixedDraftBlock(e: *const @This()) bool {
        return e.df;
    }
    pub fn draftFirstProbs(e: *@This(), first: u32, depth: u32, out: []u32, probs: []f64) !usize {
        _ = e;
        _ = first;
        _ = depth;
        @memset(out, 0);
        @memset(probs, 0.5);
        return out.len;
    }
    pub fn draftKeptProbs(e: *@This(), follow: []const u32, start: u32, depth: u32, out: []u32, probs: []f64) !usize {
        _ = e;
        _ = follow;
        _ = start;
        _ = depth;
        @memset(out, 0);
        @memset(probs, 0.5);
        return out.len;
    }
    pub fn verifyRows(e: *@This(), ids: []const u32) !void {
        _ = e;
        _ = ids;
    }
    pub fn vocab(_: *const @This()) usize {
        return 97;
    }
};

test "draft sources: WP-K7b facts() with fixedDraftBlock false/true" {
    var e: StubEngine = .{ .df = false };
    var b = try @import("xpu_lane.zig").Xpu(struct {
        pub const Engine = StubEngine;
    }).init(gpa, &e);
    defer b.deinit();
    b.streams = 2;
    b.costs = @splat(.{ .width = 1, .ms = 1.0 });
    b.mtp_ms = 2.0;
    const off = b.facts();
    try std.testing.expect(!off.fixed_draft_block);
    try std.testing.expect(!off.allocate_shared_drafts);
    try std.testing.expect(!off.granted_depth);
    try std.testing.expectEqual(@as(u32, 0), off.draft_slack);

    e.df = true;
    const on = b.facts();
    try std.testing.expect(on.fixed_draft_block);
    try std.testing.expect(on.allocate_shared_drafts);
    try std.testing.expect(on.granted_depth);
    try std.testing.expectEqual(@as(u32, 7), on.draft_slack);
    try std.testing.expectEqual(@as(u32, 7), on.drafts);
}

/// A clock that returns 150 ms once (the noisy round) and 5 ms otherwise.
const SpikeClock = struct {
    calls: u64 = 0,
    spike_at: u64 = 0,

    fn clock(c: *SpikeClock) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
    fn start(_: *anyopaque) void {}
    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *SpikeClock = @ptrCast(@alignCast(ptr));
        c.calls += 1;
        return if (c.calls == c.spike_at) 150.0 else 5.0;
    }
};

/// The realistic DFlash2 landing probabilities: 0.85, 0.78, 0.72, 0.65, 0.60, 0.55, 0.50.
const RealisticProbs = struct {
    const probs = [_]f64{ 0.85, 0.78, 0.72, 0.65, 0.60, 0.55, 0.50 };

    fn probabilities(_: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        _ = s;
        if (out.len > probs.len) return false;
        var chance: f64 = 1.0;
        for (out, 0..) |*o, i| {
            chance *= probs[i];
            o.* = chance;
        }
        return true;
    }
};

/// The lanes fake with the realistic DFlash2 probabilities in front of it.
fn simBackend(fake: *lanes.fake.Fake, vtable: *be.Backend.VTable) be.Backend {
    const base = fake.backend();
    vtable.* = base.vtable.*;
    vtable.probabilities = RealisticProbs.probabilities;
    return .{ .ptr = fake, .vtable = vtable, .chunk_invariant = true };
}

const Sim = struct {
    fake: lanes.fake.Fake,
    clock: SpikeClock,
    cfg: lanes.config.Config,
    engine: lanes.Engine = undefined,
    vtable: be.Backend.VTable = undefined,

    fn init(a: std.mem.Allocator, streams: u32, spike_at: u64) !*Sim {
        return initInner(a, streams, spike_at, true);
    }

    fn plainInit(a: std.mem.Allocator, streams: u32, spike_at: u64) !*Sim {
        return initInner(a, streams, spike_at, false);
    }

    fn initInner(a: std.mem.Allocator, streams: u32, spike_at: u64, drafting: bool) !*Sim {
        var costs: [7]lanes.config.Cost = .{
            .{ .width = 1, .ms = 6.76 },
            .{ .width = 2, .ms = 7.82 },
            .{ .width = 3, .ms = 8.42 },
            .{ .width = 4, .ms = 8.94 },
            .{ .width = 8, .ms = 11.01 },
            .{ .width = 12, .ms = 14.47 },
            .{ .width = 16, .ms = 16.51 },
        };
        const s = try a.create(Sim);
        s.* = .{
            .fake = .{ .gpa = a },
            .clock = .{ .spike_at = spike_at },
            .cfg = try lanes.config.Config.init(a, .{
                .exact_width = 16,
                .gpu_tokens = false,
                .mtp = drafting,
                .speculate = drafting,
                .speculate_early = false,
                .plain_guard = drafting,
                .drafts = if (drafting) 7 else 0,
                .draft_probabilities = drafting,
                .plain_streams = if (drafting) 16 else 0,
                .window_costs = if (drafting) &costs else &.{},
                .mtp_step_ms = 2.0,
                .hidden_rows = streams > 1,
                .batch_rows = 16,
                .max_streams = streams,
                .fixed_draft_block = drafting,
                .allocate_shared_drafts = drafting,
                .granted_depth = drafting,
                .draft_slack = if (drafting) 7 else 0,
            }, 16, 7),
        };
        s.engine = lanes.Engine.init(a, &s.cfg, simBackend(&s.fake, &s.vtable), s.clock.clock());
        return s;
    }

    fn deinit(s: *Sim) void {
        s.engine.deinit();
        s.cfg.deinit(gpa);
        s.fake.deinit();
        gpa.destroy(s);
    }

    fn addStream(s: *Sim, id: []const u8, prompt: []const u32, max_new: u32) !*lanes.Stream {
        const st = try gpa.create(lanes.Stream);
        st.* = try lanes.Stream.init(gpa, .{ .id = id, .prompt = prompt, .max_new = max_new, .drafts = true });
        try s.engine.addStream(st);
        return st;
    }

    fn plainBackend(s: *Sim) be.Backend {
        return s.fake.backend();
    }
};

const promptA = [_]u32{ 11, 23, 37, 41, 53, 67, 71, 83 };
const promptB = [_]u32{ 97, 5, 17, 29, 43, 59, 73, 89 };

test "draft sources: WP-K7b 2-stream c=2 recovers after a 150 ms spike and matches plain decode" {
    var sim = try Sim.init(gpa, 2, 6);
    defer sim.deinit();
    const a = try sim.addStream("a", &promptA, 40);
    defer {
        a.deinit(gpa);
        gpa.destroy(a);
    }
    const b = try sim.addStream("b", &promptB, 40);
    defer {
        b.deinit(gpa);
        gpa.destroy(b);
    }

    var spike_seen = false;
    var drafted_at: [2]u64 = .{ 0, 0 };
    var rounds_at: [2]u64 = .{ 0, 0 };
    while (sim.engine.activeCount() > 0) {
        try sim.engine.step();
        if (!spike_seen and sim.clock.calls >= sim.clock.spike_at) {
            spike_seen = true;
            drafted_at = .{ a.drafted, b.drafted };
            rounds_at = .{ a.rounds, b.rounds };
        }
    }
    try std.testing.expect(spike_seen);
    try std.testing.expect(sim.engine.drafted > 0);

    const steady_a = @as(f64, @floatFromInt(a.drafted - drafted_at[0])) / @as(f64, @floatFromInt(a.rounds - rounds_at[0]));
    const steady_b = @as(f64, @floatFromInt(b.drafted - drafted_at[1])) / @as(f64, @floatFromInt(b.rounds - rounds_at[1]));
    try std.testing.expect(steady_a >= 3.0);
    try std.testing.expect(steady_b >= 3.0);

    // token-for-token equality against plain decode (the same streams, drafts off)
    var plain = try Sim.plainInit(gpa, 2, 0);
    defer plain.deinit();
    const pa = try plain.addStream("a", &promptA, 40);
    defer {
        pa.deinit(gpa);
        gpa.destroy(pa);
    }
    const pb = try plain.addStream("b", &promptB, 40);
    defer {
        pb.deinit(gpa);
        gpa.destroy(pb);
    }
    while (plain.engine.activeCount() > 0) try plain.engine.step();
    try std.testing.expectEqualSlices(u32, pa.emitted(), a.emitted());
    try std.testing.expectEqualSlices(u32, pb.emitted(), b.emitted());
}

test "draft sources: WP-K7b lone stream keeps drafting deeply after a 150 ms spike and matches plain decode" {
    var sim = try Sim.init(gpa, 1, 6);
    defer sim.deinit();
    const a = try sim.addStream("solo", &promptA, 40);
    defer {
        a.deinit(gpa);
        gpa.destroy(a);
    }

    var spike_seen = false;
    var drafted_at: u64 = 0;
    var rounds_at: u64 = 0;
    while (sim.engine.activeCount() > 0) {
        try sim.engine.step();
        if (!spike_seen and sim.clock.calls >= sim.clock.spike_at) {
            spike_seen = true;
            drafted_at = a.drafted;
            rounds_at = a.rounds;
        }
    }
    try std.testing.expect(spike_seen);
    const steady = @as(f64, @floatFromInt(a.drafted - drafted_at)) / @as(f64, @floatFromInt(a.rounds - rounds_at));
    try std.testing.expect(steady >= 3.0);

    var plain = try Sim.plainInit(gpa, 1, 0);
    defer plain.deinit();
    const pa = try plain.addStream("solo", &promptA, 40);
    defer {
        pa.deinit(gpa);
        gpa.destroy(pa);
    }
    while (plain.engine.activeCount() > 0) try plain.engine.step();
    try std.testing.expectEqualSlices(u32, pa.emitted(), a.emitted());
}

test "draft sources: WP-K11e facts() carriages root_copies and copy_match without changing DFlash2 rows" {
    var e: StubEngine = .{ .df = true };
    var b = try @import("xpu_lane.zig").Xpu(struct {
        pub const Engine = StubEngine;
    }).init(gpa, &e);
    defer b.deinit();
    b.streams = 2;
    b.costs = @splat(.{ .width = 1, .ms = 1.0 });
    b.mtp_ms = 2.0;

    const off = b.facts();
    try std.testing.expect(!off.root_copies);
    try std.testing.expectEqual(@as(i64, 8), off.copy_match);
    b.copy_match = 4;
    b.root_copies = true;
    const on = b.facts();
    try std.testing.expect(on.root_copies);
    try std.testing.expectEqual(@as(i64, 4), on.copy_match);
    try std.testing.expect(on.fixed_draft_block);
    try std.testing.expectEqual(@as(u32, 7), on.drafts);
}

/// The Go instruction carries a 4-gram span that repeats once, then a fresh value each round.
const copy_context = [_]u32{ 5, 9, 13, 21, 5, 9, 13, 21, 40, 41, 42, 43 };

test "draft sources: WP-K11e root copies take the repeated span, then draft on the fresh tail like plain" {
    var fake: lanes.fake.Fake = .{ .gpa = gpa, .probe_prompt = 0, .cycle_after = 0 };
    defer fake.deinit();
    var cfg: lanes.Config = try lanes.Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = false,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .plain_guard = true,
        .drafts = 7,
        .draft_probabilities = true,
        .plain_streams = 16,
        .window_costs = &.{},
        .mtp_step_ms = 2.0,
        .hidden_rows = false,
        .batch_rows = 16,
        .max_streams = 1,
        .fixed_draft_block = true,
        .allocate_shared_drafts = true,
        .granted_depth = true,
        .draft_slack = 7,
        .root_copies = true,
        .copy_match = 4,
    }, 16, 15);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, fake.backend(), clock.clock());
    defer engine.deinit();

    var stream = try lanes.Stream.init(gpa, .{ .id = "copy4", .prompt = &copy_context, .max_new = 24, .drafts = true });
    defer stream.deinit(gpa);
    stream.pending = 21; // the first fed token starts the repeated span
    var suffix = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer suffix.deinit();
    stream.proposer = suffix.proposer();
    try engine.addStream(&stream);
    var steps: usize = 0;
    while (stream.emitted().len == 0 and steps < 1000) {
        try engine.step();
        steps += 1;
    }
    while (!stream.finished and steps < 1000) {
        try engine.step();
        steps += 1;
    }
    try std.testing.expect(steps > 0);
    // Token-for-token equality against plain decode with drafting off.
    var plain_cfg: lanes.Config = try lanes.Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = false,
        .drafts = 0,
        .root_copies = false,
        .copy_match = 4,
    }, 16, 15);
    defer plain_cfg.deinit(gpa);
    var plain_engine = lanes.Engine.init(gpa, &plain_cfg, fake.backend(), clock.clock());
    defer plain_engine.deinit();
    var plain = try lanes.Stream.init(gpa, .{ .id = "copy4-plain", .prompt = &copy_context, .max_new = 24 });
    defer plain.deinit(gpa);
    plain.pending = 21;
    try plain_engine.addStream(&plain);
    var psteps: usize = 0;
    while (plain_engine.activeCount() > 0 and psteps < 2000) : (psteps += 1) try plain_engine.step();
    try std.testing.expectEqualSlices(u32, plain.emitted(), stream.emitted());
    // Root copies on with a spent copy window fall back to the shared rounds (draft on the fresh tail).
    try std.testing.expect(fake.drafts_calls > 0);
}
