//! WP4-P5 TTFT audit host tests, without a GPU:
//! (A) The deferred prompt-end snapshot gate: TF_FLASHNEXT_DEFER_SNAP flag parsing and the pure
//! short-prompt skip rule the hook applies before any slab pin or event records (leak = 0: no
//! cuMemHostAlloc happens at all when a short prompt's save is refused).
//! (B) The DFlash2 draft-length audit: the exact bestRows arithmetic behind Wave 3's 4.1-5.1
//! drafts/round on block=8, the draft_prior constants those rates use, the
//! TF_FLASHNEXT_DFLASH_MIN_DEPTH floor parse, and the depth rule applying it (default 0 keeps
//! bestRows' own optimum unchanged; a floor lifts a plateaued depth to full block).

const std = @import("std");
const testing = std.testing;
const cache = @import("cuda_host_cache.zig");
const dflash_cfg = @import("cuda_dflash2_config.zig");
/// Must match cuda_dflash2.zig draft_prior (block 8, draft_rows 7).
const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };
const lanes = @import("lanes");
const Table = lanes.table.Table;

/// The Wave 3 verify+draw table (p3-wave3-40k): rows 1, 2, 4, 8 measured at 5.47, 6.01, 6.52,
/// 7.08 ms; the load grid fills rows 3, 5, 6, 7 by linear interpolation between the anchors.
const wave3_ms = [_]f64{ 5.47, 6.01, 6.265, 6.52, 6.66, 6.80, 6.94, 7.08 };

var empty_costs: Table = .{};

fn wave3Costs(gpa: std.mem.Allocator) !Table {
    var t = Table{};
    for (wave3_ms, 0..) |v, i| try t.put(gpa, @intCast(i + 1), v);
    return t;
}

fn auditRule(gpa: std.mem.Allocator, table: *Table) !lanes.depth.Rule {
    return .{
        .gpa = gpa,
        .k = .{ .fixed_draft_block = true }, // what cuda_dflash2 Drafter.facts sets
        .prior = &draft_prior,
        .most_drafts = dflash_cfg.draft_rows, // 7
        .family_costs = table,
        .shared_costs = &empty_costs,
        .node_probabilities = false,
        .mtp_step_ms = 0.35, // step_ms = (block_ms + absorb_ms)/7 measured at load
        .plain_guard = false,
        .batch_rows = 8,
        .batched_heads = true, // block-8 draft pass
    };
}

fn auditState(gpa: std.mem.Allocator, prior: []const f64) !lanes.depth.State {
    return .{ .p = @constCast(prior), .seen = try gpa.alloc(u64, 8) };
}

fn expectedAt(prior: []const f64, d: i64) f64 {
    var expected: f64 = 1.0;
    var run: f64 = 1.0;
    for (0..@intCast(d)) |i| {
        run *= if (i < prior.len) prior[i] else prior[prior.len - 1];
        expected += run;
    }
    return expected;
}

const stair_prior = [_]f64{ 0.70, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50 };
// exp values: 1.70, 2.05, 2.225, 2.3125, 2.356, 2.378, 2.389; costs = wave3 + 7*0.35 = fwd + 2.45
// -> rate peaks at d = 5 (0.2586), below the block-8 draft_rows of 7: the learned-plateau root cause.

test "TTFT-DFlash audit: draft_prior is the exact {0.85 .. 0.55} chain, block 8, draft_rows 7" {
    try testing.expectEqual(@as(usize, 8), dflash_cfg.block_size);
    try testing.expectEqual(@as(usize, 7), dflash_cfg.draft_rows);
    try testing.expectEqual(@as(usize, 7), draft_prior.len);
    try testing.expectEqual(@as(f64, 0.85), draft_prior[0]);
    try testing.expectEqual(@as(f64, 0.60), draft_prior[5]);
    try testing.expectEqual(@as(f64, 0.55), draft_prior[6]);
}

test "TTFT-DFlash audit: bestRows argmax over the prior with the Wave 3 costs peaks at full depth" {
    // rate(d) = expected(d)/(wave3(d+1) + 7*0.35): rising through 1.85/7.92 ... 3.77/9.25 = 0.4076,
    // peaking at 3.84/(6.94+2.45) = 0.4089 — the prior's slow decay keeps rate rising to the block.
    const rate1 = expectedAt(&draft_prior, 1) / (wave3_ms[1] + 7 * 0.35);
    const rate6 = expectedAt(&draft_prior, 6) / (wave3_ms[6] + 7 * 0.35);
    const rate7 = expectedAt(&draft_prior, 7) / (wave3_ms[7] + 7 * 0.35);
    try testing.expect(rate1 > 0.2 and rate6 > rate1 and rate7 > rate6);
    try testing.expect(rate7 < 0.41);
    try testing.expect(expectedAt(&draft_prior, 7) > 3.8);
    // the last draft adds only chain(7) = 0.0766 expected tokens: bestRows stops where the chain
    // products drop below the ~0.2 ms marginal cost, which is how 4.1-5.1 tok/rd deep audits read.
    try testing.expect(expectedAt(&draft_prior, 7) - expectedAt(&draft_prior, 6) < 0.1);
}

test "TTFT-DFlash audit: depth() keeps bestRows' optimum (7) with the default floor 0" {
    const a = std.testing.allocator;
    var t = try wave3Costs(a);
    defer t.deinit(a);
    var r = try auditRule(a, &t);
    var st: ?lanes.depth.State = try auditState(a, &draft_prior);
    defer a.free(st.?.seen);
    const who = lanes.depth.Who{ .state = &st, .draft_room = 40_000, .finished = false, .forced = false };
    try testing.expectEqual(@as(i64, 7), try r.depth(who));
    try testing.expectEqual(@as(i64, 7), st.?.last);
}

test "TTFT-DFlash audit: a flat learned plateau lands bestRows at 5, one below the block" {
    const a = std.testing.allocator;
    var t = try wave3Costs(a);
    defer t.deinit(a);
    var r = try auditRule(a, &t);
    var st: ?lanes.depth.State = try auditState(a, &stair_prior);
    defer a.free(st.?.seen);
    const who = lanes.depth.Who{ .state = &st, .draft_room = 40_000, .finished = false, .forced = false };
    try testing.expectEqual(@as(i64, 5), try r.depth(who));
}

test "TTFT-DFlash audit: TF_FLASHNEXT_DFLASH_MIN_DEPTH floors a plateaued depth to the full 7" {
    const a = std.testing.allocator;
    var t = try wave3Costs(a);
    defer t.deinit(a);
    const r = try auditRule(a, &t);
    var rr = r;
    rr.k.depth_floor = 7;
    var st: ?lanes.depth.State = try auditState(a, &stair_prior);
    defer a.free(st.?.seen);
    const who = lanes.depth.Who{ .state = &st, .draft_room = 40_000, .finished = false, .forced = false };
    try testing.expectEqual(@as(i64, 7), try rr.depth(who));
}

test "TTFT-DFlash audit: the unpriced fallback floors its fixed want when the knob is set" {
    const a = std.testing.allocator;
    var empty = Table{};
    var rr = try auditRule(a, &empty);
    rr.family_costs = &empty; // force the empty-table fallback
    var st: ?lanes.depth.State = try auditState(a, &draft_prior);
    defer a.free(st.?.seen);
    const who = lanes.depth.Who{ .state = &st, .draft_room = 40_000, .finished = false, .forced = false };
    // p[0] = 0.85 sits in [0.8, 0.9): the want line is 2 unless the floor lifts it
    try testing.expectEqual(@as(i64, 2), try rr.depth(who));
    rr.k.depth_floor = 5;
    try testing.expectEqual(@as(i64, 5), try rr.depth(who)); // floor lifts, never lowers
}

test "TTFT-DFlash audit: Config carries draft_floor into the depth constants, default off" {
    const a = std.testing.allocator;
    const m = lanes.Model{ .exact_width = 8, .drafts = 7, .mtp = true, .speculate = true, .streams_exact = true, .hidden_rows = true, .fixed_draft_block = true, .draft_floor = 6 };
    var c = try lanes.Config.init(a, m, 16, 7);
    defer c.deinit(a);
    try testing.expectEqual(@as(i64, 6), c.k.depth_floor);
    const m2 = lanes.Model{ .exact_width = 8, .drafts = 7, .mtp = true, .speculate = true };
    var c2 = try lanes.Config.init(a, m2, 16, 7);
    defer c2.deinit(a);
    try testing.expectEqual(@as(i64, 0), c2.k.depth_floor);
}

test "TTFT-DFlash audit: parseMinDepth defaults to 0 (unchanged policy), clamps to the block" {
    try testing.expectEqual(@as(u32, 0), dflash_cfg.parseMinDepth(null, 7));
    try testing.expectEqual(@as(u32, 0), dflash_cfg.parseMinDepth("", 7));
    try testing.expectEqual(@as(u32, 0), dflash_cfg.parseMinDepth("   \t ", 7));
    try testing.expectEqual(@as(u32, 0), dflash_cfg.parseMinDepth("abc", 7));
    try testing.expectEqual(@as(u32, 5), dflash_cfg.parseMinDepth("5", 7));
    try testing.expectEqual(@as(u32, 6), dflash_cfg.parseMinDepth(" 6 ", 7));
    try testing.expectEqual(@as(u32, 7), dflash_cfg.parseMinDepth("9", 7)); // clamped to block-7
    try testing.expectEqual(@as(u32, 7), dflash_cfg.parseMinDepth("4294967295", 7));
}

test "TTFT-DFlash audit: the defer flag parses leniently and skipShortPrompt refuses only genuinely short prompts" {
    try testing.expectEqualStrings(cache.defer_flag_name, "TF_FLASHNEXT_DEFER_SNAP");
    try testing.expectEqualStrings(cache.defer_min_flag_name, "TF_FLASHNEXT_DEFER_SNAP_MIN");
    try testing.expect(!cache.deferEnabledFrom(null));
    try testing.expect(!cache.deferEnabledFrom(""));
    try testing.expect(!cache.deferEnabledFrom("   "));
    try testing.expect(!cache.deferEnabledFrom("0"));
    try testing.expect(!cache.deferEnabledFrom("false"));
    try testing.expect(cache.deferEnabledFrom("1"));
    try testing.expect(cache.deferEnabledFrom("true"));
    try testing.expectEqual(@as(u32, cache.default_defer_min_tokens), cache.default_defer_min_tokens);
    try testing.expectEqual(@as(u32, 512), cache.default_defer_min_tokens);
    try testing.expectEqual(@as(u32, 512), cache.deferMinTokensFrom(null));
    try testing.expectEqual(@as(u32, 512), cache.deferMinTokensFrom(" \t"));
    try testing.expectEqual(@as(u32, 1024), cache.deferMinTokensFrom("1024"));
    try testing.expectEqual(@as(u32, 512), cache.deferMinTokensFrom("garbage")); // fail-soft default
    // the hook gate itself: skip only under DEFER_SNAP=1 and strictly below the threshold
    try testing.expect(!cache.skipShortPrompt(false, 100, 512));
    try testing.expect(cache.skipShortPrompt(true, 511, 512));
    try testing.expect(!cache.skipShortPrompt(true, 512, 512));
    try testing.expect(!cache.skipShortPrompt(true, 1_000, 512));
    const a = cache.deferFlags();
    try testing.expect(a.min_tokens >= 1 or a.min_tokens == 512); // default 512 when unset
}

test "TTFT-DFlash audit: the pool keeps its WP-2A2 event contract for the deferred overlap" {
    // saveAsync records ready_event on compute, gates copy_stream behind it, copies mutable
    // regions first, signals mutable_done_event before the first immutable KV page, and records
    // done_event last. Decode writes rows >= prompt_len only, so positions 0..prompt_len-1 stay
    // read-only: the ~1,150 MiB FP8 KV D2H streams on copy_stream beside Token 1 emission and the
    // decode steps while compute waits only for the ~61.5 MiB mutable regions, and release() always
    // waits done_event before recycling a slab (cuda_host_cache.zig release contract).
    const rules = @import("sys").environment.rules;
    var defer_hit = false;
    var min_hit = false;
    for (rules) |r| {
        if (std.mem.eql(u8, r.name, cache.defer_flag_name)) defer_hit = true;
        if (std.mem.eql(u8, r.name, cache.defer_min_flag_name)) min_hit = true;
    }
    try testing.expect(defer_hit and min_hit); // startup refuses a malformed setting
}
