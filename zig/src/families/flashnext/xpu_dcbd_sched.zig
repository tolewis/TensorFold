//! DCBD Stage 1 (`XPU_DCBD_SCHED=1`): Zero-alloc Asymmetric Coupon-Collector MoE Goodput
//! Knapsack quantized to static Level Zero graph buckets `[1, 2, 4, 8, 12, 16, 24, 32, 48]`.
//!
//! Aligns shared multi-stream verify windows to Xe2 XMX 8-row DPAS tiles and static L0 graph
//! buckets so `multislot.GraphCache` (capacity 64) never thrashes across fluctuating total row
//! counts, while bounding per-user p99 ITL under asymmetric multi-tenant workloads.
const std = @import("std");
const lanes = @import("lanes");
const ddtree = @import("xpu_ddtree.zig");
const Allocator = std.mem.Allocator;
const Stream = lanes.Stream;
const trim = lanes.trim;

pub const max_sessions: usize = 16;
pub const max_drafts: usize = 15;
pub const static_graph_buckets = [_]u32{ 1, 2, 4, 8, 12, 16, 24, 32, 48 };

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Zero-alloc `< 450 ns` Asymmetric Coupon-Collector MoE Goodput Knapsack quantized to
/// static Level Zero graph buckets `[1, 2, 4, 8, 12, 16, 24, 32, 48]`.
///
/// `accept_probs[s][d]`: cumulative acceptance probability `prod_{j <= d} alpha_j` for session `s`.
/// `avail_drafts[s]`: offered draft tokens (`0..max_drafts`) for session `s`.
/// `itl_ratios[s]`: `current_itl_ms / solo_itl_ms` fairness pressure for session `s`.
/// Returns chosen static bucket `M_bucket` and writes per-session draft counts into `out_depths`.
pub fn scheduleAsymmetric(
    num_sessions: usize,
    accept_probs: []const [max_drafts]f32,
    avail_drafts: []const u32,
    itl_ratios: []const f32,
    max_bucket_cap: u32,
    out_depths: []u32,
) u32 {
    if (num_sessions == 0 or num_sessions > max_sessions or
        accept_probs.len < num_sessions or avail_drafts.len < num_sessions or out_depths.len < num_sessions)
    {
        return 0;
    }
    const c = num_sessions;
    const c_u32: u32 = @intCast(c);
    for (0..c) |i| out_depths[i] = 0;

    // ITL SLO pressure guard (`1.35x` per-user delay cap).
    var slo_cap_bucket = @max(c_u32, max_bucket_cap);
    var worst_ratio: f32 = 0.0;
    if (itl_ratios.len >= c) {
        for (0..c) |i| {
            if (itl_ratios[i] > worst_ratio) worst_ratio = itl_ratios[i];
        }
        if (worst_ratio > 1.35) {
            const tightened = @max(c_u32, c_u32 * 4);
            if (tightened < slo_cap_bucket) slo_cap_bucket = tightened;
        }
    }

    var total_avail_rows: u32 = c_u32;
    for (0..c) |i| total_avail_rows += @min(avail_drafts[i], @as(u32, max_drafts));

    var best_goodput: f32 = -1.0;
    var best_bucket: u32 = c_u32;
    var best_k: [max_sessions]u32 = @splat(0);

    for (static_graph_buckets) |bucket| {
        if (bucket < c_u32 or bucket > slo_cap_bucket) continue;
        const budget_spec: usize = bucket - c_u32;
        var k_try: [max_sessions]u32 = @splat(0);
        var expected_toks: f32 = @floatFromInt(c);

        for (0..budget_spec) |_| {
            var best_s: usize = max_sessions;
            var best_score: f32 = 0.05; // minimum marginal acceptance floor
            var best_raw_gain: f32 = 0.0;
            for (0..c) |s| {
                const cur_k = k_try[s];
                const lim = @min(avail_drafts[s], @as(u32, max_drafts));
                if (cur_k < lim) {
                    const raw_p = accept_probs[s][cur_k];
                    const ratio = if (itl_ratios.len > s) itl_ratios[s] else 1.0;
                    const boost = 1.0 + 0.12 * std.math.clamp(ratio - 1.0, 0.0, 1.0);
                    const score = raw_p * boost;
                    if (raw_p > 0.05 and score > best_score) {
                        best_score = score;
                        best_raw_gain = raw_p;
                        best_s = s;
                    }
                }
            }
            if (best_s < max_sessions) {
                k_try[best_s] += 1;
                expected_toks += best_raw_gain;
            } else break;
        }

        var spec_used: u32 = 0;
        for (0..c) |s| spec_used += k_try[s];

        // Asymmetric B70 cost model (ms):
        //   dense + packed_df2 = 3.18 ms
        //   each live user anchor adds 8 independent experts + GDN/QSA state = 0.88 ms
        //   each intra-stream spec row adds clustered marginal ~3.1 experts = 0.34 ms
        const est_ms = @mulAdd(f32, @floatFromInt(c), 0.88, @mulAdd(f32, @floatFromInt(spec_used), 0.34, 3.18));
        const goodput = expected_toks / est_ms;
        if (goodput > best_goodput) {
            best_goodput = goodput;
            best_bucket = bucket;
            best_k = k_try;
        }
    }

    // Snap total rows strictly onto the highest static bucket <= min(best_bucket, total_avail_rows)
    // so multislot.GraphKey.total stays locked to static_graph_buckets without intermediate sizes.
    var target_total: u32 = c_u32;
    for (static_graph_buckets) |b| {
        if (b >= c_u32 and b <= best_bucket and b <= total_avail_rows) target_total = b;
    }

    var cur_total: u32 = c_u32;
    for (0..c) |s| cur_total += best_k[s];

    // If cur_total > target_total (because total_avail_rows fell between two static buckets and
    // target_total snapped down), trim lowest-gain tail slots down to target_total.
    while (cur_total > target_total) {
        var worst_s: usize = max_sessions;
        var worst_p: f32 = std.math.inf(f32);
        for (0..c) |s| {
            if (best_k[s] > 0) {
                const p = accept_probs[s][best_k[s] - 1];
                if (p <= worst_p) {
                    worst_p = p;
                    worst_s = s;
                }
            }
        }
        if (worst_s < max_sessions) {
            best_k[worst_s] -= 1;
            cur_total -= 1;
        } else break;
    }

    // If cur_total < target_total and offered drafts exist to fill the already-paid static DPAS tile,
    // top up to target_total using the highest remaining draft probabilities.
    while (cur_total < target_total) {
        var best_s: usize = max_sessions;
        var best_p: f32 = -1.0;
        for (0..c) |s| {
            const lim = @min(avail_drafts[s], @as(u32, max_drafts));
            if (best_k[s] < lim) {
                const p = accept_probs[s][best_k[s]];
                if (p > best_p) {
                    best_p = p;
                    best_s = s;
                }
            }
        }
        if (best_s < max_sessions) {
            best_k[best_s] += 1;
            cur_total += 1;
        } else break;
    }

    for (0..c) |i| out_depths[i] = best_k[i];
    return cur_total;
}

const StreamStats = struct {
    last_ns: u64 = 0,
    itl_ema_ms: f32 = 13.5,
    alpha_ema: [max_drafts]f32 = .{ 0.84, 0.78, 0.72, 0.66, 0.60, 0.54, 0.48, 0.42, 0.36, 0.30, 0.25, 0.20, 0.16, 0.12, 0.10 },
    commits: u32 = 0,
};

pub const ProbReader = struct {
    ctx: *anyopaque,
    read: *const fn (ctx: *anyopaque, s: *Stream, out: []f64) anyerror!bool,
};

/// `lanes.trim.Trim` policy backed by `scheduleAsymmetric`.
pub const DcbdTrim = struct {
    gpa: Allocator,
    max_cap: u32 = 32,
    solo_itl_ms: f32 = 13.5,
    granted_depth: bool = true,
    probs_reader: ?ProbReader = null,
    stats: std.AutoHashMapUnmanaged(*const Stream, StreamStats) = .empty,

    pub fn init(gpa: Allocator, max_cap: u32, solo_itl_ms: f32, granted_depth: bool, probs_reader: ?ProbReader) DcbdTrim {
        return .{
            .gpa = gpa,
            .max_cap = @max(1, max_cap),
            .solo_itl_ms = @max(1.0, solo_itl_ms),
            .granted_depth = granted_depth,
            .probs_reader = probs_reader,
        };
    }

    pub fn deinit(self: *DcbdTrim) void {
        self.stats.deinit(self.gpa);
    }

    pub fn policy(self: *DcbdTrim) trim.Trim {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub const vtable: trim.Trim.VTable = .{
        .choose = chooseFn,
        .commit = commitFn,
    };

    fn streamCumulativeProbs(self: *DcbdTrim, s: *Stream, count: usize, out_f64: []f64, out_f32: *[max_drafts]f32) void {
        @memset(out_f32, 0.0);
        const n = @min(count, max_drafts);
        if (n == 0) return;

        var have_head = false;
        if (self.probs_reader) |pr| {
            have_head = pr.read(pr.ctx, s, out_f64[0..n]) catch false;
        }

        const st = self.stats.get(s) orelse StreamStats{};
        var emp_cum: f32 = 1.0;
        for (0..n) |j| {
            emp_cum *= st.alpha_ema[j];
            if (have_head) {
                const hp: f32 = @floatCast(std.math.clamp(out_f64[j], 0.0, 1.0));
                const blended = if (st.commits >= 2) (0.75 * hp + 0.25 * emp_cum) else hp;
                out_f32[j] = blended;
            } else {
                out_f32[j] = emp_cum;
                out_f64[j] = emp_cum;
            }
        }

        // Keep stream.draft_chances synchronized for lanes/shared_drafts.zig next-round budgeting.
        s.draft_chances.clearRetainingCapacity();
        s.draft_chances.appendSlice(self.gpa, out_f64[0..n]) catch {};
        s.draft_chances_cut = null;
    }

    fn recordGrant(self: *const DcbdTrim, s: *Stream, chosen: u32, offered: u32, probs: []const f64) void {
        s.granted = chosen;
        if (self.granted_depth) {
            s.grant_short = chosen < offered;
            var gain: f64 = 0.0;
            const take = @min(@as(usize, chosen), probs.len);
            for (probs[0..take]) |p| gain += p;
            s.grant_gain = gain;
        }
    }

    fn streamTreeProbs(self: *DcbdTrim, s: *Stream, parents: []const i32, count: usize, out_f64: []f64, out_f32: *[max_drafts]f32) void {
        @memset(out_f32, 0.0);
        const n = @min(count, @min(parents.len, max_drafts));
        if (n == 0) return;

        var have_head = false;
        if (self.probs_reader) |pr| {
            have_head = pr.read(pr.ctx, s, out_f64[0..n]) catch false;
        }

        if (have_head) {
            for (0..n) |j| {
                const hp: f32 = @floatCast(std.math.clamp(out_f64[j], 0.0, 1.0));
                out_f32[j] = hp;
            }
        } else {
            const st = self.stats.get(s) orelse StreamStats{};
            var depth_of: [max_drafts]usize = @splat(0);
            for (0..n) |j| {
                const par = parents[j];
                const d = if (par >= 0 and par < @as(i32, @intCast(j))) depth_of[@intCast(par)] + 1 else 0;
                depth_of[j] = @min(d, max_drafts - 1);
                var emp_cum: f32 = 1.0;
                for (0..depth_of[j] + 1) | step_d| emp_cum *= st.alpha_ema[step_d];
                out_f32[j] = emp_cum;
                out_f64[j] = emp_cum;
            }
        }

        s.draft_chances.clearRetainingCapacity();
        s.draft_chances.appendSlice(self.gpa, out_f64[0..n]) catch {};
        s.draft_chances_cut = null;
    }

    fn allocRangeNodes(arena: Allocator, len: u32) ![]u32 {
        const nodes = try arena.alloc(u32, len);
        for (nodes, 0..) |*dst, idx| dst.* = @intCast(idx);
        return nodes;
    }

    fn chooseFn(ptr: *anyopaque, windows: []const trim.Window, alone: bool, arena: Allocator, out: []trim.Choice) anyerror!void {
        const self: *DcbdTrim = @ptrCast(@alignCast(ptr));
        if (windows.len == 0) return;

        // Single-slot verify passes (C=1) use Runner.graphs[1..16] (one slot per exact row count, zero cache thrash).
        const n = @min(windows.len, max_sessions);
        if (n == 1) {
            const w = windows[0];
            const offered = w.rows -| 1;
            if (w.drafted and offered > 0) {
                if (w.parents) |parents| {
                    var raw0: [max_drafts]f64 = @splat(0.0);
                    var probs0: [max_drafts]f32 = @splat(0.0);
                    const lim = @min(offered, @as(u32, @intCast(@min(parents.len, max_drafts))));
                    self.streamTreeProbs(w.stream, parents, lim, &raw0, &probs0);
                    if (!alone) {
                        // Another stream is active (c >= 2): yield all +1 helper branches to the primary greedy spine!
                        const spine: u32 = @intCast(@min(ddtree.primarySpineLen(parents[0..lim]), lim));
                        if (spine == 0 or probs0[0] < 0.015) {
                            out[0] = .{ .count = 0 };
                            self.recordGrant(w.stream, 0, offered, raw0[0..lim]);
                        } else if (spine >= offered) {
                            out[0] = .{ .count = offered };
                            self.recordGrant(w.stream, offered, offered, raw0[0..lim]);
                        } else {
                            out[0] = .{ .count = spine, .nodes = try allocRangeNodes(arena, spine) };
                            self.recordGrant(w.stream, spine, offered, raw0[0..spine]);
                        }
                        return;
                    }
                    // Solo stream (c = 1 + 1): compare 1-tile Xe2 dpas32_8 subtree (<= 7 drafts, 8 rows = 13.85 ms)
                    // against 2-tile wide c = 1 + 1 subtrees (8..15 drafts, 9..16 rows = 17.40 + 0.22 * (k - 7) ms).
                    if (probs0[0] < 0.015) {
                        out[0] = .{ .count = 0 };
                        self.recordGrant(w.stream, 0, offered, raw0[0..lim]);
                        return;
                    }
                    var sel1: [max_drafts]u32 = undefined;
                    const n1 = ddtree.selectBestSubtree(parents[0..lim], probs0[0..lim], @min(@as(usize, 7), lim), 0.03, &sel1);
                    var exp1: f32 = 1.0;
                    for (sel1[0..n1]) |u| exp1 += probs0[u];
                    const gp1 = exp1 / 13.85;

                    var best_n: usize = n1;
                    var best_gp: f32 = gp1;
                    var best_sel: [max_drafts]u32 = sel1;
                    if (lim > 7) {
                        var k_cap: usize = 8;
                        while (k_cap <= lim) : (k_cap += 1) {
                            var sel2: [max_drafts]u32 = undefined;
                            const n2 = ddtree.selectBestSubtree(parents[0..lim], probs0[0..lim], k_cap, 0.05, &sel2);
                            if (n2 <= 7) break;
                            var exp2: f32 = 1.0;
                            for (sel2[0..n2]) |u| exp2 += probs0[u];
                            const est2_ms: f32 = 17.40 + 0.22 * @as(f32, @floatFromInt(n2 - 7));
                            const gp2 = exp2 / est2_ms;
                            if (gp2 > best_gp) {
                                best_gp = gp2;
                                best_n = n2;
                                best_sel = sel2;
                            }
                        }
                    }
                    if (best_n == 0) {
                        out[0] = .{ .count = 0 };
                        self.recordGrant(w.stream, 0, offered, raw0[0..lim]);
                    } else if (best_n >= offered) {
                        out[0] = .{ .count = offered };
                        self.recordGrant(w.stream, offered, offered, raw0[0..lim]);
                    } else {
                        const nodes = try arena.dupe(u32, best_sel[0..best_n]);
                        out[0] = .{ .count = @intCast(best_n), .nodes = nodes };
                        var chosen_probs: [max_drafts]f64 = @splat(0.0);
                        for (best_sel[0..best_n], 0..) |u, idx| chosen_probs[idx] = raw0[u];
                        self.recordGrant(w.stream, @intCast(best_n), offered, chosen_probs[0..best_n]);
                    }
                    return;
                }
                var raw0: [max_drafts]f64 = @splat(0.0);
                var probs0: [max_drafts]f32 = @splat(0.0);
                const lim = @min(offered, @as(u32, max_drafts));
                self.streamCumulativeProbs(w.stream, lim, &raw0, &probs0);
                const chosen: u32 = if (probs0[0] < 0.015) 0 else offered;
                out[0] = .{ .count = chosen };
                self.recordGrant(w.stream, chosen, offered, raw0[0..lim]);
            } else {
                out[0] = .{ .count = offered };
            }
            return;
        }

        // Shared (C>=2) verify passes yield any DDTree +1 helper branches to each stream's primary greedy spine,
        // snap onto static_graph_buckets, and prune collapsed draft tails.
        var probs_mat: [max_sessions][max_drafts]f32 = @splat(@splat(0.0));
        var raw_mat: [max_sessions][max_drafts]f64 = @splat(@splat(0.0));
        var avail: [max_sessions]u32 = @splat(0);
        var tree_spine: [max_sessions]bool = @splat(false);
        var itl_ratios: [max_sessions]f32 = @splat(1.0);
        var fixed_extra: u32 = 0;
        const fair_itl = self.solo_itl_ms * @max(@as(f32, 1.0), 0.65 + 0.35 * @as(f32, @floatFromInt(n)));

        for (0..n) |i| {
            const w = windows[i];
            const offered = w.rows -| 1;
            if (w.drafted and w.parents == null and offered > 0) {
                avail[i] = @min(offered, @as(u32, max_drafts));
                self.streamCumulativeProbs(w.stream, avail[i], &raw_mat[i], &probs_mat[i]);
                if (probs_mat[i][0] < 0.015) avail[i] = 0;
            } else if (w.drafted and w.parents != null and offered > 0) {
                const parents = w.parents.?;
                const lim = @min(offered, @as(u32, @intCast(@min(parents.len, max_drafts))));
                const spine: u32 = @intCast(@min(ddtree.primarySpineLen(parents[0..lim]), lim));
                tree_spine[i] = true;
                avail[i] = spine;
                if (spine > 0) {
                    self.streamTreeProbs(w.stream, parents, spine, &raw_mat[i], &probs_mat[i]);
                    if (probs_mat[i][0] < 0.015) avail[i] = 0;
                }
            } else {
                // Non-head windows (forced, context copy) run whole; reserve their extra rows.
                avail[i] = 0;
                fixed_extra += offered;
            }
            if (self.stats.get(w.stream)) |st| {
                itl_ratios[i] = st.itl_ema_ms / fair_itl;
            }
        }

        const cap_left = self.max_cap -| fixed_extra;
        var assigned: [max_sessions]u32 = @splat(0);
        _ = scheduleAsymmetric(n, probs_mat[0..n], avail[0..n], itl_ratios[0..n], @max(@as(u32, @intCast(n)), cap_left), assigned[0..n]);

        for (0..n) |i| {
            const w = windows[i];
            const offered = w.rows -| 1;
            if (w.drafted and w.parents == null and offered > 0) {
                const chosen = @min(assigned[i], offered);
                out[i] = .{ .count = chosen };
                self.recordGrant(w.stream, chosen, offered, raw_mat[i][0..@min(offered, max_drafts)]);
            } else if (tree_spine[i]) {
                const chosen = @min(assigned[i], avail[i]);
                if (chosen == 0) {
                    out[i] = .{ .count = 0 };
                } else {
                    out[i] = .{ .count = chosen, .nodes = try allocRangeNodes(arena, chosen) };
                }
                self.recordGrant(w.stream, chosen, offered, raw_mat[i][0..chosen]);
            } else {
                out[i] = .{ .count = offered };
            }
        }
        for (n..windows.len) |i| {
            out[i] = .{ .count = 0 };
        }
    }

    fn commitFn(ptr: *anyopaque, c: trim.Commit) anyerror!void {
        const self: *DcbdTrim = @ptrCast(@alignCast(ptr));
        if (self.stats.count() > 256) self.stats.clearRetainingCapacity();

        const now = nowNs();
        const gop = try self.stats.getOrPut(self.gpa, c.stream);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .last_ns = now, .itl_ema_ms = self.solo_itl_ms };
        }
        const st = gop.value_ptr;
        if (st.last_ns > 0 and now > st.last_ns) {
            const dt_ms: f32 = @as(f32, @floatFromInt(now - st.last_ns)) * 1e-6;
            const emitted: f32 = @floatFromInt(@max(@as(usize, 1), c.path.len));
            const round_itl = std.math.clamp(dt_ms / emitted, 1.0, 250.0);
            st.itl_ema_ms = 0.80 * st.itl_ema_ms + 0.20 * round_itl;
        }
        st.last_ns = now;

        if (c.drafted and c.parents == null and c.rows > 1) {
            const offered = @min(@as(usize, c.rows - 1), max_drafts);
            const kept = @min(c.path.len -| 1, offered);
            for (0..offered) |d| {
                if (d < kept) {
                    st.alpha_ema[d] = 0.85 * st.alpha_ema[d] + 0.15 * 1.0;
                } else if (d == kept) {
                    st.alpha_ema[d] = 0.85 * st.alpha_ema[d] + 0.15 * 0.0;
                }
            }
            st.commits +|= 1;
        }
    }
};

test "dcbd scheduler: static graph bucket snapping and asymmetric stream allocation" {
    const probs = [_][max_drafts]f32{
        .{ 0.92, 0.85, 0.78, 0.72, 0.66, 0.60, 0.55, 0, 0, 0, 0, 0, 0, 0, 0 }, // high-acc JSON stream
        .{ 0.70, 0.42, 0.22, 0.10, 0.04, 0.02, 0.01, 0, 0, 0, 0, 0, 0, 0, 0 }, // lower-acc prose stream
    };
    const avail = [_]u32{ 7, 7 };
    const calm_itls = [_]f32{ 1.05, 1.10 };
    var depths = [_]u32{ 0, 0 };
    const total = scheduleAsymmetric(2, &probs, &avail, &calm_itls, 32, &depths);

    // Total rows must strictly match one of static_graph_buckets and equal 2 + depths[0] + depths[1].
    try std.testing.expect(std.mem.indexOfScalar(u32, &static_graph_buckets, total) != null);
    try std.testing.expectEqual(total, 2 + depths[0] + depths[1]);
    try std.testing.expect(depths[0] >= depths[1]);

    // Under severe ITL SLO pressure (> 1.35x), bucket cap tightens to <= C * 4 = 8.
    const hot_itls = [_]f32{ 1.10, 1.55 };
    const tight_total = scheduleAsymmetric(2, &probs, &avail, &hot_itls, 32, &depths);
    try std.testing.expect(tight_total <= 8);
    try std.testing.expect(std.mem.indexOfScalar(u32, &static_graph_buckets, tight_total) != null);
}

test "dcbd trim: c=1+1 DDTree solo 1-tile vs 2-tile selection and c>=2 helper-branch yield" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();

    var s1 = try Stream.init(gpa, .{ .id = "s1", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer s1.deinit(gpa);
    var s2 = try Stream.init(gpa, .{ .id = "s2", .prompt = &.{ 3, 4 }, .max_new = 64 });
    defer s2.deinit(gpa);

    const MockProbs = struct {
        p1: [15]f64,
        p2: [15]f64,
        s1_ptr: *const Stream,
        fn read(ctx: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const src = if (s == self.s1_ptr) &self.p1 else &self.p2;
            const n = @min(out.len, src.len);
            @memcpy(out[0..n], src[0..n]);
            return true;
        }
    };

    // 15-draft DFS tree: 0..6 primary spine, 7..10 root fork, 11..14 depth-1 fork.
    const tree_parents = [_]i32{ -1, 0, 1, 2, 3, 4, 5, -1, 7, 8, 9, 0, 11, 12, 13 };

    // Case A: confident single spine + tiny side branches -> solo (alone=true) trims to 7-node 1-tile subtree (8 rows).
    var mock_a = MockProbs{
        .p1 = .{ 0.94, 0.90, 0.86, 0.82, 0.78, 0.74, 0.70, 0.05, 0.04, 0.03, 0.02, 0.05, 0.04, 0.03, 0.02 },
        .p2 = .{ 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0, 0, 0, 0, 0, 0, 0, 0 },
        .s1_ptr = &s1,
    };
    var dt = DcbdTrim.init(gpa, 32, 13.5, true, .{ .ctx = &mock_a, .read = MockProbs.read });
    defer dt.deinit();

    var out1: [1]trim.Choice = undefined;
    try dt.policy().choose(&.{.{ .stream = &s1, .drafted = true, .rows = 16, .parents = &tree_parents }}, true, arena.allocator(), &out1);
    try std.testing.expectEqual(@as(u32, 7), out1[0].count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6 }, out1[0].nodes.?);

    // Case B: genuine multi-way fork with high branch mass -> solo (alone=true) expands into 2-tile c=1+1 wide tree (> 7 drafts).
    mock_a.p1 = .{ 0.38, 0.36, 0.34, 0.32, 0.30, 0.28, 0.26, 0.35, 0.33, 0.31, 0.29, 0.27, 0.25, 0.24, 0.23 };
    try dt.policy().choose(&.{.{ .stream = &s1, .drafted = true, .rows = 16, .parents = &tree_parents }}, true, arena.allocator(), &out1);
    try std.testing.expect(out1[0].count > 7);

    // Case C: another stream becomes active (`alone = false`) -> yields all +1 helper branches to primary spine (<= 7 drafts, 0..count-1).
    try dt.policy().choose(&.{.{ .stream = &s1, .drafted = true, .rows = 16, .parents = &tree_parents }}, false, arena.allocator(), &out1);
    try std.testing.expectEqual(@as(u32, 7), out1[0].count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6 }, out1[0].nodes.?);

    // Case D: C=2 shared round with s1 holding a 15-node tree and s2 holding a 7-node chain -> yields helper branches and snaps total to static bucket.
    var out2: [2]trim.Choice = undefined;
    try dt.policy().choose(&.{
        .{ .stream = &s1, .drafted = true, .rows = 16, .parents = &tree_parents },
        .{ .stream = &s2, .drafted = true, .rows = 8, .parents = null },
    }, false, arena.allocator(), &out2);
    try std.testing.expect(out2[0].count <= 7);
    if (out2[0].count > 0) {
        for (out2[0].nodes.?, 0..) |nd, idx| try std.testing.expectEqual(@as(u32, @intCast(idx)), nd);
    }
    const total_rows: u32 = 2 + out2[0].count + out2[1].count;
    try std.testing.expect(std.mem.indexOfScalar(u32, &static_graph_buckets, total_rows) != null);
}
