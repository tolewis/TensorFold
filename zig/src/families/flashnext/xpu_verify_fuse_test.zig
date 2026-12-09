//! Host checks of the XPU_VERIFY_FUSE=1 kernels (zig/kernels/xpu/flashnext/fn_verify_fuse.cl) against the kernels they
//! replace, on CPU mirrors of both. The mirrors share the Q4 chain (one DPAS pass: ascending groups, fma(xs, bias,
//! fma(dot, scale, q))) and the top-k arithmetic, and differ in what the fusion changes: who owns which partial, where
//! the left folds run (registers or SLM) and which work-group routes.
//! - fn_vf_moe_down_combine_mr (16 sub-groups, ExpPar = 1: sub-group s takes the EXP_GRP groups s, s + 16, ... and
//!   the shared down as one more group, folds in SLM, 16 x R threads combine) equals fn_moe_down_mr + the shared
//!   down (fn_qmv16_f32_fast) + fn_moe_combine_fast: R = 1, 2, 7, 8, 16, FN_MOE_ISHARD 1 and 2, shared on and off,
//!   duplicate, sparse, tied and random routing;
//! - fn_vf_router_route_mr gives the PICK, WTS, EXP_GRP, ACTIVE and ROW_LIST contract of fn_router_* +
//!   fn_route_topk_compact_* (R = 1..16, TP 1/2/4 expert sharding, FN_MOE_ISHARD = 2 with local_e 256), whatever
//!   order the work-groups finish in, and its completion counter is 0 after every launch (graph replay safe);
//! - fn_vf_hc_upmix_mr_dpas equals fn_hc_upmix_mr (R = 2, 7, 8, 16; 35B and 125B shapes), at most 1 BF16 ULP, in fact
//!   bit for bit.
//! Equality is bit for bit; the stated tolerance of the work package (1e-4 abs, 1e-5 rel; 1 BF16 ULP) is asserted too.
const std = @import("std");
const t = std.testing;
const q4f = @import("xpu_q4fast.zig");
const st = @import("xpu_store.zig");
const ops = @import("xpu_ops.zig");

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s +%= 0x9E3779B97F4A7C15;
        return mix(r.s);
    }
    fn below(r: *Rng, n: usize) usize {
        return @intCast(r.next() % n);
    }
    fn uniform(r: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(r.next() >> 40)) / @as(f32, 1 << 24);
        return lo + (hi - lo) * u;
    }
};

fn mix(x: u64) u64 {
    var z = x;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn rbf(f: f32) f32 {
    return bf(toBf(f));
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn bsig(x: f32) f32 {
    return rbf(sigmoid(x));
}

fn randBf(rng: *Rng, lo: f32, hi: f32) u16 {
    return toBf(rng.uniform(lo, hi));
}

/// |a - b| <= atol + rtol * |b|, the 1e-4 abs / 1e-5 rel bound of the work package.
fn closeF32(ref: f32, got: f32) bool {
    return @abs(ref - got) <= 1e-4 + 1e-5 * @abs(ref);
}

fn ulpBf(a: u16, b: u16) u32 {
    const ai: i32 = a;
    const bi: i32 = b;
    return @abs(ai - bi);
}

/// A Q4-G32 matrix in the 16-column tile layout: nibble, scale and bias of (tile group, lane) hashed from a seed.
const Q4Gen = struct {
    seed: u64,
    fn h(g: Q4Gen, tg: usize, l: usize, kk: usize) u64 {
        return mix(g.seed ^ (@as(u64, tg) << 24) ^ (@as(u64, l) << 8) ^ @as(u64, kk));
    }
    fn nib(g: Q4Gen, tg: usize, l: usize, kk: usize) u32 {
        return @intCast(g.h(tg, l, kk) & 15);
    }
    fn scale(g: Q4Gen, tg: usize, l: usize) f32 {
        return bf(toBf(0.002 + 0.01 * @as(f32, @floatFromInt(g.h(tg, l, 64) & 1023)) / 1024.0));
    }
    fn bias(g: Q4Gen, tg: usize, l: usize) f32 {
        return bf(toBf(-0.08 + 0.16 * @as(f32, @floatFromInt(g.h(tg, l, 65) & 1023)) / 1024.0));
    }
};

/// One sub-group's q4_run1 / q4_runn / Q4_RUN_MR chain for lane `l` of the tile at group base `tgb`: groups
/// g0 .. g0 + n of bf16 row `x`, q = fma(xs, bias - 128 * scale, fma(dot, scale, q)) in ascending group order.
fn q4Chain(q_in: f32, w: Q4Gen, tgb: usize, l: usize, x: []const u16, g0: usize, n: usize) f32 {
    var q = q_in;
    for (g0..g0 + n) |g| {
        var dot: f32 = 0.0;
        var xs: f32 = 0.0;
        for (0..32) |kk| {
            const xv = bf(x[g * 32 + kk]);
            dot += xv * @as(f32, @floatFromInt(128 + w.nib(tgb + g, l, kk)));
            xs += xv;
        }
        const sc = w.scale(tgb + g, l);
        const ba = @mulAdd(f32, -128.0, sc, w.bias(tgb + g, l));
        q = @mulAdd(f32, xs, ba, @mulAdd(f32, dot, sc, q));
    }
    return q;
}

fn fold(p: []const f32) f32 {
    var s = p[0];
    for (p[1..]) |x| s += x;
    return s;
}

/// The model shape of the kernels at load batch `qb` (FN_D = 512 * QB; 35B: QB 4, 125B: QB 5).
const Shape = struct {
    experts: usize,
    topk: usize,
    qb: usize,
    md_ks: usize = 4, // MD_KS: 4, or 2 with FN_MOE_ISHARD = 2
    fn slots(s: Shape) usize {
        return s.topk + 1;
    }
    fn d(s: Shape) usize {
        return 512 * s.qb;
    }
    fn dTiles(s: Shape) usize {
        return s.d() / 16;
    }
    fn moeGroups(s: Shape) usize {
        return s.md_ks * s.qb;
    }
    fn moeW(s: Shape) usize {
        return s.moeGroups() * 32;
    }
    fn lowGroups(s: Shape) usize {
        return 2 * s.qb;
    }
    fn lowK(s: Shape) usize {
        return s.lowGroups() * 32;
    }
    fn wide(s: Shape) usize {
        return 4 * s.d();
    }
    fn routerTiles(s: Shape) usize {
        return (s.experts + 1 + 15) / 16;
    }
};

const shapes = [_]Shape{
    .{ .experts = 256, .topk = 8, .qb = 1 },
    .{ .experts = 512, .topk = 10, .qb = 2 },
    .{ .experts = 256, .topk = 8, .qb = 4 }, // Qwen4-35B
    .{ .experts = 512, .topk = 10, .qb = 5 }, // Qwen4-125B
};

// ---- Router top-k + compaction ----

const RowPick = struct {
    pick: [11]i32 = @splat(-9),
    wts: [11]u32 = @splat(0xDEAD),
};

/// Mirror of topk_row in fn_verify_fuse.cl (one sub-group: lane holds experts j * 16 + lane, ties lowest id).
fn topkRow(row: []const f32, s: Shape) RowPick {
    const per = s.experts / 16;
    var v: [16][32]f32 = undefined;
    for (0..16) |lane| for (0..per) |j| {
        v[lane][j] = row[j * 16 + lane];
    };
    var top: f32 = 0.0;
    var total: f32 = 0.0;
    var mine: [16]f32 = @splat(0.0);
    var my_pick: [16]i32 = @splat(0);
    for (0..s.topk) |k| {
        var bvs: [16]f32 = undefined;
        var bis: [16]i32 = undefined;
        var win_v: f32 = -std.math.inf(f32);
        for (0..16) |lane| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = std.math.maxInt(i32);
            for (0..per) |j| {
                const idx: i32 = @intCast(j * 16 + lane);
                if (v[lane][j] > bv or (v[lane][j] == bv and idx < bi)) {
                    bv = v[lane][j];
                    bi = idx;
                }
            }
            bvs[lane] = bv;
            bis[lane] = bi;
            win_v = @max(win_v, bv);
        }
        var win_i: i32 = std.math.maxInt(i32);
        for (0..16) |lane| win_i = @min(win_i, if (bvs[lane] == win_v) bis[lane] else std.math.maxInt(i32));
        if (k == 0) top = win_v;
        for (0..16) |lane| for (0..per) |j| {
            if (@as(i32, @intCast(j * 16 + lane)) == win_i) v[lane][j] = -std.math.inf(f32);
        };
        const ex = @exp(win_v - top);
        total += ex;
        mine[k] = ex;
        my_pick[k] = win_i;
    }
    var o: RowPick = .{};
    for (0..s.topk) |lane| {
        o.pick[lane] = my_pick[lane];
        o.wts[lane] = @bitCast(rbf(mine[lane] / total));
    }
    o.pick[s.topk] = @intCast(s.experts);
    o.wts[s.topk] = @bitCast(rbf(sigmoid(rbf(row[s.experts]))));
    return o;
}

/// The contract of fn_route_topk (stock): the k-th pick is the k-th largest logit, lowest id first among equals;
/// weight k is rbf(exp(v_k - v_0) / sum), the shared gate rbf(sigmoid(rbf(logit))). A plain sort, no sub-groups.
fn topkGolden(row: []const f32, s: Shape) RowPick {
    var taken: [512]bool = @splat(false);
    var o: RowPick = .{};
    var top: f32 = 0.0;
    var total: f32 = 0.0;
    var ex: [16]f32 = undefined;
    for (0..s.topk) |k| {
        var bi: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        var found = false;
        for (0..s.experts) |e| {
            if (taken[e]) continue;
            if (!found or row[e] > bv) {
                bv = row[e];
                bi = e;
                found = true;
            }
        }
        taken[bi] = true;
        if (k == 0) top = bv;
        ex[k] = @exp(bv - top);
        total += ex[k];
        o.pick[k] = @intCast(bi);
    }
    for (0..s.topk) |k| o.wts[k] = @bitCast(rbf(ex[k] / total));
    o.pick[s.topk] = @intCast(s.experts);
    o.wts[s.topk] = @bitCast(rbf(sigmoid(rbf(row[s.experts]))));
    return o;
}

const Compact = struct {
    active: [16 * 10]i32 = @splat(-9),
    exp_grp: [16 * 10]i32 = @splat(-9),
    n_act: [2]i32 = .{ -9, -9 },
    row_list: [16 * 11]i32 = @splat(-9),
};

/// Mirror of stock fn_moe_compact for R = 1..16.
fn compactStock(picks: []const i32, r_n: usize, s: Shape, first_e: i32, local_e: usize) Compact {
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..s.topk) |sl| {
            const le = picks[sl] - first_e;
            if (le >= 0 and le < local_e) {
                o.active[rc] = @intCast((sl << 10) | @as(usize, @intCast(le)));
                o.exp_grp[rc] = @intCast((@as(usize, @intCast(le)) << 22) | (1 << 16) | rc);
                o.row_list[rc] = @intCast(rc);
                rc += 1;
            }
        }
        o.row_list[rc] = -1;
        o.n_act = .{ @intCast(rc), @intCast(rc) };
        return o;
    }
    var e_cnt: [512]i32 = @splat(0);
    var e_cur: [512]i32 = @splat(0);
    for (0..r_n) |r| for (0..s.topk) |sl| {
        const le = picks[r * s.slots() + sl] - first_e;
        if (le >= 0 and le < local_e) e_cnt[@intCast(le)] += 1;
    };
    var p_acc: i32 = 0;
    var g_acc: i32 = 0;
    var g_off: [512]i32 = @splat(0);
    for (0..local_e) |le| {
        e_cur[le] = p_acc;
        g_off[le] = g_acc;
        p_acc += e_cnt[le];
        g_acc += (e_cnt[le] + 31) >> 5;
    }
    o.n_act = .{ g_acc, p_acc };
    for (0..local_e) |le| {
        const c = e_cnt[le];
        var g: i32 = 0;
        while (g * 32 < c) : (g += 1) {
            const m = @min(32, c - g * 32);
            o.exp_grp[@intCast(g_off[le] + g)] = @intCast((le << 22) | (@as(usize, @intCast(m)) << 16) | @as(usize, @intCast(e_cur[le] + g * 32)));
        }
    }
    for (0..r_n) |r| {
        var rc: usize = 0;
        for (0..s.topk) |sl| {
            const le = picks[r * s.slots() + sl] - first_e;
            if (le >= 0 and le < local_e) {
                const pair = e_cur[@intCast(le)];
                e_cur[@intCast(le)] += 1;
                o.active[@intCast(pair)] = @intCast((r << 14) | (sl << 10) | @as(usize, @intCast(le)));
                o.row_list[r * s.slots() + rc] = pair;
                rc += 1;
            }
        }
        o.row_list[r * s.slots() + rc] = -1;
    }
    return o;
}

/// Mirror of the compaction the last work-group of fn_vf_router_route_mr runs on its picks: R = 1 scans lane k's pick
/// in one sub-group; R = 2..16 sets the expert and row masks, then 512 threads (one expert each, 32 sub-groups of 16
/// lanes) scan the counts in ascending expert order.
fn vfCompact(rows: []const RowPick, r_n: usize, s: Shape, first_e: i32, local_e: usize) Compact {
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..16) |lane| {
            if (lane >= s.topk) continue;
            const le = rows[0].pick[lane] - first_e;
            if (le >= 0 and le < local_e) {
                o.active[rc] = @intCast((lane << 10) | @as(usize, @intCast(le)));
                o.exp_grp[rc] = @intCast((@as(usize, @intCast(le)) << 22) | (1 << 16) | rc);
                o.row_list[rc] = @intCast(rc);
                rc += 1;
            }
        }
        o.row_list[rc] = -1;
        o.n_act = .{ @intCast(rc), @intCast(rc) };
        return o;
    }
    var emask: [512]u32 = @splat(0);
    var rmask: [16]u32 = @splat(0);
    for (0..r_n * s.topk) |tid| {
        const pr = tid / s.topk;
        const ps = tid % s.topk;
        const le = rows[pr].pick[ps] - first_e;
        if (le >= 0 and le < local_e) {
            emask[@intCast(le)] |= @as(u32, 1) << @intCast(pr);
            rmask[pr] |= @as(u32, 1) << @intCast(ps);
        }
    }
    var cnt: [512]i32 = @splat(0);
    for (0..512) |tid| cnt[tid] = if (tid < local_e) @popCount(emask[tid]) else 0;
    var sg_c: [32]i32 = undefined;
    var sg_g: [32]i32 = undefined;
    for (0..32) |sg| {
        var c: i32 = 0;
        var g: i32 = 0;
        for (0..16) |lane| {
            c += cnt[sg * 16 + lane];
            g += if (cnt[sg * 16 + lane] > 0) 1 else 0;
        }
        sg_c[sg] = c;
        sg_g[sg] = g;
    }
    var estart: [512]i32 = @splat(0);
    var p_all: i32 = 0;
    var g_all: i32 = 0;
    for (0..32) |sg| {
        var p0: i32 = 0;
        var g0: i32 = 0;
        for (0..sg) |i| {
            p0 += sg_c[i];
            g0 += sg_g[i];
        }
        for (0..16) |lane| { // the exclusive sub-group scans, then the sub-group prefix
            const tid = sg * 16 + lane;
            if (cnt[tid] > 0) {
                o.exp_grp[@intCast(g0)] = @intCast((tid << 22) | (@as(usize, @intCast(cnt[tid])) << 16) | @as(usize, @intCast(p0)));
                estart[tid] = p0;
                p0 += cnt[tid];
                g0 += 1;
            }
        }
        p_all += sg_c[sg];
        g_all += sg_g[sg];
    }
    o.n_act = .{ g_all, p_all };
    for (0..r_n * s.topk) |tid| {
        const pr = tid / s.topk;
        const ps = tid % s.topk;
        const le = rows[pr].pick[ps] - first_e;
        if (le >= 0 and le < local_e) {
            const lu: usize = @intCast(le);
            const pair = estart[lu] + @as(i32, @popCount(emask[lu] & ((@as(u32, 1) << @intCast(pr)) - 1)));
            o.active[@intCast(pair)] = @intCast((pr << 14) | (ps << 10) | lu);
            o.row_list[pr * s.slots() + @popCount(rmask[pr] & ((@as(u32, 1) << @intCast(ps)) - 1))] = pair;
        }
    }
    for (0..r_n) |r| o.row_list[r * s.slots() + @popCount(rmask[r])] = -1;
    return o;
}

const RouterPattern = enum { random, all_equal, quantized, spikes, tied_tops, duplicate, sparse };

fn fillRouterRow(row: []f32, s: Shape, pat: RouterPattern, r: usize, rng: *Rng) void {
    const e_n = s.experts;
    switch (pat) {
        .random, .duplicate => for (row[0..e_n]) |*x| {
            x.* = rng.uniform(-4.0, 4.0);
        },
        .all_equal => @memset(row[0..e_n], 0.25),
        .quantized => for (row[0..e_n]) |*x| {
            x.* = @round(rng.uniform(-1.0, 1.0) * 4.0) / 4.0;
        },
        .spikes => {
            for (row[0..e_n]) |*x| x.* = rng.uniform(-1.0, 0.0);
            for (0..s.topk) |k| row[rng.below(e_n)] = if (k % 3 == 0) 12.0 else 10.0 + rng.uniform(0.0, 1.0);
        },
        .tied_tops => {
            for (row[0..e_n]) |*x| x.* = rng.uniform(-2.0, 1.0);
            for (0..2 * s.topk) |k| row[(k * 37 + rng.below(16)) % e_n] = 3.5;
        },
        .sparse => { // row r owns the experts r * topk .. r * topk + topk - 1 alone: every expert has 1 pair
            for (row[0..e_n]) |*x| x.* = rng.uniform(-3.0, -1.0);
            for (0..s.topk) |k| row[(r * s.topk + k) % e_n] = 5.0 + 0.25 * @as(f32, @floatFromInt(k));
        },
    }
    row[e_n] = rng.uniform(-3.0, 3.0);
}

fn fillLogits(logits: []f32, r_n: usize, s: Shape, pat: RouterPattern, rng: *Rng) void {
    const stride = s.experts + 1;
    for (0..r_n) |r| fillRouterRow(logits[r * stride ..][0..stride], s, pat, r, rng);
    if (pat == .duplicate) for (1..r_n) |r| @memcpy(logits[r * stride ..][0..stride], logits[0..stride]);
}

fn expectCompactEqual(a: Compact, b: Compact, r_n: usize, s: Shape) !void {
    try t.expectEqual(a.n_act, b.n_act);
    const groups: usize = @intCast(a.n_act[0]);
    try t.expectEqualSlices(i32, a.exp_grp[0..groups], b.exp_grp[0..groups]);
    if (r_n == 1) {
        const pairs: usize = @intCast(a.n_act[1]);
        try t.expectEqualSlices(i32, a.active[0..pairs], b.active[0..pairs]);
        try t.expectEqualSlices(i32, a.row_list[0 .. pairs + 1], b.row_list[0 .. pairs + 1]);
    }
    for (0..r_n) |r| {
        var c: usize = 0;
        while (true) : (c += 1) {
            const pa = a.row_list[r * s.slots() + c];
            const pb = b.row_list[r * s.slots() + c];
            try t.expectEqual(pa < 0, pb < 0);
            if (pa < 0) break;
            try t.expectEqual(a.active[@intCast(pa)], b.active[@intCast(pb)]); // the same (row, slot, expert), slot order
        }
    }
    for (0..groups) |g| {
        const eg = b.exp_grp[g];
        const m: usize = @intCast((eg >> 16) & 0x3F);
        const p0: usize = @intCast(eg & 0xFFFF);
        try t.expect(m >= 1 and m <= 16);
        for (p0..p0 + m) |p| try t.expectEqual(eg >> 22, b.active[p] & 0x3FF);
    }
}

/// One fn_vf_router_route_mr launch: `nb` work-groups finish in `order`, each writes its 16-column logit tile and
/// counts in; the last one routes from L. L starts poisoned, so a route that read L before every tile landed fails.
const Launch = struct {
    counter: u32 = 0, // N_ACT[2]
    fn run(l: *Launch, logits: []const f32, order: []const usize, r_n: usize, s: Shape, first_e: i32, local_e: usize, rows: []RowPick) Compact {
        const stride = s.experts + 1;
        var lbuf: [16 * 513]f32 = @splat(std.math.nan(f32));
        var routed: ?Compact = null;
        for (order) |wg| {
            for (0..r_n) |r| for (0..16) |col16| {
                const col = wg * 16 + col16;
                if (col < stride) lbuf[r * stride + col] = logits[r * stride + col];
            };
            const prev = l.counter;
            l.counter += 1;
            if (prev == order.len - 1) {
                l.counter = 0; // the last work-group writes the counter back
                for (0..r_n) |r| {
                    for (lbuf[r * stride ..][0..stride]) |x| std.debug.assert(!std.math.isNan(x));
                    rows[r] = topkRow(lbuf[r * stride ..][0..stride], s);
                }
                routed = vfCompact(rows, r_n, s, first_e, local_e);
            }
        }
        return routed.?;
    }
};

test "xpu verify fuse: router + route gives fn_router + fn_route_topk_compact's picks, weights and compaction" {
    var rng: Rng = .{ .s = 0x7f_a001 };
    var cases: usize = 0;
    for ([_]Shape{ shapes[2], shapes[3] }) |s| {
        try t.expectEqual(@as(u32, @intCast(s.routerTiles())), st.vfRouterTiles(s.experts));
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const local_e = s.experts / tp;
            for (0..tp) |rk| {
                const first_e: i32 = @intCast(rk * local_e);
                for ([_]usize{ 1, 2, 3, 7, 8, 9, 16 }) |r_n| {
                    for (std.enums.values(RouterPattern)) |pat| {
                        var logits: [16 * 513]f32 = undefined;
                        fillLogits(&logits, r_n, s, pat, &rng);
                        var rows: [16]RowPick = undefined;
                        var order: [33]usize = undefined;
                        for (0..s.routerTiles()) |i| order[i] = i;
                        rng.s ^= r_n;
                        for (0..s.routerTiles()) |i| std.mem.swap(usize, &order[i], &order[rng.below(s.routerTiles())]);
                        var ln: Launch = .{};
                        const b = ln.run(&logits, order[0..s.routerTiles()], r_n, s, first_e, local_e, &rows);
                        try t.expectEqual(@as(u32, 0), ln.counter);
                        var picks: [16 * 11]i32 = @splat(0);
                        for (0..r_n) |r| {
                            const row = logits[r * (s.experts + 1) ..][0 .. s.experts + 1];
                            const gold = topkGolden(row, s);
                            try t.expectEqualSlices(i32, gold.pick[0..s.slots()], rows[r].pick[0..s.slots()]);
                            try t.expectEqualSlices(u32, gold.wts[0..s.slots()], rows[r].wts[0..s.slots()]);
                            @memcpy(picks[r * s.slots() ..][0..s.slots()], gold.pick[0..s.slots()]);
                        }
                        try expectCompactEqual(compactStock(&picks, r_n, s, first_e, local_e), b, r_n, s);
                        cases += 1;
                    }
                }
            }
        }
    }
    std.debug.print("xpu verify fuse router+route: {d} cases (R 1..16, TP 1/2/4, 7 router patterns, shuffled work-group order) equal the stock contract\n", .{cases});
}

test "xpu verify fuse moe_ishard: router + route with every expert local (local_e 256, first_e 0) on the 35B shape" {
    var rng: Rng = .{ .s = 0x7f_a002 };
    const s = shapes[2];
    var cases: usize = 0;
    for ([_]usize{ 1, 2, 8, 16 }) |r_n| for (std.enums.values(RouterPattern)) |pat| {
        var logits: [16 * 513]f32 = undefined;
        fillLogits(&logits, r_n, s, pat, &rng);
        var rows: [16]RowPick = undefined;
        var order: [17]usize = undefined;
        for (0..17) |i| order[i] = 16 - i; // the tile of the shared gate lands first
        var ln: Launch = .{};
        const b = ln.run(&logits, &order, r_n, s, 0, 256, &rows);
        var picks: [16 * 9]i32 = @splat(0);
        for (0..r_n) |r| @memcpy(picks[r * 9 ..][0..9], topkGolden(logits[r * 257 ..][0..257], s).pick[0..9]);
        const a = compactStock(&picks, r_n, s, 0, 256);
        try expectCompactEqual(a, b, r_n, s);
        // all 8 picks of every row are local: R * 8 pairs in total
        try t.expectEqual(@as(i32, @intCast(r_n * 8)), b.n_act[1]);
        cases += 1;
    };
    std.debug.print("xpu verify fuse moe_ishard router+route: {d} cases, every pick local\n", .{cases});
}

test "xpu verify fuse: the completion counter is 0 after every launch, so a recorded pass replays without a host reset" {
    var rng: Rng = .{ .s = 0x7f_a003 };
    const s = shapes[2];
    var ln: Launch = .{}; // one counter for all rounds, as the device's N_ACT[2]
    var rounds: usize = 0;
    for (0..48) |i| {
        const r_n = 1 + (i * 5) % 16;
        const pat: RouterPattern = std.enums.values(RouterPattern)[i % 7];
        var logits: [16 * 513]f32 = undefined;
        fillLogits(&logits, r_n, s, pat, &rng);
        var order: [17]usize = undefined;
        for (0..17) |k| order[k] = k;
        for (0..17) |k| std.mem.swap(usize, &order[k], &order[rng.below(17)]);
        var rows: [16]RowPick = undefined;
        const b = ln.run(&logits, &order, r_n, s, 0, 256, &rows);
        try t.expectEqual(@as(u32, 0), ln.counter);
        var picks: [16 * 9]i32 = @splat(0);
        for (0..r_n) |r| @memcpy(picks[r * 9 ..][0..9], topkGolden(logits[r * 257 ..][0..257], s).pick[0..9]);
        try expectCompactEqual(compactStock(&picks, r_n, s, 0, 256), b, r_n, s);
        rounds += 1;
    }
    std.debug.print("xpu verify fuse counter: {d} consecutive launches (R 1..16), counter back to 0 each time\n", .{rounds});
}

test "xpu verify fuse: the sub-group top-k equals the plain sort at every tie (all equal, tied tops, quantized)" {
    var rng: Rng = .{ .s = 0x7f_a004 };
    var n: usize = 0;
    for ([_]Shape{ shapes[2], shapes[3] }) |s| for ([_]RouterPattern{ .all_equal, .tied_tops, .quantized, .random, .spikes }) |pat| for (0..16) |_| {
        var row: [513]f32 = undefined;
        fillRouterRow(&row, s, pat, 0, &rng);
        const a = topkRow(row[0 .. s.experts + 1], s);
        const g = topkGolden(row[0 .. s.experts + 1], s);
        try t.expectEqualSlices(i32, g.pick[0..s.slots()], a.pick[0..s.slots()]);
        try t.expectEqualSlices(u32, g.wts[0..s.slots()], a.wts[0..s.slots()]);
        n += 1;
    };
    std.debug.print("xpu verify fuse top-k: {d} rows equal the plain sort\n", .{n});
}

// ---- MoE down + shared down + combine ----

const MoeWin = struct {
    r_n: usize,
    rows: [16]RowPick,
    cp: Compact,
    moe_act: []u16, // [pairs, moe_w]
    sh_act: []u16, // [R, sh_k]
    sh_k: usize,

    fn init(gpa: std.mem.Allocator, s: Shape, logits: []const f32, r_n: usize, first_e: i32, local_e: usize, sh_k: usize, seed: u64) !MoeWin {
        var w: MoeWin = .{ .r_n = r_n, .rows = undefined, .cp = undefined, .moe_act = undefined, .sh_act = undefined, .sh_k = sh_k };
        for (0..r_n) |r| w.rows[r] = topkRow(logits[r * (s.experts + 1) ..][0 .. s.experts + 1], s);
        w.cp = vfCompact(&w.rows, r_n, s, first_e, local_e);
        const pairs: usize = @intCast(w.cp.n_act[1]);
        w.moe_act = try gpa.alloc(u16, @max(pairs, 1) * s.moeW());
        for (0..pairs) |p| {
            const pk = w.cp.active[p];
            const row: usize = @intCast((pk >> 14) & 0x3FFF);
            const le: usize = @intCast(pk & 0x3FF);
            for (0..s.moeW()) |col| w.moe_act[p * s.moeW() + col] = toBf(@as(f32, @floatFromInt(@as(i64, @intCast(mix(seed ^ (row << 40) ^ (le << 20) ^ col) & 0xFFF)) - 2048)) / 1024.0);
        }
        w.sh_act = try gpa.alloc(u16, r_n * sh_k);
        for (0..r_n) |r| for (0..sh_k) |col| {
            w.sh_act[r * sh_k + col] = toBf(@as(f32, @floatFromInt(@as(i64, @intCast(mix(seed ^ 0x5a5a ^ (r << 40) ^ col) & 0xFFF)) - 2048)) / 1024.0);
        };
        return w;
    }

    fn deinit(w: MoeWin, gpa: std.mem.Allocator) void {
        gpa.free(w.moe_act);
        gpa.free(w.sh_act);
    }

    fn wt(w: *const MoeWin, r: usize, slot: usize) f32 {
        return @bitCast(w.rows[r].wts[slot]);
    }
};

const MoeW = struct { down: Q4Gen, sh_down: Q4Gen };

/// Stock: fn_moe_down_mr (MD_KS partials of QB groups, left fold) + fn_qmv16_f32_fast (the shared down's ks partials
/// of gps groups) + fn_moe_combine_fast (fma chain in ROW_LIST order, then the shared expert). OUT [R, cols].
fn moeStock(s: Shape, mw: MoeW, w: *const MoeWin, has_sh: bool, cols: []const usize, out: []f32) void {
    const sh_groups = w.sh_k / 32;
    const plan = q4f.qmvPlan(w.sh_k, s.d());
    const gps = sh_groups / plan.ks;
    for (cols, 0..) |col, ci| {
        const nb = col / 16;
        const l = col % 16;
        for (0..w.r_n) |r| {
            var total: f32 = 0.0;
            for (0..s.topk) |c| {
                const pair = w.cp.row_list[r * s.slots() + c];
                if (pair < 0) break;
                const pu: usize = @intCast(pair);
                const le: usize = @intCast(w.cp.active[pu] & 0x3FF);
                const slot: usize = @intCast((w.cp.active[pu] >> 10) & 0xF);
                var kp: [4]f32 = undefined;
                const tgb = (le * s.dTiles() + nb) * s.moeGroups();
                for (0..s.md_ks) |ks| kp[ks] = q4Chain(0.0, mw.down, tgb, l, w.moe_act[pu * s.moeW() ..][0..s.moeW()], ks * s.qb, s.qb);
                total = @mulAdd(f32, fold(kp[0..s.md_ks]), w.wt(r, slot), total);
            }
            if (has_sh) {
                var sp: [8]f32 = undefined;
                for (0..plan.ks) |p| sp[p] = q4Chain(0.0, mw.sh_down, nb * sh_groups, l, w.sh_act[r * w.sh_k ..][0..w.sh_k], p * gps, gps);
                total = @mulAdd(f32, fold(sp[0..plan.ks]), w.wt(r, s.topk), total);
            }
            out[r * cols.len + ci] = total;
        }
    }
}

/// Mirror of fn_vf_moe_down_combine_mr: 16 sub-groups, sub-group sg takes the tasks sg, sg + 16, ... (tasks 0..ng - 1
/// are the EXP_GRP groups, task ng the shared down when has_sh). The partials fold left in SLM (`md` per pair row,
/// `shl` per row) as `ks == 0 ? q : slm + q`; then 16 x R threads run the combine.
fn moeVf(s: Shape, mw: MoeW, w: *const MoeWin, has_sh: bool, cols: []const usize, out: []f32) !void {
    const sh_groups = w.sh_k / 32;
    const plan = q4f.qmvPlan(w.sh_k, s.d());
    const sh_ks: usize = if (has_sh) plan.ks else 1;
    const gps = sh_groups / sh_ks;
    const ng: usize = @intCast(w.cp.n_act[0]);
    const tasks = ng + @as(usize, @intFromBool(has_sh));
    var md: [160]f32 = undefined; // SLM: [pair][lane], this column's lane
    var shl: [16]f32 = undefined;
    for (cols, 0..) |col, ci| {
        const nb = col / 16;
        const l = col % 16;
        @memset(&md, std.math.nan(f32)); // unwritten rows must never reach the combine
        @memset(&shl, std.math.nan(f32));
        var owner: [160]i32 = @splat(-1);
        for (0..16) |sg| {
            var gi = sg;
            while (gi < tasks) : (gi += 16) {
                if (gi < ng) {
                    const grp: u32 = @bitCast(w.cp.exp_grp[gi]);
                    const le: usize = (grp >> 22) & 0x1FF;
                    const m: usize = (grp >> 16) & 0x3F;
                    const p0: usize = grp & 0xFFFF;
                    const tgb = (le * s.dTiles() + nb) * s.moeGroups();
                    for (0..s.md_ks) |ks| for (0..m) |r| {
                        const q = q4Chain(0.0, mw.down, tgb, l, w.moe_act[(p0 + r) * s.moeW() ..][0..s.moeW()], ks * s.qb, s.qb);
                        md[p0 + r] = if (ks == 0) q else md[p0 + r] + q;
                        owner[p0 + r] = @intCast(sg);
                    };
                } else {
                    for (0..sh_ks) |pp| for (0..w.r_n) |r| {
                        const q = q4Chain(0.0, mw.sh_down, nb * sh_groups, l, w.sh_act[r * w.sh_k ..][0..w.sh_k], pp * gps, gps);
                        shl[r] = if (pp == 0) q else shl[r] + q;
                    };
                }
            }
        }
        // the SLM budget: pair rows + shared rows stay under 16 KiB, so 4 work-groups fit a Xe core
        try t.expect(@as(usize, @intCast(w.cp.n_act[1])) <= 16 * s.topk);
        for (0..w.r_n) |r| {
            var total: f32 = 0.0;
            for (0..s.topk) |c| {
                const pair = w.cp.row_list[r * s.slots() + c];
                if (pair < 0) break;
                const pu: usize = @intCast(pair);
                const slot: usize = @intCast((w.cp.active[pu] >> 10) & 0xF);
                try t.expect(owner[pu] >= 0);
                total = @mulAdd(f32, md[pu], w.wt(r, slot), total);
            }
            if (has_sh) total = @mulAdd(f32, shl[r], w.wt(r, s.topk), total);
            out[r * cols.len + ci] = total;
        }
    }
}

fn expectBitsAndClose(ref: []const f32, got: []const f32) !void {
    try t.expectEqual(ref.len, got.len);
    for (ref, got) |a, b| {
        try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        try t.expect(closeF32(a, b));
    }
}

fn moeCase(gpa: std.mem.Allocator, rng: *Rng, s: Shape, tp: usize, sh_div: usize, pats: []const RouterPattern, rs: []const usize) !usize {
    const mw: MoeW = .{ .down = .{ .seed = 0x0d0e + s.qb }, .sh_down = .{ .seed = 0x5d0e + s.qb } };
    const sh_k = 128 * s.qb / sh_div; // sh_w = 128 * QB (35B 512, 125B 640), halved by TP 2
    const local_e = s.experts / tp;
    const first_e: i32 = @intCast((tp - 1) * local_e);
    const cols = [_]usize{ 0, 5, 15, s.d() / 2 + 3, s.d() - 16, s.d() - 1 };
    var n: usize = 0;
    for (rs) |r_n| for (pats) |pat| for ([_]bool{ true, false }) |has_sh| {
        var logits: [16 * 513]f32 = undefined;
        fillLogits(&logits, r_n, s, pat, rng);
        const win = try MoeWin.init(gpa, s, &logits, r_n, first_e, local_e, sh_k, rng.next());
        defer win.deinit(gpa);
        var ref: [16 * cols.len]f32 = undefined;
        var got: [16 * cols.len]f32 = undefined;
        moeStock(s, mw, &win, has_sh, &cols, &ref);
        try moeVf(s, mw, &win, has_sh, &cols, &got);
        try expectBitsAndClose(ref[0 .. r_n * cols.len], got[0 .. r_n * cols.len]);
        n += 1;
    };
    return n;
}

test "xpu verify fuse: fn_vf_moe_down_combine_mr equals fn_moe_down_mr + shared down + fn_moe_combine_fast (R 1, 2, 7, 8, 16)" {
    const gpa = t.allocator;
    var rng: Rng = .{ .s = 0x7f_b001 };
    var n: usize = 0;
    const pats = [_]RouterPattern{ .random, .duplicate, .sparse, .tied_tops };
    // reduced shapes (every pattern, TP 1 and 2), then the model shapes
    for (shapes[0..2]) |s| for ([_]usize{ 1, 2 }) |tp| {
        n += try moeCase(gpa, &rng, s, tp, 1, &pats, &.{ 1, 2, 7, 8, 16 });
    };
    for (shapes[2..4]) |s| for ([_]usize{ 1, 2 }) |tp| {
        n += try moeCase(gpa, &rng, s, tp, tp, &pats, &.{ 1, 2, 8, 16 });
    };
    std.debug.print("xpu verify fuse moe down+combine: {d} windows (shared on/off, duplicate/sparse/tied/random routing) equal the stock 3 launches, max_abs_err=0\n", .{n});
}

test "xpu verify fuse moe_ishard: fn_vf_moe_down_combine_mr with FN_MOE_ISHARD = 2 (FN_MOE_W 256, MD_KS 2) equals the stock 3 launches" {
    const gpa = t.allocator;
    var rng: Rng = .{ .s = 0x7f_b002 };
    var n: usize = 0;
    // 35B at TP 2 with XPU_MOE_ISHARD=1: all 256 experts local, routed width 256, shared K halved
    for ([_]Shape{ .{ .experts = 256, .topk = 8, .qb = 1, .md_ks = 2 }, .{ .experts = 256, .topk = 8, .qb = 4, .md_ks = 2 } }) |s| {
        try t.expectEqual(@as(usize, if (s.qb == 4) 256 else 64), s.moeW());
        const mw: MoeW = .{ .down = .{ .seed = 0x1d0e + s.qb }, .sh_down = .{ .seed = 0x1d1e + s.qb } };
        const sh_k: usize = if (s.qb == 4) 256 else 64;
        const cols = [_]usize{ 0, 7, s.d() / 2 + 1, s.d() - 1 };
        for ([_]usize{ 1, 2, 7, 8, 16 }) |r_n| for ([_]RouterPattern{ .random, .duplicate, .sparse, .tied_tops }) |pat| for ([_]bool{ true, false }) |has_sh| {
            var logits: [16 * 513]f32 = undefined;
            fillLogits(&logits, r_n, s, pat, &rng);
            const win = try MoeWin.init(gpa, s, &logits, r_n, 0, 256, sh_k, rng.next());
            defer win.deinit(gpa);
            var ref: [16 * cols.len]f32 = undefined;
            var got: [16 * cols.len]f32 = undefined;
            moeStock(s, mw, &win, has_sh, &cols, &ref);
            try moeVf(s, mw, &win, has_sh, &cols, &got);
            try expectBitsAndClose(ref[0 .. r_n * cols.len], got[0 .. r_n * cols.len]);
            n += 1;
        };
    }
    std.debug.print("xpu verify fuse moe_ishard down+combine: {d} windows equal the stock 3 launches\n", .{n});
}

// ---- HC up-mix ----

/// Stock fn_hc_upmix_mr: 8 sub-groups (stream x K half) write partials to SLM, hcu_mix adds the halves, rounds the
/// stream term to BF16 and adds the 4 terms in stream order.
fn hcStock(s: Shape, w: Q4Gen, act: []const u16, norm: []const u16, r_n: usize, cols: []const usize, out: []u16) void {
    for (cols, 0..) |col, ci| {
        const nb0 = col / 16;
        const l = col % 16;
        for (0..r_n) |r| {
            const x = act[r * s.lowK() ..][0..s.lowK()];
            var p: [8]f32 = undefined;
            for (0..8) |sg| p[sg] = q4Chain(0.0, w, ((sg >> 1) * s.dTiles() + nb0) * s.lowGroups(), l, x, (sg & 1) * s.qb, s.qb);
            var total: f32 = 0.0;
            for (0..4) |sm| {
                const acc = p[2 * sm] + p[2 * sm + 1];
                total += rbf(bsig(rbf(acc)) * bf(norm[r * s.wide() + sm * s.d() + col]));
            }
            out[r * cols.len + ci] = toBf(total * 0.25);
        }
    }
}

/// Mirror of fn_vf_hc_upmix_mr_dpas: sub-group s = stream s runs both K halves (two Q4_RUN_MR chains, DPAS rows 0-7
/// in the first accumulator and rows 8-15 in the second), adds them in registers, forms the BF16 stream term, and the
/// four terms meet in SLM.
fn hcVf(s: Shape, w: Q4Gen, act: []const u16, norm: []const u16, r_n: usize, cols: []const usize, out: []u16) void {
    for (cols, 0..) |col, ci| {
        const nb0 = col / 16;
        const l = col % 16;
        var tm: [4][16]f32 = undefined;
        for (0..4) |sg| {
            const tgb = (sg * s.dTiles() + nb0) * s.lowGroups();
            for (0..r_n) |r| {
                const x = act[r * s.lowK() ..][0..s.lowK()];
                var h = q4Chain(0.0, w, tgb, l, x, 0, s.qb);
                const k = q4Chain(0.0, w, tgb, l, x, s.qb, s.qb);
                h += k;
                tm[sg][r] = rbf(bsig(rbf(h)) * bf(norm[r * s.wide() + sg * s.d() + col]));
            }
        }
        for (0..r_n) |r| {
            var total: f32 = 0.0;
            for (0..4) |sm| total += tm[sm][r];
            out[r * cols.len + ci] = toBf(total * 0.25);
        }
    }
}

test "xpu verify fuse: fn_vf_hc_upmix_mr_dpas equals fn_hc_upmix_mr within 1 BF16 ULP (R 2, 7, 8, 16; 35B and 125B)" {
    var rng: Rng = .{ .s = 0x7f_c001 };
    var n: usize = 0;
    var worst_ulp: u32 = 0;
    for (shapes) |s| {
        const w: Q4Gen = .{ .seed = 0xc0de + s.qb };
        const act = try t.allocator.alloc(u16, 16 * s.lowK());
        defer t.allocator.free(act);
        const norm = try t.allocator.alloc(u16, 16 * s.wide());
        defer t.allocator.free(norm);
        const cols = [_]usize{ 0, 3, 15, 16, s.d() / 2 + 5, s.d() - 16, s.d() - 1 };
        for ([_]usize{ 2, 7, 8, 9, 16 }) |r_n| for (0..3) |round| {
            for (act) |*x| x.* = randBf(&rng, -3.0, 3.0);
            for (norm) |*x| x.* = randBf(&rng, if (round == 0) -1.0 else -6.0, if (round == 0) 1.0 else 6.0);
            var ref: [16 * cols.len]u16 = undefined;
            var got: [16 * cols.len]u16 = undefined;
            hcStock(s, w, act, norm, r_n, &cols, &ref);
            hcVf(s, w, act, norm, r_n, &cols, &got);
            for (ref[0 .. r_n * cols.len], got[0 .. r_n * cols.len]) |a, b| {
                try t.expect(ulpBf(a, b) <= 1);
                try t.expectEqual(a, b);
                worst_ulp = @max(worst_ulp, ulpBf(a, b));
            }
            n += 1;
        };
    }
    std.debug.print("xpu verify fuse hc upmix: {d} windows, max ulp {d}\n", .{ n, worst_ulp });
}

// ---- Plan and launch geometry ----

test "xpu verify fuse: the plan takes the fused router on 1..16 rows, the down + combine and up-mix on 2..16, fast image only" {
    for (1..17) |rows| {
        const p = ops.vfPlan(rows, true, true);
        try t.expect(p.route);
        try t.expectEqual(rows >= 2, p.down_combine);
        try t.expectEqual(rows >= 2, p.hc_upmix);
    }
    for ([_]usize{ 17, 64, 2048 }) |rows| {
        const p = ops.vfPlan(rows, true, true);
        try t.expect(!p.route and !p.down_combine and !p.hc_upmix);
    }
    for (1..17) |rows| {
        for ([_][2]bool{ .{ false, true }, .{ true, false }, .{ false, false } }) |fv| {
            const p = ops.vfPlan(rows, fv[0], fv[1]);
            try t.expect(!p.route and !p.down_combine and !p.hc_upmix);
        }
    }
}

test "xpu verify fuse: work-group sizes, tile counts and SLM of fn_verify_fuse.cl at both shapes" {
    try t.expectEqual(@as(u32, 512), st.vf_wg_router_route);
    try t.expectEqual(@as(u32, 256), st.vf_wg_down_combine);
    try t.expectEqual(@as(u32, 64), st.vf_wg_hc_upmix);
    try t.expectEqual(@as(u32, 128), st.vfDownTiles(2048));
    try t.expectEqual(@as(u32, 160), st.vfDownTiles(2560));
    try t.expectEqual(q4f.hcUpmixTiles(4 * 2048), st.vfDownTiles(2048));
    try t.expectEqual(q4f.routerTiles(256), st.vfRouterTiles(256));
    try t.expectEqual(q4f.routerTiles(512), st.vfRouterTiles(512));
    // SLM bytes ocloc reports (35B / 125B): down + combine 9216 / 11264, up-mix 4096, router 33056
    for ([_]Shape{ shapes[2], shapes[3] }, [_]usize{ 9216, 11264 }) |s, slm| {
        try t.expectEqual(slm, (16 * s.topk * 16 + 16 * 16) * 4);
        try t.expect(slm <= 16 * 1024); // 4 work-groups of 256 per Xe core at 128 GRF
    }
    try t.expectEqual(@as(usize, 4096), 4 * 256 * 4);
    // a 16-row window holds at most 16 * topk pairs and 16 * topk groups: the SLM rows cover every pair
    for ([_]Shape{ shapes[2], shapes[3] }) |s| try t.expectEqual(@as(usize, 16 * s.topk), q4f.moePairs(16, s.topk, s.experts));
}
