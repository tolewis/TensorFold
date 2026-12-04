//! Host checks of the fast Q4-G32 path (`XPU_FAST_Q4=1`): the BF16 magic-bias unpack and its fma correction against an
//! exact Q4-G32 reference, and the split-K grid and SLM sizes of fn_q4_fast.cl for qwen4_35b and qwen4_125b (fn125b).
const std = @import("std");
const ld = @import("xpu_load.zig");
const q4f = @import("xpu_q4fast.zig");

fn toBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// fn_q4_fast.cl q4_pair: nibbles (K 2p, 2p+1) of a word -> BF16 pair (128 + q) via the 0x43004300 magic bias.
fn q4Pair(w: u32, p: u5) u32 {
    const b = w >> (8 * p);
    return ((b & 0x0F) | ((b & 0xF0) << 12)) | 0x43004300;
}

const Group = struct {
    a: [32]f32, // BF16 activations
    q: [32]u4,
    sc: f32, // BF16 scale
    bi: f32, // BF16 bias

    fn random(r: std.Random) Group {
        var g: Group = undefined;
        const mag = std.math.ldexp(@as(f32, 1.0), r.intRangeAtMost(i32, -6, 6));
        for (&g.a, &g.q) |*a, *q| {
            a.* = fromBf16(toBf16(r.floatNorm(f32) * mag));
            q.* = r.int(u4);
        }
        g.sc = fromBf16(toBf16(std.math.ldexp(1.0 + r.float(f32), r.intRangeAtMost(i32, -12, -3))));
        g.bi = fromBf16(toBf16(-g.sc * 16.0 * r.float(f32)));
        return g;
    }

    /// The packed tile words of one lane: word j holds K j*8 .. j*8+7, nibble i at bits 4i.
    fn words(g: Group) [4]u32 {
        var w: [4]u32 = @splat(0);
        for (g.q, 0..) |q, k| w[k / 8] |= @as(u32, q) << @intCast(4 * (k % 8));
        return w;
    }

    /// Exact dequantized dot product sum(a * (sc * q + bi)) and its scale sum(|a * (sc * q + bi)|), in f64.
    fn exact(g: Group) struct { dot: f64, norm: f64 } {
        var dot: f64 = 0;
        var norm: f64 = 0;
        for (g.a, g.q) |a, q| {
            const t = @as(f64, a) * (@as(f64, g.sc) * @as(f64, @floatFromInt(q)) + @as(f64, g.bi));
            dot += t;
            norm += @abs(t);
        }
        return .{ .dot = dot, .norm = norm };
    }
};

/// One group through the fast kernel's arithmetic: B elements from q4Pair, DPAS as exact BF16 products summed in
/// f32 (K 0..31 in order), then bi_adj = fma(-128, sc, bi) and q = fma(xs, bi_adj, fma(d, sc, q)).
fn fastGroup(g: Group, q_in: f32) f32 {
    const w = g.words();
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |k| {
        const pair = q4Pair(w[k / 8], @intCast((k % 8) / 2));
        const half: u16 = @truncate(if (k % 2 == 0) pair else pair >> 16);
        xs += g.a[k];
        d += g.a[k] * fromBf16(half);
    }
    const bi_adj = @mulAdd(f32, -128.0, g.sc, g.bi);
    return @mulAdd(f32, xs, bi_adj, @mulAdd(f32, d, g.sc, q_in));
}

/// The stock kernel's arithmetic (B = bf16(q)) for comparison.
fn stockGroup(g: Group, q_in: f32) f32 {
    var xs: f32 = 0;
    var d: f32 = 0;
    for (g.a, g.q) |a, q| {
        xs += a;
        d += a * @as(f32, @floatFromInt(q));
    }
    return @mulAdd(f32, xs, g.bi, @mulAdd(f32, d, g.sc, q_in));
}

test "flashnext xpu q4fast: magic-bias pairs decode to 128 + q in the stock K order" {
    for (0..16) |q| try std.testing.expectEqual(@as(f32, @floatFromInt(128 + q)), fromBf16(@intCast(0x4300 | q)));
    var prng = std.Random.DefaultPrng.init(0x5134_f0a5);
    const r = prng.random();
    for (0..1000) |_| {
        const w = r.int(u32);
        for (0..4) |p| {
            const pair = q4Pair(w, @intCast(p));
            // stock unpack_q4_dpas: low half K 2p = bits 8p, high half K 2p+1 = bits 8p+4
            try std.testing.expectEqual(@as(f32, @floatFromInt(128 + ((w >> @intCast(8 * p)) & 15))), fromBf16(@truncate(pair)));
            try std.testing.expectEqual(@as(f32, @floatFromInt(128 + ((w >> @intCast(8 * p + 4)) & 15))), fromBf16(@truncate(pair >> 16)));
        }
    }
}

test "flashnext xpu q4fast: magic-bias group dot within 1e-5 of the exact Q4-G32 reference over 1000 random groups" {
    var prng = std.Random.DefaultPrng.init(0x0b70_4f45);
    const r = prng.random();
    var max_rel: f64 = 0;
    var max_rel_stock: f64 = 0;
    for (0..1000) |_| {
        const g = Group.random(r);
        const ref = g.exact();
        const got = fastGroup(g, 0.0);
        try std.testing.expect(std.math.isFinite(got));
        max_rel = @max(max_rel, @abs(@as(f64, got) - ref.dot) / ref.norm);
        max_rel_stock = @max(max_rel_stock, @abs(@as(f64, stockGroup(g, 0.0)) - ref.dot) / ref.norm);
    }
    // relative to sum(|a * w|): the cancellation of 128 * sc * xs costs about 2^-24 * 128 of it
    try std.testing.expect(max_rel < 1e-5);
    try std.testing.expect(max_rel_stock < 1e-5);

    // a whole 2048-wide row (64 groups) through the kernel's fma chain
    var row_max: f64 = 0;
    for (0..50) |_| {
        var acc: f32 = 0;
        var dot: f64 = 0;
        var norm: f64 = 0;
        for (0..64) |_| {
            const g = Group.random(r);
            const ref = g.exact();
            acc = fastGroup(g, acc);
            dot += ref.dot;
            norm += ref.norm;
        }
        try std.testing.expect(std.math.isFinite(acc));
        row_max = @max(row_max, @abs(@as(f64, acc) - dot) / norm);
    }
    try std.testing.expect(row_max < 1e-5);
}

const shapes = [_]struct { ms: ld.ModelShape, router_tiles: u32, batch: usize }{
    .{ .ms = ld.ModelShape.qwen4_35b, .router_tiles = 17, .batch = 4 },
    .{ .ms = ld.ModelShape.fn125b, .router_tiles = 33, .batch = 5 },
};

test "flashnext xpu q4fast: split-K partitions divide qwen4_35b and qwen4_125b" {
    for (shapes) |s| {
        const ms = s.ms;
        const qb = q4f.batch(ms.dims);
        try std.testing.expectEqual(s.batch, qb);
        try std.testing.expect(qb <= 5); // QB_MAX
        try std.testing.expectEqual(ms.wide / 32, q4f.hc_down_ks * 2 * qb);
        try std.testing.expectEqual(ms.low / 32, q4f.hc_upmix_ks * qb);
        try std.testing.expectEqual(ms.dims / 32, q4f.sh_up_ks * qb);
        try std.testing.expectEqual(ms.dims / 16, q4f.router_ks * qb);
        try std.testing.expectEqual(ms.dims / 32, q4f.moe_up_ks * 2 * qb);
        try std.testing.expectEqual(ms.moe_w / 32, q4f.moe_down_ks * qb);
        try std.testing.expectEqual(@as(u32, @intCast(ms.low / 16)), q4f.hcDownTiles(ms.low));
        try std.testing.expectEqual(@as(u32, @intCast(ms.low / 16 + 1)), q4f.hcDownTiles(ms.low + ld.streams));
        try std.testing.expectEqual(@as(u32, @intCast(ms.dims / 16)), q4f.hcUpmixTiles(ld.streams * ms.dims));
        try std.testing.expectEqual(s.router_tiles, q4f.routerTiles(ms.experts_n));
        try std.testing.expect(ld.max_verify_rows <= q4f.max_rows);
    }
}

test "flashnext xpu q4fast: grids cover every 1..16-row projection of qwen4_35b and qwen4_125b at TP 1/2/4" {
    for (shapes) |s| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, s.ms);
            const ms = shp.ms;
            try std.testing.expectEqual(shp.sh_w, @as(usize, q4f.shUpTiles(shp.sh_w)) * 16);
            for (1..q4f.max_rows + 1) |rows| {
                try std.testing.expectEqual(@as(u32, @intCast(rows * ms.topk)), q4f.moePairs(rows, ms.topk, shp.local_e));
                // every active expert gets a work-group, and no group holds more than 16 pairs
                const e = q4f.moeExperts(rows, ms.topk, shp.local_e);
                try std.testing.expect(e <= shp.local_e and e >= @min(rows * ms.topk, shp.local_e));
            }
            const projections = [_][2]usize{
                .{ ms.dims, shp.gdn_pw }, // GDN in-projection
                .{ ms.dims, shp.attn_pw }, // attention in-projection
                .{ shp.gdn_vdim, ms.dims }, // GDN out
                .{ shp.attn_odim, ms.dims }, // attention out
                .{ shp.sh_w, ms.dims }, // shared expert down
                .{ ms.dims, shp.vocab_per }, // LM head shard
                .{ ms.dims, ms.dims }, // MTP fc_embedding
            };
            for (projections) |kn| {
                const plan = q4f.qmvPlan(kn[0], kn[1]);
                const groups = kn[0] / 32;
                const tiles = (kn[1] + 15) / 16;
                const per_wg = 8 / plan.ks;
                try std.testing.expect(plan.ks == 1 or plan.ks == 2 or plan.ks == 4 or plan.ks == 8);
                try std.testing.expectEqual(@as(usize, 0), groups % plan.ks);
                try std.testing.expect(groups / plan.ks >= 1);
                try std.testing.expect(@as(usize, plan.x) * per_wg >= tiles);
                try std.testing.expect((@as(usize, plan.x) - 1) * per_wg < tiles);
                // the split depends on (K, N) only: 1-row and multi-row calls share it
                try std.testing.expectEqual(plan, q4f.qmvPlan(kn[0], kn[1]));
            }
        }
    }
}

test "flashnext xpu q4fast: work-group and SLM scratch sizes match the kernels and fit Xe2" {
    const wgs = [_]u32{ q4f.wg_hc_down, q4f.wg_hc_upmix, q4f.wg_sh_up, q4f.wg_router, q4f.wg_qmv, q4f.wg_moe_up, q4f.wg_moe_down };
    const want_wg = [_]u32{ 512, 128, 512, 512, 128, 256, 64 }; // reqd_work_group_size in fn_q4_fast.cl
    for (wgs, want_wg) |w, want| {
        try std.testing.expectEqual(want, w);
        try std.testing.expect(w % 16 == 0 and w <= 1024);
    }
    // slm_size from `ocloc` zeinfo of flashnext_q4fast.bin and flashnext35_q4fast.bin (same for both shapes)
    const Want = struct { k: q4f.Kernel, one: usize, multi: usize };
    for ([_]Want{
        .{ .k = .hc_down, .one = 2048, .multi = 32768 },
        .{ .k = .hc_upmix, .one = 512, .multi = 8192 },
        .{ .k = .sh_up, .one = 2048, .multi = 32768 },
        .{ .k = .router, .one = 2048, .multi = 32768 },
        .{ .k = .qmv, .one = 512, .multi = 8192 },
        .{ .k = .moe_up, .one = 1024, .multi = 16512 },
        .{ .k = .moe_down, .one = 256, .multi = 4096 },
    }) |w| {
        try std.testing.expectEqual(w.one, q4f.slmBytes(w.k, false));
        try std.testing.expectEqual(w.multi, q4f.slmBytes(w.k, true));
        try std.testing.expect(q4f.slmBytes(w.k, true) <= 64 << 10);
    }
}
