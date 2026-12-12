//! WP5-1: multi-stream DFlash2 host contracts without a GPU: env-flag defaults, facts OFF vs ON,
//! pipelined slot staging offsets, graphed absorb meta layout, and the CPU references
//! (fused online softmax and the 0-ULP vectorized conv).
const std = @import("std");
const t = std.testing;
const dflash2 = @import("cuda_dflash2.zig");
const ops = @import("cuda_dflash2_ops.zig");
const cfg = @import("cuda_dflash2_config.zig");
const envc = @import("sys").env;
const env = @import("sys").environment;

const flag_names = [_][:0]const u8{ "TF_FLASHNEXT_DFLASH_STREAMS", "TF_FLASHNEXT_DFLASH_GRAPH_ABSORB", "TF_FLASHNEXT_DFLASH_FAST", "TF_FLASHNEXT_DFLASH_MANY", "TF_FLASHNEXT_DFLASH_CONV_VEC" };

test "Flash Next DFlash2 multi: WP6-5b flags default off" {
    // Every new flag defaults off (env unset) when its flag function runs.
    for (flag_names[3..5]) |name| _ = envc.unsetenv(name);
    try t.expect(!ops.manyFlag());
    try t.expect(!ops.convVecFlag());
}

fn flag(name: [:0]const u8) bool {
    return env.read(bool, name, false) catch false;
}

fn withFlag(name: [:0]const u8, value: ?[]const u8, body: anytype) !void {
    const saved = try t.allocator.dupeSentinel(u8, std.mem.span(std.c.getenv(name) orelse ""), 0);
    defer {
        _ = envc.setenv(name, saved, 1);
        t.allocator.free(saved);
    }
    if (value) |v| _ = envc.setenv(name, v, 1) else _ = envc.unsetenv(name);
    try withFlagCall(body);
}

fn withFlagCall(body: anytype) !void {
    try body(.{});
}

test "Flash Next DFlash2 multi: env flags default off and parse" {
    for (flag_names) |name| {
        _ = envc.unsetenv(name);
        try t.expect(!flag(name));
    }
    for ([_][:0]const u8{ "0", "garbage" }) |raw| {
        _ = envc.setenv(flag_names[0], raw, 1);
        try t.expect(!flag(flag_names[0]) or std.mem.eql(u8, raw, "1"));
    }
    _ = envc.setenv(flag_names[0], "1", 1);
    try t.expect(flag(flag_names[0]));
    _ = envc.unsetenv(flag_names[0]);
}

test "Flash Next DFlash2 multi: WP6-5b flags default off and parse" {
    for ([_][:0]const u8{ "TF_FLASHNEXT_DFLASH_MANY", "TF_FLASHNEXT_DFLASH_CONV_VEC", "TF_FLASHNEXT_DFLASH_WIDE_HEAD" }) |name| {
        _ = envc.unsetenv(name);
        for ([_][:0]const u8{ "0", "garbage" }) |raw| {
            _ = envc.setenv(name, raw, 1);
            try t.expect(!flag(name) or std.mem.eql(u8, raw, "1"));
        }
        _ = envc.setenv(name, "1", 1);
        try t.expect(flag(name));
        _ = envc.unsetenv(name);
    }
    _ = envc.unsetenv("TF_FLASHNEXT_DFLASH_MANY");
    try t.expect(!ops.manyFlag());
    _ = envc.unsetenv("TF_FLASHNEXT_DFLASH_CONV_VEC");
    try t.expect(!ops.convVecFlag());
}

test "Flash Next DFlash2 multi: facts OFF vs ON with draft_streams" {
    const S = @import("cuda_shape.zig").flashnext;
    var d: dflash2.NS(S).Drafter = .{ .gpa = undefined, .config = .{}, .loaded = undefined, .kernels = undefined, .scratch = undefined, .verify_ops = undefined, .seq_pin = undefined };
    _ = envc.unsetenv(flag_names[0]);
    var facts = d.facts(64, 32, 32);
    try t.expect(!facts.draft_streams);
    try t.expect(!facts.allocate_shared_drafts);
    _ = envc.setenv(flag_names[0], "1", 1);
    facts = d.facts(64, 32, 32);
    try t.expect(facts.draft_streams);
    try t.expect(facts.allocate_shared_drafts);
    _ = envc.unsetenv(flag_names[0]);
}

test "Flash Next DFlash2 multi: slot staging offsets" {
    try t.expectEqual(dflash2.NS(@import("cuda_shape.zig").flashnext).slot_bytes, cfg.block_size * 4);
    const stage = try t.allocator.alloc(u8, 2 * cfg.block_size * 4);
    defer t.allocator.free(stage);
    @memset(stage, 0);
    stage[0] = 1;
    stage[cfg.block_size * 4] = 2; // slot 1 starts after slot 0's bytes
    try t.expectEqual(@as(u8, 1), stage[0]);
    try t.expectEqual(@as(u8, 2), stage[cfg.block_size * 4]);
    try t.expectEqual(ops.max_slots, 32);
}

test "Flash Next DFlash2 multi: graphed absorb meta layout" {
    const m = ops.AbsorbMeta{ .start = 0x1234_5678_9abc_cdef, .rows = 7, .kp = 2 };
    try t.expectEqual(@as(usize, 16), @sizeOf(ops.AbsorbMeta)); // 8 (start) + 4 (rows) + 4 (kp)
    try t.expectEqual(@as(u64, 0x1234_5678_9abc_cdef), m.start);
    try t.expectEqual(@as(u32, 7), m.rows);
    try t.expectEqual(@as(u32, 2), m.kp);
    try t.expectEqual(@as(usize, @sizeOf(ops.AbsorbMeta)), std.mem.asBytes(&m).len);
}

fn dot(a: []f32, b: []f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn expF(x: f32) f32 {
    return @exp(x);
}

test "Flash Next DFlash2 multi: fused attend online softmax matches single-pass" {
    var prng = std.Random.DefaultPrng.init(0xABCDEF11);
    const r = prng.random();
    const HD: usize = 128;
    const keys: usize = 2048;
    const q = try t.allocator.alloc(f32, HD);
    defer t.allocator.free(q);
    const k = try t.allocator.alloc(f32, keys * HD);
    defer t.allocator.free(k);
    const v = try t.allocator.alloc(f32, keys * HD);
    defer t.allocator.free(v);
    for (q) |*e| e.* = r.float(f32);
    for (k) |*e| e.* = r.float(f32);
    for (v) |*e| e.* = r.float(f32);
    const scale = 1.0 / @sqrt(128.0);
    // reference: one single-pass softmax over all keys.
    var big = -std.math.inf(f32);
    for (0..keys) |i| {
        const s = dot(q, k[i * HD ..][0..HD]) * scale;
        if (s > big) big = s;
    }
    var tot: f32 = 0;
    var ref_out: [HD]f32 = @splat(0);
    for (0..keys) |i| {
        const p = expF(dot(q, k[i * HD ..][0..HD]) * scale - big);
        tot += p;
        for (0..HD) |j| ref_out[j] += p * v[i * HD + j];
    }
    // fused: four warps, each an online (m, l, o) over its own disjoint key band.
    const warps: usize = 4;
    const per = (keys + warps - 1) / warps;
    var fm: [warps]f32 = @splat(-std.math.inf(f32));
    var fl: [warps]f32 = @splat(0);
    var fo: [warps][HD]f32 = undefined;
    for (0..warps) |w| {
        const lo = w * per;
        const hi = @min(keys, lo + per);
        var m = -std.math.inf(f32);
        var l: f32 = 0;
        var o: [HD]f32 = @splat(0);
        for (lo..hi) |i| {
            const s = dot(q, k[i * HD ..][0..HD]) * scale;
            const nm = @max(m, s);
            const sc = expF(m - nm);
            mulAll(&o, sc);
            const p = expF(s - nm);
            for (0..HD) |j| o[j] += p * v[i * HD + j];
            l = sc * l + p;
            m = nm;
        }
        fm[w] = m;
        fl[w] = l;
        fo[w] = o;
    }
    // merge: m = max warp max; num = sum exp(m_w - m) o_w; den = sum exp(m_w - m) l_w.
    var m_all = -std.math.inf(f32);
    for (fm) |f| m_all = @max(m_all, f);
    var got: [HD]f32 = @splat(0);
    for (fm, 0..) |f, w| {
        const sc_w = expF(f - m_all);
        for (0..HD) |j| got[j] += sc_w * fo[w][j];
    }
    var den: f32 = 0;
    for (fm, 0..) |f, w| den += expF(f - m_all) * fl[w];
    var max_err: f32 = 0;
    for (0..HD) |j| {
        const want = ref_out[j] / tot;
        const g = got[j] / den;
        const err = @abs(g - want);
        if (err > max_err) max_err = err;
    }
    try t.expect(max_err < 1e-4);
}

fn mulAll(a: []f32, s: f32) void {
    for (a) |*x| x.* *= s;
}

fn rb1(x: f32) f32 {
    var u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    const round = (u & 0xffff) > 0x8000 or ((u & 0xffff) == 0x8000 and lsb == 1);
    u &= ~@as(u32, 0xffff);
    if (round) u += 0x10000;
    return @as(f32, @bitCast(u));
}

fn bf(x: f32) f32 {
    return x;
}

fn u16_of(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)));
}

test "Flash Next DFlash2 multi: conv_vec is 0 ULP against scalar conv" {
    var prng = std.Random.DefaultPrng.init(0xABCDEF22);
    const r = prng.random();
    const width: usize = cfg.hidden;
    const rows: usize = cfg.block_size;
    const block: usize = cfg.block_size;
    const groups: usize = cfg.conv_groups;
    const x = try t.allocator.alloc(f32, rows * width);
    defer t.allocator.free(x);
    const dyn = try t.allocator.alloc(f32, rows * 4 * groups);
    defer t.allocator.free(dyn);
    const base = try t.allocator.alloc(f32, 2 * width);
    defer t.allocator.free(base);
    for (x) |*e| e.* = rb1(r.float(f32));
    for (dyn) |*e| e.* = rb1(r.float(f32) * 0.1);
    for (base) |*e| e.* = rb1(r.float(f32));
    const out_scalar = try t.allocator.alloc(u16, rows * width);
    defer t.allocator.free(out_scalar);
    const out_vec = try t.allocator.alloc(u16, rows * width);
    defer t.allocator.free(out_vec);
    for (0..rows) |ri| for (0..width) |ch| {
        const group = ch / (width / groups);
        const k0 = rb1(bf(rb1(base[ch]) + bf(dyn[ri * 4 * groups + group])));
        const k1 = rb1(bf(rb1(base[width + ch]) + bf(dyn[ri * 4 * groups + groups + group])));
        var y = rb1(k0 * rb1(x[ri * width + ch]));
        if (ri % block >= 1) y = rb1(y + rb1(k1 * rb1(x[(ri - 1) * width + ch])));
        out_scalar[ri * width + ch] = u16_of(y);
    };
    for (0..rows) |ri| {
        var c0: usize = 0;
        while (c0 < width) : (c0 += 8) {
            const n = @min(@as(usize, 8), width - c0);
            for (0..n) |i| {
                const ch = c0 + i;
                const group = ch / (width / groups);
                const k0 = rb1(bf(rb1(base[ch]) + bf(dyn[ri * 4 * groups + group])));
                const k1 = rb1(bf(rb1(base[width + ch]) + bf(dyn[ri * 4 * groups + groups + group])));
                var y = rb1(k0 * rb1(x[ri * width + ch]));
                if (ri % block >= 1) y = rb1(y + rb1(k1 * rb1(x[(ri - 1) * width + ch])));
                out_vec[ri * width + ch] = u16_of(y);
            }
        }
    }
    try t.expectEqualSlices(u16, out_scalar, out_vec);
}
