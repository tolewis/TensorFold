//! Host checks of the XPU_GPU_SAMPLE=1 race sampler (zig/kernels/xpu/flashnext/fn_sample.cl). The mirror below follows
//! fn_sample_race_part (256 parts a row, 256 lanes a part, the SLM tree of race_reduce) and fn_sample_race_final step
//! by step in float32. It is checked against a single pass over the whole row without the -24 cut, on the keyed bits
//! of lanes.sampling (keyBase, keyBits) and the key and uniform of lanes.gpu_rule.
const std = @import("std");
const lanes = @import("lanes");
const fwd = @import("xpu_forward.zig");
const ld = @import("xpu_load.zig");

const W = ld.race_parts;
const none = fwd.race_none;
const inf = std.math.inf(f32);

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Round to nearest even BF16 (finite inputs).
fn toBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

// -- the kernel's helpers -------------------------------------------------------------------------------------------

fn orderKey(v: f32) u32 {
    const b: u32 = @bitCast(v);
    return if (b & 0x8000_0000 != 0) ~b else b | 0x8000_0000;
}

fn raceMix(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// base_key of fn_sample_race_part: the full 64-bit position times 0xD1B54A32D192ED03.
fn baseKey(seed: u64, pos: u64) u64 {
    return raceMix(raceMix(seed +% 0x9E3779B97F4A7C15) ^ (pos *% 0xD1B54A32D192ED03));
}

fn uniform24(x: u64) f32 {
    const top: f32 = @floatFromInt(x >> 40);
    return @min((top + 0.5) * (1.0 / 16777216.0), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
}

fn score(v: f32, u: f32) f32 {
    return v - @log(-@log(u));
}

const Best = struct { s: f32 = -inf, k: u32 = 0, i: u32 = none };

/// race_wins: the higher score, then the higher key, then the lower id.
fn wins(o: Best, b: Best) bool {
    return o.s > b.s or (o.s == b.s and (o.k > b.k or (o.k == b.k and o.i < b.i)));
}

/// race_reduce: the SLM tree of 256 lanes into slot 0, nonfinite flags OR-ed alongside.
fn reduce(slots: *[W]Best, nf: *[W]bool) void {
    var n: usize = W / 2;
    while (n > 0) : (n >>= 1) {
        for (0..n) |lid| {
            nf[lid] = nf[lid] or nf[lid + n];
            if (wins(slots[lid + n], slots[lid])) slots[lid] = slots[lid + n];
        }
    }
}

/// fn_sample_race_part for group (gid, r): what thread 0 writes to OUT_S/K/I[r * 256 + gid].
fn racePart(l: []const u16, v_n: usize, out_best: []const f32, pos: []const u64, base_row: usize, r: usize, gid: usize, seed: u64, inv_t: f32) Best {
    const row = base_row + r;
    const gmax = out_best[row * 4];
    const lo = gmax * inv_t - 24.0;
    const base = baseKey(seed, pos[r]);
    const per = (v_n + W - 1) / W;
    const a = gid * per;
    const b = @min(v_n, a + per);
    const data = l[row * v_n ..][0..v_n];
    var slots: [W]Best = @splat(.{});
    var nf: [W]bool = @splat(false);
    for (0..W) |lid| {
        var i = a + lid;
        while (i < b) : (i += W) {
            const raw = bf(data[i]);
            if (!std.math.isFinite(raw)) {
                nf[lid] = true;
                continue;
            }
            const v = raw * inv_t;
            if (!std.math.isFinite(v)) {
                nf[lid] = true;
                continue;
            }
            if (!(v >= lo)) continue;
            const c: Best = .{ .s = score(v, uniform24(raceMix(base ^ @as(u64, @as(u32, @intCast(i)))))), .k = orderKey(v), .i = @intCast(i) };
            if (wins(c, slots[lid])) slots[lid] = c;
        }
    }
    reduce(&slots, &nf);
    if (nf[0] or !std.math.isFinite(gmax)) return .{ .s = inf, .k = none, .i = none };
    return slots[0];
}

/// fn_sample_race_final for row r over its 256 parts.
fn raceFinal(parts: *const [W]Best) u32 {
    var slots: [W]Best = parts.*;
    var nf: [W]bool = undefined;
    for (&nf, parts) |*f, p| f.* = p.i == none and p.s == inf;
    reduce(&slots, &nf);
    return if (nf[0]) none else slots[0].i;
}

/// Both launches: rows `base_row .. base_row + pos.len` of `l` ([rows, v_n] bf16) into `out`.
fn raceRows(l: []const u16, v_n: usize, out_best: []const f32, pos: []const u64, base_row: usize, seed: u64, inv_t: f32, out: []u32) void {
    for (0..pos.len) |r| {
        var parts: [W]Best = undefined;
        for (&parts, 0..) |*p, gid| p.* = racePart(l, v_n, out_best, pos, base_row, r, gid, seed, inv_t);
        out[r] = raceFinal(&parts);
    }
}

/// OUT_BEST of fn_logits_part / fn_logits_best: each row's max (`v > best`, so a NaN is skipped) at [row * 4].
fn logitsBest(gpa: std.mem.Allocator, l: []const u16, v_n: usize) ![]f32 {
    const rows = l.len / v_n;
    const out = try gpa.alloc(f32, rows * 4);
    @memset(out, 0);
    for (0..rows) |row| {
        var m = -inf;
        for (l[row * v_n ..][0..v_n]) |h| {
            const v = bf(h);
            if (v > m) m = v;
        }
        out[row * 4] = m;
    }
    return out;
}

/// One pass over the whole row, no cut and no parts: the largest (score, key), the lower id at a tie (ids ascend).
fn reference(row: []const u16, seed: u64, pos: u64, inv_t: f32) u32 {
    var best: Best = .{};
    for (row, 0..) |h, id| {
        const raw = bf(h);
        if (!std.math.isFinite(raw)) return none;
        const v = raw * inv_t;
        if (!std.math.isFinite(v)) return none;
        const c: Best = .{ .s = score(v, uniform24(lanes.sampling.keyBits(seed, pos, id))), .k = lanes.gpu_rule.key(v), .i = @intCast(id) };
        if (best.i == none or c.s > best.s or (c.s == best.s and c.k > best.k)) best = c;
    }
    return best.i;
}

fn invT(t: f64) f32 {
    return lanes.gpu_rule.rule(.{ .seed = 0, .temperature = t, .top_k = 0, .top_p = 1.0 }).inv_t;
}

/// A realistic peaked row: a broad body, a few spikes near the top, one clear leader.
fn peakedRow(rng: std.Random, row: []u16) void {
    for (row) |*h| h.* = toBf16(rng.floatNorm(f32) * 1.8 - 3.0);
    const spikes = [_]f32{ 14.0, 13.25, 12.75, 12.5, 11.75, 11.0, 10.0, 9.5 };
    for (spikes) |s| row[rng.uintLessThan(usize, row.len)] = toBf16(s + rng.float(f32) * 0.25);
}

const vocab = ld.vocab;

test "xpu gpu sample: the race's keyed bits are lanes.sampling keyBase / keyBits for 64-bit positions" {
    const seeds = [_]u64{ 0, 77, 0x5DEECE66D, (1 << 63) - 25 };
    const positions = [_]u64{ 0, 1, 4095, (1 << 32) - 1, 1 << 32, (1 << 32) + 7, (1 << 40) + 3, std.math.maxInt(u64) };
    for (seeds) |seed| for (positions) |pos| {
        const base = baseKey(seed, pos);
        try std.testing.expectEqual(lanes.sampling.keyBase(seed, pos), base);
        for ([_]u64{ 0, 1, 248_319, 123_457 }) |id| try std.testing.expectEqual(lanes.sampling.keyBits(seed, pos, id), raceMix(base ^ id));
        if (pos >> 32 != 0) try std.testing.expect(base != baseKey(seed, pos & 0xFFFF_FFFF)); // no truncation to u32
        if (pos >> 32 == 0) for ([_]u32{ 0, 9, 248_319 }) |id| {
            try std.testing.expectEqual(lanes.gpu_rule.uniform24(seed, @intCast(pos), id), (@as(f32, @floatFromInt(raceMix(base ^ id) >> 40)) + 0.5) * (1.0 / 16777216.0));
        };
    };
    for ([_]f32{ -inf, -3.5, -0.0, 0.0, 1e-30, 2.0, 14.25, inf }) |v| try std.testing.expectEqual(lanes.gpu_rule.key(v), orderKey(v));
    // the clamp keeps u below 1, and the window drops no possible winner: noise lies inside [-2.9, 16.7]
    const u_hi: f32 = @bitCast(@as(u32, 0x3F7FFFFF));
    try std.testing.expectEqual(u_hi, uniform24(std.math.maxInt(u64)));
    try std.testing.expect(-@log(-@log(u_hi)) < 16.7 and -@log(-@log(uniform24(0))) > -2.9);
}

test "xpu gpu sample: 256 parts and the tree pick the single-pass token on 248,320 peaked logits at T 1.0, 0.6, 1.5" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0x5A3B1E);
    const rng = prng.random();
    const rows = 4;
    const l = try gpa.alloc(u16, rows * vocab);
    defer gpa.free(l);
    for (0..rows) |r| peakedRow(rng, l[r * vocab ..][0..vocab]);
    const best = try logitsBest(gpa, l, vocab);
    defer gpa.free(best);
    const seed: u64 = 0x2F6A_91C3_0D44_B7E5 & ((1 << 63) - 1);
    for ([_]f64{ 1.0, 0.6, 1.5 }) |t| {
        const inv_t = invT(t);
        var seen: [rows]std.AutoHashMapUnmanaged(u32, void) = @splat(.empty);
        defer for (&seen) |*m| m.deinit(gpa);
        for (0..5) |step| {
            var pos: [rows]u64 = undefined;
            for (&pos, 0..) |*p, r| p.* = 1000 + step * 37 + r + (if (step % 2 == 1) @as(u64, 1) << 33 else 0);
            var out: [rows]u32 = undefined;
            raceRows(l, vocab, best, &pos, 0, seed, inv_t, &out);
            for (out, pos, 0..) |tok, p, r| {
                try std.testing.expect(tok < vocab);
                try std.testing.expectEqual(reference(l[r * vocab ..][0..vocab], seed, p, inv_t), tok);
                try seen[r].put(gpa, tok, {});
            }
        }
        // a draw, not an argmax: the warmer rows spread over more than one token across positions
        if (t >= 1.0) {
            var spread: usize = 0;
            for (seen) |m| spread += m.count();
            try std.testing.expect(spread > rows);
        }
    }
}

test "xpu gpu sample: ties go to the higher key (larger logit), then to the lower id, in any part order" {
    const k2 = orderKey(2.0);
    const k3 = orderKey(3.0);
    try std.testing.expect(wins(.{ .s = 1.5, .k = k3, .i = 900 }, .{ .s = 1.5, .k = k2, .i = 10 }));
    try std.testing.expect(!wins(.{ .s = 1.5, .k = k2, .i = 10 }, .{ .s = 1.5, .k = k3, .i = 900 }));
    try std.testing.expect(wins(.{ .s = 2.0, .k = k2, .i = 20 }, .{ .s = 2.0, .k = k2, .i = 50 }));
    try std.testing.expect(wins(.{ .s = 2.5, .k = k2, .i = 99 }, .{ .s = 2.0, .k = k3, .i = 1 }));
    try std.testing.expect(wins(.{ .s = -1e30, .k = 0, .i = 4 }, .{})); // any candidate beats an empty part
    // equal scores, the larger logit in the later part and the higher id
    var parts: [W]Best = @splat(.{});
    parts[3] = .{ .s = 1.5, .k = k2, .i = 10 };
    parts[200] = .{ .s = 1.5, .k = k3, .i = 900 };
    try std.testing.expectEqual(@as(u32, 900), raceFinal(&parts));
    // equal score and key: the lower id, here in the later part
    parts = @splat(.{});
    parts[7] = .{ .s = 2.0, .k = k2, .i = 50 };
    parts[100] = .{ .s = 2.0, .k = k2, .i = 20 };
    parts[255] = .{ .s = 1.0, .k = k3, .i = 3 };
    try std.testing.expectEqual(@as(u32, 20), raceFinal(&parts));
    // end to end: at 2^30 a float's half ulp (64) is above every noise, so equal logits score equal
    const gpa = std.testing.allocator;
    const l = try gpa.alloc(u16, vocab);
    defer gpa.free(l);
    @memset(l, toBf16(-50.0));
    const top = toBf16(0x1p30);
    for ([_]usize{ 190_000, 70_000, 5 }) |id| l[id] = top;
    const best = try logitsBest(gpa, l, vocab);
    defer gpa.free(best);
    for ([_]u64{ 0, 3, 1 << 34 }) |pos| {
        var out: [1]u32 = undefined;
        raceRows(l, vocab, best, &.{pos}, 0, 11, 1.0, &out);
        try std.testing.expectEqual(@as(u32, 5), out[0]);
        try std.testing.expectEqual(@as(u32, 5), reference(l, 11, pos, 1.0));
    }
    l[5] = toBf16(-50.0);
    var out: [1]u32 = undefined;
    raceRows(l, vocab, best, &.{9}, 0, 11, 1.0, &out);
    try std.testing.expectEqual(@as(u32, 70_000), out[0]);
}

test "xpu gpu sample: a NaN, +Inf or -Inf logit anywhere in a row gives 0xFFFFFFFF for that row only" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0xBADF00D);
    const rng = prng.random();
    const rows = 3;
    const l = try gpa.alloc(u16, rows * vocab);
    defer gpa.free(l);
    for (0..rows) |r| peakedRow(rng, l[r * vocab ..][0..vocab]);
    const clean = try gpa.dupe(u16, l);
    defer gpa.free(clean);
    const top_id = blk: {
        var m: usize = 0;
        for (clean[vocab..][0..vocab], 0..) |h, i| {
            if (bf(h) > bf(clean[vocab + m])) m = i;
        }
        break :blk m;
    };
    for ([_]u16{ 0x7FC0, 0x7F80, 0xFF80 }) |bad| for ([_]usize{ 0, top_id, 124_000, vocab - 1 }) |id| {
        @memcpy(l, clean);
        l[vocab + id] = bad; // row 1 only
        const best = try logitsBest(gpa, l, vocab);
        defer gpa.free(best);
        const pos = [_]u64{ 500, 501, 502 };
        var out: [rows]u32 = undefined;
        raceRows(l, vocab, best, &pos, 0, 42, invT(1.0), &out);
        try std.testing.expectEqual(none, out[1]);
        try std.testing.expectEqual(none, reference(l[vocab..][0..vocab], 42, 501, invT(1.0)));
        try std.testing.expectEqual(reference(l[0..vocab], 42, 500, invT(1.0)), out[0]);
        try std.testing.expectEqual(reference(l[2 * vocab ..][0..vocab], 42, 502, invT(1.0)), out[2]);
        try std.testing.expect(out[0] < vocab and out[2] < vocab);
    };
    // a row of -Inf: fn_logits_best's max is -Inf, so no part has a finite cut
    @memset(l[0..vocab], 0xFF80);
    const best = try logitsBest(gpa, l, vocab);
    defer gpa.free(best);
    var out: [1]u32 = undefined;
    raceRows(l, vocab, best, &.{1}, 0, 42, 1.0, &out);
    try std.testing.expectEqual(none, out[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), fwd.race_none);
}

test "xpu gpu sample: a row's token does not depend on the row count or the window's base row" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0xC0FFEE);
    const rng = prng.random();
    const n = 8;
    const base = 3;
    const wide = try gpa.alloc(u16, (base + n + 1) * vocab);
    defer gpa.free(wide);
    for (0..base + n + 1) |r| peakedRow(rng, wide[r * vocab ..][0..vocab]);
    const wide_best = try logitsBest(gpa, wide, vocab);
    defer gpa.free(wide_best);
    var pos: [n]u64 = undefined;
    for (&pos, 0..) |*p, r| p.* = (@as(u64, 1) << 32) + 4096 + r; // a window past 2^32, one row a position
    const seed: u64 = 987_654_321;
    for ([_]f64{ 1.0, 0.6 }) |t| {
        const inv_t = invT(t);
        var shared: [n]u32 = undefined;
        raceRows(wide, vocab, wide_best, &pos, base, seed, inv_t, &shared);
        for (0..n) |r| {
            // the same row alone at base 0 of its own buffer, and alone at base 3 + r of the wide one
            const one = wide[(base + r) * vocab ..][0..vocab];
            const one_best = try logitsBest(gpa, one, vocab);
            defer gpa.free(one_best);
            var alone: [1]u32 = undefined;
            raceRows(one, vocab, one_best, pos[r..][0..1], 0, seed, inv_t, &alone);
            try std.testing.expectEqual(shared[r], alone[0]);
            raceRows(wide, vocab, wide_best, pos[r..][0..1], base + r, seed, inv_t, &alone);
            try std.testing.expectEqual(shared[r], alone[0]);
            try std.testing.expectEqual(reference(one, seed, pos[r], inv_t), shared[r]);
        }
    }
}

test "xpu gpu sample: draws over many positions follow the softmax, with empty parts on a small vocabulary" {
    const gpa = std.testing.allocator;
    const v_n = 300; // 150 parts of 2 ids, 106 empty parts
    var l: [v_n]u16 = undefined;
    for (&l, 0..) |*h, i| h.* = toBf16(@as(f32, @floatFromInt((i * 37) % 17)) / 4.0 - 2.0);
    l[11] = toBf16(3.0);
    const best = try logitsBest(gpa, &l, v_n);
    defer gpa.free(best);
    const t = 0.8;
    const inv_t = invT(t);
    var p: [v_n]f64 = undefined;
    var z: f64 = 0;
    for (&p, l) |*w, h| {
        w.* = @exp(@as(f64, bf(h)) / t);
        z += w.*;
    }
    // the parts (empty ones included) pick the single-pass token; the single pass then carries the count
    for (0..300) |pos| {
        var out: [1]u32 = undefined;
        raceRows(&l, v_n, best, &.{pos}, 0, 5, inv_t, &out);
        try std.testing.expectEqual(reference(&l, 5, pos, inv_t), out[0]);
    }
    var count: [v_n]u32 = @splat(0);
    const draws: u32 = 30_000;
    for (0..draws) |pos| count[reference(&l, 5, pos, inv_t)] += 1;
    const nf: f64 = @floatFromInt(draws);
    for (count, p) |c, w| {
        const q = w / z;
        const got = @as(f64, @floatFromInt(c)) / nf;
        try std.testing.expect(@abs(got - q) <= 5.0 * @sqrt(q * (1.0 - q) / nf) + 1e-4);
    }
}

test "xpu gpu sample: positions past 2^32 key their own draws" {
    const gpa = std.testing.allocator;
    const v_n = 4096;
    var l: [v_n]u16 = undefined;
    for (&l) |*h| h.* = toBf16(0.0); // flat: every id equally likely, so the key decides
    const best = try logitsBest(gpa, &l, v_n);
    defer gpa.free(best);
    var differ: usize = 0;
    for (0..16) |k| {
        const lo: u64 = 77 + k;
        const hi: u64 = lo + (@as(u64, 5) << 32);
        var a: [1]u32 = undefined;
        var b: [1]u32 = undefined;
        raceRows(&l, v_n, best, &.{lo}, 0, 3, 1.0, &a);
        raceRows(&l, v_n, best, &.{hi}, 0, 3, 1.0, &b);
        try std.testing.expectEqual(reference(&l, 3, hi, 1.0), b[0]);
        if (a[0] != b[0]) differ += 1;
    }
    try std.testing.expect(differ >= 12);
}
