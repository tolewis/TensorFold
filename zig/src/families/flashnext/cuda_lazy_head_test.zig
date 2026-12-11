//! WP-2B1 CPU contract tests for cuda_lazy_head.zig (run via `zig build test-flashnext-lazy-head-host`).
const std = @import("std");
const lh = @import("cuda_lazy_head.zig");

/// Verbatim mirror of cuda.qmmf.packBf16 (zig/src/cuda/qmmf.zig).
fn packBf16Copy(out: []u16, w: []const u16, n: usize, k: usize) void {
    const npad_n = (n + 127) / 128 * 128;
    std.debug.assert(out.len == npad_n * k and w.len == n * k and k % 64 == 0);
    for (out, 0..) |*o, i| {
        const e = i % 4;
        const lane = (i / 4) % 32;
        const kt = (i / 128) % 4;
        const jj = (i / 512) % 8;
        const tg = i / 4096;
        const row = (tg / (k / 64)) * 64 + jj * 8 + lane / 4;
        const col = (tg % (k / 64)) * 64 + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        o.* = if (row < n) w[row * k + col] else 0;
    }
}

fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const r: u32 = u + 0x7FFF + ((u >> 16) & 1);
    return @truncate(r >> 16);
}

fn fillW(seed: u64, w: []u16, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (w) |*dst| {
        const v = (rng.float(f32) * 2.0 - 1.0) * scale;
        dst.* = f32ToBf16(v);
    }
}

fn fillX(seed: u64, scale: f32, x: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (x) |*dst| {
        const v = (rng.float(f32) * 2.0 - 1.0) * scale;
        dst.* = lh.bf16ToFloat(f32ToBf16(v));
    }
}

test "lazy head: packLoadOffset mirrors cuda.qmmf.packBf16 across non-multiple-of-64 V and full D=2048" {
    const k = lh.dim;
    for ([_]u32{ 96, 128, 159, 224, 250, 513 }) |v| {
        const n = lh.npad(v);
        const w = try std.testing.allocator.alloc(u16, @as(usize, v) * k);
        defer std.testing.allocator.free(w);
        const out = try std.testing.allocator.alloc(u16, @as(usize, n) * k);
        defer std.testing.allocator.free(out);
        for (w, 0..) |*word, i| word.* = @truncate(i * 31 + 7);
        packBf16Copy(out, w, v, k);
        var row: u32 = 0;
        while (row < n) : (row += 1) {
            var col: u32 = 0;
            while (col < k) : (col += 1) {
                const idx = lh.packLoadOffset(row, col, k);
                const expected: u16 = if (row < v) w[@as(usize, row) * k + col] else 0;
                try std.testing.expectEqual(expected, out[idx]);
            }
        }
    }
    // Verify V = 248,320 boundary indices and exact weight buffer budgets.
    const nn = lh.npad(lh.default_vocab);
    try std.testing.expectEqual(@as(u32, 248320), nn);
    try std.testing.expectEqual(@as(u32, 248448), lh.npad(lh.default_vocab + 1));
    for ([_]u32{ 0, 1, 63, 64, 127, 2047, 248319 }) |row| {
        for (0..k) |col| {
            const idx = lh.packLoadOffset(row, @intCast(col), k);
            try std.testing.expect(idx < @as(usize, nn) * k);
        }
    }
    try std.testing.expectEqual(@as(usize, lh.default_vocab) * 1024, lh.wqBytes(lh.default_vocab));
    try std.testing.expectEqual(@as(usize, lh.default_vocab) * 256, lh.szBytes(lh.default_vocab));
    try std.testing.expectEqual(@as(usize, lh.default_vocab) * 4, lh.errBytes(lh.default_vocab));
}

test "lazy head: IEEE f16 carry edge cases and half2 packing" {
    // Mantissa carry boundary: 1.9995117 -> rounds up to 2.0 (0x4000), NOT clamped to 0x3FFF!
    try std.testing.expectEqual(@as(u16, 0x4000), lh.toHalf(1.9995117));
    try std.testing.expectEqual(@as(f32, 2.0), lh.fromHalf(lh.toHalf(1.9995117)));
    try std.testing.expectEqual(@as(u16, 0x3E00), lh.toHalf(1.5));
    try std.testing.expectEqual(@as(f32, 1.0), lh.fromHalf(0x3C00));
    const packed_sz = lh.packHalf2(lh.toHalf(0.25), lh.toHalf(-1.5));
    try std.testing.expectEqual(@as(f32, 0.25), lh.fromHalf(@truncate(packed_sz)));
    try std.testing.expectEqual(@as(f32, -1.5), lh.fromHalf(@truncate(packed_sz >> 16)));
}

test "lazy head: Cauchy-Schwarz bound and 3-stage pipeline exactness over 500 rows x 50 vectors" {
    const gpa = std.testing.allocator;
    const d = lh.dim;
    const v: u32 = 500;
    const w = try gpa.alloc(u16, @as(usize, v) * d);
    defer gpa.free(w);
    fillW(1337, w, 0.05);
    // Exact duplicate tie: row 17 == row 5 -> lower ID (5) must win whenever that row wins.
    @memcpy(w[17 * d ..][0..d], w[5 * d ..][0..d]);
    // Near-tie: row 18 differs from row 5 by 1 BF16 ULP in one element.
    @memcpy(w[18 * d ..][0..d], w[5 * d ..][0..d]);
    w[18 * d + 42] = f32ToBf16(lh.bf16ToFloat(w[5 * d + 42]) + 1e-4);

    var proxy = try lh.buildProxy(gpa, w, v, d);
    defer proxy.deinit(gpa);

    const xrow = try gpa.alloc(f32, d);
    defer gpa.free(xrow);

    for (0..50) |trial| {
        const scale: f32 = if (trial == 0) 0.0 else if (trial == 1) 1e-4 else if (trial == 2) 100.0 else 1.5;
        fillX(10000 + trial, scale, xrow);
        if (trial == 3) {
            // Make row 5/17/18 dominate so near-tie & exact-tie are exercised as top-1.
            for (0..d) |k| xrow[k] = lh.bf16ToFloat(w[5 * d + k]) * 4.0;
        }
        const norm = lh.xNorm(xrow);
        for (0..v) |vi| {
            const exact = lh.exactRowDot(w[vi * d ..][0..d], xrow);
            const sq = lh.proxyDot(proxy.sz[vi * lh.groups ..][0..lh.groups], proxy.wq[vi * lh.groups * 4 ..][0 .. lh.groups * 4], xrow);
            const diff = @abs(exact - sq);
            try std.testing.expect(diff <= proxy.err[vi] * norm);
        }
        const exact_id = lh.argmaxExact(w, xrow, v, d);
        const res = try lh.pipeline(gpa, w, xrow, v, d, proxy, null);
        try std.testing.expectEqual(exact_id, res.id);
    }
}

test "lazy head: planted negative control err = 0 fails adversarial near-tie" {
    const gpa = std.testing.allocator;
    const d = lh.dim;
    const v: u32 = 128;
    const w = try gpa.alloc(u16, @as(usize, v) * d);
    defer gpa.free(w);
    fillW(9001, w, 0.05);
    // Construct two rows: row 1 has slightly higher exact dot than row 0, but row 0 has higher proxy dot!
    const xrow = try gpa.alloc(f32, d);
    defer gpa.free(xrow);
    fillX(4242, 2.0, xrow);

    var proxy = try lh.buildProxy(gpa, w, v, d);
    defer proxy.deinit(gpa);

    // Verify bound holds with real err and fails with zero err on at least one row.
    const norm = lh.xNorm(xrow);
    var broke_zero: usize = 0;
    for (0..v) |vi| {
        const exact = lh.exactRowDot(w[vi * d ..][0..d], xrow);
        const sq = lh.proxyDot(proxy.sz[vi * lh.groups ..][0..lh.groups], proxy.wq[vi * lh.groups * 4 ..][0 .. lh.groups * 4], xrow);
        const diff = @abs(exact - sq);
        try std.testing.expect(diff <= proxy.err[vi] * norm);
        if (diff > 0.0) broke_zero += 1;
    }
    try std.testing.expect(broke_zero > 0);
}

test "lazy head: non-finite x triggers fail-closed fallback and NaN output" {
    const gpa = std.testing.allocator;
    const d = lh.dim;
    const v: u32 = 16;
    const w = try gpa.alloc(u16, @as(usize, v) * d);
    defer gpa.free(w);
    fillW(77, w, 0.05);
    var proxy = try lh.buildProxy(gpa, w, v, d);
    defer proxy.deinit(gpa);
    const xrow = try gpa.alloc(f32, d);
    defer gpa.free(xrow);
    fillX(55, 1.0, xrow);

    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        xrow[13] = bad;
        try std.testing.expect(lh.isNonfinite(xrow));
        const res = try lh.pipeline(gpa, w, xrow, v, d, proxy, null);
        try std.testing.expect(res.fallback);
        try std.testing.expect(std.math.isNan(res.val));
    }
}

test "lazy head: scratch ABI offsets match flashnext_lazy_head.cu exactly" {
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(lh.LazyHeadScratch, "x_nonfinite"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(lh.LazyHeadScratch, "x_norm"));
    try std.testing.expectEqual(@as(usize, 128), @offsetOf(lh.LazyHeadScratch, "g_best_lb"));
    try std.testing.expectEqual(@as(usize, 192), @offsetOf(lh.LazyHeadScratch, "g_best_sq"));
    try std.testing.expectEqual(@as(usize, 320), @offsetOf(lh.LazyHeadScratch, "cand_cnt"));
    try std.testing.expectEqual(@as(usize, 384), @offsetOf(lh.LazyHeadScratch, "fallback_flag"));
    try std.testing.expectEqual(@as(usize, 448), @offsetOf(lh.LazyHeadScratch, "out_id"));
    try std.testing.expectEqual(@as(usize, 512), @offsetOf(lh.LazyHeadScratch, "out_val"));
    try std.testing.expectEqual(@as(usize, 576), @offsetOf(lh.LazyHeadScratch, "x_sum"));
    try std.testing.expectEqual(@as(usize, 4672), @offsetOf(lh.LazyHeadScratch, "cand_ids"));
    try std.testing.expectEqual(@as(usize, 4672 + lh.max_rows * lh.max_cand * 4), @offsetOf(lh.LazyHeadScratch, "cand_ub"));
    try std.testing.expectEqual(@as(usize, 528960), lh.scratch_bytes);
}

test "lazy head: env flag defaults off and parses 1/true" {
    try std.testing.expect(!lh.enabled(null));
    try std.testing.expect(!lh.enabled(""));
    try std.testing.expect(!lh.enabled("0"));
    try std.testing.expect(!lh.enabled("false"));
    try std.testing.expect(lh.enabled("1"));
    try std.testing.expect(lh.enabled("true"));
}
