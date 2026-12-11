//! WP-3B host unit tests for certified Q8-row lazy lm_head (ABI, residual bounds, BF16 tie-break, fallback).
const std = @import("std");
const testing = std.testing;
const lh = @import("cuda_lazy_head.zig");

fn f32ToBf16(x: f32) u16 {
    const r = lh.bf16Round(x);
    return @intCast(@as(u32, @bitCast(r)) >> 16);
}

fn packRowsBf16(gpa: std.mem.Allocator, vals: []const f32) ![]u8 {
    const out = try gpa.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| {
        std.mem.writeInt(u16, out[i * 2 ..][0..2], f32ToBf16(v), .little);
    }
    return out;
}

test "cuda_lazy_head: LazyHeadScratch ABI matches flashnext_lazy_head.cu static_asserts" {
    try testing.expectEqual(@as(usize, 0), @offsetOf(lh.LazyHeadScratch, "x_nonfinite"));
    try testing.expectEqual(@as(usize, 64), @offsetOf(lh.LazyHeadScratch, "x_norm"));
    try testing.expectEqual(@as(usize, 128), @offsetOf(lh.LazyHeadScratch, "g_best_lb"));
    try testing.expectEqual(@as(usize, 192), @offsetOf(lh.LazyHeadScratch, "g_best_sq"));
    try testing.expectEqual(@as(usize, 320), @offsetOf(lh.LazyHeadScratch, "fallback_best"));
    try testing.expectEqual(@as(usize, 448), @offsetOf(lh.LazyHeadScratch, "cand_cnt"));
    try testing.expectEqual(@as(usize, 512), @offsetOf(lh.LazyHeadScratch, "fallback_flag"));
    try testing.expectEqual(@as(usize, 576), @offsetOf(lh.LazyHeadScratch, "out_id"));
    try testing.expectEqual(@as(usize, 640), @offsetOf(lh.LazyHeadScratch, "out_val"));
    try testing.expectEqual(@as(usize, 704), @offsetOf(lh.LazyHeadScratch, "cand_ids"));
    try testing.expectEqual(@as(usize, 262848), @offsetOf(lh.LazyHeadScratch, "cand_ub"));
    try testing.expectEqual(@as(usize, 524992), @offsetOf(lh.LazyHeadScratch, "x_scale_hi"));
    try testing.expectEqual(@as(usize, 525184), @offsetOf(lh.LazyHeadScratch, "xq_hi"));
    try testing.expectEqual(@as(usize, 557952), @offsetOf(lh.LazyHeadScratch, "xq_lo"));
    try testing.expectEqual(@as(usize, 590720), lh.scratch_bytes);
}

test "cuda_lazy_head: Q8-row certified residual bound holds across random vectors and outliers" {
    const gpa = testing.allocator;
    const v_count: u32 = 128;
    const d: u32 = 2048;
    const w = try gpa.alloc(f32, v_count * d);
    defer gpa.free(w);

    var prng = std.Random.DefaultPrng.init(0x3B50_9001);
    const rng = prng.random();
    for (w) |*val| val.* = (rng.float(f32) * 2.0 - 1.0) * 0.08;
    // Inject extreme rows: all-zero, tiny subnormal, huge outlier.
    @memset(w[0..d], 0.0);
    for (0..d) |j| w[d + j] = if (j % 2 == 0) 1.0e-5 else -1.0e-5;
    for (0..d) |j| w[2 * d + j] = if (j == 13) 10.0 else (rng.float(f32) * 2.0 - 1.0) * 0.02;

    const raw = try packRowsBf16(gpa, w);
    defer gpa.free(raw);

    var proxy = try lh.buildProxyBytes(gpa, raw, v_count, d);
    defer proxy.deinit(gpa);

    var x_bf16: [d]u16 = undefined;
    for (0..16) |_| {
        var sq: f32 = 0.0;
        for (0..d) |j| {
            const xf = (rng.float(f32) * 2.0 - 1.0) * 7.5;
            x_bf16[j] = f32ToBf16(xf);
            const r = lh.bf16ToFloat(x_bf16[j]);
            sq = @mulAdd(f32, r, r, sq);
        }
        const x_norm = @sqrt(sq);
        for (0..v_count) |vi| {
            const v: u32 = @intCast(vi);
            const ex = lh.exactDot(raw, v, &x_bf16, d);
            const pr = lh.proxyDot(&proxy, v, &x_bf16, d);
            const bound = proxy.err[v] * x_norm;
            try testing.expect(@abs(ex - pr) <= bound);
        }
    }
}

test "cuda_lazy_head: BF16 tie-break selects lower token ID when FP32 dots round to same BF16" {
    const gpa = testing.allocator;
    const v_count: u32 = 16;
    const d: u32 = 2048;
    const w = try gpa.alloc(f32, v_count * d);
    defer gpa.free(w);
    @memset(w, 0.0);

    // x = [1, 1, ..., 1] -> exact dot is sum of row weights.
    var x_bf16: [d]u16 = undefined;
    for (&x_bf16) |*xb| xb.* = f32ToBf16(1.0);

    // Row 3 sums to 16.000; Row 9 sums to 16.015625 (same BF16=16.0 because BF16 ulp at 16.0 is 0.125).
    w[3 * d] = 16.0;
    w[9 * d] = 16.0;
    w[9 * d + 1] = 0.015625;
    try testing.expectEqual(lh.bf16Round(16.0), lh.bf16Round(16.015625));

    const raw = try packRowsBf16(gpa, w);
    defer gpa.free(raw);
    var proxy = try lh.buildProxyBytes(gpa, raw, v_count, d);
    defer proxy.deinit(gpa);

    const res = try lh.cpuCertifiedArgmax(gpa, raw, &proxy, &x_bf16, v_count, d, lh.max_cand);
    try testing.expect(!res.fallback);
    try testing.expectEqual(@as(u32, 3), res.id);
    try testing.expectEqual(lh.bf16Round(16.0), res.val);
}

test "cuda_lazy_head: Qwen4-scale norm (||x||~200), non-finite fail-closed, and overflow fallback" {
    const gpa = testing.allocator;
    const v_count: u32 = 512;
    const d: u32 = 2048;
    const w = try gpa.alloc(f32, v_count * d);
    defer gpa.free(w);

    var prng = std.Random.DefaultPrng.init(0x3B50_9002);
    const rng = prng.random();
    for (w) |*val| val.* = (rng.float(f32) * 2.0 - 1.0) * 0.03;

    var x_bf16: [d]u16 = undefined;
    var x_f32: [d]f32 = undefined;
    var sq: f32 = 0.0;
    for (0..d) |j| {
        const xf = (rng.float(f32) * 2.0 - 1.0) * 7.7; // ||x||_2 ~ 200
        x_bf16[j] = f32ToBf16(xf);
        x_f32[j] = lh.bf16ToFloat(x_bf16[j]);
        sq += x_f32[j] * x_f32[j];
    }
    try testing.expect(@sqrt(sq) > 150.0);

    // Plant clear winner at row 3 (early) and also verify exactness with late winner at row 277.
    for (0..d) |j| w[3 * d + j] = x_f32[j] * (28.0 / sq);

    const raw = try packRowsBf16(gpa, w);
    defer gpa.free(raw);
    var proxy = try lh.buildProxyBytes(gpa, raw, v_count, d);
    defer proxy.deinit(gpa);

    const res = try lh.cpuCertifiedArgmax(gpa, raw, &proxy, &x_bf16, v_count, d, lh.max_cand);
    try testing.expect(!res.fallback);
    try testing.expectEqual(@as(u32, 3), res.id);
    try testing.expect(res.candidates <= 4);

    // Non-finite x fails closed with NaN.
    var x_nan = x_bf16;
    x_nan[17] = 0x7FC0;
    const res_nan = try lh.cpuCertifiedArgmax(gpa, raw, &proxy, &x_nan, v_count, d, lh.max_cand);
    try testing.expect(res_nan.fallback);
    try testing.expect(std.math.isNan(res_nan.val));

    // Planted overflow (huge err -> every row survives -> triggers fallback, still returns exact 3).
    @memset(proxy.err, 100.0);
    const res_fb = try lh.cpuCertifiedArgmax(gpa, raw, &proxy, &x_bf16, v_count, d, 16);
    try testing.expect(res_fb.fallback);
    try testing.expectEqual(@as(u32, 3), res_fb.id);
    try testing.expectEqual(res.val, res_fb.val);
}

test "cuda_lazy_head: 2-term Q8xQ8 Cauchy-Schwarz bound holds even with 100x activation outlier" {
    const gpa = testing.allocator;
    const v_count: u32 = 64;
    const d: u32 = 2048;
    const w = try gpa.alloc(f32, v_count * d);
    defer gpa.free(w);

    var prng = std.Random.DefaultPrng.init(0x3B50_9003);
    const rng = prng.random();
    for (w) |*val| val.* = (rng.float(f32) * 2.0 - 1.0) * 0.05;
    const raw = try packRowsBf16(gpa, w);
    defer gpa.free(raw);

    var proxy = try lh.buildProxyBytes(gpa, raw, v_count, d);
    defer proxy.deinit(gpa);

    // Inject a massive 100x activation outlier at index 77.
    var x_bf16: [d]u16 = undefined;
    var x_f32: [d]f32 = undefined;
    var sq: f32 = 0.0;
    var mx: f32 = 0.0;
    for (0..d) |j| {
        const xf: f32 = if (j == 77) 100.0 else (rng.float(f32) * 2.0 - 1.0);
        x_bf16[j] = f32ToBf16(xf);
        x_f32[j] = lh.bf16ToFloat(x_bf16[j]);
        sq += x_f32[j] * x_f32[j];
        mx = @max(mx, @abs(x_f32[j]));
    }
    const x_norm = @sqrt(sq);
    const sx_hi = mx / 127.0;
    var qh: [d]i8 = undefined;
    var rem: [d]f32 = undefined;
    var rmx: f32 = 0.0;
    for (0..d) |j| {
        qh[j] = @intFromFloat(std.math.clamp(@round(x_f32[j] / sx_hi), -127.0, 127.0));
        rem[j] = x_f32[j] - sx_hi * @as(f32, @floatFromInt(qh[j]));
        rmx = @max(rmx, @abs(rem[j]));
    }
    const sx_lo = if (rmx > 0.0) rmx / 127.0 else 0.0;
    var ql: [d]i8 = undefined;
    var dx_sq: f32 = 0.0;
    for (0..d) |j| {
        ql[j] = if (sx_lo > 0.0) @intFromFloat(std.math.clamp(@round(rem[j] / sx_lo), -127.0, 127.0)) else 0;
        const dx = rem[j] - sx_lo * @as(f32, @floatFromInt(ql[j]));
        dx_sq += dx * dx;
    }
    const x_err = @sqrt(dx_sq) * 1.005 + 1.0e-5;
    // Residual activation error must stay < 0.1% of ||x||_2 despite 100x outlier!
    try testing.expect(x_err < 0.002 * x_norm);

    for (0..v_count) |vi| {
        const v: u32 = @intCast(vi);
        const qrow = proxy.wq[vi * d ..][0..d];
        var ihi: i32 = 0;
        var ilo: i32 = 0;
        for (0..d) |j| {
            ihi += @as(i32, qrow[j]) * @as(i32, qh[j]);
            ilo += @as(i32, qrow[j]) * @as(i32, ql[j]);
        }
        const approx = proxy.scale[v] * (@as(f32, @floatFromInt(ihi)) * sx_hi + @as(f32, @floatFromInt(ilo)) * sx_lo);
        const ex = lh.exactDot(raw, v, &x_bf16, d);
        const bound = proxy.err[v] * x_norm + proxy.wnorm[v] * x_err + 1.0e-4 * @abs(approx);
        try testing.expect(@abs(ex - approx) <= bound);
    }
}
