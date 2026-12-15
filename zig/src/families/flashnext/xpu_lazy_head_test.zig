const std = @import("std");
const lh = @import("xpu_lazy_head.zig");

test "lazy head: q2_pair BF16 magic-bias unpack and floatToOrd monotonicity" {
    for (0..4) |q_even| {
        for (0..4) |q_odd| {
            const nib: u32 = @intCast(q_even | (q_odd << 2));
            for (0..8) |p| {
                const w: u32 = nib << @intCast(4 * p);
                const packed_pair = lh.q2PairBits(w, @intCast(p));
                const lo_bf: u16 = @truncate(packed_pair);
                const hi_bf: u16 = @truncate(packed_pair >> 16);
                try std.testing.expectEqual(@as(f32, 128.0 + @as(f32, @floatFromInt(q_even))), lh.bfVal(lo_bf));
                try std.testing.expectEqual(@as(f32, 128.0 + @as(f32, @floatFromInt(q_odd))), lh.bfVal(hi_bf));
            }
        }
    }

    const vals = [_]f32{ -std.math.inf(f32), -1000.0, -1.5, -1.0e-6, -0.0, 0.0, 1.0e-6, 0.75, 42.5, std.math.inf(f32) };
    for (vals) |v| {
        const rt = lh.ordToFloat(lh.floatToOrd(v));
        if (v == 0.0) {
            try std.testing.expectEqual(@as(f32, 0.0), rt);
        } else {
            try std.testing.expectEqual(v, rt);
        }
    }
    for (0..vals.len - 1) |i| {
        if (vals[i] < vals[i + 1]) {
            try std.testing.expect(lh.floatToOrd(vals[i]) < lh.floatToOrd(vals[i + 1]));
        }
    }

    // Qwen4-35B lm_head shape (K=2048, N=248320) uses ks == 1 and is eligible for 1..48 rows.
    try std.testing.expect(lh.eligible(2048, 248_320, 1, 48));
    try std.testing.expect(lh.eligible(2048, 248_320, 48, 48));
    try std.testing.expect(!lh.eligible(2048, 248_320, 49, 48));
}

test "lazy head: 0 false negatives and 100% bit-exact argmax across 1000 rows (non-multiple-of-64 N=1036)" {
    const gpa = std.testing.allocator;
    const n: usize = 1036; // 65 tiles, last tile partially populated (12 of 16 lanes valid)
    const k: usize = 256; // 8 groups (divisible by 4 * 32 = 128)
    const groups = k / 32;
    const nb_total = (n + 15) / 16;

    const w_packed = try gpa.alloc(u32, nb_total * groups * 64);
    defer gpa.free(w_packed);
    const s_packed = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(s_packed);
    const b_packed = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(b_packed);

    var prng = std.Random.DefaultPrng.init(0xDCBD_B705_2026);
    const rnd = prng.random();

    for (0..nb_total) |nb| {
        for (0..groups) |g| {
            const tg = nb * groups + g;
            for (0..16) |lane| {
                const col = nb * 16 + lane;
                if (col < n) {
                    const sc = 0.005 + rnd.float(f32) * 0.025;
                    const bi = -7.5 * sc + (rnd.float(f32) - 0.5) * 0.01;
                    s_packed[tg * 16 + lane] = lh.toBf(sc);
                    b_packed[tg * 16 + lane] = lh.toBf(bi);
                    for (0..4) |u| {
                        w_packed[tg * 64 + u * 16 + lane] = rnd.int(u32);
                    }
                } else {
                    s_packed[tg * 16 + lane] = 0;
                    b_packed[tg * 16 + lane] = 0;
                    for (0..4) |u| w_packed[tg * 64 + u * 16 + lane] = 0;
                }
            }
        }
    }

    var sketch = try lh.buildSketchFromPackedQ4(gpa, w_packed, s_packed, b_packed, n, k);
    defer sketch.deinit(gpa);

    const x_bf16 = try gpa.alloc(u16, k);
    defer gpa.free(x_bf16);

    var total_survived: usize = 0;
    const num_rows: usize = 1000;
    for (0..num_rows) |row_idx| {
        // Plant a realistic peaked target direction on 85% of rows so pruning is exercised realistically,
        // and pure isotropic random vectors on 15% of rows to stress tight near-tie clusters!
        const hot_col = (row_idx * 37) % n;
        const hot_nb = hot_col / 16;
        const hot_lane = hot_col % 16;
        const peaked = (row_idx % 7) != 0;

        for (0..groups) |g| {
            const tg = hot_nb * groups + g;
            const sc = lh.bfVal(s_packed[tg * 16 + hot_lane]);
            const bi = lh.bfVal(b_packed[tg * 16 + hot_lane]);
            for (0..4) |u| {
                const w32 = w_packed[tg * 64 + u * 16 + hot_lane];
                for (0..8) |p| {
                    const q4: f32 = @floatFromInt((w32 >> @intCast(4 * p)) & 0xF);
                    const w_dir = q4 * sc + bi;
                    const noise = (rnd.float(f32) - 0.5) * 1.6;
                    const val = if (peaked) (w_dir * 8.0 + noise * 0.4) else noise;
                    x_bf16[g * 32 + u * 8 + p] = lh.toBf(val);
                }
            }
        }

        const exact = lh.cpuExactQ4FastArgmax(w_packed, s_packed, b_packed, x_bf16, n, k);
        const sim = try lh.cpuSimulateLazyHead(gpa, sketch, w_packed, s_packed, b_packed, x_bf16, exact);
        try std.testing.expect(sim.argmax_tile_survived);
        try std.testing.expectEqual(exact, sim.winner);
        total_survived += sim.survived_tiles;
    }

    const avg_pruned_ratio = 1.0 - (@as(f64, @floatFromInt(total_survived)) / @as(f64, @floatFromInt(num_rows * nb_total)));
    try std.testing.expect(avg_pruned_ratio > 0.75);
}

test "lazy head: adversarial exact-tie and 1-BF16-ULP near-tie with worst-case Q2 quantization residuals" {
    const gpa = std.testing.allocator;
    const n: usize = 256; // 16 tiles
    const k: usize = 128; // 4 groups
    const groups = k / 32;
    const nb_total = n / 16;

    const w_packed = try gpa.alloc(u32, nb_total * groups * 64);
    defer gpa.free(w_packed);
    const s_packed = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(s_packed);
    const b_packed = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(b_packed);
    @memset(w_packed, 0);
    @memset(s_packed, lh.toBf(0.125));
    @memset(b_packed, lh.toBf(-1.0));

    // Put row v1 = 5 (tile 0) with q4 = 12 (q2 = 3, midpoint 13.5 -> negative residual -1.5 * sc, so Stage 1 OVER-estimates v1)
    // and row v2 = 100 (tile 6) with q4 = 15 (q2 = 3, midpoint 13.5 -> positive residual +1.5 * sc, so Stage 1 UNDER-estimates v2!)
    // Make v2's true logit slightly higher than v1's by adjusting v1's bias so Stage 1 approx prefers v1 while true Q4 prefers v2!
    const v1: usize = 5;
    const v2: usize = 100;
    for (0..groups) |g| {
        const tg1 = (v1 / 16) * groups + g;
        const tg2 = (v2 / 16) * groups + g;
        for (0..4) |u| {
            w_packed[tg1 * 64 + u * 16 + (v1 % 16)] = 0xCCCC_CCCC; // every nibble = 12
            w_packed[tg2 * 64 + u * 16 + (v2 % 16)] = 0xFFFF_FFFF; // every nibble = 15
        }
        // Compensate bias so v1 exact weight = 12*0.125 + (-0.625) = 0.875,
        // and v2 exact weight = 15*0.125 + (-1.0) = 0.875 (EXACT TIE!), while Q2 approx of v1 is 13.5*0.125 - 0.625 = 1.0625
        // and Q2 approx of v2 is 13.5*0.125 - 1.0 = 0.6875!
        b_packed[tg1 * 16 + (v1 % 16)] = lh.toBf(-0.625);
        b_packed[tg2 * 16 + (v2 % 16)] = lh.toBf(-1.0);
    }

    const x_bf16 = try gpa.alloc(u16, k);
    defer gpa.free(x_bf16);
    @memset(x_bf16, lh.toBf(0.5));

    // Case A: Exact tie -> lowest token ID (v1 = 5) must win!
    {
        var sketch = try lh.buildSketchFromPackedQ4(gpa, w_packed, s_packed, b_packed, n, k);
        defer sketch.deinit(gpa);
        const exact = lh.cpuExactQ4FastArgmax(w_packed, s_packed, b_packed, x_bf16, n, k);
        try std.testing.expectEqual(@as(u32, v1), exact);
        const sim = try lh.cpuSimulateLazyHead(gpa, sketch, w_packed, s_packed, b_packed, x_bf16, exact);
        try std.testing.expect(sim.argmax_tile_survived);
        try std.testing.expectEqual(exact, sim.winner);
    }

    // Case B: 1-BF16-ULP advantage to v2 = 100 despite Stage 1 Q2 approx strongly favoring v1 = 5!
    b_packed[((v2 / 16) * groups + 0) * 16 + (v2 % 16)] = lh.toBf(-0.984375); // nudges v2 up by ~1 BF16 ULP on group 0
    {
        var sketch = try lh.buildSketchFromPackedQ4(gpa, w_packed, s_packed, b_packed, n, k);
        defer sketch.deinit(gpa);
        const exact = lh.cpuExactQ4FastArgmax(w_packed, s_packed, b_packed, x_bf16, n, k);
        try std.testing.expectEqual(@as(u32, v2), exact);
        const sim = try lh.cpuSimulateLazyHead(gpa, sketch, w_packed, s_packed, b_packed, x_bf16, exact);
        try std.testing.expect(sim.argmax_tile_survived);
        try std.testing.expectEqual(exact, sim.winner);
    }
}
