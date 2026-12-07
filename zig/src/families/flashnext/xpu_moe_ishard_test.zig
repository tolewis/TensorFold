//! Host unit tests for WP-K12a: TP=2 Intermediate-Sharded MoE (`XPU_MOE_ISHARD=1`).
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const pf = @import("xpu_prefill.zig");
const st = @import("xpu_state.zig");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn swigluBf16(g: f32, u: f32) u16 {
    const silu = rbf(g / (1.0 + @exp(-g)));
    return f32ToBf16(silu * rbf(u));
}

/// Deterministic Q4-G32 weight matrix `[rows, cols]` where `cols % 32 == 0`.
const Q4Mat = struct {
    rows: usize,
    cols: usize,
    q: []u8, // nibbles [0..15], length rows * cols
    s: []u16, // bf16 scales, length rows * (cols / 32)
    b: []u16, // bf16 biases, length rows * (cols / 32)

    fn init(gpa: std.mem.Allocator, rows: usize, cols: usize, seed: u64) !Q4Mat {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const q = try gpa.alloc(u8, rows * cols);
        const ng = cols / 32;
        const s = try gpa.alloc(u16, rows * ng);
        const b = try gpa.alloc(u16, rows * ng);
        for (q) |*v| v.* = r.intRangeAtMost(u8, 0, 15);
        for (s) |*v| v.* = f32ToBf16(0.01 + r.float(f32) * 0.04);
        for (b) |*v| v.* = f32ToBf16((r.float(f32) - 0.5) * 0.2);
        return .{ .rows = rows, .cols = cols, .q = q, .s = s, .b = b };
    }

    fn deinit(self: Q4Mat, gpa: std.mem.Allocator) void {
        gpa.free(self.q);
        gpa.free(self.s);
        gpa.free(self.b);
    }

    /// Reference Q4-G32 dot product over `[col_from .. col_from + col_len)` for output row `row`.
    fn dotBf16(self: Q4Mat, row: usize, x_bf16: []const u16, col_from: usize, col_len: usize) f32 {
        const ng = self.cols / 32;
        const g0 = col_from / 32;
        const gn = col_len / 32;
        var acc: f32 = 0.0;
        for (0..gn) |gi| {
            const g = g0 + gi;
            const sc = bf16ToF32(self.s[row * ng + g]);
            const bi = bf16ToF32(self.b[row * ng + g]);
            var xs: f32 = 0.0;
            var qd: f32 = 0.0;
            for (0..32) |j| {
                const xv = bf16ToF32(x_bf16[gi * 32 + j]);
                const wv: f32 = @floatFromInt(self.q[row * self.cols + g * 32 + j]);
                xs += xv;
                qd += xv * wv;
            }
            acc = @mulAdd(f32, xs, bi, @mulAdd(f32, qd, sc, acc));
        }
        return acc;
    }

    /// Reference W4A8 per-group int8 dot product over `[col_from .. col_from + col_len)` for output row `row`.
    fn dotW4A8(self: Q4Mat, row: usize, x_bf16: []const u16, col_from: usize, col_len: usize) f32 {
        const ng = self.cols / 32;
        const g0 = col_from / 32;
        const gn = col_len / 32;
        var acc: f32 = 0.0;
        for (0..gn) |gi| {
            const g = g0 + gi;
            // Per-group symmetric int8 quantization of the 32 BF16 activations (exact group-32 boundary).
            var amax: f32 = 0.0;
            for (0..32) |j| amax = @max(amax, @abs(bf16ToF32(x_bf16[gi * 32 + j])));
            const asc = if (amax > 0.0) amax / 127.0 else 1.0;
            const inv = 1.0 / asc;
            var q_sum: i32 = 0;
            var dot_i: i32 = 0;
            for (0..32) |j| {
                const xv = bf16ToF32(x_bf16[gi * 32 + j]);
                const qa: i32 = @intFromFloat(@round(std.math.clamp(xv * inv, -127.0, 127.0)));
                const qw: i32 = @as(i32, self.q[row * self.cols + g * 32 + j]);
                q_sum += qa;
                dot_i += qa * qw;
            }
            const sc = bf16ToF32(self.s[row * ng + g]);
            const bi = bf16ToF32(self.b[row * ng + g]);
            const xs = @as(f32, @floatFromInt(q_sum)) * asc;
            const qd = @as(f32, @floatFromInt(dot_i)) * asc;
            acc = @mulAdd(f32, xs, bi, @mulAdd(f32, qd, sc, acc));
        }
        return acc;
    }
};

test "moe_ishard: TpShape enables I-sharding only for TP=2 Qwen4-35B" {
    const s35_tp2_off = (try ld.TpShape.forTpShape(2, .qwen4_35b)).withMoeIshard(false);
    try t.expect(!s35_tp2_off.moe_ishard);
    try t.expectEqual(@as(usize, 128), s35_tp2_off.local_e);
    try t.expectEqual(@as(usize, 512), s35_tp2_off.local_moe_w);
    try t.expectEqual(@as(usize, 256), s35_tp2_off.sh_w);

    const s35_tp2_on = (try ld.TpShape.forTpShape(2, .qwen4_35b)).withMoeIshard(true);
    try t.expect(s35_tp2_on.moe_ishard);
    try t.expectEqual(@as(usize, 256), s35_tp2_on.local_e);
    try t.expectEqual(@as(usize, 256), s35_tp2_on.local_moe_w);
    try t.expectEqual(@as(usize, 256), s35_tp2_on.sh_w);

    // TP=1, TP=4, and 125B remain untouched even when requested.
    for ([_]struct { usize, ld.ModelShape }{
        .{ 1, .qwen4_35b },
        .{ 4, .qwen4_35b },
        .{ 2, .fn125b },
    }) |c| {
        const s = (try ld.TpShape.forTpShape(c[0], c[1])).withMoeIshard(true);
        try t.expect(!s.moe_ishard);
        try t.expectEqual(c[1].experts_n / c[0], s.local_e);
        try t.expectEqual(c[1].moe_w, s.local_moe_w);
    }
}

test "moe_ishard: W8Layout and prefill grid dimensions at local_moe_w = 256" {
    const shp = (try ld.TpShape.forTpShape(2, .qwen4_35b)).withMoeIshard(true);
    try t.expectEqual(@as(u32, 4), pf.moeUpX(shp.local_moe_w));
    try t.expectEqual(@as(u32, 2), pf.moeUpW8X(shp.local_moe_w));
    const l = pf.W8Layout.init(shp.ms.dims, shp.local_moe_w, shp.ms.wide, shp.ms.topk, 64, st.moeDownBytes(shp.ms, 64));
    try t.expectEqual(@as(usize, 256), l.aq.k);
    try t.expect(l.denseFits(64, shp.ms.dims));
}

test "moe_ishard: rank0(0..256) + rank1(256..512) == tp1(0..512) for decode (M=1, M=8) and prefill (M=64, W4A8)" {
    const gpa = t.allocator;
    const d_in: usize = 64; // representative hidden dim (multiple of 32)
    const d_out: usize = 32; // representative output dim
    const moe_w: usize = 512;
    const half_w: usize = 256;

    const gate = try Q4Mat.init(gpa, moe_w, d_in, 0x12A01);
    defer gate.deinit(gpa);
    const up = try Q4Mat.init(gpa, moe_w, d_in, 0x12A02);
    defer up.deinit(gpa);
    const down = try Q4Mat.init(gpa, d_out, moe_w, 0x12A03);
    defer down.deinit(gpa);

    var rng = std.Random.DefaultPrng.init(0x12A04);
    const r = rng.random();

    for ([_]struct { rows: usize, w4a8: bool }{
        .{ .rows = 1, .w4a8 = false },
        .{ .rows = 8, .w4a8 = false },
        .{ .rows = 64, .w4a8 = true },
    }) |case| {
        const x = try gpa.alloc(u16, case.rows * d_in);
        defer gpa.free(x);
        for (x) |*v| v.* = f32ToBf16((r.float(f32) - 0.5) * 2.0);

        const act_full = try gpa.alloc(u16, moe_w);
        defer gpa.free(act_full);

        var max_rel: f32 = 0.0;
        for (0..case.rows) |row| {
            const x_row = x[row * d_in ..][0..d_in];
            // Gate + Up -> SwiGLU BF16 (identical across TP=1 and TP=2 I-sharded halves)
            for (0..moe_w) |i| {
                const g_val = if (case.w4a8) gate.dotW4A8(i, x_row, 0, d_in) else gate.dotBf16(i, x_row, 0, d_in);
                const u_val = if (case.w4a8) up.dotW4A8(i, x_row, 0, d_in) else up.dotBf16(i, x_row, 0, d_in);
                act_full[i] = swigluBf16(g_val, u_val);
            }
            const act_r0 = act_full[0..half_w];
            const act_r1 = act_full[half_w..moe_w];

            for (0..d_out) |o| {
                const ref = if (case.w4a8)
                    down.dotW4A8(o, act_full, 0, moe_w)
                else
                    down.dotBf16(o, act_full, 0, moe_w);
                const r0 = if (case.w4a8)
                    down.dotW4A8(o, act_r0, 0, half_w)
                else
                    down.dotBf16(o, act_r0, 0, half_w);
                const r1 = if (case.w4a8)
                    down.dotW4A8(o, act_r1, half_w, half_w)
                else
                    down.dotBf16(o, act_r1, half_w, half_w);
                const rel = @abs((r0 + r1) - ref) / @max(@as(f32, 1.0), @abs(ref));
                if (rel > max_rel) max_rel = rel;
            }
        }
        // Only FP32 associativity difference between summing 16 groups vs 8 + 8 groups.
        try t.expect(max_rel < 1e-5);
    }
}
