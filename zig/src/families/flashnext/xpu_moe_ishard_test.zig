//! Host unit tests for WP-K12a: TP=2 Intermediate-Sharded MoE (`XPU_MOE_ISHARD=1`).
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const pf = @import("xpu_prefill.zig");
const st = @import("xpu_state.zig");
const tp_mod = @import("xpu_tp");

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
    const md_bytes = st.moeDownBytes(shp.ms, 64);
    const pairs = 64 * shp.ms.topk;
    const l = pf.W8Layout.initDown(shp.ms.dims, shp.local_moe_w, shp.ms.wide, shp.ms.topk, 64, md_bytes, 4);
    try t.expectEqual(@as(usize, 256), l.aq.k);
    try t.expect(l.denseFits(64, shp.ms.dims));
    if (l.shared) {
        // the FP32 routed down output of every pair must fit before the quantized activations start
        try t.expect(l.aq_off >= pairs * shp.ms.dims * 4);
    } else {
        // its own buffer: the FP32 output in moe_down cannot alias the quantized activations
        try t.expect(l.total > 0);
    }
    try t.expect(l.dq_off >= l.aq_off + l.aq.bytes());
    try t.expect(l.total >= l.dq_off + l.dq.bytes());
    // the BF16 layout of the stock image keeps its own (smaller) down region
    const lb = pf.W8Layout.init(shp.ms.dims, shp.local_moe_w, shp.ms.wide, shp.ms.topk, 64, md_bytes);
    if (lb.shared) try t.expect(lb.aq_off >= pairs * shp.ms.dims * 2);
    try t.expect(lb.total <= md_bytes or !lb.shared);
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

test "moe_ishard: FP32 half-width routed down partials match the full-width sum, BF16 truncation drifts" {
    const gpa = t.allocator;
    const d_in: usize = 64;
    const d_out: usize = 32;
    const moe_w: usize = 512;
    const half_w: usize = 256;

    const gate = try Q4Mat.init(gpa, moe_w, d_in, 0x13A01);
    defer gate.deinit(gpa);
    const up = try Q4Mat.init(gpa, moe_w, d_in, 0x13A02);
    defer up.deinit(gpa);
    const down = try Q4Mat.init(gpa, d_out, moe_w, 0x13A03);
    defer down.deinit(gpa);

    var rng = std.Random.DefaultPrng.init(0x13A04);
    const r = rng.random();

    const x = try gpa.alloc(u16, d_in);
    defer gpa.free(x);
    for (x) |*v| v.* = f32ToBf16((r.float(f32) - 0.5) * 2.0);

    const act_full = try gpa.alloc(u16, moe_w);
    defer gpa.free(act_full);
    for (0..moe_w) |i| {
        const g_val = gate.dotBf16(i, x, 0, d_in);
        const u_val = up.dotBf16(i, x, 0, d_in);
        act_full[i] = swigluBf16(g_val, u_val);
    }
    const act_r0 = act_full[0..half_w];
    const act_r1 = act_full[half_w..moe_w];

    var max_fp32: f32 = 0.0;
    var max_bf16: f32 = 0.0;
    var bf16_worse: usize = 0;
    for (0..d_out) |o| {
        const ref = down.dotBf16(o, act_full, 0, moe_w);
        const r0 = down.dotBf16(o, act_r0, 0, half_w);
        const r1 = down.dotBf16(o, act_r1, half_w, half_w);
        // rank 0 then rank 1, exactly as tp2_allreduce_f32_spin sums them
        const fp32 = tp_mod.spinSum(0, r0, r1);
        const bf16 = tp_mod.spinSum(0, rbf(r0), rbf(r1));
        const den = @max(@as(f32, 1.0), @abs(ref));
        const e_fp32 = @abs(fp32 - ref) / den;
        const e_bf16 = @abs(bf16 - ref) / den;
        if (e_fp32 > max_fp32) max_fp32 = e_fp32;
        if (e_bf16 > max_bf16) max_bf16 = e_bf16;
        if (e_bf16 > e_fp32) bf16_worse += 1;
    }
    // FP32 partials: only the associativity of 8 + 8 groups vs 16 groups.
    try t.expect(max_fp32 < 1e-5);
    // BF16 truncation of each half-sum before the AllReduce is strictly worse on most columns.
    try t.expect(max_bf16 > max_fp32);
    try t.expect(bf16_worse > d_out / 2);
}

test "moe_ishard: tp.zig multi-CTA spin slots, ctas and SPIN_MAX_F32" {
    // SPIN_MAX_F32 is 48 rows of 2560 (tp.cl TP_SPIN_MAX_N4 * 4, covers XPU_MULTISLOT=1)
    try t.expectEqual(@as(usize, 48 * 2560), tp_mod.SPIN_MAX_F32);
    try t.expectEqual(@as(usize, 30720), tp_mod.SPIN_MAX_F32 / 4);

    // ctas: 1 while the slice fits the register cache, 2 above it, never more than SPIN_MAX_CTAS
    try t.expectEqual(@as(usize, 1), tp_mod.spinCtas(0));
    try t.expectEqual(@as(usize, 1), tp_mod.spinCtas(4 * tp_mod.SPIN_CACHE_N4));
    try t.expectEqual(@as(usize, 2), tp_mod.spinCtas(4 * tp_mod.SPIN_CACHE_N4 + 4));
    try t.expectEqual(@as(usize, 2), tp_mod.spinCtas(tp_mod.SPIN_MAX_F32));
    for ([_]usize{ 1, 8, 16 }) |rows| {
        for ([_]usize{ 2048, 2560 }) |dims| {
            const n = rows * dims;
            try t.expect(tp_mod.spinEligible(true, 2, n));
            const ctas = tp_mod.spinCtas(n);
            try t.expect(ctas <= tp_mod.SPIN_MAX_CTAS);
            // the register cache covers every eligible call, so phase 3 never re-reads `send` from GDDR6
            try t.expect(n / 4 <= tp_mod.SPIN_CACHE_K * ctas * tp_mod.SPIN_WG);
        }
    }

    // the fused HC+norm kernel: 1 CTA up to 8 rows, 2 above, and every CTA gets at least one row
    for (1..tp_mod.SPIN_MAX_ROWS + 1) |rows| {
        try t.expect(tp_mod.spinHcNormEligibleArgs(true, 2, rows, 2048));
        const ctas = tp_mod.spinHcNormCtas(rows);
        try t.expect(ctas <= tp_mod.SPIN_HC_NORM_MAX_CTAS);
        try t.expect(ctas <= rows);
        const per = tp_mod.spinHcNormRowsPerCta(rows, ctas);
        try t.expect(per * ctas >= rows);
        try t.expect(per * (ctas - 1) < rows);
        // two rows of 256 threads per work-group
        try t.expectEqual(@as(usize, 2 * 256), tp_mod.SPIN_HC_NORM_WG);
    }

    // every flag/epoch slot is 16 u32 on its own cache line, inside the buffer, and pairwise disjoint
    var slots: [2 * (tp_mod.SPIN_MAX_CTAS + tp_mod.SPIN_HC_NORM_MAX_CTAS)]usize = undefined;
    var n_slots: usize = 0;
    for (0..tp_mod.SPIN_MAX_CTAS) |cta| {
        slots[n_slots] = tp_mod.SPIN_FLAG_AT + cta * tp_mod.SPIN_CTA_STRIDE;
        n_slots += 1;
        slots[n_slots] = tp_mod.SPIN_EPOCH_AT + cta * tp_mod.SPIN_CTA_STRIDE;
        n_slots += 1;
    }
    for (0..tp_mod.SPIN_HC_NORM_MAX_CTAS) |cta| {
        slots[n_slots] = tp_mod.SPIN_ROW_FLAG_BASE + cta * 16;
        n_slots += 1;
        slots[n_slots] = tp_mod.SPIN_ROW_EPOCH_BASE + cta * 16;
        n_slots += 1;
    }
    for (slots[0..n_slots], 0..) |a, i| {
        try t.expect(a % 16 == 0);
        try t.expect(a + 16 <= tp_mod.SPIN_FLAG_WORDS);
        for (slots[0..n_slots], 0..) |b, j| {
            if (i == j) continue;
            try t.expect(a + 16 <= b or b + 16 <= a);
        }
    }
    // the f32-spin CTA slots sit below the fused HC+norm slots
    try t.expect(tp_mod.SPIN_MAX_CTAS * tp_mod.SPIN_CTA_STRIDE <= tp_mod.SPIN_ROW_FLAG_BASE);
    try t.expect(tp_mod.SPIN_ROW_FLAG_BASE + tp_mod.SPIN_HC_NORM_MAX_CTAS * 16 <= tp_mod.SPIN_ROW_EPOCH_BASE);
    try t.expect(tp_mod.SPIN_ROW_EPOCH_BASE + tp_mod.SPIN_HC_NORM_MAX_CTAS * 16 <= tp_mod.SPIN_FLAG_WORDS);
}
