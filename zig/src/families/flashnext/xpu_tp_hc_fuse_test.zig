//! Host unit tests for WP-K11a: fused TP=2 spin AllReduce + HC writeback + RMSNorm (XPU_TP_HC_FUSE=1).
const std = @import("std");
const tp_mod = @import("xpu_tp");
const eng = @import("xpu_engine.zig");
const fwd = @import("xpu_forward.zig");
const ops = @import("xpu_ops.zig");

fn bf2f(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f2bf(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn rbf(f: f32) f32 {
    return bf2f(f2bf(f));
}

fn wgSum256(vals: [256]f32) f32 {
    var red: [16]f32 = undefined;
    for (0..16) |sg| {
        var s: f32 = 0.0;
        for (0..16) |lane| s += vals[sg * 16 + lane];
        red[sg] = s;
    }
    var tot: f32 = 0.0;
    for (0..16) |i| tot += red[i];
    return tot;
}

/// Reference: tp2_allreduce_f32_spin followed by fn_hc_writeback_norm_fast.
fn refAllReduceThenHcNorm(
    gpa: std.mem.Allocator,
    send0: []const f32,
    send1: []const f32,
    rank: usize,
    h: []u16,
    inj: []const u16,
    scale: []const f32,
    norm: []u16,
    eps: f32,
    rows: usize,
    D: usize,
) !void {
    const br = try gpa.alloc(f32, rows * D);
    defer gpa.free(br);
    for (0..rows * D) |i| {
        const mine = if (rank == 0) send0[i] else send1[i];
        const peer = if (rank == 0) send1[i] else send0[i];
        br[i] = tp_mod.spinSum(rank, mine, peer);
    }
    for (0..rows) |r| {
        for (0..4) |s| {
            const h_base = (r * 4 + s) * D;
            const s_base = s * D;
            const b_base = r * D;
            const inj_v = bf2f(inj[r * 4 + s]);
            var ss_threads: [256]f32 = undefined;
            var hv_buf = try gpa.alloc(f32, D);
            defer gpa.free(hv_buf);
            for (0..256) |lid| {
                var ss: f32 = 0.0;
                inline for (0..2) |chunk| {
                    const base = chunk * 1024 + lid * 4;
                    inline for (0..4) |k| {
                        const d = base + k;
                        const b = rbf(br[b_base + d]);
                        const hv_in = bf2f(h[h_base + d]);
                        const v = @mulAdd(f32, b, inj_v, hv_in);
                        const hv_out = rbf(v);
                        h[h_base + d] = f2bf(hv_out);
                        hv_buf[d] = hv_out;
                        ss = @mulAdd(f32, hv_out, hv_out, ss);
                    }
                }
                if (D > 2048) {
                    const base = 2048 + lid * 2;
                    inline for (0..2) |k| {
                        const d = base + k;
                        const b = rbf(br[b_base + d]);
                        const hv_in = bf2f(h[h_base + d]);
                        const v = @mulAdd(f32, b, inj_v, hv_in);
                        const hv_out = rbf(v);
                        h[h_base + d] = f2bf(hv_out);
                        hv_buf[d] = hv_out;
                        ss = @mulAdd(f32, hv_out, hv_out, ss);
                    }
                }
                ss_threads[lid] = ss;
            }
            const tot = wgSum256(ss_threads);
            const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(D)) + eps);
            for (0..D) |d| {
                norm[h_base + d] = f2bf((hv_buf[d] * rinv) * scale[s_base + d]);
            }
        }
    }
}

/// Host mirror of tp2_allreduce_hc_norm_spin in zig/kernels/xpu/tp.cl.
fn fusedAllReduceHcNorm(
    gpa: std.mem.Allocator,
    send0: []const f32,
    send1: []const f32,
    rank: usize,
    h: []u16,
    inj: []const u16,
    scale: []const f32,
    norm: []u16,
    eps: f32,
    rows: usize,
    D: usize,
) !void {
    const mine_all = if (rank == 0) send0 else send1;
    const peer_all = if (rank == 0) send1 else send0;
    const b_row = try gpa.alloc(f32, D);
    defer gpa.free(b_row);
    const hv_buf = try gpa.alloc(f32, D);
    defer gpa.free(hv_buf);
    for (0..rows) |r| {
        const b_base = r * D;
        for (0..D) |d| {
            const sum = tp_mod.spinSum(rank, mine_all[b_base + d], peer_all[b_base + d]);
            b_row[d] = rbf(sum);
        }
        for (0..4) |s| {
            const h_base = (r * 4 + s) * D;
            const s_base = s * D;
            const inj_v = bf2f(inj[r * 4 + s]);
            var ss_threads: [256]f32 = undefined;
            for (0..256) |lid| {
                var ss: f32 = 0.0;
                inline for (0..2) |chunk| {
                    const base = chunk * 1024 + lid * 4;
                    inline for (0..4) |k| {
                        const d = base + k;
                        const hv_in = bf2f(h[h_base + d]);
                        const v = @mulAdd(f32, b_row[d], inj_v, hv_in);
                        const hv_out = rbf(v);
                        h[h_base + d] = f2bf(hv_out);
                        hv_buf[d] = hv_out;
                        ss = @mulAdd(f32, hv_out, hv_out, ss);
                    }
                }
                if (D > 2048) {
                    const base = 2048 + lid * 2;
                    inline for (0..2) |k| {
                        const d = base + k;
                        const hv_in = bf2f(h[h_base + d]);
                        const v = @mulAdd(f32, b_row[d], inj_v, hv_in);
                        const hv_out = rbf(v);
                        h[h_base + d] = f2bf(hv_out);
                        hv_buf[d] = hv_out;
                        ss = @mulAdd(f32, hv_out, hv_out, ss);
                    }
                }
                ss_threads[lid] = ss;
            }
            const tot = wgSum256(ss_threads);
            const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(D)) + eps);
            for (0..D) |d| {
                norm[h_base + d] = f2bf((hv_buf[d] * rinv) * scale[s_base + d]);
            }
        }
    }
}

test "wp-k11a: bit-exact parity for D=2048 and D=2560, rows=1,8,16, ranks=0,1" {
    const gpa = std.testing.allocator;
    const eps: f32 = 1e-6;
    var prng = std.Random.DefaultPrng.init(0x5750_4B31_3141);
    const rng = prng.random();

    for ([_]usize{ 2048, 2560 }) |D| {
        for ([_]usize{ 1, 8, 16 }) |rows| {
            const send0 = try gpa.alloc(f32, rows * D);
            defer gpa.free(send0);
            const send1 = try gpa.alloc(f32, rows * D);
            defer gpa.free(send1);
            const h_init = try gpa.alloc(u16, rows * 4 * D);
            defer gpa.free(h_init);
            const inj = try gpa.alloc(u16, rows * 4);
            defer gpa.free(inj);
            const scale = try gpa.alloc(f32, 4 * D);
            defer gpa.free(scale);

            for (send0) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
            for (send1) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
            // Inject edge cases: zero, negative, denormal, BF16 round-to-even tie, NaN
            send0[0] = -0.0;
            send1[0] = 0.0;
            send0[1] = 1e-40;
            send1[1] = -1e-40;
            send0[2] = @bitCast(@as(u32, 0x3F80_8000)); // exact tie for bf16
            send1[2] = 0.0;
            send0[3] = std.math.nan(f32);
            send1[3] = 1.0;

            for (h_init) |*v| v.* = f2bf((rng.float(f32) - 0.5) * 2.0);
            for (inj) |*v| v.* = f2bf(rng.float(f32) * 2.0);
            for (scale) |*v| v.* = 0.5 + rng.float(f32);

            for ([_]usize{ 0, 1 }) |rank| {
                const h_ref = try gpa.dupe(u16, h_init);
                defer gpa.free(h_ref);
                const h_fus = try gpa.dupe(u16, h_init);
                defer gpa.free(h_fus);
                const norm_ref = try gpa.alloc(u16, rows * 4 * D);
                defer gpa.free(norm_ref);
                const norm_fus = try gpa.alloc(u16, rows * 4 * D);
                defer gpa.free(norm_fus);

                try refAllReduceThenHcNorm(gpa, send0, send1, rank, h_ref, inj, scale, norm_ref, eps, rows, D);
                try fusedAllReduceHcNorm(gpa, send0, send1, rank, h_fus, inj, scale, norm_fus, eps, rows, D);

                try std.testing.expectEqualSlices(u16, h_ref, h_fus);
                try std.testing.expectEqualSlices(u16, norm_ref, norm_fus);
            }
        }
    }
}

test "wp-k11a: per-CTA flag/epoch interleaving with barrierSpin has zero collision" {
    var flags: [2][tp_mod.SPIN_FLAG_WORDS]u32 = .{ @splat(0), @splat(0) };

    const seq = [_]usize{ 8, 1, 8, 1, 16, 0, 1, 4, 0, 16 };
    var hc_calls: [tp_mod.SPIN_HC_NORM_MAX_CTAS]u32 = @splat(0);
    var barrier_calls: u32 = 0;
    for (seq) |rows| {
        if (rows == 0) {
            // barrierSpin runs tp2_allreduce_f32_spin with n4 = 0 on its CTA 0 slot
            for (0..2) |rk| {
                const peer = 1 - rk;
                const ep = flags[rk][tp_mod.SPIN_EPOCH_AT] +% 1;
                flags[peer][tp_mod.SPIN_FLAG_AT] = ep;
                flags[rk][tp_mod.SPIN_EPOCH_AT] = ep;
            }
            barrier_calls += 1;
            try std.testing.expect(tp_mod.spinArrived(flags[0][tp_mod.SPIN_FLAG_AT], flags[0][tp_mod.SPIN_EPOCH_AT]));
            try std.testing.expect(tp_mod.spinArrived(flags[1][tp_mod.SPIN_FLAG_AT], flags[1][tp_mod.SPIN_EPOCH_AT]));
        } else {
            // tp2_allreduce_hc_norm_spin: one flag/epoch slot per CTA, ctas = 1 up to 8 rows and 2 above
            const ctas = tp_mod.spinHcNormCtas(rows);
            try std.testing.expectEqual(if (rows <= 8) @as(usize, 1) else 2, ctas);
            try std.testing.expect(ctas <= tp_mod.SPIN_HC_NORM_MAX_CTAS);
            try std.testing.expect(tp_mod.spinHcNormRowsPerCta(rows, ctas) * ctas >= rows);
            for (0..ctas) |cta| {
                const flag_idx = tp_mod.SPIN_ROW_FLAG_BASE + cta * 16;
                const epoch_idx = tp_mod.SPIN_ROW_EPOCH_BASE + cta * 16;
                try std.testing.expect(flag_idx < tp_mod.SPIN_ROW_EPOCH_BASE);
                try std.testing.expect(epoch_idx < tp_mod.SPIN_FLAG_WORDS);
                // the f32-spin CTA slots never overlap the fused HC+norm slots
                try std.testing.expect(flag_idx >= tp_mod.SPIN_MAX_CTAS * tp_mod.SPIN_CTA_STRIDE);
                for (0..2) |rk| {
                    const peer = 1 - rk;
                    const ep = flags[rk][epoch_idx] +% 1;
                    flags[peer][flag_idx] = ep;
                    flags[rk][epoch_idx] = ep;
                }
                try std.testing.expect(tp_mod.spinArrived(flags[0][flag_idx], flags[0][epoch_idx]));
                try std.testing.expect(tp_mod.spinArrived(flags[1][flag_idx], flags[1][epoch_idx]));
                hc_calls[cta] += 1;
            }
        }
    }

    // CTA 0 ran 8 fused calls, CTA 1 ran 2, barrierSpin ran 2, and no slot ever collided
    try std.testing.expectEqual(@as(u32, 8), hc_calls[0]);
    try std.testing.expectEqual(@as(u32, 2), hc_calls[1]);
    try std.testing.expectEqual(@as(u32, 2), barrier_calls);
    try std.testing.expectEqual(@as(u32, 2), flags[0][tp_mod.SPIN_EPOCH_AT]);
    try std.testing.expectEqual(@as(u32, 8), flags[0][tp_mod.SPIN_ROW_EPOCH_BASE + 0 * 16]);
    try std.testing.expectEqual(@as(u32, 2), flags[0][tp_mod.SPIN_ROW_EPOCH_BASE + 1 * 16]);
    // the f32-spin CTA 1 slot stays untouched by the fused kernel
    try std.testing.expectEqual(@as(u32, 0), flags[0][tp_mod.SPIN_EPOCH_AT + tp_mod.SPIN_CTA_STRIDE]);
}

test "wp-k11a: eligibility and symbol wiring" {
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 1, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 16, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 16, 2560));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(false, 2, 1, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 1, 1, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 4, 1, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 0, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 48, 2560)); // XPU_MULTISLOT=1: 6 streams of 8 rows
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 49, 2048));
    // the per-CTA flag and epoch words of SPIN_HC_NORM_MAX_CTAS CTAs do not overlap
    try std.testing.expect(tp_mod.SPIN_ROW_FLAG_BASE + (tp_mod.SPIN_HC_NORM_MAX_CTAS - 1) * 16 < tp_mod.SPIN_ROW_EPOCH_BASE);
    try std.testing.expect(tp_mod.SPIN_ROW_EPOCH_BASE + (tp_mod.SPIN_HC_NORM_MAX_CTAS - 1) * 16 < tp_mod.SPIN_FLAG_WORDS);
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 1, 1024));

    _ = &eng.Engine.tpHcFuseName;
    _ = &tp_mod.TpComm.spinHcNormEligible;
    _ = &tp_mod.TpComm.allReduceHcNormSpin;
    _ = &fwd.Runner.loadTpHcFuse;
    _ = &ops.hcReadoutPostNorm;
}
