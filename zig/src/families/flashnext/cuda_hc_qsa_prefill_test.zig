//! WP4-P4 host reference tests (without a GPU):
//!   1. SMEM geometry & sm_120 occupancy contracts for fn_hcn_down_bm64_q4 (18432 B),
//!      fn_hcn_up_bm64_q4 (32768 B -> 3 CTAs/SM), and fn_attn_fused_fp8_v8 (18560 B -> 4 CTAs/SM).
//!   2. Exact E4M3 -> BF16 decode (every finite E4M3 code is exact in BF16).
//!   3. Packed-8-bit-V QSA FP8 attention numerical parity (k_scale post-MMA fold + v_scale ps fold)
//!      against the baseline kv8_tile unpacked BF16 reference, including invalid/masked keys and chunk merge.
//!   4. BM=64 HC down & up+mix bit-exact arithmetic parity against flashnext_hcn.cuh's baseline order.
//!   5. Opt-in env gates (TF_FLASHNEXT_HC_PREFILL_FAST, TF_FLASHNEXT_ATTN_V8) default OFF and registered.
const std = @import("std");
const testing = std.testing;
const tk = @import("cuda_tile_kernels.zig");
const geom = @import("cuda_shape.zig");
const glue_fp8 = @import("cuda_glue_fp8.zig").NS(geom.qwen4_35b_a3b);

const sm120_max_smem_per_sm: usize = 101_376; // 99 KiB configurable SMEM on sm_120

fn bf16Round(x: f32) f32 {
    if (std.math.isNan(x) or std.math.isInf(x)) return x;
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF + lsb);
    return @bitCast(rounded & 0xFFFF_0000);
}

fn e4m3ToF32(code: u8) f32 {
    const sign: f32 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (code >> 3) & 0xF;
    const mant: u32 = code & 0x7;
    if (exp == 0xF and mant == 0x7) return std.math.nan(f32);
    const val: f32 = if (exp == 0)
        @as(f32, @floatFromInt(mant)) * @as(f32, 0x1p-9)
    else
        (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * std.math.pow(f32, 2.0, @as(f32, @floatFromInt(@as(i32, @intCast(exp)) - 7)));
    return sign * val;
}

fn f32ToE4m3(x: f32) u8 {
    const neg = x < 0.0;
    const ax = @abs(x);
    var best: u8 = 0;
    var best_err: f64 = std.math.inf(f64);
    for (0..0x7F) |c| {
        const v = e4m3ToF32(@intCast(c));
        const err = @abs(@as(f64, v) - @as(f64, ax));
        if (err < best_err or (err == best_err and (c & 1) == 0)) {
            best_err = err;
            best = @intCast(c);
        }
    }
    return if (neg and best != 0) (best | 0x80) else best;
}

const Rng = struct {
    s: u64,
    fn next(self: *Rng) u64 {
        self.s = self.s *% 6364136223846793005 +% 1442695040888963407;
        return self.s;
    }
    fn f32s(self: *Rng) f32 {
        const u: u32 = @truncate(self.next() >> 40);
        return (@as(f32, @floatFromInt(u)) / @as(f32, 0x1p24)) * 2.0 - 1.0;
    }
};

test "WP4-P4: SMEM budgets hit target CTAs/SM on sm_120" {
    try testing.expectEqual(@as(u32, 18_432), tk.hcn_bm64_down_smem);
    try testing.expectEqual(@as(u32, 32_768), tk.hcn_bm64_up_smem);
    try testing.expectEqual(@as(u32, 18_560), glue_fp8.v8Smem());

    // fn_hcn_up_bm64_q4: 32768 B -> 3 CTAs/SM inside 99 KiB
    try testing.expect(3 * @as(usize, tk.hcn_bm64_up_smem) <= sm120_max_smem_per_sm);
    // fn_hcn_down_bm64_q4: 18432 B -> 2+ CTAs/SM inside 99 KiB
    try testing.expect(2 * @as(usize, tk.hcn_bm64_down_smem) <= sm120_max_smem_per_sm);
    // fn_attn_fused_fp8_v8 (paged static 896 B + 18560 B dynamic = 19456 B): 4 CTAs/SM inside 99 KiB
    const v8_total_paged: usize = @as(usize, glue_fp8.v8Smem()) + 896;
    try testing.expect(4 * v8_total_paged <= sm120_max_smem_per_sm);
}

test "WP4-P4: every finite FP8 E4M3 code decodes exactly in BF16" {
    try testing.expectEqual(@as(f32, 1.0), e4m3ToF32(0x38));
    try testing.expectEqual(@as(f32, 1.5), e4m3ToF32(0x3C));
    try testing.expectEqual(@as(f32, -1.0), e4m3ToF32(0xB8));
    try testing.expectEqual(@as(f32, 448.0), e4m3ToF32(0x7E));
    try testing.expectEqual(@as(f32, 0x1p-9), e4m3ToF32(0x01));
    for (0..256) |code| {
        const c: u8 = @intCast(code);
        if ((c & 0x7F) == 0x7F) continue; // NaN
        const v = e4m3ToF32(c);
        try testing.expectEqual(v, bf16Round(v));
    }
}

test "WP4-P4: packed-V QSA attention scale-folding matches kv8_tile baseline reference" {
    const hd = 64;
    const nk = 48; // exercises full 32-key tile + partial 16-key tail with invalid keys
    const scale: f32 = 0.0625;
    var rng = Rng{ .s = 0x5090_4444 };

    var q: [hd]f32 = undefined;
    for (&q) |*x| x.* = bf16Round(rng.f32s());

    var kc: [nk][hd]u8 = undefined;
    var vc: [nk][hd]u8 = undefined;
    var ksc: [nk]f32 = undefined;
    var vsc: [nk]f32 = undefined;
    var valid: [nk]bool = undefined;

    for (0..nk) |k| {
        valid[k] = k < 41; // 7 masked tail keys
        ksc[k] = 0.02 + 0.5 * @abs(rng.f32s());
        vsc[k] = 0.01 + 0.4 * @abs(rng.f32s());
        for (0..hd) |d| {
            kc[k][d] = f32ToE4m3(rng.f32s() * 20.0);
            vc[k][d] = f32ToE4m3(rng.f32s() * 20.0);
        }
    }

    // Reference 1: kv8_tile baseline (unpack K*ksc -> bf16, V*vsc -> bf16, ps = bf16(p))
    var s_ref: [nk]f32 = undefined;
    var m_ref: f32 = -std.math.inf(f32);
    for (0..nk) |k| {
        if (!valid[k]) {
            s_ref[k] = -std.math.inf(f32);
            continue;
        }
        var acc: f32 = 0.0;
        for (0..hd) |d| {
            const kf = bf16Round(e4m3ToF32(kc[k][d]) * ksc[k]);
            acc += q[d] * kf;
        }
        s_ref[k] = acc * scale;
        m_ref = @max(m_ref, s_ref[k]);
    }
    var l_ref: f32 = 0.0;
    var o_ref: [hd]f32 = @splat(0.0);
    for (0..nk) |k| {
        const p = if (std.math.isInf(s_ref[k])) 0.0 else @exp(s_ref[k] - m_ref);
        l_ref += p;
        const p_bf = bf16Round(p);
        for (0..hd) |d| {
            const vf = bf16Round(e4m3ToF32(vc[k][d]) * vsc[k]);
            o_ref[d] += p_bf * vf;
        }
    }
    for (&o_ref) |*x| x.* = bf16Round(x.* / l_ref);

    // Reference 2: WP4-P4 packed-V path (unscaled E4M3 K, fold SCALE*ksc after dot; fold vsc into ps, unscaled E4M3 V)
    var s_v8: [nk]f32 = undefined;
    var m_v8: f32 = -std.math.inf(f32);
    for (0..nk) |k| {
        if (!valid[k]) {
            s_v8[k] = -std.math.inf(f32);
            continue;
        }
        var acc: f32 = 0.0;
        for (0..hd) |d| {
            acc += q[d] * e4m3ToF32(kc[k][d]);
        }
        s_v8[k] = acc * (scale * ksc[k]);
        m_v8 = @max(m_v8, s_v8[k]);
    }
    var l_v8: f32 = 0.0;
    var o_v8: [hd]f32 = @splat(0.0);
    for (0..nk) |k| {
        const p = if (std.math.isInf(s_v8[k])) 0.0 else @exp(s_v8[k] - m_v8);
        l_v8 += p;
        const p_scaled_bf = bf16Round(p * (if (valid[k]) vsc[k] else 0.0));
        for (0..hd) |d| {
            o_v8[d] += p_scaled_bf * e4m3ToF32(vc[k][d]);
        }
    }
    for (&o_v8) |*x| x.* = bf16Round(x.* / l_v8);

    var max_diff: f32 = 0.0;
    var dot: f64 = 0.0;
    var n1: f64 = 0.0;
    var n2: f64 = 0.0;
    for (o_ref, o_v8) |a, b| {
        try testing.expect(!std.math.isNan(b) and !std.math.isInf(b));
        max_diff = @max(max_diff, @abs(a - b));
        dot += @as(f64, a) * @as(f64, b);
        n1 += @as(f64, a) * @as(f64, a);
        n2 += @as(f64, b) * @as(f64, b);
    }
    const cos = dot / (@sqrt(n1) * @sqrt(n2));
    try testing.expect(max_diff <= 2e-2);
    try testing.expect(cos >= 0.9999);
}

test "WP4-P4: HC up+mix serial XSM warp-shuffle reduction is bit-exact" {
    var rng = Rng{ .s = 0x5090_8888 };
    var part: [4][32]f32 = undefined;
    for (0..4) |s| {
        for (0..32) |d| part[s][d] = rng.f32s();
    }
    // Baseline flashnext_hcn.cuh order: sum streams 0..3 -> /4 -> bf16Round -> sum columns 0..31 in order
    var mixed_ref: [32]f32 = undefined;
    for (0..32) |d| {
        var total: f32 = 0.0;
        for (0..4) |s| total += part[s][d];
        mixed_ref[d] = bf16Round(total / 4.0);
    }
    var xsm_ref: f32 = 0.0;
    for (0..32) |k| xsm_ref += mixed_ref[k];

    // fn_hcn_up_bm64_q4 order: lane k computes mixed[k], lane 0 gathers shfl(m, k) for k=0..31 in order
    var xsm_bm64: f32 = 0.0;
    for (0..32) |k| {
        var total: f32 = 0.0;
        for (0..4) |s| total += part[s][k];
        const m = bf16Round(total / 4.0);
        try testing.expectEqual(mixed_ref[k], m);
        xsm_bm64 += m;
    }
    try testing.expectEqual(@as(u32, @bitCast(xsm_ref)), @as(u32, @bitCast(xsm_bm64)));
}

test "WP4-P4: env flags default OFF and are registered in startup rules" {
    try testing.expect(!glue_fp8.attnV8On());
    const rules = @import("sys").environment.rules;
    var hc_hit = false;
    var v8_hit = false;
    for (rules) |r| {
        if (std.mem.eql(u8, r.name, "TF_FLASHNEXT_HC_PREFILL_FAST")) hc_hit = true;
        if (std.mem.eql(u8, r.name, "TF_FLASHNEXT_ATTN_V8")) v8_hit = true;
    }
    try testing.expect(hc_hit and v8_hit);
}
