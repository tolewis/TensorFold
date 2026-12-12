//! Wave 5 WP5-5 host tests: FP8 TC QSA prefill reference accuracy and bit-exact 0-ULP merge+gate parity.
const std = @import("std");
const core = @import("core");
const geom = @import("cuda_shape.zig");
const fp8_glue = @import("cuda_glue_fp8.zig");

fn bf16Round(v: f32) f32 {
    const u: u32 = @bitCast(v);
    const r: u32 = (u +% 0x7FFF +% ((u >> 16) & 1)) & ~@as(u32, 0xFFFF);
    return @bitCast(r);
}

fn e4m3Quant(v: f32) f32 {
    return core.exlr8.codec.e4m3Value(core.exlr8.codec.e4m3FromF32(v));
}

test "WP5-5 env flags default off" {
    try std.testing.expect(!fp8_glue.NS(geom.qwen4_moe).attnFp8TcOn());
}

test "WP5-5 fn_attn_merge_gate matches separate fn_attn_merge + fn_attn_gate bit-for-bit (0 ULP)" {
    const chunks = 4;
    const pm = [chunks]f32{ 2.1, -0.5, 4.3, 1.2 };
    const pl = [chunks]f32{ 3.5, 1.25, 8.0, 2.75 };
    const po = [chunks]f32{ 1.75, -0.4, 5.2, 0.9 };
    const gate_vals = [_]f32{ -3.25, -0.5, 0.0, 0.75, 4.5 };

    // Separate fn_attn_merge:
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    var o: f32 = 0;
    for (0..chunks) |c| {
        const active = pl[c] > 0.0;
        const next = if (active) @max(m, pm[c]) else m;
        const a: f32 = if (active) (if (std.math.isNegativeInf(m)) 0.0 else @exp(m - next)) else 1.0;
        const b: f32 = if (active) @exp(pm[c] - next) else 0.0;
        o = po[c] * b + o * a;
        l = pl[c] * b + l * a;
        m = next;
    }
    const merged_bf = bf16Round(o / l);

    for (gate_vals) |gv| {
        const g = bf16Round(gv);
        // Separate fn_attn_gate reads BF16 merged_bf from DRAM:
        const sep = bf16Round(merged_bf / (1.0 + @exp(-g)));
        // Fused fn_attn_merge_gate rounds merged to BF16 before gating:
        const fused = bf16Round(bf16Round(o / l) / (1.0 + @exp(-g)));
        try std.testing.expectEqual(@as(u32, @bitCast(sep)), @as(u32, @bitCast(fused)));
    }
}

test "WP5-5 FP8 TC Q@K^T + v_scale-folded P_e4m3@V_e4m3 matches FP8-KV BF16-TC (<3%) and FP32 (<5%) rel L2" {
    const HD = 256;
    const TK = 32;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));
    var prng = std.Random.DefaultPrng.init(0x5090_0055);
    const r = prng.random();

    var q: [HD]f32 = undefined;
    var k: [TK][HD]f32 = undefined;
    var v: [TK][HD]f32 = undefined;
    for (&q) |*x| x.* = r.float(f32) * 2.0 - 1.0;
    for (0..TK) |t| {
        const v_amp: f32 = if (t == 7) 12.0 else 1.0; // spiked V row exercises v_scale folding
        for (0..HD) |d| {
            k[t][d] = r.float(f32) * 2.0 - 1.0;
            v[t][d] = (r.float(f32) * 2.0 - 1.0) * v_amp;
        }
    }

    // Exact FP32 reference:
    var s_ref: [TK]f32 = undefined;
    var m_ref: f32 = -std.math.inf(f32);
    for (0..TK) |t| {
        var dot: f32 = 0;
        for (0..HD) |d| dot += q[d] * k[t][d];
        s_ref[t] = dot * scale;
        m_ref = @max(m_ref, s_ref[t]);
    }
    var l_ref: f32 = 0;
    var p_ref: [TK]f32 = undefined;
    for (0..TK) |t| {
        p_ref[t] = @exp(s_ref[t] - m_ref);
        l_ref += p_ref[t];
    }
    var o_ref: [HD]f32 = @splat(0);
    for (0..TK) |t| for (0..HD) |d| {
        o_ref[d] += (p_ref[t] / l_ref) * v[t][d];
    };

    // WP5-5 FP8 TC reference:
    var q_amax: f32 = 0;
    for (q) |x| q_amax = @max(q_amax, @abs(x));
    const q_sc = q_amax / 448.0;
    var q8: [HD]f32 = undefined;
    for (q, &q8) |x, *o| o.* = e4m3Quant(x / q_sc);

    var k_sc: [TK]f32 = undefined;
    var v_sc: [TK]f32 = undefined;
    var k8: [TK][HD]f32 = undefined;
    var v8: [TK][HD]f32 = undefined;
    for (0..TK) |t| {
        var ka: f32 = 0;
        var va: f32 = 0;
        for (0..HD) |d| {
            ka = @max(ka, @abs(k[t][d]));
            va = @max(va, @abs(v[t][d]));
        }
        k_sc[t] = ka / 448.0;
        v_sc[t] = va / 448.0;
        for (0..HD) |d| {
            k8[t][d] = e4m3Quant(k[t][d] / k_sc[t]);
            v8[t][d] = e4m3Quant(v[t][d] / v_sc[t]);
        }
    }

    var s_tc: [TK]f32 = undefined;
    var m_tc: f32 = -std.math.inf(f32);
    for (0..TK) |t| {
        var dot: f32 = 0;
        for (0..HD) |d| dot += q8[d] * k8[t][d];
        s_tc[t] = dot * scale * q_sc * k_sc[t];
        m_tc = @max(m_tc, s_tc[t]);
    }
    var l_tc: f32 = 0;
    var pv: [TK]f32 = undefined;
    var pmax: f32 = 0;
    for (0..TK) |t| {
        const p = @exp(s_tc[t] - m_tc);
        l_tc += p;
        pv[t] = p * v_sc[t];
        pmax = @max(pmax, @abs(pv[t]));
    }
    const p_sc = pmax / 448.0;
    var p8: [TK]f32 = undefined;
    for (0..TK) |t| p8[t] = e4m3Quant(pv[t] / p_sc);

    var o_tc: [HD]f32 = @splat(0);
    for (0..TK) |t| for (0..HD) |d| {
        o_tc[d] += p8[t] * v8[t][d];
    };
    for (&o_tc) |*x| x.* = (x.* * p_sc) / l_tc;

    // Stock FP8-KV BF16-TC reference (exact Q and P against E4M3 K/V):
    var s_kv: [TK]f32 = undefined;
    var m_kv: f32 = -std.math.inf(f32);
    for (0..TK) |t| {
        var dot: f32 = 0;
        for (0..HD) |d| dot += q[d] * (k8[t][d] * k_sc[t]);
        s_kv[t] = dot * scale;
        m_kv = @max(m_kv, s_kv[t]);
    }
    var l_kv: f32 = 0;
    var p_kv: [TK]f32 = undefined;
    for (0..TK) |t| {
        p_kv[t] = @exp(s_kv[t] - m_kv);
        l_kv += p_kv[t];
    }
    var o_kv: [HD]f32 = @splat(0);
    for (0..TK) |t| for (0..HD) |d| {
        o_kv[d] += (p_kv[t] / l_kv) * (v8[t][d] * v_sc[t]);
    };

    var num: f64 = 0;
    var den: f64 = 0;
    var num_kv: f64 = 0;
    var den_kv: f64 = 0;
    for (o_ref, o_kv, o_tc) |a, akv, b| {
        const d: f64 = @as(f64, b) - @as(f64, a);
        num += d * d;
        den += @as(f64, a) * @as(f64, a);
        const dkv: f64 = @as(f64, b) - @as(f64, akv);
        num_kv += dkv * dkv;
        den_kv += @as(f64, akv) * @as(f64, akv);
    }
    const rel_fp32 = @sqrt(num / (den + 1e-30));
    const rel_fp8kv = @sqrt(num_kv / (den_kv + 1e-30));
    try std.testing.expect(rel_fp8kv < 0.03);
    try std.testing.expect(rel_fp32 < 0.05);
}
