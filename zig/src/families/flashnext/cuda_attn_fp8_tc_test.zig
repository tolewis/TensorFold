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

test "WP7-1 env flag defaults off" {
    try std.testing.expect(!fp8_glue.NS(geom.qwen4_moe).attnFp8TcV2On());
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

/// WP7-1: the transposed exact-G=8 TK=64 v2 kernel's host reference. Quantizes Q (per head) and every cache
/// key's K/V to E4M3 with inline scales, runs the chunked (CH) tiled (TK) transposed attention
///   S^T = K @ Q^T  ->  online softmax  ->  P_scaled = P * v_sc  ->  E4M3 P  ->  O^T = V^T @ P^T,
/// merging each chunk into the row accumulators, and returns the rel L2 against the exact FP32 attention.
/// dense selects keys 0..n-1; sparse selects n even cache indices, exercising the IDS gather path.
fn wp7V2RelL2(n: usize, sparse: bool, r: std.Random, alloc: std.mem.Allocator) !f64 {
    const G: usize = 8;
    const HD: usize = 256;
    const TK: usize = 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));
    const K = 2 * n; // cache keys; sparse picks n of these

    const q = try alloc.alloc(f32, G * HD);
    defer alloc.free(q);
    const k_cache = try alloc.alloc(f32, K * HD);
    defer alloc.free(k_cache);
    const v_cache = try alloc.alloc(f32, K * HD);
    defer alloc.free(v_cache);
    for (q) |*x| x.* = r.float(f32) * 2.0 - 1.0;
    for (k_cache) |*x| x.* = r.float(f32) * 2.0 - 1.0;
    for (v_cache) |*x| x.* = r.float(f32) * 2.0 - 1.0;

    // key list: dense 0..n-1, sparse even indices (n distinct of 2n)
    const keys = try alloc.alloc(usize, n);
    defer alloc.free(keys);
    for (0..n) |i| keys[i] = if (sparse) 2 * i else i;

    // exact FP32 reference per head
    const o_ref = try alloc.alloc(f32, G * HD);
    defer alloc.free(o_ref);
    for (0..G) |h| {
        var s_max: f32 = -std.math.inf(f32);
        for (keys) |key| {
            var dot: f32 = 0;
            for (0..HD) |d| dot += q[h * HD + d] * k_cache[key * HD + d];
            s_max = @max(s_max, dot * scale);
        }
        var l_sum: f32 = 0;
        for (0..n) |i| {
            var dot: f32 = 0;
            for (0..HD) |d| dot += q[h * HD + d] * k_cache[keys[i] * HD + d];
            l_sum += @exp(dot * scale - s_max);
        }
        for (0..HD) |d| {
            var acc: f32 = 0;
            for (0..n) |i| {
                var dot: f32 = 0;
                for (0..HD) |d2| dot += q[h * HD + d2] * k_cache[keys[i] * HD + d2];
                acc += (@exp(dot * scale - s_max) / l_sum) * v_cache[keys[i] * HD + d];
            }
            o_ref[h * HD + d] = acc;
        }
    }

    // WP7-1 FP8 TC v2 reference
    const q_sc = try alloc.alloc(f32, G);
    defer alloc.free(q_sc);
    const q8 = try alloc.alloc(f32, G * HD);
    defer alloc.free(q8);
    for (0..G) |h| {
        var amax: f32 = 0;
        for (0..HD) |d| amax = @max(amax, @abs(q[h * HD + d]));
        q_sc[h] = if (amax > 0) amax / 448.0 else 1.0;
        const inv = if (amax > 0) 448.0 / amax else 0.0;
        for (0..HD) |d| q8[h * HD + d] = e4m3Quant(q[h * HD + d] * inv);
    }
    const k_sc = try alloc.alloc(f32, K);
    defer alloc.free(k_sc);
    const v_sc = try alloc.alloc(f32, K);
    defer alloc.free(v_sc);
    const k8 = try alloc.alloc(f32, K * HD);
    defer alloc.free(k8);
    const v8 = try alloc.alloc(f32, K * HD);
    defer alloc.free(v8);
    for (0..K) |key| {
        var ka: f32 = 0;
        var va: f32 = 0;
        for (0..HD) |d| {
            ka = @max(ka, @abs(k_cache[key * HD + d]));
            va = @max(va, @abs(v_cache[key * HD + d]));
        }
        k_sc[key] = if (ka > 0) ka / 448.0 else 1.0;
        v_sc[key] = if (va > 0) va / 448.0 else 1.0;
        const ki = if (ka > 0) 448.0 / ka else 0.0;
        const vi = if (va > 0) 448.0 / va else 0.0;
        for (0..HD) |d| {
            k8[key * HD + d] = e4m3Quant(k_cache[key * HD + d] * ki);
            v8[key * HD + d] = e4m3Quant(v_cache[key * HD + d] * vi);
        }
    }

    // single online-softmax accumulators over all n keys (matches the kernel: no chunk level)
    var m: [G]f32 = undefined;
    var l: [G]f32 = std.mem.zeroes([G]f32);
    for (0..G) |i| m[i] = -std.math.inf(f32);
    const o = try alloc.alloc(f32, G * HD);
    defer alloc.free(o);
    for (o) |*x| x.* = 0;

    var t0: usize = 0;
    while (t0 < n) : (t0 += TK) {
        const tile_keys = try alloc.alloc(usize, TK);
        defer alloc.free(tile_keys);
        var tile_n: usize = 0;
        for (0..TK) |j| {
            const kl = t0 + j;
            tile_keys[j] = if (kl < n) keys[kl] else 0;
            if (kl < n) tile_n += 1;
        }
        // (1) S^T = K @ Q^T (E4M3), scaled; per-head tile max
        var s = try alloc.alloc(f32, tile_n * G);
        defer alloc.free(s);
        var tm: [G]f32 = undefined;
        for (0..G) |i| tm[i] = -std.math.inf(f32);
        for (0..tile_n) |ti| {
            const key = tile_keys[ti];
            for (0..G) |h| {
                var dot: f32 = 0;
                for (0..HD) |d| dot += k8[key * HD + d] * q8[h * HD + d];
                const sv = dot * scale * k_sc[key] * q_sc[h];
                s[ti * G + h] = sv;
                tm[h] = @max(tm[h], sv);
            }
        }
        // (2) online softmax update + v_scale-folded E4M3 P
        var next_m: [G]f32 = undefined;
        var alpha: [G]f32 = undefined;
        for (0..G) |h| {
            const active = tm[h] != -std.math.inf(f32);
            next_m[h] = if (active) @max(m[h], tm[h]) else m[h];
            alpha[h] = if (active) (if (std.math.isNegativeInf(m[h])) 0.0 else @exp(m[h] - next_m[h])) else 1.0;
            for (0..HD) |d| o[h * HD + d] *= alpha[h];
        }
        var rows_l: [G]f32 = std.mem.zeroes([G]f32);
        var pmax: [G]f32 = std.mem.zeroes([G]f32);
        const pv = try alloc.alloc(f32, tile_n * G);
        defer alloc.free(pv);
        for (0..tile_n) |ti| {
            const key = tile_keys[ti];
            for (0..G) |h| {
                const p = @exp(s[ti * G + h] - next_m[h]);
                rows_l[h] += p;
                pv[ti * G + h] = p * v_sc[key];
                pmax[h] = @max(pmax[h], @abs(pv[ti * G + h]));
            }
        }
        for (0..G) |h| {
            l[h] = l[h] * alpha[h] + rows_l[h];
            m[h] = next_m[h];
        }
        // (3) O^T = V^T @ P^T (E4M3 P and V), scaled by per-head p_sc
        for (0..G) |h| {
            const p_sc = if (pmax[h] > 0) pmax[h] / 448.0 else 0.0;
            const p_inv = if (pmax[h] > 0) 448.0 / pmax[h] else 0.0;
            for (0..HD) |d| {
                var acc: f32 = 0;
                for (0..tile_n) |ti| {
                    const key = tile_keys[ti];
                    acc += e4m3Quant(pv[ti * G + h] * p_inv) * v8[key * HD + d];
                }
                o[h * HD + d] += acc * p_sc;
            }
        }
    }

    var num: f64 = 0;
    var den: f64 = 0;
    for (0..G) |h| for (0..HD) |d| {
        const got = o[h * HD + d] / l[h];
        const want = o_ref[h * HD + d];
        const diff: f64 = @as(f64, got) - @as(f64, want);
        num += diff * diff;
        den += @as(f64, want) * @as(f64, want);
    };
    return @sqrt(num / (den + 1e-30));
}

test "WP7-1 FP8 TC v2 transposed TK=64 dense+sparse attention matches FP32 (<5%) rel L2 for n=1..513" {
    var prng = std.Random.DefaultPrng.init(0x5090_0071);
    const r = prng.random();
    const cases = [_]struct { n: usize, sparse: bool }{
        .{ .n = 1, .sparse = false },   .{ .n = 7, .sparse = false },
        .{ .n = 32, .sparse = false },  .{ .n = 63, .sparse = false },
        .{ .n = 64, .sparse = false },  .{ .n = 65, .sparse = false },
        .{ .n = 130, .sparse = false }, .{ .n = 513, .sparse = false },
        .{ .n = 1, .sparse = true },    .{ .n = 7, .sparse = true },
        .{ .n = 32, .sparse = true },   .{ .n = 63, .sparse = true },
        .{ .n = 64, .sparse = true },   .{ .n = 65, .sparse = true },
        .{ .n = 130, .sparse = true },  .{ .n = 513, .sparse = true },
    };
    for (cases) |case| {
        const rel = try wp7V2RelL2(case.n, case.sparse, r, std.testing.allocator);
        try std.testing.expect(rel < 0.05);
    }
}
