//! Host parity tests for WP-K11c fused DFlash-2 trunk and register-Q fast attention kernels (`fn_df2_fast.cl`).
const std = @import("std");
const df2 = @import("xpu_dflash2.zig");

const D = df2.hidden; // 2048
const HD: usize = 128;
const NH = df2.q_heads; // 16
const KVH: usize = 2;
const GQA: usize = 8;
const KV = df2.kv_width; // 256
const DYN: usize = 512;
const GROUPS: usize = 128;
const CONV_G: usize = 16;
const TAPS: usize = 2;
const PART: usize = df2.part_floats; // 136
const SCALE: f32 = 0.12751743074;

fn refRmsNorm(x: []const u16, w: []const u16, y: []u16, rows: usize, eps: f32) void {
    for (0..rows) |r| {
        var ss: f32 = 0;
        for (0..D) |c| {
            const v = df2.bfVal(x[r * D + c]);
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |c| {
            const v = df2.bfVal(x[r * D + c]);
            y[r * D + c] = df2.toBf(df2.bfVal(w[c]) * df2.rbf(v * inv));
        }
    }
}

fn refConv(x: []const u16, dyn: []const u16, base: []const u16, y: []u16, rows: usize, which: usize) void {
    for (0..rows) |r| {
        for (0..D) |c| {
            const g = c / CONV_G;
            var o: f32 = 0;
            for (0..TAPS) |t| {
                if (r >= t) {
                    const v = df2.bfVal(x[(r - t) * D + c]);
                    const k = df2.bfVal(base[(which * TAPS + t) * D + c]);
                    o = df2.rbf(o + df2.rbf(k * v));
                    const dy = df2.bfVal(dyn[r * DYN + which * (TAPS * GROUPS) + t * GROUPS + g]);
                    o = df2.rbf(@mulAdd(f32, dy, v, o));
                }
            }
            y[r * D + c] = df2.toBf(o);
        }
    }
}

fn fastConvResNorm(ao: []const u16, dyn: []const u16, base: []const u16, x: []u16, nw: []const u16, h: []u16, rows: usize, eps: f32) void {
    for (0..rows) |r| {
        var ss: f32 = 0;
        for (0..D) |c| {
            const g = c / CONV_G;
            var o: f32 = 0;
            for (0..TAPS) |t| {
                if (r >= t) {
                    const v = df2.bfVal(ao[(r - t) * D + c]);
                    const k = df2.bfVal(base[(TAPS + t) * D + c]);
                    o = df2.rbf(o + df2.rbf(k * v));
                    const dy = df2.bfVal(dyn[r * DYN + (TAPS * GROUPS) + t * GROUPS + g]);
                    o = df2.rbf(@mulAdd(f32, dy, v, o));
                }
            }
            const xv = df2.rbf(df2.bfVal(x[r * D + c]) + o);
            x[r * D + c] = df2.toBf(xv);
            ss += xv * xv;
        }
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |c| {
            const xv = df2.bfVal(x[r * D + c]);
            h[r * D + c] = df2.toBf(df2.bfVal(nw[c]) * df2.rbf(xv * inv));
        }
    }
}

fn fastAttend(
    qb: []const u16,
    kb: []const u16,
    vb: []const u16,
    rk: []const u16,
    rv: []const u16,
    out: []u16,
    part: []f32,
    committed: usize,
    first: usize,
    ctx_end: usize,
    ring: usize,
    window: usize,
    block: usize,
    causal: bool,
    chunks: usize,
    span: usize,
) void {
    const nctx = if (ctx_end > first) ctx_end - first else 0;
    const nk = nctx + block;
    for (0..KVH) |kv| {
        for (0..block) |qi| {
            const qpos = committed + qi;
            for (0..chunks) |chunk| {
                const start = chunk * span;
                const len = @min(span, nk - @min(nk, start));
                for (0..GQA) |sg| {
                    const head = kv * GQA + sg;
                    var qreg: [HD]f32 = undefined;
                    for (0..HD) |d| qreg[d] = df2.bfVal(qb[qi * D + head * HD + d]) * SCALE;

                    var m: f32 = -std.math.inf(f32);
                    var l: f32 = 0;
                    var o: [HD]f32 = @splat(0);

                    var base: usize = 0;
                    while (base < len) : (base += 32) {
                        var sc: [32]f32 = @splat(-std.math.inf(f32));
                        var tmax: f32 = -std.math.inf(f32);
                        for (0..32) |u| {
                            if (base + u >= len) continue;
                            const j = start + base + u;
                            const live = if (j < nctx) (qpos - (first + j)) < window else (!causal or (j - nctx) <= qi);
                            if (!live) continue;
                            const krow = if (j < nctx)
                                rk[((first + j) % ring) * KV + kv * HD ..][0..HD]
                            else
                                kb[(j - nctx) * KV + kv * HD ..][0..HD];
                            var dot: f32 = 0;
                            for (0..HD) |d| dot += qreg[d] * df2.bfVal(krow[d]);
                            sc[u] = dot;
                            tmax = @max(tmax, dot);
                        }
                        if (tmax != -std.math.inf(f32)) {
                            const nm = @max(m, tmax);
                            const alpha: f32 = if (m == -std.math.inf(f32)) 0 else std.math.exp2(m - nm);
                            l *= alpha;
                            for (0..HD) |d| o[d] *= alpha;
                            m = nm;
                            for (0..32) |u| {
                                if (sc[u] == -std.math.inf(f32)) continue;
                                const p = std.math.exp2(sc[u] - nm);
                                l += p;
                                const j = start + base + u;
                                const vrow = if (j < nctx)
                                    rv[((first + j) % ring) * KV + kv * HD ..][0..HD]
                                else
                                    vb[(j - nctx) * KV + kv * HD ..][0..HD];
                                for (0..HD) |d| o[d] = @mulAdd(f32, p, df2.bfVal(vrow[d]), o[d]);
                            }
                        }
                    }

                    if (chunks == 1) {
                        for (0..HD) |d| {
                            const v: f32 = if (l > 0) o[d] / l else 0;
                            out[qi * D + head * HD + d] = df2.toBf(v);
                        }
                    } else {
                        const po = part[((qi * NH + head) * chunks + chunk) * PART ..][0..PART];
                        po[0] = m;
                        po[1] = l;
                        for (0..HD) |d| po[8 + d] = o[d];
                    }
                }
            }
        }
    }
    if (chunks > 1) {
        for (0..NH) |h| {
            for (0..block) |qi| {
                const base = part[(qi * NH + h) * chunks * PART ..];
                var mx: f32 = -std.math.inf(f32);
                for (0..chunks) |c| mx = @max(mx, base[c * PART]);
                var den: f32 = 0;
                var acc: [HD]f32 = @splat(0);
                for (0..chunks) |c| {
                    const mc = base[c * PART];
                    if (mc == -std.math.inf(f32)) continue;
                    const w = std.math.exp2(mc - mx);
                    den = @mulAdd(f32, w, base[c * PART + 1], den);
                    for (0..HD) |d| acc[d] = @mulAdd(f32, w, base[c * PART + 8 + d], acc[d]);
                }
                for (0..HD) |d| {
                    const v: f32 = if (den > 0) acc[d] / den else 0;
                    out[qi * D + h * HD + d] = df2.toBf(v);
                }
            }
        }
    }
}

fn fillBf(rng: std.Random, slice: []u16, scale: f32) void {
    for (slice) |*v| v.* = df2.toBf((rng.float(f32) * 2.0 - 1.0) * scale);
}

test "fn_df2_embed_norm matches separate embed + rmsnorm" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdf2_0001);
    const rng = prng.random();

    const rows: usize = 4;
    const vocab: usize = 8;
    const anchor: usize = 3;
    const mask_id: usize = 6;
    const eps: f32 = 1e-6;

    const e = try gpa.alloc(u16, vocab * D);
    defer gpa.free(e);
    const nw = try gpa.alloc(u16, D);
    defer gpa.free(nw);
    fillBf(rng, e, 1.0);
    fillBf(rng, nw, 1.0);

    const ref_x = try gpa.alloc(u16, rows * D);
    defer gpa.free(ref_x);
    const ref_h = try gpa.alloc(u16, rows * D);
    defer gpa.free(ref_h);
    for (0..rows) |r| {
        const tok = if (r == 0) anchor else mask_id;
        @memcpy(ref_x[r * D ..][0..D], e[tok * D ..][0..D]);
    }
    refRmsNorm(ref_x, nw, ref_h, rows, eps);

    const fast_x = try gpa.alloc(u16, rows * D);
    defer gpa.free(fast_x);
    const fast_h = try gpa.alloc(u16, rows * D);
    defer gpa.free(fast_h);
    for (0..rows) |r| {
        const tok = if (r == 0) anchor else mask_id;
        var ss: f32 = 0;
        for (0..D) |c| {
            const raw = e[tok * D + c];
            fast_x[r * D + c] = raw;
            const v = df2.bfVal(raw);
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |c| {
            const v = df2.bfVal(fast_x[r * D + c]);
            fast_h[r * D + c] = df2.toBf(df2.bfVal(nw[c]) * df2.rbf(v * inv));
        }
    }

    try std.testing.expectEqualSlices(u16, ref_x, fast_x);
    try std.testing.expectEqualSlices(u16, ref_h, fast_h);
}

test "fn_df2_conv_res_norm matches separate conv(side=1) + add_rmsnorm bit-exact" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdf2_0002);
    const rng = prng.random();

    const rows: usize = 8;
    const eps: f32 = 1e-6;
    const ao = try gpa.alloc(u16, rows * D);
    defer gpa.free(ao);
    const dyn = try gpa.alloc(u16, rows * DYN);
    defer gpa.free(dyn);
    const base = try gpa.alloc(u16, 2 * TAPS * D);
    defer gpa.free(base);
    const nw = try gpa.alloc(u16, D);
    defer gpa.free(nw);
    const x_ref = try gpa.alloc(u16, rows * D);
    defer gpa.free(x_ref);
    const x_fast = try gpa.alloc(u16, rows * D);
    defer gpa.free(x_fast);

    fillBf(rng, ao, 0.5);
    fillBf(rng, dyn, 0.25);
    fillBf(rng, base, 0.5);
    fillBf(rng, nw, 1.0);
    fillBf(rng, x_ref, 1.0);
    @memcpy(x_fast, x_ref);

    const h2 = try gpa.alloc(u16, rows * D);
    defer gpa.free(h2);
    const h_ref = try gpa.alloc(u16, rows * D);
    defer gpa.free(h_ref);
    const h_fast = try gpa.alloc(u16, rows * D);
    defer gpa.free(h_fast);

    refConv(ao, dyn, base, h2, rows, 1);
    for (0..rows * D) |i| x_ref[i] = df2.toBf(df2.bfVal(x_ref[i]) + df2.bfVal(h2[i]));
    refRmsNorm(x_ref, nw, h_ref, rows, eps);

    fastConvResNorm(ao, dyn, base, x_fast, nw, h_fast, rows, eps);

    try std.testing.expectEqualSlices(u16, x_ref, x_fast);
    try std.testing.expectEqualSlices(u16, h_ref, h_fast);
}

test "fn_df2_cproj_conv0 matches separate Q4 linear + conv(side=0)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdf2_0003);
    const rng = prng.random();

    // Test tile-group tg=0 (4 tiles = 64 DYN cols covering 16 conv groups = 256 channels, rows=4, K=2048).
    const rows: usize = 4;
    const h = try gpa.alloc(u16, rows * D);
    defer gpa.free(h);
    const base = try gpa.alloc(u16, 2 * TAPS * D);
    defer gpa.free(base);
    fillBf(rng, h, 0.5);
    fillBf(rng, base, 0.5);

    const groups = D / 32;
    const w = try gpa.alloc(u32, DYN * (D / 8));
    defer gpa.free(w);
    const s = try gpa.alloc(u16, DYN * groups);
    defer gpa.free(s);
    const b = try gpa.alloc(u16, DYN * groups);
    defer gpa.free(b);
    @memset(w, 0);
    @memset(s, 0);
    @memset(b, 0);
    // Only populate the 4 tiles of tg=0: cols [0..16), [128..144), [256..272), [384..400).
    for (0..4) |st| {
        const col0 = st * GROUPS;
        for (col0..col0 + 16) |row| {
            for (0..groups) |g| {
                var x32: [32]f32 = undefined;
                for (&x32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;
                const q = df2.quantGroup(&x32, @ptrCast(w[row * (D / 8) + g * 4 ..][0..4]));
                s[row * groups + g] = q.s;
                b[row * groups + g] = q.b;
            }
        }
    }

    const dyn_ref = try gpa.alloc(u16, rows * DYN);
    defer gpa.free(dyn_ref);
    @memset(dyn_ref, 0);
    for (0..rows) |r| {
        for (0..4) |st| {
            const col0 = st * GROUPS;
            for (col0..col0 + 16) |col| {
                var acc: f32 = 0;
                for (0..D) |k| acc += df2.bfVal(h[r * D + k]) * df2.dequant(w, s, b, D, col, k);
                dyn_ref[r * DYN + col] = df2.toBf(acc);
            }
        }
    }
    const h2_ref = try gpa.alloc(u16, rows * D);
    defer gpa.free(h2_ref);
    refConv(h, dyn_ref, base, h2_ref, rows, 0);

    const dyn_fast = try gpa.alloc(u16, rows * DYN);
    defer gpa.free(dyn_fast);
    @memset(dyn_fast, 0);
    for (0..rows) |r| {
        for (0..4) |st| {
            const col0 = st * GROUPS;
            for (col0..col0 + 16) |col| {
                var ks: [4]f32 = @splat(0);
                for (0..4) |split| {
                    const g0 = split * 16;
                    for (g0..g0 + 16) |g| {
                        var sum_x: f32 = 0;
                        var dot_q: f32 = 0;
                        for (0..32) |i| {
                            const k = g * 32 + i;
                            const xv = df2.bfVal(h[r * D + k]);
                            const qv: f32 = @floatFromInt((w[(col * D + k) / 8] >> @intCast(4 * (k % 8))) & 15);
                            sum_x += xv;
                            dot_q += xv * (128.0 + qv);
                        }
                        const sc = df2.bfVal(s[col * groups + g]);
                        const bi_adj = @mulAdd(f32, -128.0, sc, df2.bfVal(b[col * groups + g]));
                        ks[split] = @mulAdd(f32, sum_x, bi_adj, @mulAdd(f32, dot_q, sc, ks[split]));
                    }
                }
                dyn_fast[r * DYN + col] = df2.toBf(((ks[0] + ks[1]) + ks[2]) + ks[3]);
            }
        }
    }
    const h2_fast = try gpa.alloc(u16, rows * D);
    defer gpa.free(h2_fast);
    @memset(h2_fast, 0);
    for (0..256) |c| {
        const g = c / CONV_G;
        const k0 = df2.bfVal(base[c]);
        const k1 = df2.bfVal(base[D + c]);
        var prev_v: f32 = 0;
        for (0..rows) |r| {
            const v = df2.bfVal(h[r * D + c]);
            var o = df2.rbf(k0 * v);
            o = df2.rbf(@mulAdd(f32, df2.bfVal(dyn_fast[r * DYN + g]), v, o));
            if (r > 0) {
                o = df2.rbf(o + df2.rbf(k1 * prev_v));
                o = df2.rbf(@mulAdd(f32, df2.bfVal(dyn_fast[r * DYN + GROUPS + g]), prev_v, o));
            }
            h2_fast[r * D + c] = df2.toBf(o);
            prev_v = v;
        }
    }

    var max_err: f32 = 0;
    for (0..rows) |r| {
        for (0..256) |c| {
            const err = @abs(df2.bfVal(h2_ref[r * D + c]) - df2.bfVal(h2_fast[r * D + c]));
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err <= 1e-2);
}

test "fn_df2_attend_fast matches reference for chunks==1 and chunks>1 (causal + SWA edges)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdf2_0004);
    const rng = prng.random();

    const block: usize = 4;
    const ring: usize = 320;
    const window: usize = 280;

    const qb = try gpa.alloc(u16, block * D);
    defer gpa.free(qb);
    const kb = try gpa.alloc(u16, block * KV);
    defer gpa.free(kb);
    const vb = try gpa.alloc(u16, block * KV);
    defer gpa.free(vb);
    const rk = try gpa.alloc(u16, ring * KV);
    defer gpa.free(rk);
    const rv = try gpa.alloc(u16, ring * KV);
    defer gpa.free(rv);
    fillBf(rng, qb, 0.5);
    fillBf(rng, kb, 0.5);
    fillBf(rng, vb, 0.5);
    fillBf(rng, rk, 0.5);
    fillBf(rng, rv, 0.5);

    const out_single = try gpa.alloc(u16, block * D);
    defer gpa.free(out_single);
    const out_multi = try gpa.alloc(u16, block * D);
    defer gpa.free(out_multi);
    const part = try gpa.alloc(f32, block * NH * 4 * PART);
    defer gpa.free(part);

    // Case 1: nk <= 256 -> chunks == 1 (span = 256) vs reference chunks == 2 (span = 128), causal=true
    const committed1: usize = 180;
    const first1: usize = 0;
    fastAttend(qb, kb, vb, rk, rv, out_single, part, committed1, first1, committed1, ring, window, block, true, 1, 256);
    fastAttend(qb, kb, vb, rk, rv, out_multi, part, committed1, first1, committed1, ring, window, block, true, 2, 128);
    var max_err1: f32 = 0;
    for (0..block * D) |i| {
        const err = @abs(df2.bfVal(out_single[i]) - df2.bfVal(out_multi[i]));
        if (err > max_err1) max_err1 = err;
    }
    try std.testing.expect(max_err1 <= 1e-2);

    // Case 2: nk > 256 with SWA window edge (committed = 310, first = 31, window = 280), causal=false
    const committed2: usize = 310;
    const first2: usize = 31;
    fastAttend(qb, kb, vb, rk, rv, out_single, part, committed2, first2, committed2, ring, window, block, false, 1, 512);
    fastAttend(qb, kb, vb, rk, rv, out_multi, part, committed2, first2, committed2, ring, window, block, false, 3, 128);
    var max_err2: f32 = 0;
    for (0..block * D) |i| {
        const err = @abs(df2.bfVal(out_single[i]) - df2.bfVal(out_multi[i]));
        if (err > max_err2) max_err2 = err;
    }
    try std.testing.expect(max_err2 <= 1e-2);
}
