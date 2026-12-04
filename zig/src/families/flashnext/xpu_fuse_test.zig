//! Host checks of the XPU_FUSE_STEP=1 kernels (zig/kernels/xpu/flashnext/fn_gdn_exact.cl and fn_fuse_fast.cl)
//! against the kernels they replace, on CPU mirrors of both:
//! - fn_gdn_step_{1,mr}_exact gives the GDN_OUT, f32 state and conv window of fn_gdn_front + fn_gdn_rows +
//!   fn_gdn_norm (+ fn_shift_window) with max_abs_err 0 over 8 tokens (nk 16 / nv 32, nk 16 / nv 48 and TP shards):
//!   8 decode steps, one 8-row verify window, one 8-row in-place pass, and a 16-row window;
//! - fn_route_topk_compact_{1,mr}_fast gives the PICK and WTS of fn_route_topk and routes every (row, slot) like
//!   fn_moe_compact (ties, spikes, quantized and random router rows, R = 1..16, TP 1, 2 and 4);
//! - fn_moe_down_combine_{1,mr}_fast gives row r the same MoE output alone (R = 1) and inside a 2..16-row window,
//!   equal to fn_moe_down_* + the shared down (fn_qmv*_f32_fast) + fn_moe_combine_fast.
//! The mirrors add a sub-group reduction in lane order and a DPAS dot in K order. Both sides of every check reduce the
//! same values with the same instruction, so the order the hardware uses is the same on both sides.
const std = @import("std");
const t = std.testing;
const q4f = @import("xpu_q4fast.zig");
const st = @import("xpu_store.zig");

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s +%= 0x9E3779B97F4A7C15;
        return mix(r.s);
    }
    fn below(r: *Rng, n: usize) usize {
        return @intCast(r.next() % n);
    }
    /// Uniform in [lo, hi).
    fn uniform(r: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(r.next() >> 40)) / @as(f32, 1 << 24);
        return lo + (hi - lo) * u;
    }
};

fn mix(x: u64) u64 {
    var z = x;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn rbf(f: f32) f32 {
    return bf(toBf(f));
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn rsqrt(x: f32) f32 {
    return 1.0 / @sqrt(x);
}

fn randBf(rng: *Rng, lo: f32, hi: f32) u16 {
    return toBf(rng.uniform(lo, hi));
}

/// sub_group_reduce_add of one value per lane.
fn subAdd(parts: *const [16]f32) f32 {
    var s: f32 = 0.0;
    for (parts) |p| s += p;
    return s;
}

// ---- Gated DeltaNet step ----

const GdnShape = struct {
    nk: usize,
    nv: usize,
    fn c(s: GdnShape) usize {
        return 2 * s.nk * 128 + s.nv * 128;
    }
    fn pw(s: GdnShape) usize {
        return s.c() + s.nv * 128 + 2 * s.nv;
    }
    fn ratio(s: GdnShape) usize {
        return s.nv / s.nk;
    }
};

const GdnW = struct {
    cw: []const u16, // [c, 4] bf16
    a_log: []const f32, // [nv]
    dt: []const f32, // [nv]
    norm_w: []const u16, // [128] bf16
};

/// One GDN launch: `rows` projection rows from window `conv` (shifted past them when `inplace`), `s_in` -> `s_out`.
const GdnRun = struct {
    p: []const u16, // [rows, pw] bf16
    conv: []u16, // [3, c] bf16
    s_in: []const f32, // [nv, 128, 128]
    s_out: []f32, // [nv, 128, 128]; may be s_in's memory
    out: []u16, // [rows, nv * 128] bf16
    rows: usize,
    inplace: bool,
};

const gdn_eps: f32 = 1e-6;

/// gdn_conv_act of fn_mixers.cl: taps r .. r + 3 of [conv rows, P rows], then SiLU and a bf16 rounding.
fn convAct(p: []const u16, cs: []const u16, cw: []const u16, r: usize, ch: usize, c_n: usize, pw: usize) f32 {
    var acc: f32 = 0.0;
    for (0..4) |tap| {
        const at = r + tap;
        const x = if (at < 3) bf(cs[at * c_n + ch]) else bf(p[(at - 3) * pw + ch]);
        acc += bf(cw[ch * 4 + tap]) * x;
    }
    return rbf(acc * sigmoid(acc));
}

/// Mirror of the stock step: fn_gdn_front (R, NK + NV), fn_gdn_rows (16, NV), fn_gdn_norm (R, NV) and, in place,
/// fn_shift_window (FP_CONTRACT OFF: every multiply rounds before its add).
fn gdnStock(gpa: std.mem.Allocator, sh: GdnShape, w: GdnW, run: GdnRun) !void {
    const c_n = sh.c();
    const pw = sh.pw();
    const nk = sh.nk;
    const nv = sh.nv;
    const rows = run.rows;
    const qn = try gpa.alloc(f32, rows * nk * 128);
    defer gpa.free(qn);
    const kn = try gpa.alloc(f32, rows * nk * 128);
    defer gpa.free(kn);
    const v = try gpa.alloc(f32, rows * nv * 128);
    defer gpa.free(v);
    const gb = try gpa.alloc(f32, rows * nv * 2);
    defer gpa.free(gb);
    const ys = try gpa.alloc(f32, rows * nv * 128);
    defer gpa.free(ys);

    for (0..rows) |r| {
        for (0..nk) |hk| {
            var x: [2][128]f32 = undefined;
            for (0..256) |th| {
                const ch = if (th < 128) hk * 128 + th else nk * 128 + hk * 128 + (th - 128);
                x[th / 128][th % 128] = convAct(run.p, run.conv, w.cw, r, ch, c_n, pw);
            }
            for (0..2) |sg| {
                var parts: [16]f32 = undefined;
                for (0..16) |lane| {
                    var ss: f32 = 0.0;
                    for (0..8) |i| ss += x[sg][lane * 8 + i] * x[sg][lane * 8 + i];
                    parts[lane] = ss;
                }
                var inv = rsqrt(subAdd(&parts) + 1e-6);
                if (sg == 0) inv *= rsqrt(128.0);
                const dst = if (sg == 0) qn else kn;
                for (0..128) |i| dst[(r * nk + hk) * 128 + i] = x[sg][i] * inv;
            }
        }
        for (0..nv) |hv| {
            for (0..128) |th| v[(r * nv + hv) * 128 + th] = convAct(run.p, run.conv, w.cw, r, 2 * nk * 128 + hv * 128 + th, c_n, pw);
            const b = bf(run.p[r * pw + c_n + nv * 128 + hv]);
            const a = bf(run.p[r * pw + c_n + nv * 128 + nv + hv]);
            gb[(r * nv + hv) * 2 + 0] = @exp(-@exp(w.a_log[hv]) * softplus(a + w.dt[hv]));
            gb[(r * nv + hv) * 2 + 1] = rbf(sigmoid(b));
        }
    }

    const ratio = nv / nk;
    for (0..nv) |hv| {
        const hk = hv / ratio;
        for (0..16) |vb| {
            const v0 = vb * 8;
            var s: [16][8][8]f32 = undefined; // [lane][V-row][K-col i * 16 + lane]
            for (0..16) |lane| for (0..8) |j| for (0..8) |i| {
                s[lane][j][i] = run.s_in[hv * 128 * 128 + (v0 + j) * 128 + i * 16 + lane];
            };
            for (0..rows) |r| {
                const g = gb[(r * nv + hv) * 2 + 0];
                const beta = gb[(r * nv + hv) * 2 + 1];
                const q8 = qn[(r * nk + hk) * 128 ..][0..128];
                const k8 = kn[(r * nk + hk) * 128 ..][0..128];
                for (0..8) |j| {
                    var parts: [16]f32 = undefined;
                    for (0..16) |lane| {
                        var kv: f32 = 0.0;
                        for (0..8) |i| {
                            s[lane][j][i] *= g;
                            kv += s[lane][j][i] * k8[i * 16 + lane];
                        }
                        parts[lane] = kv;
                    }
                    const kv = subAdd(&parts);
                    const delta = (v[(r * nv + hv) * 128 + v0 + j] - kv) * beta;
                    for (0..16) |lane| {
                        var o: f32 = 0.0;
                        for (0..8) |i| {
                            s[lane][j][i] += k8[i * 16 + lane] * delta;
                            o += s[lane][j][i] * q8[i * 16 + lane];
                        }
                        parts[lane] = o;
                    }
                    ys[(r * nv + hv) * 128 + v0 + j] = rbf(subAdd(&parts));
                }
            }
            for (0..16) |lane| for (0..8) |j| for (0..8) |i| {
                run.s_out[hv * 128 * 128 + (v0 + j) * 128 + i * 16 + lane] = s[lane][j][i];
            };
        }
    }

    for (0..rows) |r| for (0..nv) |hv| {
        const y = ys[(r * nv + hv) * 128 ..][0..128];
        var red: [8]f32 = undefined;
        for (0..8) |sg| {
            var parts: [16]f32 = undefined;
            for (0..16) |lane| parts[lane] = y[sg * 16 + lane] * y[sg * 16 + lane];
            red[sg] = subAdd(&parts);
        }
        var tot: f32 = 0.0;
        for (red) |x| tot += x;
        const rinv = rsqrt(tot / 128.0 + gdn_eps);
        for (0..128) |d| {
            const yn = rbf(rbf(y[d] * rinv) * bf(w.norm_w[d]));
            const z = bf(run.p[r * pw + c_n + hv * 128 + d]);
            run.out[(r * nv + hv) * 128 + d] = toBf(rbf(yn * sigmoid(z)));
        }
    };

    if (run.inplace) {
        for (0..c_n) |ch| {
            var next: [3]u16 = undefined;
            for (0..3) |j| {
                const src = j + rows;
                next[j] = if (src < 3) run.conv[src * c_n + ch] else run.p[(src - 3) * pw + ch];
            }
            for (0..3) |j| run.conv[j * c_n + ch] = next[j];
        }
    }
}

/// Conv channel of thread `th` in work-group `kh` of fn_gdn_step_*_exact: q, k, then the value heads' channels.
fn exactChannel(sh: GdnShape, kh: usize, th: usize) usize {
    if (th < 128) return kh * 128 + th;
    if (th < 256) return sh.nk * 128 + kh * 128 + (th - 128);
    return 2 * sh.nk * 128 + kh * sh.ratio() * 128 + (th - 256);
}

/// Mirror of fn_gdn_step_{1,mr}_exact: work-group kh (key head kh, value heads kh * ratio + j); each phase between
/// two barriers runs thread by thread.
fn gdnExact(gpa: std.mem.Allocator, sh: GdnShape, w: GdnW, run: GdnRun) !void {
    const c_n = sh.c();
    const pw = sh.pw();
    const nv = sh.nv;
    const ratio = sh.ratio();
    const ch_n = 256 + 128 * ratio;
    const sg_n = 16 * ratio;
    const s = try gpa.alloc([16][8][8]f32, sg_n); // [sub-group][lane][V-row][K-col], registers across rows
    defer gpa.free(s);
    for (0..sh.nk) |kh| {
        var win: [640][3]u16 = undefined;
        var cwr: [640][4]u16 = undefined;
        for (0..ch_n) |th| {
            const ch = exactChannel(sh, kh, th);
            for (0..3) |j| win[th][j] = run.conv[j * c_n + ch];
            for (0..4) |tap| cwr[th][tap] = w.cw[ch * 4 + tap];
        }
        for (0..sg_n) |sg| {
            const hv = kh * ratio + sg / 16;
            const v0 = (sg % 16) * 8;
            for (0..16) |lane| for (0..8) |j| for (0..8) |i| {
                s[sg][lane][j][i] = run.s_in[hv * 128 * 128 + (v0 + j) * 128 + i * 16 + lane];
            };
        }
        for (0..run.rows) |r| {
            var xs: [640]f32 = undefined;
            for (0..ch_n) |th| {
                const w3 = run.p[r * pw + exactChannel(sh, kh, th)];
                var acc: f32 = 0.0;
                for (0..4) |tap| {
                    const x = bf(if (tap < 3) win[th][tap] else w3);
                    acc += bf(cwr[th][tap]) * x;
                }
                xs[th] = rbf(acc * sigmoid(acc));
                win[th] = .{ win[th][1], win[th][2], w3 };
            }
            for (0..2) |sg| {
                var parts: [16]f32 = undefined;
                for (0..16) |lane| {
                    var ss: f32 = 0.0;
                    for (0..8) |i| ss += xs[sg * 128 + lane * 8 + i] * xs[sg * 128 + lane * 8 + i];
                    parts[lane] = ss;
                }
                var inv = rsqrt(subAdd(&parts) + 1e-6);
                if (sg == 0) inv *= rsqrt(128.0);
                for (0..128) |i| xs[sg * 128 + i] = xs[sg * 128 + i] * inv;
            }
            var gbs: [6]f32 = undefined;
            for (0..ratio) |lane| {
                const h = kh * ratio + lane;
                const b = bf(run.p[r * pw + c_n + nv * 128 + h]);
                const a = bf(run.p[r * pw + c_n + nv * 128 + nv + h]);
                gbs[lane * 2 + 0] = @exp(-@exp(w.a_log[h]) * softplus(a + w.dt[h]));
                gbs[lane * 2 + 1] = rbf(sigmoid(b));
            }
            var ys: [384]f32 = undefined;
            for (0..sg_n) |sg| {
                const j = sg / 16;
                const v0 = (sg % 16) * 8;
                const g = gbs[j * 2 + 0];
                const beta = gbs[j * 2 + 1];
                for (0..8) |jj| {
                    var parts: [16]f32 = undefined;
                    for (0..16) |lane| {
                        var kv: f32 = 0.0;
                        for (0..8) |i| {
                            s[sg][lane][jj][i] *= g;
                            kv += s[sg][lane][jj][i] * xs[128 + i * 16 + lane];
                        }
                        parts[lane] = kv;
                    }
                    const kv = subAdd(&parts);
                    const delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
                    for (0..16) |lane| {
                        var o: f32 = 0.0;
                        for (0..8) |i| {
                            s[sg][lane][jj][i] += xs[128 + i * 16 + lane] * delta;
                            o += s[sg][lane][jj][i] * xs[i * 16 + lane];
                        }
                        parts[lane] = o;
                    }
                    ys[j * 128 + v0 + jj] = rbf(subAdd(&parts));
                }
            }
            var red: [24]f32 = undefined;
            for (0..8 * ratio) |sg| {
                var parts: [16]f32 = undefined;
                for (0..16) |lane| parts[lane] = ys[sg * 16 + lane] * ys[sg * 16 + lane];
                red[sg] = subAdd(&parts);
            }
            for (0..128 * ratio) |th| {
                const jh = th / 128;
                const d = th % 128;
                var tot: f32 = 0.0;
                for (0..8) |i| tot += red[jh * 8 + i];
                const rinv = rsqrt(tot / 128.0 + gdn_eps);
                const h = kh * ratio + jh;
                const yn = rbf(rbf(ys[th] * rinv) * bf(w.norm_w[d]));
                const z = bf(run.p[r * pw + c_n + h * 128 + d]);
                run.out[(r * nv + h) * 128 + d] = toBf(rbf(yn * sigmoid(z)));
            }
        }
        for (0..sg_n) |sg| {
            const hv = kh * ratio + sg / 16;
            const v0 = (sg % 16) * 8;
            for (0..16) |lane| for (0..8) |j| for (0..8) |i| {
                run.s_out[hv * 128 * 128 + (v0 + j) * 128 + i * 16 + lane] = s[sg][lane][j][i];
            };
        }
        if (run.inplace) {
            for (0..ch_n) |th| {
                const ch = exactChannel(sh, kh, th);
                for (0..3) |j| run.conv[j * c_n + ch] = win[th][j];
            }
        }
    }
}

/// Largest |a - b| over two f32 slices.
fn maxAbsF32(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

/// Largest |a - b| over two bf16 slices (as f32).
fn maxAbsBf(a: []const u16, b: []const u16) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| m = @max(m, @abs(bf(x) - bf(y)));
    return m;
}

/// Bit-equal f32 slices (max_abs_err 0 and the same signs of zero).
fn expectBitsF32(a: []const f32, b: []const f32) !void {
    try t.expectEqual(@as(f32, 0.0), maxAbsF32(a, b));
    for (a, b) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
}

const GdnCase = struct {
    gpa: std.mem.Allocator,
    sh: GdnShape,
    w: GdnW,
    p: []u16, // [16, pw]
    conv0: []u16,
    s0: []f32,

    fn init(gpa: std.mem.Allocator, sh: GdnShape, seed: u64) !GdnCase {
        var rng: Rng = .{ .s = seed };
        const c_n = sh.c();
        const pw = sh.pw();
        const p = try gpa.alloc(u16, 16 * pw);
        for (0..16) |r| {
            for (0..c_n) |ch| p[r * pw + ch] = randBf(&rng, -2.0, 2.0);
            for (c_n..pw) |ch| p[r * pw + ch] = randBf(&rng, -3.0, 3.0);
        }
        const cw = try gpa.alloc(u16, c_n * 4);
        for (cw) |*x| x.* = randBf(&rng, -0.6, 0.6);
        const a_log = try gpa.alloc(f32, sh.nv);
        for (a_log) |*x| x.* = rng.uniform(-1.5, 1.0);
        const dt = try gpa.alloc(f32, sh.nv);
        for (dt) |*x| x.* = rng.uniform(-1.0, 1.0);
        const norm_w = try gpa.alloc(u16, 128);
        for (norm_w) |*x| x.* = randBf(&rng, 0.5, 1.5);
        const conv0 = try gpa.alloc(u16, 3 * c_n);
        for (conv0) |*x| x.* = randBf(&rng, -2.0, 2.0);
        const s0 = try gpa.alloc(f32, sh.nv * 128 * 128);
        for (s0) |*x| x.* = rng.uniform(-0.05, 0.05);
        return .{ .gpa = gpa, .sh = sh, .w = .{ .cw = cw, .a_log = a_log, .dt = dt, .norm_w = norm_w }, .p = p, .conv0 = conv0, .s0 = s0 };
    }

    fn deinit(c: *GdnCase) void {
        c.gpa.free(c.p);
        c.gpa.free(c.w.cw);
        c.gpa.free(c.w.a_log);
        c.gpa.free(c.w.dt);
        c.gpa.free(c.w.norm_w);
        c.gpa.free(c.conv0);
        c.gpa.free(c.s0);
    }
};

/// The results of `rows` rows from the case's start: as `steps` launches of rows / steps rows each.
const GdnOut = struct {
    conv: []u16,
    s: []f32,
    out: []u16,

    fn run(c: *const GdnCase, exact: bool, rows: usize, steps: usize, inplace: bool) !GdnOut {
        const gpa = c.gpa;
        const pw = c.sh.pw();
        const vdim = c.sh.nv * 128;
        const o: GdnOut = .{ .conv = try gpa.dupe(u16, c.conv0), .s = try gpa.dupe(f32, c.s0), .out = try gpa.alloc(u16, rows * vdim) };
        const per = rows / steps;
        const s_out = if (inplace) o.s else try gpa.alloc(f32, o.s.len);
        defer if (!inplace) {
            @memcpy(o.s, s_out);
            gpa.free(s_out);
        };
        for (0..steps) |k| {
            const r: GdnRun = .{
                .p = c.p[k * per * pw ..][0 .. per * pw],
                .conv = o.conv,
                .s_in = o.s,
                .s_out = s_out,
                .out = o.out[k * per * vdim ..][0 .. per * vdim],
                .rows = per,
                .inplace = inplace,
            };
            if (exact) try gdnExact(gpa, c.sh, c.w, r) else try gdnStock(gpa, c.sh, c.w, r);
        }
        return o;
    }

    fn deinit(o: GdnOut, gpa: std.mem.Allocator) void {
        gpa.free(o.conv);
        gpa.free(o.s);
        gpa.free(o.out);
    }
};

fn expectGdnEqual(a: GdnOut, b: GdnOut) !f32 {
    const err = @max(maxAbsBf(a.out, b.out), maxAbsF32(a.s, b.s));
    try t.expectEqualSlices(u16, a.out, b.out);
    try expectBitsF32(a.s, b.s);
    try t.expectEqualSlices(u16, a.conv, b.conv);
    return err;
}

test "xpu fuse step: exact GDN step equals the stock 3-kernel GDN step bit for bit over 8 tokens" {
    const gpa = t.allocator;
    // 35B and 125B at TP=1 (value heads per key head 2 and 3), 35B at TP=2 and 125B at TP=4
    for ([_]GdnShape{ .{ .nk = 16, .nv = 32 }, .{ .nk = 16, .nv = 48 }, .{ .nk = 8, .nv = 16 }, .{ .nk = 4, .nv = 12 } }, 0..) |sh, si| {
        var c = try GdnCase.init(gpa, sh, 0x6d_e8ac + si);
        defer c.deinit();
        var worst: f32 = 0.0;
        // 8 decode steps (R = 1, in place: front + rows + norm + shift)
        const dec_s = try GdnOut.run(&c, false, 8, 8, true);
        defer dec_s.deinit(gpa);
        const dec_x = try GdnOut.run(&c, true, 8, 8, true);
        defer dec_x.deinit(gpa);
        worst = @max(worst, try expectGdnEqual(dec_s, dec_x));
        // one 8-row verify window (saved projections, temp end state, no shift)
        const ver_s = try GdnOut.run(&c, false, 8, 1, false);
        defer ver_s.deinit(gpa);
        const ver_x = try GdnOut.run(&c, true, 8, 1, false);
        defer ver_x.deinit(gpa);
        worst = @max(worst, try expectGdnEqual(ver_s, ver_x));
        // one 8-row in-place pass (a short prompt chunk, the partial-accept replay)
        const rep_s = try GdnOut.run(&c, false, 8, 1, true);
        defer rep_s.deinit(gpa);
        const rep_x = try GdnOut.run(&c, true, 8, 1, true);
        defer rep_x.deinit(gpa);
        worst = @max(worst, try expectGdnEqual(rep_s, rep_x));
        // verify parity: the 8-row window's rows and end state are the 8 decode steps'
        try t.expectEqualSlices(u16, dec_x.out, ver_x.out);
        try expectBitsF32(dec_x.s, ver_x.s);
        try t.expectEqualSlices(u16, dec_x.conv, rep_x.conv);
        try t.expectEqualSlices(u16, c.conv0, ver_x.conv);
        // the largest window (max_verify_rows)
        if (si < 2) {
            const big_s = try GdnOut.run(&c, false, 16, 1, false);
            defer big_s.deinit(gpa);
            const big_x = try GdnOut.run(&c, true, 16, 1, false);
            defer big_x.deinit(gpa);
            worst = @max(worst, try expectGdnEqual(big_s, big_x));
        }
        try t.expectEqual(@as(f32, 0.0), worst);
        std.debug.print("xpu fuse step gdn nk={d} nv={d}: 8 decode steps, 8-row verify, 8-row replay: max_abs_err={d} (bf16 out, f32 state), conv bits equal\n", .{ sh.nk, sh.nv, worst });
    }
}

// ---- Router top-k + expert compaction ----

const Route = struct {
    experts: usize,
    topk: usize,
    slots: usize,
};

/// One router row's PICK and WTS slots (shared expert last).
const RowPick = struct {
    pick: [11]i32 = @splat(-9),
    wts: [11]u32 = @splat(0xDEAD),
};

/// Mirror of stock fn_route_topk (WG 128: thread th holds experts th, th + 128, ...; 8 sub-groups, ties lowest id).
fn topkStock(row: []const f32, rt: Route) RowPick {
    const per = rt.experts / 128;
    var v: [128][4]f32 = undefined;
    for (0..128) |th| for (0..per) |j| {
        v[th][j] = row[th + j * 128];
    };
    var top: f32 = 0.0;
    var total: f32 = 0.0;
    var mine: [16]f32 = @splat(0.0);
    var my_pick: [16]i32 = @splat(0);
    for (0..rt.topk) |k| {
        var sv: [8]f32 = undefined;
        var si: [8]i32 = undefined;
        for (0..8) |sg| {
            var sg_max: f32 = -std.math.inf(f32);
            var bvs: [16]f32 = undefined;
            var bis: [16]i32 = undefined;
            for (0..16) |lane| {
                const th = sg * 16 + lane;
                var bv: f32 = -std.math.inf(f32);
                var bi: i32 = std.math.maxInt(i32);
                for (0..per) |j| {
                    const idx: i32 = @intCast(th + j * 128);
                    if (v[th][j] > bv or (v[th][j] == bv and idx < bi)) {
                        bv = v[th][j];
                        bi = idx;
                    }
                }
                bvs[lane] = bv;
                bis[lane] = bi;
                sg_max = @max(sg_max, bv);
            }
            var sg_id: i32 = std.math.maxInt(i32);
            for (0..16) |lane| sg_id = @min(sg_id, if (bvs[lane] == sg_max) bis[lane] else std.math.maxInt(i32));
            sv[sg] = sg_max;
            si[sg] = sg_id;
        }
        var win_v = sv[0];
        var win_i = si[0];
        for (1..8) |sw| {
            if (sv[sw] > win_v or (sv[sw] == win_v and si[sw] < win_i)) {
                win_v = sv[sw];
                win_i = si[sw];
            }
        }
        if (k == 0) top = win_v;
        for (0..128) |th| for (0..per) |j| {
            if (@as(i32, @intCast(th + j * 128)) == win_i) v[th][j] = -std.math.inf(f32);
        };
        const ex = @exp(win_v - top);
        total += ex;
        mine[k] = ex;
        my_pick[k] = win_i;
    }
    var o: RowPick = .{};
    for (0..rt.topk) |k| {
        o.pick[k] = my_pick[k];
        o.wts[k] = @bitCast(rbf(mine[k] / total));
    }
    o.pick[rt.topk] = @intCast(rt.experts);
    o.wts[rt.topk] = @bitCast(rbf(sigmoid(rbf(row[rt.experts]))));
    return o;
}

/// Mirror of topk_row in fn_fuse_fast.cl (one sub-group: lane holds experts j * 16 + lane, ties lowest id).
fn topkFused(row: []const f32, rt: Route) RowPick {
    const per = rt.experts / 16;
    var v: [16][32]f32 = undefined;
    for (0..16) |lane| for (0..per) |j| {
        v[lane][j] = row[j * 16 + lane];
    };
    var top: f32 = 0.0;
    var total: f32 = 0.0;
    var mine: [16]f32 = @splat(0.0);
    var my_pick: [16]i32 = @splat(0);
    for (0..rt.topk) |k| {
        var bvs: [16]f32 = undefined;
        var bis: [16]i32 = undefined;
        var win_v: f32 = -std.math.inf(f32);
        for (0..16) |lane| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = std.math.maxInt(i32);
            for (0..per) |j| {
                const idx: i32 = @intCast(j * 16 + lane);
                if (v[lane][j] > bv or (v[lane][j] == bv and idx < bi)) {
                    bv = v[lane][j];
                    bi = idx;
                }
            }
            bvs[lane] = bv;
            bis[lane] = bi;
            win_v = @max(win_v, bv);
        }
        var win_i: i32 = std.math.maxInt(i32);
        for (0..16) |lane| win_i = @min(win_i, if (bvs[lane] == win_v) bis[lane] else std.math.maxInt(i32));
        if (k == 0) top = win_v;
        for (0..16) |lane| for (0..per) |j| {
            if (@as(i32, @intCast(j * 16 + lane)) == win_i) v[lane][j] = -std.math.inf(f32);
        };
        const ex = @exp(win_v - top);
        total += ex;
        mine[k] = ex; // lane k
        my_pick[k] = win_i;
    }
    var o: RowPick = .{};
    for (0..rt.topk) |lane| {
        o.pick[lane] = my_pick[lane];
        o.wts[lane] = @bitCast(rbf(mine[lane] / total));
    }
    o.pick[rt.topk] = @intCast(rt.experts);
    o.wts[rt.topk] = @bitCast(rbf(sigmoid(rbf(row[rt.experts]))));
    return o;
}

const Compact = struct {
    active: [16 * 10]i32 = @splat(-9),
    exp_grp: [16 * 10]i32 = @splat(-9),
    n_act: [2]i32 = .{ -9, -9 },
    row_list: [16 * 11]i32 = @splat(-9),
};

/// Mirror of stock fn_moe_compact for R = 1..16; `rev` runs the row threads' pair atomics last row first.
fn compactStock(picks: []const i32, r_n: usize, rt: Route, first_e: i32, local_e: usize, rev: bool) Compact {
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..rt.topk) |s| {
            const le = picks[s] - first_e;
            if (le >= 0 and le < local_e) {
                o.active[rc] = @intCast((s << 10) | @as(usize, @intCast(le)));
                o.exp_grp[rc] = @intCast((@as(usize, @intCast(le)) << 22) | (1 << 16) | rc);
                o.row_list[rc] = @intCast(rc);
                rc += 1;
            }
        }
        o.row_list[rc] = -1;
        o.n_act = .{ @intCast(rc), @intCast(rc) };
        return o;
    }
    var e_cnt: [512]i32 = @splat(0);
    var e_cur: [512]i32 = @splat(0);
    for (0..r_n) |r| for (0..rt.topk) |s| {
        const le = picks[r * rt.slots + s] - first_e;
        if (le >= 0 and le < local_e) e_cnt[@intCast(le)] += 1;
    };
    var p_acc: i32 = 0;
    var g_acc: i32 = 0;
    var g_off: [512]i32 = @splat(0);
    for (0..local_e) |le| {
        e_cur[le] = p_acc;
        g_off[le] = g_acc;
        p_acc += e_cnt[le];
        g_acc += (e_cnt[le] + 31) >> 5;
    }
    o.n_act = .{ g_acc, p_acc };
    for (0..local_e) |le| {
        const c = e_cnt[le];
        var g: i32 = 0;
        while (g * 32 < c) : (g += 1) {
            const m = @min(32, c - g * 32);
            o.exp_grp[@intCast(g_off[le] + g)] = @intCast((le << 22) | (@as(usize, @intCast(m)) << 16) | @as(usize, @intCast(e_cur[le] + g * 32)));
        }
    }
    for (0..r_n) |ri| {
        const r = if (rev) r_n - 1 - ri else ri;
        var rc: usize = 0;
        for (0..rt.topk) |s| {
            const le = picks[r * rt.slots + s] - first_e;
            if (le >= 0 and le < local_e) {
                const pair = e_cur[@intCast(le)];
                e_cur[@intCast(le)] += 1;
                o.active[@intCast(pair)] = @intCast((r << 14) | (s << 10) | @as(usize, @intCast(le)));
                o.row_list[r * rt.slots + rc] = pair;
                rc += 1;
            }
        }
        o.row_list[r * rt.slots + rc] = -1;
    }
    return o;
}

/// Mirror of fn_route_topk_compact_1_fast (R = 1: the compaction scans lane k's pick) and
/// fn_route_topk_compact_mr_fast (R = 2..16: sub-group r's picks in SLM, then fn_moe_compact_fast's masks).
fn routeFused(logits: []const f32, r_n: usize, rt: Route, first_e: i32, local_e: usize, rows: []RowPick) Compact {
    for (0..r_n) |r| rows[r] = topkFused(logits[r * (rt.experts + 1) ..][0 .. rt.experts + 1], rt);
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..16) |lane| {
            if (lane >= rt.topk) continue;
            const le = rows[0].pick[lane] - first_e;
            if (le >= 0 and le < local_e) {
                o.active[rc] = @intCast((lane << 10) | @as(usize, @intCast(le)));
                o.exp_grp[rc] = @intCast((@as(usize, @intCast(le)) << 22) | (1 << 16) | rc);
                o.row_list[rc] = @intCast(rc);
                rc += 1;
            }
        }
        o.row_list[rc] = -1;
        o.n_act = .{ @intCast(rc), @intCast(rc) };
        return o;
    }
    var spick: [16 * 10]i32 = undefined;
    for (0..r_n) |r| for (0..rt.topk) |lane| {
        spick[r * rt.topk + lane] = rows[r].pick[lane];
    };
    var emask: [512]u32 = @splat(0);
    var rmask: [16]u32 = @splat(0);
    for (0..r_n * rt.topk) |tid| {
        const pr = tid / rt.topk;
        const ps = tid % rt.topk;
        const le = spick[pr * rt.topk + ps] - first_e;
        if (le >= 0 and le < local_e) {
            emask[@intCast(le)] |= @as(u32, 1) << @intCast(pr);
            rmask[pr] |= @as(u32, 1) << @intCast(ps);
        }
    }
    var estart: [512]i32 = @splat(0);
    var p0: i32 = 0;
    var g0: i32 = 0;
    for (0..rt.experts) |e| { // 256 threads own ascending runs of FN_E_PER experts; the scans visit them in order
        const c: i32 = if (e < local_e) @popCount(emask[e]) else 0;
        if (c > 0) {
            o.exp_grp[@intCast(g0)] = @intCast((e << 22) | (@as(usize, @intCast(c)) << 16) | @as(usize, @intCast(p0)));
            estart[e] = p0;
            p0 += c;
            g0 += 1;
        }
    }
    o.n_act = .{ g0, p0 };
    for (0..r_n * rt.topk) |tid| {
        const pr = tid / rt.topk;
        const ps = tid % rt.topk;
        const le = spick[pr * rt.topk + ps] - first_e;
        if (le >= 0 and le < local_e) {
            const lu: usize = @intCast(le);
            const pair = estart[lu] + @as(i32, @popCount(emask[lu] & ((@as(u32, 1) << @intCast(pr)) - 1)));
            o.active[@intCast(pair)] = @intCast((pr << 14) | (ps << 10) | lu);
            o.row_list[pr * rt.slots + @popCount(rmask[pr] & ((@as(u32, 1) << @intCast(ps)) - 1))] = pair;
        }
    }
    for (0..r_n) |r| o.row_list[r * rt.slots + @popCount(rmask[r])] = -1;
    return o;
}

const RouterPattern = enum { random, all_equal, quantized, spikes, tied_tops };

fn fillRouterRow(row: []f32, rt: Route, pat: RouterPattern, rng: *Rng) void {
    const e_n = rt.experts;
    switch (pat) {
        .random => for (row[0..e_n]) |*x| {
            x.* = rng.uniform(-4.0, 4.0);
        },
        .all_equal => @memset(row[0..e_n], 0.25),
        .quantized => for (row[0..e_n]) |*x| {
            x.* = @round(rng.uniform(-1.0, 1.0) * 4.0) / 4.0;
        },
        .spikes => {
            for (row[0..e_n]) |*x| x.* = rng.uniform(-1.0, 0.0);
            for (0..rt.topk) |k| row[rng.below(e_n)] = if (k % 3 == 0) 12.0 else 10.0 + rng.uniform(0.0, 1.0);
        },
        .tied_tops => {
            for (row[0..e_n]) |*x| x.* = rng.uniform(-2.0, 1.0);
            // 2 * topk experts share the top value, spread over every sub-group and lane
            for (0..2 * rt.topk) |k| row[(k * 37 + rng.below(16)) % e_n] = 3.5;
        },
    }
    row[e_n] = rng.uniform(-3.0, 3.0);
}

test "xpu fuse step: fused top-k + compaction equals fn_route_topk + fn_moe_compact (ties, spikes, random)" {
    var rng: Rng = .{ .s = 0x70_9c07 };
    var cases: usize = 0;
    for ([_]Route{ .{ .experts = 256, .topk = 8, .slots = 9 }, .{ .experts = 512, .topk = 10, .slots = 11 } }) |rt| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const local_e = rt.experts / tp;
            for (0..tp) |rk| {
                const first_e: i32 = @intCast(rk * local_e);
                for (1..17) |r_n| {
                    for (std.enums.values(RouterPattern)) |pat| {
                        var logits: [16 * 513]f32 = undefined;
                        for (0..r_n) |r| fillRouterRow(logits[r * (rt.experts + 1) ..][0 .. rt.experts + 1], rt, pat, &rng);
                        var fused_rows: [16]RowPick = undefined;
                        const b = routeFused(&logits, r_n, rt, first_e, local_e, &fused_rows);
                        var picks: [16 * 11]i32 = @splat(0);
                        for (0..r_n) |r| {
                            const a_row = topkStock(logits[r * (rt.experts + 1) ..][0 .. rt.experts + 1], rt);
                            // PICK and WTS (all slots and the shared expert) bit for bit
                            try t.expectEqualSlices(i32, a_row.pick[0..rt.slots], fused_rows[r].pick[0..rt.slots]);
                            try t.expectEqualSlices(u32, a_row.wts[0..rt.slots], fused_rows[r].wts[0..rt.slots]);
                            @memcpy(picks[r * rt.slots ..][0..rt.slots], a_row.pick[0..rt.slots]);
                        }
                        const a = compactStock(&picks, r_n, rt, first_e, local_e, pat == .quantized);
                        try t.expectEqual(a.n_act, b.n_act);
                        const groups: usize = @intCast(a.n_act[0]);
                        try t.expectEqualSlices(i32, a.exp_grp[0..groups], b.exp_grp[0..groups]);
                        if (r_n == 1) {
                            const pairs: usize = @intCast(a.n_act[1]);
                            try t.expectEqualSlices(i32, a.active[0..pairs], b.active[0..pairs]);
                            try t.expectEqualSlices(i32, a.row_list[0 .. pairs + 1], b.row_list[0 .. pairs + 1]);
                        }
                        for (0..r_n) |r| {
                            var c: usize = 0;
                            while (true) : (c += 1) {
                                const pa = a.row_list[r * rt.slots + c];
                                const pb = b.row_list[r * rt.slots + c];
                                try t.expectEqual(pa < 0, pb < 0);
                                if (pa < 0) break;
                                // the same (row, slot, local expert) in the same slot order
                                try t.expectEqual(a.active[@intCast(pa)], b.active[@intCast(pb)]);
                            }
                        }
                        for (0..groups) |g| {
                            const eg = b.exp_grp[g];
                            const m: usize = @intCast((eg >> 16) & 0x3F);
                            const p_0: usize = @intCast(eg & 0xFFFF);
                            try t.expect(m <= 16);
                            for (p_0..p_0 + m) |p| try t.expectEqual(eg >> 22, b.active[p] & 0x3FF);
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    std.debug.print("xpu fuse step topk+compact: {d} cases (R 1..16, TP 1/2/4, 5 router patterns) equal fn_route_topk + fn_moe_compact\n", .{cases});
}

// ---- MoE down + shared down + combine ----

/// The MoE mirror's shape: the model's experts and top-k with the kernels' partitions at load batch `qb`
/// (FN_D = 512 * QB, FN_MOE_W = 128 * QB). Weights are hashed, so the shapes need no tensors.
const MoeShape = struct {
    rt: Route,
    qb: usize,
    sh_ks: usize, // qmvPlan(sh_w, FN_D).ks of the shared down
    sh_gps: usize, // groups per shared partial
    fn d(s: MoeShape) usize {
        return 512 * s.qb;
    }
    fn dTiles(s: MoeShape) usize {
        return s.d() / 16;
    }
    fn moeW(s: MoeShape) usize {
        return 128 * s.qb;
    }
    fn moeGroups(s: MoeShape) usize {
        return 4 * s.qb;
    }
    fn shK(s: MoeShape) usize {
        return s.sh_ks * s.sh_gps * 32;
    }
};

const md_ks: usize = 4; // MD_KS

/// A Q4-G32 matrix in the 16-column tile layout: nibble, scale and bias of (tile group, lane) hashed from a seed.
const Q4Gen = struct {
    seed: u64,
    fn h(g: Q4Gen, tg: usize, l: usize, kk: usize) u64 {
        return mix(g.seed ^ (@as(u64, tg) << 24) ^ (@as(u64, l) << 8) ^ @as(u64, kk));
    }
    fn nib(g: Q4Gen, tg: usize, l: usize, kk: usize) u32 {
        return @intCast(g.h(tg, l, kk) & 15);
    }
    fn scale(g: Q4Gen, tg: usize, l: usize) f32 {
        return bf(toBf(0.002 + 0.01 * @as(f32, @floatFromInt(g.h(tg, l, 64) & 1023)) / 1024.0));
    }
    fn bias(g: Q4Gen, tg: usize, l: usize) f32 {
        return bf(toBf(-0.08 + 0.16 * @as(f32, @floatFromInt(g.h(tg, l, 65) & 1023)) / 1024.0));
    }
};

/// One sub-group's q4_run1 / q4_runn / Q4_RUN_MR chain for lane `l` of the tile at group base `tgb`: groups
/// g0 .. g0 + n of bf16 row `x`, q = fma(xs, bias - 128 * scale, fma(dot, scale, q)) in ascending group order.
fn q4Chain(q_in: f32, w: Q4Gen, tgb: usize, l: usize, x: []const u16, g0: usize, n: usize) f32 {
    var q = q_in;
    for (g0..g0 + n) |g| {
        var dot: f32 = 0.0;
        var xs: f32 = 0.0;
        for (0..32) |kk| {
            const xv = bf(x[g * 32 + kk]);
            dot += xv * @as(f32, @floatFromInt(128 + w.nib(tgb + g, l, kk)));
            xs += xv;
        }
        const sc = w.scale(tgb + g, l);
        const ba = @mulAdd(f32, -128.0, sc, w.bias(tgb + g, l));
        q = @mulAdd(f32, xs, ba, @mulAdd(f32, dot, sc, q));
    }
    return q;
}

/// Left fold over sub-group partials: ((p0 + p1) + p2) + ...
fn fold(p: []const f32) f32 {
    var s = p[0];
    for (p[1..]) |x| s += x;
    return s;
}

/// The window the MoE kernels see: R rows of PICK/WTS, the compaction, and the activations the up kernels wrote.
const MoeWin = struct {
    r_n: usize,
    rows: [16]RowPick,
    cp: Compact,
    moe_act: []u16, // [pairs, moe_w]: pair p holds the SwiGLU of (its row, its expert)
    sh_act: []u16, // [R, sh_k]

    /// Rows `row0 .. row0 + r_n` of `logits` as one launch: MOE_ACT pair p is the hashed stand-in of
    /// fn_moe_up_*'s output for (window row ACTIVE[p] >> 14, expert ACTIVE[p] & 0x3FF), keyed by the global row.
    fn init(gpa: std.mem.Allocator, ms: MoeShape, logits: []const f32, row0: usize, r_n: usize, first_e: i32, local_e: usize, seed: u64) !MoeWin {
        var w: MoeWin = .{ .r_n = r_n, .rows = undefined, .cp = undefined, .moe_act = undefined, .sh_act = undefined };
        w.cp = routeFused(logits[row0 * (ms.rt.experts + 1) ..], r_n, ms.rt, first_e, local_e, &w.rows);
        const pairs: usize = @intCast(w.cp.n_act[1]);
        w.moe_act = try gpa.alloc(u16, @max(pairs, 1) * ms.moeW());
        for (0..pairs) |p| {
            const pk = w.cp.active[p];
            const row: usize = @intCast((pk >> 14) & 0x3FFF);
            const le: usize = @intCast(pk & 0x3FF);
            for (0..ms.moeW()) |col| w.moe_act[p * ms.moeW() + col] = toBf(@as(f32, @floatFromInt(@as(i64, @intCast(mix(seed ^ ((row0 + row) << 40) ^ (le << 20) ^ col) & 0xFFF)) - 2048)) / 1024.0);
        }
        w.sh_act = try gpa.alloc(u16, r_n * ms.shK());
        for (0..r_n) |r| for (0..ms.shK()) |col| {
            w.sh_act[r * ms.shK() + col] = toBf(@as(f32, @floatFromInt(@as(i64, @intCast(mix(seed ^ 0x5a5a ^ ((row0 + r) << 40) ^ col) & 0xFFF)) - 2048)) / 1024.0);
        };
        return w;
    }

    fn deinit(w: MoeWin, gpa: std.mem.Allocator) void {
        gpa.free(w.moe_act);
        gpa.free(w.sh_act);
    }

    fn wt(w: *const MoeWin, r: usize, slot: usize) f32 {
        return @bitCast(w.rows[r].wts[slot]);
    }
};

const MoeW = struct { down: Q4Gen, sh_down: Q4Gen };

/// Mirror of fn_moe_down_{1_fast,mr} + fn_qmv{1,16}_f32_fast (shared down) + fn_moe_combine_fast: OUT [R, cols].
fn moeUnfused(ms: MoeShape, mw: MoeW, w: *const MoeWin, cols: []const usize, out: []f32) void {
    const slots = ms.rt.slots;
    const sh_groups = ms.shK() / 32;
    for (cols, 0..) |col, ci| {
        const nb = col / 16;
        const l = col % 16;
        for (0..w.r_n) |r| {
            var total: f32 = 0.0;
            for (0..ms.rt.topk) |c| {
                const pair = w.cp.row_list[r * slots + c];
                if (pair < 0) break;
                const pu: usize = @intCast(pair);
                const le: usize = @intCast(w.cp.active[pu] & 0x3FF);
                const slot: usize = @intCast((w.cp.active[pu] >> 10) & 0xF);
                // MOE_DOWN[pair][col]: fn_moe_down_* (4-way split-K, QB groups a sub-group, left fold)
                var kp: [4]f32 = undefined;
                const tgb = (le * ms.dTiles() + nb) * ms.moeGroups();
                for (0..md_ks) |ks| kp[ks] = q4Chain(0.0, mw.down, tgb, l, w.moe_act[pu * ms.moeW() ..][0..ms.moeW()], ks * ms.qb, ms.qb);
                total = @mulAdd(f32, fold(&kp), w.wt(r, slot), total);
            }
            // SH_OUT[r][col]: the generic linear's ks partials of gps groups
            var sp: [8]f32 = undefined;
            for (0..ms.sh_ks) |p| sp[p] = q4Chain(0.0, mw.sh_down, nb * sh_groups, l, w.sh_act[r * ms.shK() ..][0..ms.shK()], p * ms.sh_gps, ms.sh_gps);
            total = @mulAdd(f32, fold(sp[0..ms.sh_ks]), w.wt(r, ms.rt.topk), total);
            out[r * cols.len + ci] = total;
        }
    }
}

/// combine_row of fn_fuse_fast.cl: per-pair partials kp [pair][MD_KS], shared partials shp [p][R].
fn combineRow(ms: MoeShape, w: *const MoeWin, kp: []const [4]f32, shp: []const [16]f32, r: usize) f32 {
    var total: f32 = 0.0;
    for (0..ms.rt.topk) |c| {
        const pair = w.cp.row_list[r * ms.rt.slots + c];
        if (pair < 0) break;
        const pu: usize = @intCast(pair);
        const slot: usize = @intCast((w.cp.active[pu] >> 10) & 0xF);
        total = @mulAdd(f32, fold(&kp[pu]), w.wt(r, slot), total);
    }
    var sp: [8]f32 = undefined;
    for (0..ms.sh_ks) |p| sp[p] = shp[p][r];
    return @mulAdd(f32, fold(sp[0..ms.sh_ks]), w.wt(r, ms.rt.topk), total);
}

/// Mirror of fn_moe_down_combine_1_fast (R = 1: sub-group set p < FN_TOPK runs pair p, set FN_TOPK the shared
/// partials ks, ks + 4) and fn_moe_down_combine_mr_fast (8 sets take EXP_GRP groups set, set + 8, ...; sub-group
/// 31 - p runs shared partial p for every row).
fn moeFusedDownCombine(ms: MoeShape, mw: MoeW, w: *const MoeWin, cols: []const usize, out: []f32) void {
    const sh_groups = ms.shK() / 32;
    var kp: [160][4]f32 = undefined;
    var shp: [8][16]f32 = undefined;
    for (cols, 0..) |col, ci| {
        const nb = col / 16;
        const l = col % 16;
        if (w.r_n == 1) {
            const n: usize = @intCast(w.cp.n_act[1]);
            for (0..ms.rt.topk) |set| {
                if (set >= n) continue;
                const le: usize = @intCast(w.cp.active[set] & 0x3FF);
                const tgb = (le * ms.dTiles() + nb) * ms.moeGroups();
                for (0..md_ks) |ks| kp[set][ks] = q4Chain(0.0, mw.down, tgb, l, w.moe_act[set * ms.moeW() ..][0..ms.moeW()], ks * ms.qb, ms.qb);
            }
            for (0..md_ks) |ks| {
                var p = ks;
                while (p < ms.sh_ks) : (p += md_ks) shp[p][0] = q4Chain(0.0, mw.sh_down, nb * sh_groups, l, w.sh_act[0..ms.shK()], p * ms.sh_gps, ms.sh_gps);
            }
        } else {
            for (0..32) |sg| {
                const sp = 31 - sg;
                if (sp < ms.sh_ks) for (0..w.r_n) |r| {
                    shp[sp][r] = q4Chain(0.0, mw.sh_down, nb * sh_groups, l, w.sh_act[r * ms.shK() ..][0..ms.shK()], sp * ms.sh_gps, ms.sh_gps);
                };
            }
            const ng: usize = @intCast(w.cp.n_act[0]);
            for (0..8) |set| {
                var gi = set;
                while (gi < ng) : (gi += 8) {
                    const grp: u32 = @bitCast(w.cp.exp_grp[gi]);
                    const le: usize = (grp >> 22) & 0x1FF;
                    const m: usize = (grp >> 16) & 0x3F;
                    const p0: usize = grp & 0xFFFF;
                    const tgb = (le * ms.dTiles() + nb) * ms.moeGroups();
                    for (0..md_ks) |ks| for (0..m) |r| {
                        kp[p0 + r][ks] = q4Chain(0.0, mw.down, tgb, l, w.moe_act[(p0 + r) * ms.moeW() ..][0..ms.moeW()], ks * ms.qb, ms.qb);
                    };
                }
            }
        }
        for (0..w.r_n) |r| out[r * cols.len + ci] = combineRow(ms, w, &kp, &shp, r);
    }
}

test "xpu fuse step: fused MoE down + combine gives each row the same bits at R = 1 and in a 2..16-row window" {
    const gpa = t.allocator;
    var rng: Rng = .{ .s = 0xd0_3c0b };
    // the shared down's split-K of the real shapes: qmvPlan(sh_w, D) at TP 1, 2, 4 (35B: 8/4/2 of 2 groups;
    // 125B: 4/2/1 of 5 groups) fits the kernels' QMV_KS_MAX = 8 partials
    for ([_][2]usize{ .{ 2048, 512 }, .{ 2560, 640 } }) |dm| for ([_]usize{ 1, 2, 4 }) |tp| {
        const plan = q4f.qmvPlan(dm[1] / tp, dm[0]);
        try t.expect(plan.ks <= 8 and (dm[1] / tp / 32) % plan.ks == 0);
    };
    try t.expectEqual(@as(u32, 576), st.fuseWgDownCombine1(8));
    try t.expectEqual(@as(u32, 704), st.fuseWgDownCombine1(10));
    // (route, QB, shared ks, shared gps): both models' top-k, every shared partition of the table above
    const shapes = [_]MoeShape{
        .{ .rt = .{ .experts = 256, .topk = 8, .slots = 9 }, .qb = 1, .sh_ks = 8, .sh_gps = 2 },
        .{ .rt = .{ .experts = 256, .topk = 8, .slots = 9 }, .qb = 1, .sh_ks = 4, .sh_gps = 2 },
        .{ .rt = .{ .experts = 256, .topk = 8, .slots = 9 }, .qb = 2, .sh_ks = 2, .sh_gps = 2 },
        .{ .rt = .{ .experts = 512, .topk = 10, .slots = 11 }, .qb = 1, .sh_ks = 4, .sh_gps = 5 },
        .{ .rt = .{ .experts = 512, .topk = 10, .slots = 11 }, .qb = 1, .sh_ks = 2, .sh_gps = 5 },
        .{ .rt = .{ .experts = 512, .topk = 10, .slots = 11 }, .qb = 1, .sh_ks = 1, .sh_gps = 5 },
    };
    var checked: usize = 0;
    for (shapes, 0..) |ms, si| {
        const mw: MoeW = .{ .down = .{ .seed = 0x0d0e + si }, .sh_down = .{ .seed = 0x5d0e + si } };
        // columns: the first, a middle and the last tile of FN_D
        const cols = [_]usize{ 0, 5, 15, ms.d() / 2 + 3, ms.d() - 16, ms.d() - 1 };
        for ([_]usize{ 1, 2 }) |tp| {
            const local_e = ms.rt.experts / tp;
            const first_e: i32 = @intCast((tp - 1) * local_e);
            for ([_]usize{ 2, 5, 8, 16 }) |r_n| {
                for ([_]RouterPattern{ .random, .tied_tops }) |pat| {
                    var logits: [16 * 513]f32 = undefined;
                    for (0..r_n) |r| fillRouterRow(logits[r * (ms.rt.experts + 1) ..][0 .. ms.rt.experts + 1], ms.rt, pat, &rng);
                    // rows 0 .. r_n - 1 repeat expert picks across rows half of the time (shared experts in a window)
                    if (pat == .random and r_n > 2) @memcpy(logits[(ms.rt.experts + 1) .. 2 * (ms.rt.experts + 1)], logits[0 .. ms.rt.experts + 1]);
                    const seed = rng.next();
                    const win = try MoeWin.init(gpa, ms, &logits, 0, r_n, first_e, local_e, seed);
                    defer win.deinit(gpa);
                    var mr_fused: [16 * cols.len]f32 = undefined;
                    var mr_ref: [16 * cols.len]f32 = undefined;
                    moeFusedDownCombine(ms, mw, &win, &cols, &mr_fused);
                    moeUnfused(ms, mw, &win, &cols, &mr_ref);
                    try expectBitsF32(mr_ref[0 .. r_n * cols.len], mr_fused[0 .. r_n * cols.len]);
                    for (0..r_n) |r| {
                        const one = try MoeWin.init(gpa, ms, &logits, r, 1, first_e, local_e, seed);
                        defer one.deinit(gpa);
                        var r1_fused: [cols.len]f32 = undefined;
                        var r1_ref: [cols.len]f32 = undefined;
                        moeFusedDownCombine(ms, mw, &one, &cols, &r1_fused);
                        moeUnfused(ms, mw, &one, &cols, &r1_ref);
                        try expectBitsF32(&r1_ref, &r1_fused);
                        // row r alone equals row r of the window
                        try expectBitsF32(mr_fused[r * cols.len ..][0..cols.len], &r1_fused);
                        checked += 1;
                    }
                }
            }
        }
    }
    std.debug.print("xpu fuse step moe down+combine: {d} rows, R=1 == R=2..16 window == unfused fast path, max_abs_err=0\n", .{checked});
}
