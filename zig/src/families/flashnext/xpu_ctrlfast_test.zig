//! Host checks of the XPU_FAST_CTRL=1 control kernels (zig/kernels/xpu/flashnext/fn_ctrl_fast.cl) against the stock
//! kernels, on CPU mirrors of both:
//! - the 4-launch 16-partition QSA select (fn_qsa_fast_hist/collect/refine/emit) returns the same 2052 IDS, NKR and
//!   SPR as fn_qsa_select, bit for bit;
//! - fn_gdn_step_fused_1 (fma) keeps the f32 state and readout within 1e-4 of fn_gdn_front + fn_gdn_rows +
//!   fn_gdn_norm + fn_shift_window, the conv window bit for bit, and GDN_OUT within 1e-4 or its bf16 roundings;
//! - fn_moe_compact_fast gives every (row, slot) the same expert and slot order as fn_moe_compact for R = 1..16.
const std = @import("std");
const t = std.testing;

const qsa_top: usize = 512;
const qsa_ratio: usize = 4;
const qsa_idw: usize = qsa_top * qsa_ratio + qsa_ratio; // 2052
const qsa_parts: usize = 16; // QSA_P
const qsa_bins: usize = 2048; // QSA_NB
const qsa_seg: usize = 4096; // QSA_SEG
const wg: usize = 256;

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s +%= 0x9E3779B97F4A7C15;
        var z = r.s;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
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

fn orderKey(v: f32) u32 {
    const bits: u32 = @bitCast(v);
    return if (bits & 0x80000000 != 0) ~bits else bits | 0x80000000;
}

/// qsa_bin in fn_ctrl_fast.cl.
fn coarseBin(key: u32) u32 {
    return if (key & 0x80000000 != 0) (key >> 20) & 0x7FF else 0;
}

const Sel = struct { nkr: i32, spr: i32 };

/// CPU mirror of stock fn_qsa_select for row `row` (complete = end / 4): 4 radix passes, then 256 contiguous slices.
fn stockSelect(row: []const f32, end: usize, out: []i32) Sel {
    const complete = end / qsa_ratio;
    if (complete <= qsa_top) return .{ .nkr = @intCast(end), .spr = 0 };
    var cut: u32 = 0;
    var need: i64 = qsa_top;
    for (0..4) |p| {
        const shift: u5 = @intCast(24 - 8 * p);
        var hist: [256]i64 = @splat(0);
        for (row[0..complete]) |v| {
            const k = orderKey(v);
            const keep = p == 0 or (k >> @intCast(@as(u6, shift) + 8)) == (cut >> @intCast(@as(u6, shift) + 8));
            if (keep) hist[(k >> shift) & 0xFF] += 1;
        }
        var s: i64 = 0;
        var best: u32 = 0;
        var rest = need;
        var found = false;
        var d: usize = 255;
        while (d >= 1) : (d -= 1) {
            if (s + hist[d] >= need) {
                best = @intCast(d);
                rest = need - s;
                found = true;
                break;
            }
            s += hist[d];
        }
        if (!found) {
            best = 0;
            rest = need - s;
        }
        cut |= best << shift;
        need = rest;
    }
    const per = (complete + wg - 1) / wg;
    var scan_gt: [wg]i64 = undefined;
    var scan_eq: [wg]i64 = undefined;
    for (0..wg) |th| {
        const lo = th * per;
        const hi = @min(complete, lo + per);
        var gt: i64 = 0;
        var eq: i64 = 0;
        var b = lo;
        while (b < hi) : (b += 1) {
            const k = orderKey(row[b]);
            if (k > cut) gt += 1 else if (k == cut) eq += 1;
        }
        scan_gt[th] = gt;
        scan_eq[th] = eq;
    }
    var sg_acc: i64 = 0;
    var sq_acc: i64 = 0;
    for (0..wg) |i| {
        const g0 = scan_gt[i];
        const e0 = scan_eq[i];
        scan_gt[i] = sg_acc;
        scan_eq[i] = sq_acc;
        sg_acc += g0;
        sq_acc += e0;
    }
    const high = sg_acc;
    const rem_need: i64 = @as(i64, qsa_top) - high;
    for (0..wg) |th| {
        const lo = th * per;
        const hi = @min(complete, lo + per);
        var at_gt = scan_gt[th];
        var at_eq = scan_eq[th];
        var b = lo;
        while (b < hi) : (b += 1) {
            const k = orderKey(row[b]);
            if (k > cut) {
                for (0..qsa_ratio) |j| out[@as(usize, @intCast(at_gt)) * qsa_ratio + j] = @intCast(b * qsa_ratio + j);
                at_gt += 1;
            } else if (k == cut and at_eq < rem_need) {
                for (0..qsa_ratio) |j| out[@as(usize, @intCast(high + at_eq)) * qsa_ratio + j] = @intCast(b * qsa_ratio + j);
                at_eq += 1;
            }
        }
    }
    for (0..qsa_ratio) |j| {
        const tail = qsa_ratio * complete + j;
        if (tail < end) out[qsa_top * qsa_ratio + j] = @intCast(tail);
    }
    return .{ .nkr = @intCast(qsa_top * qsa_ratio + (end - qsa_ratio * complete)), .spr = 1 };
}

/// The fast select's scratch for one row (GH, CAND, CNT, WIN, META, OFF in fn_ctrl_fast.cl).
const FastScratch = struct {
    gh: []i32,
    cand: []u32,
    cs: usize,
    cnt: [qsa_parts][2]i32 = undefined,
    win: u32 = 0,
    above: i32 = 0,
    cut: u32 = 0,
    high: i32 = 0,
    rem: i32 = 0,
    offs: [qsa_parts][2]i32 = undefined,

    fn init(gpa: std.mem.Allocator, nb: usize) !FastScratch {
        const cs = (nb + qsa_parts - 1) / qsa_parts;
        const gh = try gpa.alloc(i32, qsa_bins);
        @memset(gh, 0);
        const cand = try gpa.alloc(u32, qsa_parts * cs);
        @memset(cand, 0xA5A5A5A5);
        return .{ .gh = gh, .cand = cand, .cs = cs };
    }

    fn deinit(f: *FastScratch, gpa: std.mem.Allocator) void {
        gpa.free(f.gh);
        gpa.free(f.cand);
    }
};

fn chunkRange(complete: usize, p: usize) [2]usize {
    const clen = (complete + qsa_parts - 1) / qsa_parts;
    const lo = @min(complete, p * clen);
    return .{ lo, @min(complete, lo + clen) };
}

/// qsa_chunk_of: the last partition whose candidate prefix is <= j.
fn chunkOf(cpre: *const [qsa_parts + 1]i32, j: i32) usize {
    var p: usize = 0;
    if (cpre[p + 8] <= j) p += 8;
    if (cpre[p + 4] <= j) p += 4;
    if (cpre[p + 2] <= j) p += 2;
    if (cpre[p + 1] <= j) p += 1;
    return p;
}

/// CPU mirror of fn_qsa_fast_hist + fn_qsa_fast_collect + fn_qsa_fast_refine + fn_qsa_fast_emit for one row.
fn fastSelect(row: []const f32, end: usize, f: *FastScratch, out: []i32) !Sel {
    const complete = end / qsa_ratio;
    if (complete <= qsa_top) return .{ .nkr = @intCast(end), .spr = 0 };

    // fn_qsa_fast_hist: each partition's coarse histogram, added into GH.
    for (0..qsa_parts) |p| {
        const rg = chunkRange(complete, p);
        for (row[rg[0]..rg[1]]) |v| f.gh[coarseBin(orderKey(v))] += 1;
    }

    // fn_qsa_fast_collect: thread th owns bins 8th .. 8th + 7; `above` counts every bin above them.
    var s_t: [wg]i32 = undefined;
    for (0..wg) |th| {
        var s: i32 = 0;
        for (0..8) |i| s += f.gh[th * 8 + i];
        s_t[th] = s;
    }
    var found: usize = 0;
    var suffix: i32 = 0;
    var th_i: usize = wg;
    while (th_i > 0) {
        th_i -= 1;
        var above = suffix;
        var i: usize = 8;
        while (i > 0) {
            i -= 1;
            const v = f.gh[th_i * 8 + i];
            if (above < qsa_top and above + v >= qsa_top) {
                f.win = @intCast(th_i * 8 + i);
                f.above = above;
                found += 1;
            }
            above += v;
        }
        suffix += s_t[th_i];
    }
    try t.expectEqual(@as(usize, 1), found);
    for (0..qsa_parts) |p| {
        const rg = chunkRange(complete, p);
        var gt1: i32 = 0;
        var n: usize = 0;
        // Candidates land in any order (one SLM atomic per subgroup): store each 256-tile back to front.
        var b0 = rg[0];
        while (b0 < rg[1]) : (b0 += wg) {
            const b1 = @min(rg[1], b0 + wg);
            var b = b1;
            while (b > b0) {
                b -= 1;
                const key = orderKey(row[b]);
                const h = coarseBin(key);
                if (h > f.win) gt1 += 1;
                if (h == f.win) {
                    try t.expect(n < f.cs);
                    f.cand[p * f.cs + n] = key;
                    n += 1;
                }
            }
        }
        f.cnt[p] = .{ gt1, @intCast(n) };
    }

    // fn_qsa_fast_refine: radix select of the (512 - above)-th largest candidate, then per-partition offsets.
    var cpre: [qsa_parts + 1]i32 = undefined;
    cpre[0] = 0;
    for (0..qsa_parts) |p| cpre[p + 1] = cpre[p] + f.cnt[p][1];
    const n_cand = cpre[qsa_parts];
    var cut: u32 = if (f.win != 0) (0x800 | f.win) << 20 else 0;
    var need: i32 = @as(i32, qsa_top) - f.above;
    const passes: usize = if (f.win != 0) 3 else 4;
    for (0..passes) |pass| {
        const sh: u5 = if (f.win != 0) (if (pass == 0) 12 else if (pass == 1) 4 else 0) else @intCast(24 - 8 * pass);
        const wd: u6 = if (f.win != 0 and pass == 2) 4 else 8;
        const dmask: u32 = (@as(u32, 1) << @intCast(wd)) - 1;
        const top_bit: u6 = @as(u6, sh) + wd;
        var hist: [256]i32 = @splat(0);
        var j: i32 = 0;
        while (j < n_cand) : (j += 1) {
            const pc = chunkOf(&cpre, j);
            const key = f.cand[pc * f.cs + @as(usize, @intCast(j - cpre[pc]))];
            const act = top_bit >= 32 or (key >> @intCast(top_bit)) == (cut >> @intCast(top_bit));
            if (act) hist[(key >> sh) & dmask] += 1;
        }
        var hits: usize = 0;
        var cut_s: u32 = 0;
        var need_s: i32 = 0;
        for (0..256) |d| {
            var ab: i32 = 0;
            for (d + 1..256) |e| ab += hist[e];
            if (ab < need and ab + hist[d] >= need) {
                cut_s = cut | (@as(u32, @intCast(d)) << sh);
                need_s = need - ab;
                hits += 1;
            }
        }
        try t.expectEqual(@as(usize, 1), hits);
        cut = cut_s;
        need = need_s;
    }
    f.cut = cut;
    f.rem = need;
    f.high = @as(i32, qsa_top) - need;
    var gtc: [qsa_parts]i32 = @splat(0);
    var eqc: [qsa_parts]i32 = @splat(0);
    var j: i32 = 0;
    while (j < n_cand) : (j += 1) {
        const pc = chunkOf(&cpre, j);
        const key = f.cand[pc * f.cs + @as(usize, @intCast(j - cpre[pc]))];
        if (key > cut) gtc[pc] += 1;
        if (key == cut) eqc[pc] += 1;
    }
    var ex_g: i32 = 0;
    var ex_e: i32 = 0;
    for (0..qsa_parts) |p| {
        f.offs[p] = .{ ex_g, ex_e };
        ex_g += f.cnt[p][0] + gtc[p];
        ex_e += eqc[p];
    }
    try t.expectEqual(f.high, ex_g);
    try t.expect(ex_e >= f.rem);
    @memset(f.gh, 0);

    // fn_qsa_fast_emit: per partition, 4096-key segments, packed (above | at << 16) exclusive counts.
    for (0..qsa_parts) |p| {
        const rg = chunkRange(complete, p);
        var gt_at = f.offs[p][0];
        var eq_at = f.offs[p][1];
        var seg = rg[0];
        while (seg < rg[1]) : (seg += qsa_seg) {
            const seg_hi = @min(rg[1], seg + qsa_seg);
            var o: i32 = 0;
            for (seg..seg_hi) |b| {
                const k = orderKey(row[b]);
                const ids = [_]i32{ @intCast(4 * b), @intCast(4 * b + 1), @intCast(4 * b + 2), @intCast(4 * b + 3) };
                if (k > cut) {
                    const at: usize = @intCast(gt_at + (o & 0xFFFF));
                    @memcpy(out[at * 4 ..][0..4], &ids);
                    o += 1;
                } else if (k == cut) {
                    const e = eq_at + (o >> 16);
                    if (e < f.rem) {
                        const at: usize = @intCast(f.high + e);
                        @memcpy(out[at * 4 ..][0..4], &ids);
                    }
                    o += 0x10000;
                }
            }
            gt_at += o & 0xFFFF;
            eq_at += o >> 16;
        }
    }
    for (0..qsa_ratio) |jj| {
        const tail = qsa_ratio * complete + jj;
        if (tail < end) out[qsa_top * qsa_ratio + jj] = @intCast(tail);
    }
    return .{ .nkr = @intCast(qsa_top * qsa_ratio + (end - qsa_ratio * complete)), .spr = 1 };
}

const Pattern = enum { zero, equal, border_ties, ascending, descending, random, quantized, one_bin, spikes, mixed_sign };

fn fillRow(row: []f32, complete: usize, pat: Pattern, rng: *Rng) void {
    for (row, 0..) |*v, b| {
        v.* = switch (pat) {
            .zero => 0.0,
            .equal => 1.5,
            // 300 clear winners, then 4000 copies of one score straddling the 512th place, the rest below
            .border_ties => if (b % 97 == 3 and b / 97 < 300) 100.0 + @as(f32, @floatFromInt(b)) else if (rng.below(complete) < 4000) 7.25 else rng.uniform(0.0, 7.0),
            .ascending => @as(f32, @floatFromInt(b)) * 0.001,
            .descending => @as(f32, @floatFromInt(complete -| b)) * 0.001,
            .random => rng.uniform(0.0, 64.0),
            .quantized => @as(f32, @floatFromInt(rng.below(40))) * 0.25,
            // every score in [1, 1.125): one coarse bin, all deciding bits below bit 20
            .one_bin => 1.0 + rng.uniform(0.0, 0.125),
            .spikes => if (rng.below(64) == 0) rng.uniform(1.0, 1000.0) else 0.0,
            .mixed_sign => switch (rng.below(8)) {
                0 => -0.0,
                1 => 0.0,
                2 => -rng.uniform(0.0, 3.0),
                3 => @bitCast(@as(u32, @intCast(rng.below(0x7FFFFF) + 1))), // denormal
                4 => std.math.inf(f32),
                else => rng.uniform(-1.0, 1.0),
            },
        };
    }
}

test "xpu fast ctrl: 16-partition QSA select equals fn_qsa_select bit for bit" {
    const gpa = t.allocator;
    const completes = [_]usize{ 513, 1024, 10240, 31744, 65535 };
    const nb: usize = 65536; // XPU_CTX=262144: nb_max = 262144 / 4
    const row = try gpa.alloc(f32, nb);
    defer gpa.free(row);
    var fs = try FastScratch.init(gpa, nb);
    defer fs.deinit(gpa);
    var want: [qsa_idw]i32 = undefined;
    var got: [qsa_idw]i32 = undefined;
    var rng: Rng = .{ .s = 0x5eed_0b70 };
    var cases: usize = 0;
    const patterns = [_]Pattern{ .zero, .equal, .border_ties, .ascending, .descending, .random, .quantized, .one_bin, .spikes, .mixed_sign };
    for (patterns) |pat| {
        for (completes) |complete| {
            for ([_]usize{ 0, 1, 3 }) |tail| {
                const end = complete * qsa_ratio + tail;
                fillRow(row[0..complete], complete, pat, &rng);
                @memset(row[complete..], -9.0); // past `complete`: never read
                @memset(&want, -7);
                @memset(&got, -7);
                const a = stockSelect(row, end, &want);
                const b = try fastSelect(row, end, &fs, &got);
                try t.expectEqual(a, b);
                t.expectEqualSlices(i32, &want, &got) catch |err| {
                    std.debug.print("QSA mismatch: pattern {s}, complete {d}, tail {d}\n", .{ @tagName(pat), complete, tail });
                    return err;
                };
                for (fs.gh) |h| try t.expectEqual(@as(i32, 0), h);
                cases += 1;
            }
        }
    }
    try t.expectEqual(@as(usize, patterns.len * completes.len * 3), cases);
}

test "xpu fast ctrl: QSA select rows with 512 or fewer complete blocks keep the dense path" {
    var fs = try FastScratch.init(t.allocator, 256);
    defer fs.deinit(t.allocator);
    var out: [qsa_idw]i32 = @splat(-7);
    const row: [256]f32 = @splat(0.5);
    for ([_]usize{ 1, 4, 2048, 2051 }) |end| {
        const a = stockSelect(&row, end, &out);
        const b = try fastSelect(&row, end, &fs, &out);
        try t.expectEqual(a, b);
        try t.expectEqual(Sel{ .nkr = @intCast(end), .spr = 0 }, b);
    }
}

// ---- Gated DeltaNet one-row step ----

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

const GdnShape = struct { nk: usize, nv: usize };

const GdnIn = struct {
    p: []u16, // [pw]
    cw: []u16, // [c, 4]
    a_log: []f32, // [nv]
    dt: []f32, // [nv]
    norm_w: []u16, // [128]
};

const GdnState = struct {
    conv: []u16, // [3, c]
    s: []f32, // [nv, 128, 128]
    out: []u16, // [nv * 128]
    o_raw: []f32, // [nv * 128] recurrence readout before its bf16 rounding
};

/// Mirror of fn_gdn_front + fn_gdn_rows + fn_gdn_norm + fn_shift_window for one row (FP_CONTRACT OFF: no fusion).
fn gdnStock(gpa: std.mem.Allocator, sh: GdnShape, in: GdnIn, x: GdnState, eps: f32) !void {
    const c_n = 2 * sh.nk * 128 + sh.nv * 128;
    const act = try gpa.alloc(f32, c_n);
    defer gpa.free(act);
    for (0..c_n) |c| {
        var acc: f32 = 0.0;
        for (0..4) |tap| {
            const xv = if (tap < 3) bf(x.conv[tap * c_n + c]) else bf(in.p[c]);
            acc += bf(in.cw[c * 4 + tap]) * xv;
        }
        act[c] = rbf(acc * sigmoid(acc));
    }
    const qn = try gpa.alloc(f32, sh.nk * 128);
    defer gpa.free(qn);
    const kn = try gpa.alloc(f32, sh.nk * 128);
    defer gpa.free(kn);
    for (0..sh.nk) |hk| {
        for (0..2) |sg| {
            const base = if (sg == 0) hk * 128 else sh.nk * 128 + hk * 128;
            var ss: f32 = 0.0;
            for (0..16) |lane| {
                var part: f32 = 0.0;
                for (0..8) |i| part += act[base + lane * 8 + i] * act[base + lane * 8 + i];
                ss += part;
            }
            var inv = rsqrt(ss + 1e-6);
            if (sg == 0) inv *= rsqrt(128.0);
            const dst = if (sg == 0) qn else kn;
            for (0..128) |i| dst[hk * 128 + i] = act[base + i] * inv;
        }
    }
    const ratio = sh.nv / sh.nk;
    for (0..sh.nv) |hv| {
        const hk = hv / ratio;
        const b = bf(in.p[c_n + sh.nv * 128 + hv]);
        const a = bf(in.p[c_n + sh.nv * 128 + sh.nv + hv]);
        const g = @exp(-@exp(in.a_log[hv]) * softplus(a + in.dt[hv]));
        const beta = rbf(sigmoid(b));
        var ys: [128]f32 = undefined;
        for (0..128) |vr| {
            const srow = x.s[(hv * 128 + vr) * 128 ..][0..128];
            var kv: f32 = 0.0;
            for (0..16) |lane| {
                var part: f32 = 0.0;
                for (0..8) |i| {
                    const col = i * 16 + lane;
                    srow[col] *= g;
                    part += srow[col] * kn[hk * 128 + col];
                }
                kv += part;
            }
            const delta = (act[2 * sh.nk * 128 + hv * 128 + vr] - kv) * beta;
            var o: f32 = 0.0;
            for (0..16) |lane| {
                var part: f32 = 0.0;
                for (0..8) |i| {
                    const col = i * 16 + lane;
                    srow[col] += kn[hk * 128 + col] * delta;
                    part += srow[col] * qn[hk * 128 + col];
                }
                o += part;
            }
            x.o_raw[hv * 128 + vr] = o;
            ys[vr] = rbf(o);
        }
        gdnNorm(sh, in, x, hv, &ys, eps);
    }
    for (0..c_n) |c| {
        x.conv[c] = x.conv[c_n + c];
        x.conv[c_n + c] = x.conv[2 * c_n + c];
        x.conv[2 * c_n + c] = in.p[c];
    }
}

/// fn_gdn_norm for value head `hv` (8 subgroup sums, added in subgroup order), shared by both mirrors.
fn gdnNorm(sh: GdnShape, in: GdnIn, x: GdnState, hv: usize, ys: *const [128]f32, eps: f32) void {
    const c_n = 2 * sh.nk * 128 + sh.nv * 128;
    var tot: f32 = 0.0;
    for (0..8) |sg| {
        var part: f32 = 0.0;
        for (0..16) |lane| part += ys[sg * 16 + lane] * ys[sg * 16 + lane];
        tot += part;
    }
    const rinv = rsqrt(tot / 128.0 + eps);
    for (0..128) |d| {
        const yn = rbf(rbf(ys[d] * rinv) * bf(in.norm_w[d]));
        const z = bf(in.p[c_n + hv * 128 + d]);
        x.out[hv * 128 + d] = toBf(rbf(yn * sigmoid(z)));
    }
}

/// Mirror of fn_gdn_step_fused_1 (inplace): work-group kh owns key head kh and value heads kh * ratio + j; fma throughout.
fn gdnFused(sh: GdnShape, in: GdnIn, x: GdnState, eps: f32) void {
    const c_n = 2 * sh.nk * 128 + sh.nv * 128;
    const ratio = sh.nv / sh.nk;
    for (0..sh.nk) |kh| {
        var xs: [256 + 128 * 3]f32 = undefined;
        var newc: [256 + 128 * 3][3]u16 = undefined;
        for (0..256 + 128 * ratio) |th| {
            const c = if (th < 128) kh * 128 + th else if (th < 256) sh.nk * 128 + kh * 128 + (th - 128) else 2 * sh.nk * 128 + kh * ratio * 128 + (th - 256);
            const c0 = x.conv[c];
            const c1 = x.conv[c_n + c];
            const c2 = x.conv[2 * c_n + c];
            const c3 = in.p[c];
            var acc = @mulAdd(f32, bf(in.cw[c * 4 + 0]), bf(c0), 0.0);
            acc = @mulAdd(f32, bf(in.cw[c * 4 + 1]), bf(c1), acc);
            acc = @mulAdd(f32, bf(in.cw[c * 4 + 2]), bf(c2), acc);
            acc = @mulAdd(f32, bf(in.cw[c * 4 + 3]), bf(c3), acc);
            xs[th] = rbf(acc * sigmoid(acc));
            newc[th] = .{ c1, c2, c3 };
        }
        // the window shift is per channel, by the channel's own thread
        for (0..256 + 128 * ratio) |th| {
            const c = if (th < 128) kh * 128 + th else if (th < 256) sh.nk * 128 + kh * 128 + (th - 128) else 2 * sh.nk * 128 + kh * ratio * 128 + (th - 256);
            x.conv[c] = newc[th][0];
            x.conv[c_n + c] = newc[th][1];
            x.conv[2 * c_n + c] = newc[th][2];
        }
        for (0..2) |sg| {
            var ss: f32 = 0.0;
            for (0..16) |lane| {
                var part: f32 = 0.0;
                for (0..8) |i| part = @mulAdd(f32, xs[sg * 128 + lane * 8 + i], xs[sg * 128 + lane * 8 + i], part);
                ss += part;
            }
            var inv = rsqrt(ss + 1e-6);
            if (sg == 0) inv *= rsqrt(128.0);
            for (0..128) |i| xs[sg * 128 + i] *= inv;
        }
        for (0..ratio) |j| {
            const h = kh * ratio + j;
            const b = bf(in.p[c_n + sh.nv * 128 + h]);
            const a = bf(in.p[c_n + sh.nv * 128 + sh.nv + h]);
            const g = @exp(-@exp(in.a_log[h]) * softplus(a + in.dt[h]));
            const beta = rbf(sigmoid(b));
            var ys: [128]f32 = undefined;
            for (0..128) |vr| {
                const srow = x.s[(h * 128 + vr) * 128 ..][0..128];
                var kv: f32 = 0.0;
                for (0..16) |lane| {
                    var part: f32 = 0.0;
                    for (0..8) |i| {
                        const col = i * 16 + lane;
                        srow[col] *= g;
                        part = @mulAdd(f32, srow[col], xs[128 + col], part);
                    }
                    kv += part;
                }
                const delta = (xs[256 + j * 128 + vr] - kv) * beta;
                var o: f32 = 0.0;
                for (0..16) |lane| {
                    var part: f32 = 0.0;
                    for (0..8) |i| {
                        const col = i * 16 + lane;
                        srow[col] = @mulAdd(f32, xs[128 + col], delta, srow[col]);
                        part = @mulAdd(f32, srow[col], xs[col], part);
                    }
                    o += part;
                }
                x.o_raw[h * 128 + vr] = o;
                ys[vr] = rbf(o);
            }
            gdnNorm(sh, in, x, h, &ys, eps);
        }
    }
}

fn randBf(rng: *Rng, lo: f32, hi: f32) u16 {
    return toBf(rng.uniform(lo, hi));
}

/// One bf16 step (unit in the last place) at the magnitude of `x`.
fn bfUlp(x: f32) f32 {
    const e: u32 = @as(u32, @bitCast(@abs(x))) & 0x7F800000;
    return if (e > (7 << 23)) @bitCast(e - (7 << 23)) else std.math.floatMin(f32);
}

fn maxAbs(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

test "xpu fast ctrl: fused one-row GDN step keeps state and readout within 1e-4 of the 3-kernel GDN step" {
    const gpa = t.allocator;
    // 125B and 35B at TP=1 (value heads per key head 3 and 2) and 35B at TP=4
    for ([_]GdnShape{ .{ .nk = 16, .nv = 48 }, .{ .nk = 16, .nv = 32 }, .{ .nk = 4, .nv = 8 } }) |sh| {
        const c_n = 2 * sh.nk * 128 + sh.nv * 128;
        const pw = c_n + sh.nv * 128 + 2 * sh.nv;
        var rng: Rng = .{ .s = 0x6d0_0000 + sh.nv };
        const in: GdnIn = .{
            .p = try gpa.alloc(u16, pw),
            .cw = try gpa.alloc(u16, c_n * 4),
            .a_log = try gpa.alloc(f32, sh.nv),
            .dt = try gpa.alloc(f32, sh.nv),
            .norm_w = try gpa.alloc(u16, 128),
        };
        defer {
            gpa.free(in.p);
            gpa.free(in.cw);
            gpa.free(in.a_log);
            gpa.free(in.dt);
            gpa.free(in.norm_w);
        }
        var xs: [2]GdnState = undefined;
        for (&xs) |*x| x.* = .{
            .conv = try gpa.alloc(u16, 3 * c_n),
            .s = try gpa.alloc(f32, sh.nv * 128 * 128),
            .out = try gpa.alloc(u16, sh.nv * 128),
            .o_raw = try gpa.alloc(f32, sh.nv * 128),
        };
        defer for (&xs) |*x| {
            gpa.free(x.conv);
            gpa.free(x.s);
            gpa.free(x.out);
            gpa.free(x.o_raw);
        };
        for (in.cw) |*w| w.* = randBf(&rng, -0.6, 0.6);
        for (in.a_log, in.dt) |*al, *dt| {
            al.* = rng.uniform(-2.0, 1.0);
            dt.* = rng.uniform(-1.0, 1.0);
        }
        for (in.norm_w) |*w| w.* = randBf(&rng, 0.5, 1.5);
        for (xs[0].conv) |*c| c.* = randBf(&rng, -2.0, 2.0);
        for (xs[0].s) |*s| s.* = rng.uniform(-0.05, 0.05);
        @memcpy(xs[1].conv, xs[0].conv);
        @memcpy(xs[1].s, xs[0].s);

        var worst_state: f32 = 0.0;
        var worst_o: f32 = 0.0;
        var worst_out: f32 = 0.0;
        var flips: usize = 0; // GDN_OUT values more than 1e-4 apart
        var flips_ok: usize = 0; // ... of which within 4 bf16 steps of the larger value
        var worst_steps: f32 = 0.0;
        const out_a = try gpa.alloc(f32, sh.nv * 128);
        defer gpa.free(out_a);
        const out_b = try gpa.alloc(f32, sh.nv * 128);
        defer gpa.free(out_b);
        for (0..8) |_| { // 8 decode tokens: the state difference carries over
            for (in.p) |*p| p.* = randBf(&rng, -3.0, 3.0);
            try gdnStock(gpa, sh, in, xs[0], 1e-6);
            gdnFused(sh, in, xs[1], 1e-6);
            try t.expectEqualSlices(u16, xs[0].conv, xs[1].conv);
            worst_state = @max(worst_state, maxAbs(xs[0].s, xs[1].s));
            worst_o = @max(worst_o, maxAbs(xs[0].o_raw, xs[1].o_raw));
            for (xs[0].out, xs[1].out, out_a, out_b) |a, b, *fa, *fb| {
                fa.* = bf(a);
                fb.* = bf(b);
                const diff = @abs(bf(a) - bf(b));
                if (diff >= 1e-4) {
                    flips += 1;
                    const steps = diff / bfUlp(@max(@abs(bf(a)), @abs(bf(b))));
                    worst_steps = @max(worst_steps, steps);
                    if (steps <= 4.0) flips_ok += 1;
                }
            }
            worst_out = @max(worst_out, maxAbs(out_a, out_b));
        }
        std.debug.print("GDN fused vs 3-kernel (nk={d}, nv={d}, 8 tokens): max_abs_err state {e}, readout {e}; GDN_OUT max_abs_err {e}, {d} of {d} values 1e-4 or more apart (at most {d:.0} bf16 steps)\n", .{ sh.nk, sh.nv, worst_state, worst_o, worst_out, flips, 8 * sh.nv * 128, worst_steps });
        // The f32 recurrence (state, readout) meets 1e-4. Four bf16 roundings follow the readout (ys, y * rinv, * norm_w,
        // * sigmoid(z)); where an fma moves a value across one of their boundaries, GDN_OUT rounds a step the other way
        // there. Every other value meets 1e-4.
        try t.expect(worst_state < 1e-4);
        try t.expect(worst_o < 1e-4);
        try t.expectEqual(flips, flips_ok);
    }
}

// ---- MoE expert compaction ----

const Compact = struct {
    active: [16 * 10]i32 = @splat(-9),
    exp_grp: [16 * 10]i32 = @splat(-9),
    n_act: [2]i32 = .{ -9, -9 },
    row_list: [16 * 11]i32 = @splat(-9),
};

/// Mirror of stock fn_moe_compact for R = 1..16; `rev` runs the row threads' pair atomics last row first.
fn compactStock(picks: []const i32, r_n: usize, topk: usize, slots: usize, first_e: i32, local_e: usize, rev: bool) Compact {
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..topk) |s| {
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
    for (0..r_n) |r| for (0..topk) |s| {
        const le = picks[r * slots + s] - first_e;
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
        for (0..topk) |s| {
            const le = picks[r * slots + s] - first_e;
            if (le >= 0 and le < local_e) {
                const pair = e_cur[@intCast(le)];
                e_cur[@intCast(le)] += 1;
                o.active[@intCast(pair)] = @intCast((r << 14) | (s << 10) | @as(usize, @intCast(le)));
                o.row_list[r * slots + rc] = pair;
                rc += 1;
            }
        }
        o.row_list[r * slots + rc] = -1;
    }
    return o;
}

/// Mirror of fn_moe_compact_fast (R = 1..16): per-expert row masks, per-row slot masks, popcount ranks.
fn compactFast(picks: []const i32, r_n: usize, topk: usize, slots: usize, experts: usize, first_e: i32, local_e: usize) Compact {
    var o: Compact = .{};
    if (r_n == 1) {
        var rc: usize = 0;
        for (0..16) |lane| { // one subgroup: exclusive scan of the valid flags
            if (lane >= topk) continue;
            const le = picks[lane] - first_e;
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
    var emask: [512]u32 = @splat(0);
    var rmask: [16]u32 = @splat(0);
    for (0..r_n * topk) |tid| {
        const pr = tid / topk;
        const ps = tid % topk;
        const le = picks[pr * slots + ps] - first_e;
        if (le >= 0 and le < local_e) {
            emask[@intCast(le)] |= @as(u32, 1) << @intCast(pr);
            rmask[pr] |= @as(u32, 1) << @intCast(ps);
        }
    }
    var estart: [512]i32 = @splat(0);
    var p0: i32 = 0;
    var g0: i32 = 0;
    for (0..experts) |e| { // threads own ascending expert runs; the scan visits experts in order
        const c: i32 = if (e < local_e) @popCount(emask[e]) else 0;
        if (c > 0) {
            o.exp_grp[@intCast(g0)] = @intCast((e << 22) | (@as(usize, @intCast(c)) << 16) | @as(usize, @intCast(p0)));
            estart[e] = p0;
            p0 += c;
            g0 += 1;
        }
    }
    o.n_act = .{ g0, p0 };
    for (0..r_n * topk) |tid| {
        const pr = tid / topk;
        const ps = tid % topk;
        const le = picks[pr * slots + ps] - first_e;
        if (le >= 0 and le < local_e) {
            const lu: usize = @intCast(le);
            const pair = estart[lu] + @as(i32, @popCount(emask[lu] & ((@as(u32, 1) << @intCast(pr)) - 1)));
            o.active[@intCast(pair)] = @intCast((pr << 14) | (ps << 10) | lu);
            o.row_list[pr * slots + @popCount(rmask[pr] & ((@as(u32, 1) << @intCast(ps)) - 1))] = pair;
        }
    }
    for (0..r_n) |r| o.row_list[r * slots + @popCount(rmask[r])] = -1;
    return o;
}

test "xpu fast ctrl: fast MoE compaction routes every (row, slot) like fn_moe_compact for R = 1..16" {
    var rng: Rng = .{ .s = 0xc0_3ac7 };
    // (experts, topk, slots): 35B and 125B
    for ([_][3]usize{ .{ 256, 8, 9 }, .{ 512, 10, 11 } }) |shape| {
        const experts = shape[0];
        const topk = shape[1];
        const slots = shape[2];
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const local_e = experts / tp;
            for (0..tp) |rk| {
                const first_e: i32 = @intCast(rk * local_e);
                for (1..17) |r_n| {
                    for (0..3) |mode| {
                        var picks: [16 * 11]i32 = @splat(0);
                        for (0..r_n) |r| {
                            var used: [512]bool = @splat(false);
                            for (0..topk) |s| {
                                // mode 0: random experts; 1: every row the same experts; 2: a pool of 12 experts
                                var e: usize = switch (mode) {
                                    0 => rng.below(experts),
                                    1 => (s * 37 + 5) % experts,
                                    else => (rng.below(12) * 41) % experts,
                                };
                                while (used[e]) e = (e + 1) % experts;
                                used[e] = true;
                                picks[r * slots + s] = @intCast(e);
                            }
                            picks[r * slots + topk] = @intCast(experts);
                        }
                        const a = compactStock(&picks, r_n, topk, slots, first_e, local_e, mode == 2);
                        const b = compactFast(&picks, r_n, topk, slots, experts, first_e, local_e);
                        try t.expectEqual(a.n_act, b.n_act);
                        const groups: usize = @intCast(a.n_act[0]);
                        try t.expectEqualSlices(i32, a.exp_grp[0..groups], b.exp_grp[0..groups]);
                        for (0..r_n) |r| {
                            var c: usize = 0;
                            while (true) : (c += 1) {
                                const pa = a.row_list[r * slots + c];
                                const pb = b.row_list[r * slots + c];
                                try t.expectEqual(pa < 0, pb < 0);
                                if (pa < 0) break;
                                // the same (row, slot, local expert) in the same slot order
                                try t.expectEqual(a.active[@intCast(pa)], b.active[@intCast(pb)]);
                                try t.expectEqual(@as(i32, @intCast(r)), b.active[@intCast(pb)] >> 14);
                            }
                        }
                        // fast pairs of one expert follow ascending rows
                        for (0..groups) |g| {
                            const eg = b.exp_grp[g];
                            const m: usize = @intCast((eg >> 16) & 0x3F);
                            const p_0: usize = @intCast(eg & 0xFFFF);
                            for (p_0..p_0 + m) |p| {
                                try t.expectEqual(eg >> 22, b.active[p] & 0x3FF);
                                if (p > p_0) try t.expect(b.active[p] >> 14 > b.active[p - 1] >> 14);
                            }
                        }
                    }
                }
            }
        }
    }
}
