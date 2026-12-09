//! Host checks of the FlashNext DFlash2 drafter (xpu_dflash2.zig, fn_dflash2.cl) without a device: the Q4-G32
//! quantizer and its DPAS tile packing, the context ring's cursors, and host mirrors of the kernels' tap, grouped
//! conv, attention mask and chunked softmax, top 16 and selector walk against independent references.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const store = @import("xpu_store.zig");
const fwd = @import("xpu_forward.zig");
const df2 = @import("xpu_dflash2.zig");
const t = std.testing;
const bfVal = df2.bfVal;
const toBf = df2.toBf;
const rbf = df2.rbf;

fn gaussBf16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = toBf(rng.floatNorm(f32) * scale);
}

fn cosine(a: []const f64, b: []const f64) f64 {
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |x, y| {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    return ab / @sqrt(aa * bb);
}

const Quantized = struct {
    w: []u32,
    s: []u16,
    b: []u16,
    fn init(src: []const u16, n: usize, k: usize) !Quantized {
        const q: Quantized = .{ .w = try t.allocator.alloc(u32, n * k / 8), .s = try t.allocator.alloc(u16, n * k / 32), .b = try t.allocator.alloc(u16, n * k / 32) };
        try df2.quantize(null, std.mem.sliceAsBytes(src), n, k, q.w, q.s, q.b);
        return q;
    }
    fn deinit(q: Quantized) void {
        t.allocator.free(q.w);
        t.allocator.free(q.s);
        t.allocator.free(q.b);
    }
};

test "dflash2 q4: quantizeBf16ToQ4G32 round trip keeps cosine above 0.995 (weights and their products)" {
    const n = 64;
    const k = 2048;
    var prng: std.Random.DefaultPrng = .init(0x0df1a5);
    const rng = prng.random();
    const src = try t.allocator.alloc(u16, n * k);
    defer t.allocator.free(src);
    gaussBf16(rng, src, 0.02);
    const q = try Quantized.init(src, n, k);
    defer q.deinit();

    const ref = try t.allocator.alloc(f64, n * k);
    defer t.allocator.free(ref);
    const got = try t.allocator.alloc(f64, n * k);
    defer t.allocator.free(got);
    for (0..n) |row| for (0..k) |i| {
        ref[row * k + i] = bfVal(src[row * k + i]);
        got[row * k + i] = df2.dequant(q.w, q.s, q.b, k, row, i);
    };
    const c_all = cosine(ref, got);
    try t.expect(c_all > 0.995);
    for (0..n) |row| try t.expect(cosine(ref[row * k ..][0..k], got[row * k ..][0..k]) > 0.99);

    // y = W x through the quantized rows
    var x: [k]f64 = undefined;
    for (&x) |*v| v.* = bfVal(toBf(rng.floatNorm(f32)));
    var y_ref: [n]f64 = undefined;
    var y_got: [n]f64 = undefined;
    for (0..n) |row| {
        y_ref[row] = 0;
        y_got[row] = 0;
        for (0..k) |i| {
            y_ref[row] += ref[row * k + i] * x[i];
            y_got[row] += got[row * k + i] * x[i];
        }
    }
    try t.expect(cosine(&y_ref, &y_got) > 0.995);
}

test "dflash2 q4: a constant group and a group on a 16-level grid round trip exactly" {
    var x: [32]f32 = @splat(bfVal(toBf(-0.375)));
    var w: [4]u32 = undefined;
    var r = df2.quantGroup(&x, &w);
    for (0..32) |i| try t.expectEqual(x[i], @as(f32, @floatFromInt((w[i / 8] >> @intCast(4 * (i % 8))) & 15)) * bfVal(r.s) + bfVal(r.b));
    for (&x, 0..) |*v, i| v.* = -1.0 + 0.25 * @as(f32, @floatFromInt((i * 7) % 16));
    r = df2.quantGroup(&x, &w);
    for (0..32) |i| try t.expectEqual(x[i], @as(f32, @floatFromInt((w[i / 8] >> @intCast(4 * (i % 8))) & 15)) * bfVal(r.s) + bfVal(r.b));
}

test "dflash2 q4: PackJob tiles hold the quantized rows (packing parity with xpu_load) and row views address them" {
    const n = 40; // two full 16-column tiles and a partial one
    const k = 96; // 3 groups
    const groups = k / 32;
    const nb_total = (n + 15) / 16;
    var prng: std.Random.DefaultPrng = .init(7);
    var src: [n * k]u16 = undefined;
    gaussBf16(prng.random(), &src, 1.0);
    const q = try Quantized.init(&src, n, k);
    defer q.deinit();

    // stacked parts quantize row by row: q | k | v quantized apart equal the whole
    const top = try Quantized.init(src[0 .. 32 * k], 32, k);
    defer top.deinit();
    const tail = try Quantized.init(src[32 * k ..], n - 32, k);
    defer tail.deinit();
    try t.expectEqualSlices(u32, q.w[0 .. 32 * k / 8], top.w);
    try t.expectEqualSlices(u32, q.w[32 * k / 8 ..], tail.w);
    try t.expectEqualSlices(u16, q.s[32 * groups ..], tail.s);
    try t.expectEqualSlices(u16, q.b[0 .. 32 * groups], top.b);

    var w_out: [nb_total * groups * 64]u32 = undefined;
    var s_out: [nb_total * groups * 16]u16 = undefined;
    var b_out: [nb_total * groups * 16]u16 = undefined;
    const job: ld.PackJob = .{
        .w_in = std.mem.sliceAsBytes(q.w),
        .s_in = std.mem.sliceAsBytes(q.s),
        .b_in = std.mem.sliceAsBytes(q.b),
        .w_out = &w_out,
        .s_out = &s_out,
        .b_out = &b_out,
        .n = n,
        .groups = groups,
        .nb_total = nb_total,
        .per = nb_total,
    };
    job.packRange(0, nb_total);
    for ([_]usize{ 0, 16, 32 }) |lo| {
        const at = df2.viewOffsets(k, lo);
        const vw: []const u32 = @as([*]const u32, @ptrCast(&w_out))[at.w / 4 ..][0 .. w_out.len - at.w / 4];
        const vs: []const u16 = s_out[at.sb / 2 ..];
        const vb: []const u16 = b_out[at.sb / 2 ..];
        for (lo..n) |row| for (0..k) |i| {
            const local = row - lo;
            const tg = (local / 16) * groups + i / 32;
            const lane = local % 16;
            const word = vw[tg * 64 + ((i % 32) / 8) * 16 + lane];
            const v = @as(f32, @floatFromInt((word >> @intCast(4 * (i % 8))) & 15)) * bfVal(vs[tg * 16 + lane]) + bfVal(vb[tg * 16 + lane]);
            try t.expectEqual(df2.dequant(q.w, q.s, q.b, k, row, i), v);
        };
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The ring's cursors, against a simulated ring of positions.

const Ring = struct {
    slot: []i64,
    cur: df2.Cursor = .{},

    fn absorb(r: *Ring, pos0: usize, n: usize, skip_below: usize) void {
        const lo = df2.Cursor.firstRow(pos0, n, skip_below, r.slot.len);
        for (pos0 + lo..pos0 + n) |p| r.slot[p % r.slot.len] = @intCast(p);
        r.cur.absorbed(pos0, n, lo);
    }

    /// Every key a block at `committed` reads holds its own position.
    fn expectLive(r: *const Ring, committed: usize, window: usize) !void {
        try t.expectEqual(committed, r.cur.end);
        for (r.cur.first(committed, window)..committed) |p| try t.expectEqual(@as(i64, @intCast(p)), r.slot[p % r.slot.len]);
    }
};

test "dflash2 ring: prefill skips rows before the prompt's last window and the ring holds that window" {
    const window = 2048;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    const prompt = 5000;
    const skip = prompt - window;
    try t.expectEqual(@as(usize, 2048), df2.Cursor.firstRow(0, 2048, skip, window));
    var at: usize = 0;
    while (at < prompt) {
        const n = @min(2048, prompt - at);
        r.absorb(at, n, skip);
        at += n;
    }
    try t.expectEqual(@as(usize, skip), r.cur.from);
    try t.expectEqual(@as(usize, prompt), r.cur.end);
    try t.expectEqual(@as(usize, prompt - window + 1), r.cur.first(prompt, window));
    try r.expectLive(prompt, window);
    // nothing from before the skip was written
    for (slot) |p| try t.expect(p >= skip);
}

test "dflash2 ring: a window keeps only its accepted rows, and a long run of rounds keeps every live key" {
    const window = 2048;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    r.absorb(0, 100, 0);
    // an 8-row window at 100 of which 3 rows are kept
    r.absorb(100, 3, 0);
    try t.expectEqual(@as(usize, 103), r.cur.end);
    try t.expectEqual(@as(i64, -1), slot[103]);
    try r.expectLive(103, window);
    var prng: std.Random.DefaultPrng = .init(11);
    const rng = prng.random();
    var pos: usize = 103;
    for (0..3000) |_| {
        const n = switch (rng.uintLessThan(u8, 4)) {
            0 => 1, // a plain step
            1, 2 => 1 + rng.uintLessThan(usize, 16), // the kept rows of a verify window
            else => 1 + rng.uintLessThan(usize, 2048), // a prompt chunk
        };
        r.absorb(pos, n, 0);
        pos += n;
        try r.expectLive(pos, window);
    }
}

test "dflash2 ring: a prompt-cache restore brings back the saved keys and cursors, and a reset forgets them" {
    const window = 64;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    r.absorb(0, 50, 0);
    const saved_slot = slot;
    const saved = r.cur;
    r.absorb(50, 40, 0);
    r.absorb(90, 5, 0);
    try t.expect(!std.mem.eql(i64, &saved_slot, &slot));
    slot = saved_slot;
    r.cur = saved;
    try r.expectLive(50, window);
    // the restored stream continues from the snapshot's position
    r.absorb(50, 10, 0);
    try r.expectLive(60, window);
    // a reset: no context, and a later prompt starts it where it begins
    r.cur = .{};
    try t.expectEqual(@as(usize, 0), r.cur.first(0, window));
    r.absorb(0, 8, 0);
    try t.expectEqual(@as(usize, 0), r.cur.from);
    // a gap restarts the context after it, a rewind before `from` restarts it at the rewind
    r.absorb(20, 4, 0);
    try t.expectEqual(@as(usize, 20), r.cur.from);
    r.absorb(10, 4, 0);
    try t.expectEqual(@as(usize, 10), r.cur.from);
    try t.expectEqual(@as(usize, 14), r.cur.end);
}

// ---------------------------------------------------------------------------------------------------------------
// Host mirrors of fn_dflash2.cl.

const D = df2.hidden;

/// fn_df2_tap_hc_mean: the four streams of a row in order, a quarter, rounded to BF16.
fn tapHcMean(h: []const u16, row: usize, d: usize) u16 {
    const at = row * 4 * D + d;
    const s = ((bfVal(h[at]) + bfVal(h[at + D])) + bfVal(h[at + 2 * D])) + bfVal(h[at + 3 * D]);
    return toBf(0.25 * s);
}

test "dflash2 mirror: the tap is the streams' mean (exact for equal streams, within a BF16 step otherwise)" {
    var prng: std.Random.DefaultPrng = .init(3);
    const rng = prng.random();
    const h = try t.allocator.alloc(u16, 2 * 4 * D);
    defer t.allocator.free(h);
    gaussBf16(rng, h, 1.0);
    for (0..D) |d| for (0..4) |s| {
        h[4 * D + s * D + d] = h[4 * D + d];
    };
    for (0..D) |d| {
        try t.expectEqual(h[4 * D + d], tapHcMean(h, 1, d));
        var m: f64 = 0;
        for (0..4) |s| m += bfVal(h[s * D + d]);
        m *= 0.25;
        try t.expect(@abs(bfVal(tapHcMean(h, 0, d)) - m) <= @abs(m) * (1.0 / 128.0) + 1e-6);
    }
}

/// fn_df2_conv: the rounded base product, then the dynamic weight's addcmul, tap by tap; rows before 0 are zero.
fn conv(x: []const f32, dyn: []const f32, base: []const f32, which: usize, r: usize, c: usize) f32 {
    var o: f32 = 0;
    for (0..2) |tap| if (r >= tap) {
        const v = x[(r - tap) * D + c];
        o = rbf(o + rbf(base[(which * 2 + tap) * D + c] * v));
        o = rbf(@mulAdd(f32, dyn[r * 512 + which * 256 + tap * 128 + c / 16], v, o));
    };
    return o;
}

test "dflash2 mirror: the grouped dynamic conv is causal over the block and equals sum (base + dyn) x" {
    const rows = 8;
    var prng: std.Random.DefaultPrng = .init(5);
    const rng = prng.random();
    const x = try t.allocator.alloc(f32, rows * D);
    defer t.allocator.free(x);
    var dyn: [rows * 512]f32 = undefined;
    var base: [4 * D]f32 = undefined;
    for (x) |*v| v.* = rbf(rng.floatNorm(f32));
    for (&dyn) |*v| v.* = rbf(rng.floatNorm(f32) * 0.1);
    for (&base) |*v| v.* = rbf(rng.floatNorm(f32) * 0.5);
    for (0..2) |which| for (0..rows) |r| for (0..D) |c| {
        var want: f64 = 0;
        var mag: f64 = 0;
        for (0..2) |tap| if (r >= tap) {
            const v: f64 = x[(r - tap) * D + c];
            const bk: f64 = base[(which * 2 + tap) * D + c];
            const dk: f64 = dyn[r * 512 + which * 256 + tap * 128 + c / 16];
            want += (bk + dk) * v;
            // the kernel rounds the base and the dynamic products apart: they may cancel
            mag += (@abs(bk) + @abs(dk)) * @abs(v);
        };
        try t.expect(@abs(conv(x, &dyn, &base, which, r, c) - want) <= mag * (4.0 / 256.0) + 1e-6);
    };
    // row r reads rows r and r - 1 only
    const before = conv(x, &dyn, &base, 0, 3, 17);
    x[4 * D + 17] += 1.0;
    x[5 * D + 17] -= 2.0;
    try t.expectEqual(before, conv(x, &dyn, &base, 0, 3, 17));
    try t.expectEqual(rbf(@mulAdd(f32, dyn[0], x[0], rbf(base[0] * x[0]))), conv(x, &dyn, &base, 0, 0, 0));
}

/// fn_df2_attend's mask: key j of a block row's stream is context position first + j, else block key j - nctx.
fn live(qi: usize, j: usize, nctx: usize, first: usize, committed: usize, window: usize, causal: bool) bool {
    if (j < nctx) return (committed + qi) - (first + j) < window;
    return !causal or j - nctx <= qi;
}

test "dflash2 mirror: the attention mask is the reference's causal sliding mask over positions" {
    const window = 32;
    for ([_]bool{ true, false }) |causal| for ([_]usize{ 0, 5, 31, 32, 33, 90 }) |committed| for (0..committed + 1) |from| {
        const c: df2.Cursor = .{ .from = from, .end = committed };
        const first = c.first(committed, window);
        const nctx = committed - first;
        const block = 8;
        for (0..block) |qi| {
            const qpos = committed + qi;
            // every position the ring holds, live or not by the reference (position masks)
            for (from..committed) |kpos| {
                const want = (!causal or kpos <= qpos) and qpos - kpos < window and (causal or kpos - @min(kpos, qpos) < window);
                const got = kpos >= first and live(qi, kpos - first, nctx, first, committed, window, causal);
                try t.expectEqual(want, got);
            }
            for (0..block) |b| {
                const kpos = committed + b;
                const want = if (causal) kpos <= qpos else (kpos - @min(kpos, qpos) < window and qpos - @min(qpos, kpos) < window);
                try t.expectEqual(want, live(qi, nctx + b, nctx, first, committed, window, causal));
            }
        }
    };
}

/// fn_df2_attend and fn_df2_attend_merge for one (row, head): 16-key tiles with a base-2 online softmax in chunks of
/// 128 keys, then the chunks merged.
fn attendMirror(q: []const f32, keys: []const []const f32, vals: []const []const f32, mask: []const bool, out: []f32) void {
    const scale: f32 = 0.12751743074;
    var qs: [128]f32 = undefined;
    for (&qs, q) |*a, b| a.* = b * scale;
    const nk = keys.len;
    const chunks = (nk + 127) / 128;
    var pm: [64]f32 = undefined;
    var pl: [64]f32 = undefined;
    var po: [64][128]f32 = undefined;
    for (0..chunks) |ch| {
        var m: f32 = -std.math.inf(f32);
        var l: f32 = 0;
        var o: [128]f32 = @splat(0);
        const start = ch * 128;
        const len = @min(128, nk - start);
        var base: usize = 0;
        while (base < len) : (base += 16) {
            var sc: [16]f32 = @splat(-std.math.inf(f32));
            var tmax: f32 = -std.math.inf(f32);
            for (0..16) |u| {
                const j = start + base + u;
                if (base + u < len and mask[j]) {
                    var acc: [8]f32 = @splat(0);
                    for (0..16) |cc| for (0..8) |e| {
                        acc[e] = @mulAdd(f32, qs[cc * 8 + e], keys[j][cc * 8 + e], acc[e]);
                    };
                    sc[u] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                    tmax = @max(tmax, sc[u]);
                }
            }
            if (tmax == -std.math.inf(f32)) continue;
            const nm = @max(m, tmax);
            const alpha: f32 = if (m == -std.math.inf(f32)) 0 else std.math.exp2(m - nm);
            var psum: f32 = 0;
            var p: [16]f32 = undefined;
            for (0..16) |u| {
                p[u] = if (sc[u] == -std.math.inf(f32)) 0 else std.math.exp2(sc[u] - nm);
                psum += p[u];
            }
            l = l * alpha + psum;
            for (&o) |*v| v.* *= alpha;
            m = nm;
            for (0..16) |u| if (p[u] != 0) for (&o, 0..) |*v, dd| {
                v.* = @mulAdd(f32, p[u], vals[start + base + u][dd], v.*);
            };
        }
        pm[ch] = m;
        pl[ch] = l;
        po[ch] = o;
    }
    var mx: f32 = -std.math.inf(f32);
    for (pm[0..chunks]) |m| mx = @max(mx, m);
    var den: f32 = 0;
    var acc: [128]f32 = @splat(0);
    for (0..chunks) |ch| {
        if (pm[ch] == -std.math.inf(f32)) continue;
        const w = std.math.exp2(pm[ch] - mx);
        den = @mulAdd(f32, w, pl[ch], den);
        for (&acc, po[ch]) |*a, v| a.* = @mulAdd(f32, w, v, a.*);
    }
    for (out, acc) |*o, a| o.* = if (den > 0) a / den else 0;
}

test "dflash2 mirror: the chunked base-2 online softmax equals direct attention over the live keys" {
    const nctx = 300;
    const block = 8;
    const nk = nctx + block;
    var prng: std.Random.DefaultPrng = .init(9);
    const rng = prng.random();
    const kbuf = try t.allocator.alloc([128]f32, nk);
    defer t.allocator.free(kbuf);
    const vbuf = try t.allocator.alloc([128]f32, nk);
    defer t.allocator.free(vbuf);
    var keys: [nk][]const f32 = undefined;
    var vals: [nk][]const f32 = undefined;
    for (0..nk) |j| {
        for (&kbuf[j], &vbuf[j]) |*a, *b| {
            a.* = rbf(rng.floatNorm(f32));
            b.* = rbf(rng.floatNorm(f32));
        }
        keys[j] = &kbuf[j];
        vals[j] = &vbuf[j];
    }
    var q: [128]f32 = undefined;
    for (&q) |*v| v.* = rbf(rng.floatNorm(f32));
    const committed = 1000;
    const first = committed - nctx;
    for ([_]usize{ 0, 3, 7 }) |qi| {
        var mask: [nk]bool = undefined;
        for (&mask, 0..) |*m, j| m.* = live(qi, j, nctx, first, committed, 250, true);
        var got: [128]f32 = undefined;
        attendMirror(&q, &keys, &vals, &mask, &got);
        // direct softmax(q k / sqrt(128)) v in f64
        var mx: f64 = -std.math.inf(f64);
        var sc: [nk]f64 = undefined;
        for (0..nk) |j| {
            sc[j] = -std.math.inf(f64);
            if (!mask[j]) continue;
            var s: f64 = 0;
            for (0..128) |dd| s += @as(f64, q[dd]) * keys[j][dd];
            sc[j] = s / @sqrt(128.0);
            mx = @max(mx, sc[j]);
        }
        var den: f64 = 0;
        var want: [128]f64 = @splat(0);
        for (0..nk) |j| if (mask[j]) {
            const p = @exp(sc[j] - mx);
            den += p;
            for (&want, 0..) |*w, dd| w.* += p * vals[j][dd];
        };
        for (got, want) |g, w| try t.expect(@abs(g - w / den) < 2e-4);
    }
}

/// fn_df2_topk16 stages 1 and 2 for one row: the logit transform, 32 slices of 16 picks each, then 16 of those 512.
fn beats(av: f32, ai: i32, bv: f32, bi: i32) bool {
    return av > bv or (av == bv and ai < bi);
}

fn logitOf(x: u16, mult: f32, softcap: f32) f32 {
    var v = bfVal(x);
    if (mult != 1.0) v = rbf(v * mult);
    if (softcap > 0) v = rbf(std.math.tanh(v / softcap) * softcap);
    return if (std.math.isNan(v)) -std.math.inf(f32) else v;
}

fn topk16(logits: []const u16, mult: f32, softcap: f32, tv: *[16]f32, ti: *[16]i32) void {
    const vocab = logits.len;
    const per = (vocab + 31) / 32;
    var pv: [512]f32 = undefined;
    var pi: [512]i32 = undefined;
    for (0..32) |w| {
        const lo = w * per;
        const hi = @min(vocab, lo + per);
        var lv: f32 = std.math.inf(f32);
        var li: i32 = -1;
        for (0..16) |kk| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = std.math.maxInt(i32);
            for (lo..@max(lo, hi)) |id| {
                const v = logitOf(logits[id], mult, softcap);
                const idi: i32 = @intCast(id);
                if (beats(lv, li, v, idi) and beats(v, idi, bv, bi)) {
                    bv = v;
                    bi = idi;
                }
            }
            pv[w * 16 + kk] = bv;
            pi[w * 16 + kk] = bi;
            lv = bv;
            li = bi;
        }
    }
    var lv: f32 = std.math.inf(f32);
    var li: i32 = -1;
    for (0..16) |kk| {
        var bv: f32 = -std.math.inf(f32);
        var bi: i32 = std.math.maxInt(i32);
        for (pv, pi) |v, id| if (beats(lv, li, v, id) and beats(v, id, bv, bi)) {
            bv = v;
            bi = id;
        };
        tv[kk] = bv;
        ti[kk] = bi;
        lv = bv;
        li = bi;
    }
}

test "dflash2 mirror: top 16 is the full sort (value descending, lower id first), NaN as -inf" {
    const vocab = 248320;
    const logits = try t.allocator.alloc(u16, vocab);
    defer t.allocator.free(logits);
    var prng: std.Random.DefaultPrng = .init(13);
    const rng = prng.random();
    // few distinct values so ties cross slices; a NaN and an inf at the top
    for (logits) |*v| v.* = toBf(@as(f32, @floatFromInt(rng.uintLessThan(u32, 64))) * 0.25);
    logits[5] = 0x7fc0;
    logits[vocab - 1] = 0x7fc0;
    logits[123456] = toBf(100.0);
    const Pair = struct { v: f32, i: i32 };
    for ([_][2]f32{ .{ 1.0, 0.0 }, .{ 2.0, 0.0 }, .{ 1.0, 5.0 } }) |ms| {
        const ref = try t.allocator.alloc(Pair, vocab);
        defer t.allocator.free(ref);
        for (ref, 0..) |*p, i| p.* = .{ .v = logitOf(logits[i], ms[0], ms[1]), .i = @intCast(i) };
        std.mem.sort(Pair, ref, {}, struct {
            fn less(_: void, a: Pair, b: Pair) bool {
                return beats(a.v, a.i, b.v, b.i);
            }
        }.less);
        var tv: [16]f32 = undefined;
        var ti: [16]i32 = undefined;
        topk16(logits, ms[0], ms[1], &tv, &ti);
        for (0..16) |kk| {
            try t.expectEqual(ref[kk].v, tv[kk]);
            try t.expectEqual(ref[kk].i, ti[kk]);
        }
        try t.expectEqual(@as(i32, 123456), ti[0]);
    }
}

/// fn_df2_walk: greedy over steps, predecessor chained from the anchor; the first highest score wins.
fn walk(tv: []const f32, ti: []const i32, hid: []const u16, pcb: []const u16, scb: []const u16, anchor: u32, rows: usize, vocab: usize, ids: []i32, ps: []f32) void {
    const rank = 256;
    var pred: usize = anchor;
    for (0..rows) |e| {
        var sc: [16]f32 = undefined;
        for (0..16) |kk| {
            const cand = ti[e * 16 + kk];
            if (cand < 0 or cand >= vocab) {
                sc[kk] = -std.math.inf(f32);
                continue;
            }
            // lane l sums ranks l, l + 16, ... then the sub-group adds the 16 lane sums
            var lanes: [16]f32 = @splat(0);
            for (0..16) |lane| for (0..16) |j| {
                const r = lane + 16 * j;
                const ph = rbf(bfVal(pcb[pred * rank + r]) * bfVal(hid[e * rank + r]));
                lanes[lane] = @mulAdd(f32, ph, bfVal(scb[@as(usize, @intCast(cand)) * rank + r]), lanes[lane]);
            };
            var dot: f32 = 0;
            for (lanes) |v| dot += v;
            sc[kk] = rbf(tv[e * 16 + kk] + rbf(dot));
        }
        var best: f32 = -std.math.inf(f32);
        var bk: ?usize = null;
        for (sc, 0..) |v, kk| if (v > best) {
            best = v;
            bk = kk;
        };
        if (bk) |b| {
            var den: f32 = 0;
            for (sc) |v| if (v != -std.math.inf(f32)) {
                den += @exp(v - best);
            };
            ids[e] = ti[e * 16 + b];
            ps[e] = 1.0 / den;
        } else {
            ids[e] = @intCast(pred);
            ps[e] = 0;
        }
        pred = @intCast(ids[e]);
    }
}

test "dflash2 mirror: the selector walk adds the pair score to the unary, chains the predecessor, keeps the first best" {
    const vocab = 64;
    const rank = 256;
    const rows = 3;
    var prng: std.Random.DefaultPrng = .init(17);
    const rng = prng.random();
    const pcb = try t.allocator.alloc(u16, vocab * rank);
    defer t.allocator.free(pcb);
    const scb = try t.allocator.alloc(u16, vocab * rank);
    defer t.allocator.free(scb);
    var hid: [rows * rank]u16 = undefined;
    gaussBf16(rng, pcb, 0.5);
    gaussBf16(rng, scb, 0.5);
    gaussBf16(rng, &hid, 0.5);
    var tv: [rows * 16]f32 = undefined;
    var ti: [rows * 16]i32 = undefined;
    for (0..rows) |e| for (0..16) |kk| {
        tv[e * 16 + kk] = rbf(10.0 - @as(f32, @floatFromInt(kk)) * 0.5);
        ti[e * 16 + kk] = @intCast((e * 16 + kk * 3 + 1) % vocab);
    };
    ti[1 * 16 + 4] = -1; // an empty pick
    var ids: [rows]i32 = undefined;
    var ps: [rows]f32 = undefined;
    walk(&tv, &ti, &hid, pcb, scb, 9, rows, vocab, &ids, &ps);
    var pred: usize = 9;
    for (0..rows) |e| {
        var best: f64 = -std.math.inf(f64);
        var bk: usize = 0;
        var s64: [16]f64 = undefined;
        for (0..16) |kk| {
            const cand = ti[e * 16 + kk];
            s64[kk] = -std.math.inf(f64);
            if (cand < 0) continue;
            var dot: f64 = 0;
            for (0..rank) |r| dot += @as(f64, bfVal(pcb[pred * rank + r])) * bfVal(hid[e * rank + r]) * bfVal(scb[@as(usize, @intCast(cand)) * rank + r]);
            s64[kk] = tv[e * 16 + kk] + dot;
            if (s64[kk] > best) {
                best = s64[kk];
                bk = kk;
            }
        }
        // the pick: the reference's best, or a near tie the BF16 rounding resolves
        const got_k = for (0..16) |kk| {
            if (ti[e * 16 + kk] == ids[e]) break kk;
        } else unreachable;
        try t.expect(best - s64[got_k] < 0.1);
        var den: f64 = 0;
        for (s64) |v| if (v != -std.math.inf(f64)) {
            den += @exp(v - s64[got_k]);
        };
        try t.expect(@abs(ps[e] - 1.0 / den) < 0.05);
        pred = @intCast(ids[e]);
    }
    // equal scores: the first candidate wins; no candidate: the predecessor repeats with probability 0
    var zero: [16 * rank]u16 = @splat(0);
    var flat_v: [16]f32 = @splat(1.0);
    var flat_i: [16]i32 = undefined;
    for (&flat_i, 0..) |*v, kk| v.* = @intCast(kk + 2);
    walk(&flat_v, &flat_i, zero[0..rank], pcb, scb, 5, 1, vocab, ids[0..1], ps[0..1]);
    try t.expectEqual(@as(i32, 2), ids[0]);
    try t.expectApproxEqAbs(@as(f32, 1.0 / 16.0), ps[0], 1e-6);
    for (&flat_i) |*v| v.* = -1;
    walk(&flat_v, &flat_i, zero[0..rank], pcb, scb, 5, 1, vocab, ids[0..1], ps[0..1]);
    try t.expectEqual(@as(i32, 5), ids[0]);
    try t.expectEqual(@as(f32, 0), ps[0]);
}

test "dflash2: RoPE inverse frequencies match HF's default rope at theta 1e7" {
    const inv = df2.invFreq(10_000_000);
    try t.expectEqual(@as(f32, 1.0), inv[0]);
    try t.expectApproxEqRel(@as(f32, @floatCast(1.0 / std.math.pow(f64, 1e7, 126.0 / 128.0))), inv[63], 1e-6);
    for (1..64) |i| try t.expect(inv[i] < inv[i - 1]);
}

// ---------------------------------------------------------------------------------------------------------------
// WP-K13b host mirrors: fn_df2_block_attn_xmx, vectorized fn_df2_conv, and async pipelining / imm_dirty invariants.

fn xmxKeyMask(u: usize, first: usize, nctx: usize, nk: usize, committed: usize, block: usize, window: usize, causal: bool) u32 {
    if (u >= nk) return 0;
    if (u < nctx) {
        const kpos: i64 = @intCast(first + u);
        const cpos: i64 = @intCast(committed);
        const win: i64 = @intCast(window);
        const mb: i64 = @min(@as(i64, @intCast(block)) - 1, (kpos - cpos) + (win - 1));
        if (mb < 0) return 0;
        return (@as(u32, 2) << @intCast(mb)) - 1;
    }
    var m: u32 = (@as(u32, 1) << @intCast(block)) - 1;
    if (causal) {
        const b = u - nctx;
        m &= ~((@as(u32, 1) << @intCast(b)) - 1);
    }
    return m;
}

/// Exact host mirror of `fn_df2_block_attn_xmx` (single-pass 128-GRF XMX DPAS, 16-key double-buffered tiles,
/// two 64-dim halves combined via x_slm, base-2 online softmax with BF16 P weights, direct BF16 store).
fn blockAttnXmxMirror(
    qb: []const u16, // [rows, 2048] bf16
    kb: []const u16, // [rows, 256] bf16
    vb: []const u16, // [rows, 256] bf16
    rk: []const u16, // [ring, 256] bf16
    rv: []const u16, // [ring, 256] bf16
    out: []u16, // [rows, 2048] bf16
    out_f32: []f32, // [rows, 2048] f32 (pre-BF16-round for tight numeric inspection)
    committed: usize,
    first: usize,
    ctx_end: usize,
    ring: usize,
    window: usize,
    block: usize,
    causal: bool,
) void {
    const scale: f32 = 0.12751743074;
    const nctx = if (ctx_end > first) ctx_end - first else 0;
    const nk = nctx + block;
    const n_tiles = (nk + 15) >> 4;
    const ring_mask: usize = if ((ring & (ring - 1)) == 0) ring - 1 else 0;

    if (n_tiles == 0) {
        @memset(out[0 .. block * D], 0);
        @memset(out_f32[0 .. block * D], 0);
        return;
    }

    for (0..2) |kv| {
        for (0..8) |gqa_h| {
            const hq = kv * 8 + gqa_h;
            var o: [8][128]f32 = @splat(@splat(0));
            var lp: [8][16]f32 = @splat(@splat(0));
            var m_max: [8]f32 = @splat(-1e29);

            for (0..n_tiles) |ti| {
                // Stage 16-key K and V tiles from ring (u < nctx) or block (u >= nctx)
                var k_tile: [16][128]f32 = @splat(@splat(0));
                var v_tile: [16][128]f32 = @splat(@splat(0));
                for (0..16) |lane| {
                    const u = (ti << 4) + lane;
                    if (u < nk) {
                        const src_k = if (u < nctx) blk: {
                            const pos = first + u;
                            const slot = if (ring_mask != 0) (pos & ring_mask) else (pos % ring);
                            break :blk rk[slot * 256 + kv * 128 ..][0..128];
                        } else kb[(u - nctx) * 256 + kv * 128 ..][0..128];
                        const src_v = if (u < nctx) blk: {
                            const pos = first + u;
                            const slot = if (ring_mask != 0) (pos & ring_mask) else (pos % ring);
                            break :blk rv[slot * 256 + kv * 128 ..][0..128];
                        } else vb[(u - nctx) * 256 + kv * 128 ..][0..128];
                        for (0..128) |d| {
                            k_tile[lane][d] = bfVal(src_k[d]);
                            v_tile[lane][d] = bfVal(src_v[d]);
                        }
                    }
                }

                // QK DPAS split across dh=0 (dims 0..63) and dh=1 (dims 64..127), combined via x_slm
                var sc: [8][16]f32 = @splat(@splat(-1e30));
                for (0..block) |r| {
                    const qrow = qb[r * D + hq * 128 ..][0..128];
                    for (0..16) |lane| {
                        var s0: f32 = 0;
                        var s1: f32 = 0;
                        for (0..64) |d| s0 = @mulAdd(f32, bfVal(qrow[d]), k_tile[lane][d], s0);
                        for (64..128) |d| s1 = @mulAdd(f32, bfVal(qrow[d]), k_tile[lane][d], s1);
                        sc[r][lane] = (s0 + s1) * scale;
                    }
                }

                // Exact sliding-window + causal bitmask
                for (0..16) |lane| {
                    const am = xmxKeyMask((ti << 4) + lane, first, nctx, nk, committed, block, window, causal);
                    for (0..block) |r| {
                        if (((am >> @intCast(r)) & 1) == 0) sc[r][lane] = -1e30;
                    }
                }

                // Online base-2 softmax update + BF16-rounded P * V DPAS
                for (0..block) |r| {
                    var tmax: f32 = m_max[r];
                    for (0..16) |lane| tmax = @max(tmax, sc[r][lane]);
                    if (tmax > m_max[r]) {
                        const al = std.math.exp2(m_max[r] - tmax);
                        m_max[r] = tmax;
                        for (0..128) |d| o[r][d] *= al;
                        for (0..16) |lane| lp[r][lane] *= al;
                    }
                    var pb: [16]f32 = undefined;
                    for (0..16) |lane| {
                        const p = std.math.exp2(sc[r][lane] - m_max[r]);
                        lp[r][lane] += p;
                        pb[lane] = rbf(p); // BF16 A-operand to PV DPAS
                    }
                    for (0..128) |d| {
                        var acc = o[r][d];
                        for (0..16) |lane| acc = @mulAdd(f32, pb[lane], v_tile[lane][d], acc);
                        o[r][d] = acc;
                    }
                }
            }

            for (0..block) |r| {
                var lr: f32 = 0;
                for (0..16) |lane| lr += lp[r][lane];
                const inv: f32 = if (lr > 0) 1.0 / lr else 0;
                for (0..128) |d| {
                    const v = o[r][d] * inv;
                    out_f32[r * D + hq * 128 + d] = v;
                    out[r * D + hq * 128 + d] = toBf(v);
                }
            }
        }
    }
}

test "dflash2 mirror: fn_df2_block_attn_xmx matches fn_df2_attend + merge across rows, causal, ring wrap and nctx" {
    var prng: std.Random.DefaultPrng = .init(1337);
    const rng = prng.random();
    const ring: usize = 1024;
    const window: usize = 1024;
    const max_rows: usize = 8;

    const qb = try t.allocator.alloc(u16, max_rows * D);
    defer t.allocator.free(qb);
    const kb = try t.allocator.alloc(u16, max_rows * 256);
    defer t.allocator.free(kb);
    const vb = try t.allocator.alloc(u16, max_rows * 256);
    defer t.allocator.free(vb);
    const rk = try t.allocator.alloc(u16, ring * 256);
    defer t.allocator.free(rk);
    const rv = try t.allocator.alloc(u16, ring * 256);
    defer t.allocator.free(rv);
    const xmx_out = try t.allocator.alloc(u16, max_rows * D);
    defer t.allocator.free(xmx_out);
    const xmx_f32 = try t.allocator.alloc(f32, max_rows * D);
    defer t.allocator.free(xmx_f32);
    const ref_f32 = try t.allocator.alloc(f32, max_rows * D);
    defer t.allocator.free(ref_f32);

    gaussBf16(rng, qb, 0.35);
    gaussBf16(rng, kb, 0.35);
    gaussBf16(rng, vb, 0.25);
    gaussBf16(rng, rk, 0.35);
    gaussBf16(rng, rv, 0.25);

    const Case = struct { rows: usize, nctx: usize, committed: usize, causal: bool };
    const cases = [_]Case{
        .{ .rows = 1, .nctx = 0, .committed = 0, .causal = true },
        .{ .rows = 1, .nctx = 17, .committed = 1030, .causal = true }, // ring wrap: first=1013, 1013+17=1030 > 1024
        .{ .rows = 1, .nctx = 1024, .committed = 1500, .causal = false }, // ring wrap + full window
        .{ .rows = 4, .nctx = 0, .committed = 0, .causal = false },
        .{ .rows = 4, .nctx = 17, .committed = 1030, .causal = true },
        .{ .rows = 4, .nctx = 1024, .committed = 1600, .causal = true },
        .{ .rows = 8, .nctx = 0, .committed = 0, .causal = true },
        .{ .rows = 8, .nctx = 17, .committed = 1030, .causal = false },
        .{ .rows = 8, .nctx = 1024, .committed = 1700, .causal = true },
        .{ .rows = 8, .nctx = 1024, .committed = 1700, .causal = false },
    };

    const kbuf = try t.allocator.alloc([128]f32, 1024 + max_rows);
    defer t.allocator.free(kbuf);
    const vbuf = try t.allocator.alloc([128]f32, 1024 + max_rows);
    defer t.allocator.free(vbuf);
    var keys_ptr: [1024 + max_rows][]const f32 = undefined;
    var vals_ptr: [1024 + max_rows][]const f32 = undefined;
    var mask: [1024 + max_rows]bool = undefined;

    for (cases) |c| {
        const first = c.committed - c.nctx;
        const nk = c.nctx + c.rows;
        blockAttnXmxMirror(qb, kb, vb, rk, rv, xmx_out, xmx_f32, c.committed, first, c.committed, ring, window, c.rows, c.causal);

        var max_abs: f64 = 0;
        var ab: f64 = 0;
        var aa: f64 = 0;
        var bb: f64 = 0;

        for (0..2) |kv| {
            for (0..nk) |j| {
                const src_k = if (j < c.nctx)
                    rk[((first + j) % ring) * 256 + kv * 128 ..][0..128]
                else
                    kb[(j - c.nctx) * 256 + kv * 128 ..][0..128];
                const src_v = if (j < c.nctx)
                    rv[((first + j) % ring) * 256 + kv * 128 ..][0..128]
                else
                    vb[(j - c.nctx) * 256 + kv * 128 ..][0..128];
                for (0..128) |d| {
                    kbuf[j][d] = bfVal(src_k[d]);
                    vbuf[j][d] = bfVal(src_v[d]);
                }
                keys_ptr[j] = &kbuf[j];
                vals_ptr[j] = &vbuf[j];
            }
            for (0..c.rows) |qi| {
                for (0..nk) |j| mask[j] = live(qi, j, c.nctx, first, c.committed, window, c.causal);
                for (0..8) |gqa_h| {
                    const hq = kv * 8 + gqa_h;
                    var q_f32: [128]f32 = undefined;
                    for (0..128) |d| q_f32[d] = bfVal(qb[qi * D + hq * 128 + d]);
                    const ref_slice = ref_f32[qi * D + hq * 128 ..][0..128];
                    attendMirror(&q_f32, keys_ptr[0..nk], vals_ptr[0..nk], mask[0..nk], ref_slice);
                    const got_slice = xmx_f32[qi * D + hq * 128 ..][0..128];
                    for (0..128) |d| {
                        const g: f64 = got_slice[d];
                        const r: f64 = ref_slice[d];
                        max_abs = @max(max_abs, @abs(g - r));
                        ab += g * r;
                        aa += g * g;
                        bb += r * r;
                        // BF16 stored value matches rounded pre-store value bit-for-bit
                        try t.expectEqual(toBf(got_slice[d]), xmx_out[qi * D + hq * 128 + d]);
                    }
                }
            }
        }
        const cos = ab / @sqrt(aa * bb);
        try t.expect(max_abs <= 1e-3);
        try t.expect(cos >= 0.99999);
    }
}

test "dflash2 mirror: vectorized fn_df2_conv matches scalar conv bit-for-bit" {
    const rows = 8;
    var prng: std.Random.DefaultPrng = .init(29);
    const rng = prng.random();
    const x = try t.allocator.alloc(f32, rows * D);
    defer t.allocator.free(x);
    var dyn: [rows * 512]f32 = undefined;
    var base: [4 * D]f32 = undefined;
    for (x) |*v| v.* = rbf(rng.floatNorm(f32));
    for (&dyn) |*v| v.* = rbf(rng.floatNorm(f32) * 0.2);
    for (&base) |*v| v.* = rbf(rng.floatNorm(f32) * 0.5);

    for (0..2) |which| for (0..rows) |r| {
        // 16 sub-groups x 128 channels = 2048; lane l holds channels sg*128 + k*16 + l (group sg*8 + k)
        for (0..16) |sg| {
            const b = sg * 128;
            const g0 = sg * 8;
            for (0..16) |lane| {
                for (0..8) |k| {
                    const c = b + k * 16 + lane;
                    const g = g0 + k;
                    const v0 = x[r * D + c];
                    const k0 = base[(which * 2) * D + c];
                    const dy0 = dyn[r * 512 + which * 256 + g];
                    var o = rbf(k0 * v0);
                    o = rbf(@mulAdd(f32, dy0, v0, o));
                    if (r >= 1) {
                        const v1 = x[(r - 1) * D + c];
                        const k1 = base[(which * 2 + 1) * D + c];
                        const dy1 = dyn[r * 512 + which * 256 + 128 + g];
                        o = rbf(o + rbf(k1 * v1));
                        o = rbf(@mulAdd(f32, dy1, v1, o));
                    }
                    try t.expectEqual(toBf(conv(x, &dyn, &base, which, r, c)), toBf(o));
                }
            }
        }
    };
}

test "dflash2: useXmxAttn guard checks flag, rows <= 8, and GQA-8 2-KV shape" {
    var df: df2.Drafter = undefined;
    df.cfg = .{
        .hidden = 2048,
        .inter = 6144,
        .layers = 5,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 128,
        .vocab = 248320,
        .window = 1024,
        .block = 8,
        .causal = true,
        .mask_id = 248070,
        .conv_k = 2,
        .conv_g = 16,
        .sel_rank = 256,
        .sel_k = 16,
        .ntaps = 5,
        .taps = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
        .eps = 1e-6,
        .theta = 1e7,
        .out_mult = 1.0,
        .softcap = 0.0,
    };
    df.xmx_attn_enabled = false;
    try t.expect(!df.useXmxAttn(8));
    df.xmx_attn_enabled = true;
    try t.expect(!df.useXmxAttn(0));
    try t.expect(df.useXmxAttn(1));
    try t.expect(df.useXmxAttn(4));
    try t.expect(df.useXmxAttn(8));
    try t.expect(!df.useXmxAttn(9));
    try t.expect(!df.useXmxAttn(16));
    df.cfg.kv_heads = 4;
    try t.expect(!df.useXmxAttn(8));
}

const AsyncFakeZe = struct {
    var launches: usize = 0;
    var copies: usize = 0;
    var waits: usize = 0;
    var ev_resets: usize = 0;

    fn reset() void {
        launches = 0;
        copies = 0;
        waits = 0;
        ev_resets = 0;
    }

    fn setArg(_: ze.H, _: u32, _: usize, _: ?*const anyopaque) callconv(.c) u32 {
        return 0;
    }
    fn launch(_: ze.H, _: ze.H, _: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        launches += 1;
        return 0;
    }
    fn copy(_: ze.H, _: ?*anyopaque, _: ?*const anyopaque, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        copies += 1;
        return 0;
    }
    fn hostSync(_: ze.H, _: u64) callconv(.c) u32 {
        waits += 1;
        return 0;
    }
    fn hostEvReset(_: ze.H) callconv(.c) u32 {
        ev_resets += 1;
        return 0;
    }
};

test "dflash2 async: proposeWalkSubmit queues without sync, flushDeferred drains imm_dirty once, and collect isolates slots" {
    AsyncFakeZe.reset();
    var g: ze.Gpu = undefined;
    g.owned = .{};
    g.api.zeKernelSetArgumentValue = AsyncFakeZe.setArg;
    g.api.zeCommandListAppendLaunchKernel = AsyncFakeZe.launch;
    g.api.zeCommandListAppendMemoryCopy = AsyncFakeZe.copy;
    g.api.zeCommandListHostSynchronize = AsyncFakeZe.hostSync;
    g.api.zeEventHostReset = AsyncFakeZe.hostEvReset;

    const imm0: ze.H = @ptrFromInt(0x100);
    const imm1: ze.H = @ptrFromInt(0x200);
    var r: fwd.Runner = undefined;
    r.tp = 2;
    r.gpus[0] = g;
    r.gpus[1] = g;
    r.lists = .{ imm0, imm1, null, null };
    r.devs[0] = .{ .g = g, .list = imm0, .imm_list = imm0, .k = undefined };
    r.devs[1] = .{ .g = g, .list = imm1, .imm_list = imm1, .k = undefined };
    r.devs[0].kf_df2 = std.mem.zeroes(store.DFlash2Kernels);
    r.devs[0].kf_df2.?.walk = @ptrFromInt(0x300);
    r.comm = .{ .tp = 2, .max_bytes = 0, .step = 0, .spin_used = false };
    r.df_evs = .{
        .{ @ptrFromInt(0x400), @ptrFromInt(0x401), null, null },
        .{ @ptrFromInt(0x410), @ptrFromInt(0x411), null, null },
    };
    r.df_ev_slot = 0;
    r.df2_async = true;

    var host_id: [df2.max_async_slots * df2.max_block]i32 = @splat(0);
    var host_p: [df2.max_async_slots * df2.max_block]f32 = @splat(0);
    var df: df2.Drafter = undefined;
    df.vocab = 248320;
    df.tv = @ptrFromInt(0x500);
    df.ti = @ptrFromInt(0x510);
    df.hid = @ptrFromInt(0x520);
    df.pcb = @ptrFromInt(0x530);
    df.scb = @ptrFromInt(0x540);
    df.out_id = @ptrFromInt(0x550);
    df.out_p = @ptrFromInt(0x560);
    df.host_id = &host_id;
    df.host_p = &host_p;
    r.df = &df;

    // 1. flushDeferred on clean ranks does zero host syncs
    try r.flushDeferred();
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);

    // 2. Submitting 3 multi-stream proposals queues work with ZERO host syncs and marks imm_dirty
    try df.proposeWalkSubmit(&r.devs[0], 11, 4, 0);
    try df.proposeWalkSubmit(&r.devs[0], 22, 5, 1);
    try df.proposeWalkSubmit(&r.devs[0], 33, 3, 31);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expectEqual(@as(usize, 3), AsyncFakeZe.launches);
    try t.expectEqual(@as(usize, 6), AsyncFakeZe.copies);
    try t.expect(r.devs[0].imm_dirty);
    try t.expect(!r.devs[1].imm_dirty);

    // Simulate rank 1 also receiving deferred keepRows work
    var dummy: [8]u8 = @splat(0);
    try r.devs[1].copy(&dummy, &dummy, 8);
    try t.expect(r.devs[1].imm_dirty);

    // 3. ONE flushDeferred syncs both ranks once and clears imm_dirty on every rank
    try r.dflashProposeSync();
    try t.expectEqual(@as(usize, 2), AsyncFakeZe.waits); // 1 wait per rank
    try t.expect(!r.devs[0].imm_dirty);
    try t.expect(!r.devs[1].imm_dirty);

    // 4. Second flushDeferred is a complete no-op
    try r.flushDeferred();
    try t.expectEqual(@as(usize, 2), AsyncFakeZe.waits);

    // 5. Disjoint slot collection reads exact pinned host slices
    for (0..4) |i| {
        host_id[0 * df2.max_block + i] = @intCast(100 + i);
        host_p[0 * df2.max_block + i] = 0.9 - @as(f32, @floatFromInt(i)) * 0.1;
    }
    for (0..3) |i| {
        host_id[31 * df2.max_block + i] = @intCast(900 + i);
        host_p[31 * df2.max_block + i] = 0.5 + @as(f32, @floatFromInt(i)) * 0.1;
    }
    var out0: [8]u32 = undefined;
    var p0: [8]f64 = undefined;
    var out31: [8]u32 = undefined;
    var p31: [8]f64 = undefined;
    try t.expectEqual(@as(usize, 4), r.dflashProposeCollect(0, 4, &out0, &p0));
    try t.expectEqual(@as(usize, 3), r.dflashProposeCollect(31, 3, &out31, &p31));
    try t.expectEqualSlices(u32, &.{ 100, 101, 102, 103 }, out0[0..4]);
    try t.expectEqualSlices(u32, &.{ 900, 901, 902 }, out31[0..3]);
    try t.expectApproxEqAbs(@as(f64, 0.9), p0[0], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.7), p31[2], 1e-6);

    // 6. Error recovery resets both ping-pong event sets and resets df_ev_slot to 0
    r.df_ev_slot = 1;
    r.dflashResetAllEvents();
    try t.expectEqual(@as(u1, 0), r.df_ev_slot);
    try t.expectEqual(@as(usize, 4), AsyncFakeZe.ev_resets); // 2 ping-pong sets x 2 ranks
}
