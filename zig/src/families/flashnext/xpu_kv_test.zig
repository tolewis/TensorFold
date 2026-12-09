//! Host checks of the XPU Flash Next int8 K/V cache (XPU_KV_INT8=1): the code rule of fn_mixers_fast.cl, the cache and
//! snapshot sizes against bf16, the 4096-row indexer-key ring under prefill, verify rollback and snapshot restore, the
//! GQA-8 dispatch rule, and the sliced, chunked log2 softmax and merge of the sparse kernels. No device.
const std = @import("std");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const ops = @import("xpu_ops.zig");

const t = std.testing;
const head_dim = ld.head_dim;
const index_dim = ld.index_dim;
const ring = st.ikc_ring;

/// rint: round to nearest, ties to even (OpenCL `rint`).
fn rint(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2.0) != 0) return r - std.math.sign(x);
    return r;
}

/// fn_mixers_fast.cl's q8 rule for one head row: scale = amax / 127, code = rint(x * 127 / amax) in [-127, 127].
fn quantRow(x: []const f32, codes: []i8) f32 {
    var amax: f32 = 0;
    for (x) |v| amax = @max(amax, @abs(v));
    const inv: f32 = if (amax > 0) 127.0 / amax else 0;
    for (x, codes) |v, *c| c.* = @intFromFloat(std.math.clamp(rint(v * inv), -127.0, 127.0));
    return if (amax > 0) amax / 127.0 else 0;
}

fn fill(rng: std.Random, x: []f32, lo: f32, hi: f32) void {
    for (x) |*v| v.* = lo + (hi - lo) * rng.float(f32);
}

test "flashnext xpu int8 kv: the q8 rule keeps a head row within 0.8% and the factored dot within 0.8%" {
    var prng = std.Random.DefaultPrng.init(0x5eed_1);
    const rng = prng.random();
    var worst_l2: f64 = 0;
    var worst_dot: f64 = 0;
    for (0..256) |trial| {
        var x: [head_dim]f32 = undefined;
        var q: [head_dim]f32 = undefined;
        const span: f32 = if (trial % 3 == 0) 0.05 else if (trial % 3 == 1) 1 else 40;
        fill(rng, &x, -span, span);
        fill(rng, &q, -1, 1);
        var codes: [head_dim]i8 = undefined;
        const sc = quantRow(&x, &codes);
        var amax: f32 = 0;
        for (x) |v| amax = @max(amax, @abs(v));
        try t.expectApproxEqRel(amax / 127.0, sc, 1e-6);
        var err2: f64 = 0;
        var sig2: f64 = 0;
        var dot: f64 = 0;
        var code_dot: f64 = 0;
        var qn: f64 = 0;
        for (x, codes, q) |v, c, qv| {
            try t.expect(c >= -127 and c <= 127);
            const back = @as(f32, @floatFromInt(c)) * sc;
            // half a step at most (plus the float rounding of x * inv)
            try t.expect(@abs(back - v) <= sc * 0.5001);
            err2 += (back - v) * (back - v);
            sig2 += v * v;
            dot += @as(f64, qv) * v;
            code_dot += @as(f64, qv) * @as(f64, @floatFromInt(c));
            qn += @as(f64, qv) * qv;
        }
        const l2 = @sqrt(err2 / sig2);
        // the kernels fold the scale out of the sum: (sum q * code) * scale
        const rel_dot = @abs(code_dot * sc - dot) / (@sqrt(qn) * @sqrt(sig2));
        worst_l2 = @max(worst_l2, l2);
        worst_dot = @max(worst_dot, rel_dot);
    }
    try t.expect(worst_l2 < 0.008);
    try t.expect(worst_dot < 0.008);

    // a zero row: scale 0 and every code 0, so it dequantizes to exact zeros
    var zero: [head_dim]f32 = @splat(0);
    var codes: [head_dim]i8 = undefined;
    try t.expectEqual(@as(f32, 0), quantRow(&zero, &codes));
    for (codes) |c| try t.expectEqual(@as(i8, 0), c);
    // the extreme values code to +-127 exactly
    zero[3] = -2.5;
    zero[9] = 2.5;
    _ = quantRow(&zero, &codes);
    try t.expectEqual(@as(i8, -127), codes[3]);
    try t.expectEqual(@as(i8, 127), codes[9]);
}

test "flashnext xpu int8 kv: stream and snapshot bytes at 128K are under 0.55x bf16, and bf16 sizes are unchanged" {
    const cap: usize = 131072;
    for ([_]ld.ModelShape{ .qwen4_35b, .fn125b }) |ms| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, ms);
            for ([_]bool{ false, true }) |mtp| {
                const bf = st.seqBytes(shp, mtp, false, cap);
                const q8 = st.seqBytes(shp, mtp, true, cap);
                try t.expect(@as(f64, @floatFromInt(q8)) < 0.55 * @as(f64, @floatFromInt(bf)));
                const sb = st.snapBytesFor(shp, tp, mtp, false, cap);
                const sq = st.snapBytesFor(shp, tp, mtp, true, cap);
                try t.expect(@as(f64, @floatFromInt(sq)) < 0.55 * @as(f64, @floatFromInt(sb)));

                // the bf16 formulas the int8 switch replaced, term for term
                const conv_b = (ld.gdn_taps - 1) * shp.gdn_conv * 2;
                const st_b = shp.nv * 128 * 128 * 4;
                const sproj_b = ld.max_verify_rows * shp.gdn_pw * 2;
                const kv_b = cap * shp.nkv * head_dim * 2;
                const ik_b = cap * index_dim * 2;
                const pl_b = ((cap + 3) / 4) * index_dim * 2;
                const attn_total = shp.ms.attn_n + @as(usize, @intFromBool(mtp));
                try t.expectEqual(shp.ms.linear_n * (conv_b + 2 * st_b + sproj_b) + attn_total * (2 * kv_b + ik_b + pl_b) + (ld.ple_tail_n + 2 * ld.max_verify_rows + 2) * shp.ms.wide * 2, bf);
                const at: u32 = 5003;
                const kv_s: u64 = @as(u64, at) * shp.nkv * head_dim * 2;
                const snap_bf: u64 = (@as(u64, shp.ms.linear_n) * (conv_b + st_b) + attn_total * (2 * kv_s + @as(u64, at) * index_dim * 2 + @as(u64, (at + 3) / 4) * index_dim * 2) + (ld.ple_tail_n + 1) * @as(u64, shp.ms.wide) * 2) * tp;
                try t.expectEqual(snap_bf, st.snapBytesFor(shp, tp, mtp, false, at));
            }
        }
    }

    // Qwen4-35B-A3B at TP 1, 256K, 10 QSA layers and the MTP layer: the attention caches of one stream
    const shp = try ld.TpShape.forTpShape(1, .qwen4_35b);
    const long: usize = 262144;
    const bf = 11 * st.AttnBytes.seq(shp.nkv, long, false).total();
    const q8 = 11 * st.AttnBytes.seq(shp.nkv, long, true).total();
    try t.expect(q8 < 3 << 30);
    try t.expect(bf - q8 > (34 << 30) / 10);
    // the ring: 4 MiB a layer (16384 rows x 128 bf16) whatever the context
    try t.expectEqual(@as(usize, 1 << 22), st.AttnBytes.seq(shp.nkv, long, true).ik);
    try t.expectEqual(@as(usize, 1 << 22), st.AttnBytes.seq(shp.nkv, 8, true).ik);
}

test "flashnext xpu phase arena: 8192-row shared arena strictly beats unshared sum and stays 256B aligned" {
    for ([_]usize{ 1, 2 }) |tp| {
        const shp = try ld.TpShape.forTpShape(tp, .qwen4_35b);
        const nb_max: usize = 262144 / ld.index_ratio;
        const sizes = st.PhaseSizes.field(shp, ld.max_chunk_rows, nb_max, ld.streams * ld.max_chunk_rows, ld.attn_tile_rows);
        try t.expectEqual(@as(usize, 0), sizes.ple_a % st.PhaseSizes.align_bytes);
        try t.expectEqual(@as(usize, 0), sizes.gdn_b % st.PhaseSizes.align_bytes);
        try t.expectEqual(@as(usize, 0), sizes.qsa_c % st.PhaseSizes.align_bytes);
        try t.expectEqual(@as(usize, 0), sizes.moe_d % st.PhaseSizes.align_bytes);
        try t.expect(sizes.total() < sizes.sum());
        // At 8192 rows, sharing the 4 disjoint phases saves > 450 MiB/rank on TP=2 and > 600 MiB on TP=1
        try t.expect(sizes.sum() - sizes.total() > (450 << 20));
    }
}

test "flashnext xpu int8 kv: rows are 256-byte K/V heads and 128-byte pooled blocks with one f32 scale each" {
    for ([_]usize{ 1, 2 }) |nkv| {
        const b = st.AttnBytes.seq(nkv, 1000, true);
        try t.expectEqual(1000 * nkv * 256, b.kv);
        try t.expectEqual(1000 * nkv * 4, b.kv_s);
        try t.expectEqual(@as(usize, 250 * 128), b.pl);
        try t.expectEqual(@as(usize, 250 * 4), b.pl_s);
        const bf = st.AttnBytes.seq(nkv, 1000, false);
        try t.expectEqual(@as(usize, 0), bf.kv_s);
        try t.expectEqual(@as(usize, 0), bf.pl_s);
        try t.expectEqual(2 * b.kv, bf.kv);
        // an int8 snapshot keeps the 4 ring rows of the open block: 1 KiB a layer
        try t.expectEqual(@as(usize, 1024), st.AttnBytes.snap(nkv, 1001, true).ik);
        try t.expectEqual(@as(usize, 1001 * 256), st.AttnBytes.snap(nkv, 1001, false).ik);
    }
}

test "flashnext xpu int8 kv: the 4096-row ring window of a snapshot never wraps and holds the open block" {
    var at: usize = 0;
    while (at < 3 * ring + 17) : (at += 1) {
        const row = st.ringBlockRow(at);
        try t.expect(row % 4 == 0);
        try t.expect(row + 4 <= ring);
        try t.expectEqual((at - at % 4) % ring, row);
        // the rows the next pool reads before position `at` are inside [row, row + 4) of the ring
        var p = at - at % 4;
        while (p < at) : (p += 1) try t.expect(p % ring >= row and p % ring < row + 4);
    }
}

/// A host model of the indexer-key path: every position's key is a distinct value, written to a full-length array
/// (the bf16 layout) and to the 4096-row ring (the int8 layout); each completed block's 4 keys are read from both.
const RingModel = struct {
    full: []u64,
    ring: [ring]u64 = @splat(0xdead),
    pooled: []u64,
    pos: usize = 0,
    stamp: u64 = 1,

    fn block(keys: [4]u64) u64 {
        return keys[0] *% 0x9e3779b97f4a7c15 +% keys[1] *% 0xbf58476d1ce4e5b9 +% keys[2] *% 0x94d049bb133111eb +% keys[3];
    }

    /// One forward pass of `rows` rows at `pos` (fn_attn_prep_int8 then fn_qsa_pool_int8). The ring must give every
    /// pooled block the same keys as the full array.
    fn pass(m: *RingModel, rows: usize) !void {
        const pos0 = m.pos;
        for (pos0..pos0 + rows) |p| {
            m.full[p] = m.stamp;
            m.ring[p & (ring - 1)] = m.stamp;
            m.stamp += 1;
        }
        var b = pos0 / 4;
        while (4 * b + 4 <= pos0 + rows) : (b += 1) {
            var from_full: [4]u64 = undefined;
            var from_ring: [4]u64 = undefined;
            for (0..4) |k| {
                from_full[k] = m.full[4 * b + k];
                from_ring[k] = m.ring[(4 * b + k) & (ring - 1)];
            }
            try t.expectEqualSlices(u64, &from_full, &from_ring);
            m.pooled[b] = block(from_ring);
        }
    }
};

test "flashnext xpu int8 kv: the indexer-key ring pools the same blocks as a full cache through prefill, verify rollback and snapshot restore" {
    const cap: usize = 160000;
    const full = try t.allocator.alloc(u64, cap);
    defer t.allocator.free(full);
    const pooled = try t.allocator.alloc(u64, cap / 4 + 1);
    defer t.allocator.free(pooled);
    @memset(full, 0);
    @memset(pooled, 0);
    var m: RingModel = .{ .full = full, .pooled = pooled };
    var prng = std.Random.DefaultPrng.init(0x41c);
    const rng = prng.random();

    var snap_at: ?usize = null;
    var snap_window: [4]u64 = undefined;
    var snap_full: []u64 = &.{};
    defer if (snap_full.len > 0) t.allocator.free(snap_full);
    var steps: usize = 0;
    while (m.pos + ld.max_chunk_rows + 16 < cap) : (steps += 1) {
        switch (rng.uintLessThan(u8, 5)) {
            // a prompt chunk of 1 to ld.max_chunk_rows rows
            0 => {
                const rows = 1 + rng.uintLessThan(usize, ld.max_chunk_rows);
                try m.pass(rows);
                m.pos += rows;
            },
            // a decode step
            1 => {
                try m.pass(1);
                m.pos += 1;
            },
            // a verify window of 2 to 16 rows, 1 to all of them kept (keepRows)
            2 => {
                const rows = 2 + rng.uintLessThan(usize, ld.max_verify_rows - 1);
                try m.pass(rows);
                m.pos += 1 + rng.uintLessThan(usize, rows);
            },
            // a snapshot: the first `pos` rows of the full cache, or the 4 ring rows of the open block
            3 => {
                const at = m.pos;
                const row = st.ringBlockRow(at);
                @memcpy(&snap_window, m.ring[row .. row + 4]);
                if (snap_full.len > 0) t.allocator.free(snap_full);
                snap_full = try t.allocator.dupe(u64, m.full[0..at]);
                snap_at = at;
            },
            // a restore: only the window goes back into the ring
            else => if (snap_at) |at| {
                const row = st.ringBlockRow(at);
                @memcpy(m.ring[row .. row + 4], &snap_window);
                @memcpy(m.full[0..at], snap_full);
                m.pos = at;
            },
        }
    }
    try t.expect(steps > 50);
    try t.expect(m.pos > 3 * ring);
}

test "flashnext xpu int8 kv: one work-group a KV head wherever the query heads of a KV head fit in 8 sub-groups" {
    const cases = [_]struct { ms: ld.ModelShape, tp: usize, gqa8: bool }{
        .{ .ms = .qwen4_35b, .tp = 1, .gqa8 = true }, // 16 / 2
        .{ .ms = .qwen4_35b, .tp = 2, .gqa8 = true }, // 8 / 1
        .{ .ms = .qwen4_35b, .tp = 4, .gqa8 = true }, // 4 / 1
        .{ .ms = .fn125b, .tp = 1, .gqa8 = false }, // 24 / 2 = 12: fn_attn_sparse_int8
        .{ .ms = .fn125b, .tp = 2, .gqa8 = false }, // 12 / 1
        .{ .ms = .fn125b, .tp = 4, .gqa8 = true }, // 6 / 1
    };
    for (cases) |c| {
        const shp = try ld.TpShape.forTpShape(c.tp, c.ms);
        try t.expectEqual(c.gqa8, ops.useGqa8(shp.nq, shp.nkv));
    }
    try t.expect(!ops.useGqa8(16, 3));
    try t.expect(!ops.useGqa8(16, 0));
}

/// The sparse kernels' fold over one slice of keys [j0, j1): chunks of 8, scores in log2 units (the key scale times
/// log2(e) / 16), one rescale a chunk. Returns m (log2 units), l and the 256 dims of o.
fn slice(q: []const f32, kc: []const i8, ks: []const f32, vc: []const i8, vs: []const f32, j0: usize, j1: usize, o: *[head_dim]f32) struct { m: f32, l: f32 } {
    const log2e: f32 = 1.4426950408889634;
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    @memset(o, 0);
    var jb = j0;
    while (jb < j1) : (jb += 8) {
        const bk = @min(8, j1 - jb);
        var s: [8]f32 = undefined;
        var mn = m;
        for (0..bk) |tt| {
            const j = jb + tt;
            var d: f32 = 0;
            for (0..head_dim) |i| d = @mulAdd(f32, q[i], @floatFromInt(kc[j * head_dim + i]), d);
            s[tt] = d * (ks[j] * (log2e / 16.0));
            mn = @max(mn, s[tt]);
        }
        const al: f32 = if (m == -std.math.inf(f32)) 0 else std.math.exp2(m - mn);
        l *= al;
        for (o) |*x| x.* *= al;
        for (0..bk) |tt| {
            const j = jb + tt;
            const p = std.math.exp2(s[tt] - mn);
            l += p;
            const pv = p * vs[j];
            for (0..head_dim) |i| o[i] = @mulAdd(f32, pv, @floatFromInt(vc[j * head_dim + i]), o[i]);
        }
        m = mn;
    }
    return .{ .m = m, .l = l };
}

test "flashnext xpu int8 kv: sliced log2 softmax and the merge equal one softmax over the dequantized keys" {
    var prng = std.Random.DefaultPrng.init(0x9a8);
    const rng = prng.random();
    for ([_]usize{ 1, 7, 8, 9, 31, 32, 33, 300, 2051 }) |nkeys| {
        const kc = try t.allocator.alloc(i8, nkeys * head_dim);
        defer t.allocator.free(kc);
        const vc = try t.allocator.alloc(i8, nkeys * head_dim);
        defer t.allocator.free(vc);
        const ks = try t.allocator.alloc(f32, nkeys);
        defer t.allocator.free(ks);
        const vs = try t.allocator.alloc(f32, nkeys);
        defer t.allocator.free(vs);
        var q: [head_dim]f32 = undefined;
        fill(rng, &q, -1, 1);
        for (0..nkeys) |j| {
            var row: [head_dim]f32 = undefined;
            fill(rng, &row, -3, 3);
            ks[j] = quantRow(&row, kc[j * head_dim ..][0..head_dim]);
            fill(rng, &row, -2, 2);
            vs[j] = quantRow(&row, vc[j * head_dim ..][0..head_dim]);
        }
        // the slices fn_attn_sparse_gqa8_int8 writes, then fn_attn_merge_gate's ascending merge in log2 units
        const used = (nkeys + 31) / 32;
        const pm = try t.allocator.alloc(f32, used);
        defer t.allocator.free(pm);
        const pl = try t.allocator.alloc(f32, used);
        defer t.allocator.free(pl);
        const po = try t.allocator.alloc([head_dim]f32, used);
        defer t.allocator.free(po);
        for (0..used) |sp| {
            const r = slice(&q, kc, ks, vc, vs, sp * 32, @min(sp * 32 + 32, nkeys), &po[sp]);
            pm[sp] = r.m;
            pl[sp] = r.l;
        }
        var mm: f32 = -std.math.inf(f32);
        for (pm) |v| mm = @max(mm, v);
        var l: f32 = 0;
        var o: [head_dim]f32 = @splat(0);
        for (0..used) |sp| {
            const w = std.math.exp2(pm[sp] - mm);
            l = @mulAdd(f32, pl[sp], w, l);
            for (0..head_dim) |i| o[i] = @mulAdd(f32, po[sp][i], w, o[i]);
        }
        // the reference: softmax(q . k / 16) . v over the dequantized rows, in f64
        const sc = try t.allocator.alloc(f64, nkeys);
        defer t.allocator.free(sc);
        var mx: f64 = -std.math.inf(f64);
        for (0..nkeys) |j| {
            var d: f64 = 0;
            for (0..head_dim) |i| d += @as(f64, q[i]) * @as(f64, @floatFromInt(kc[j * head_dim + i])) * ks[j];
            sc[j] = d / 16.0;
            mx = @max(mx, sc[j]);
        }
        var den: f64 = 0;
        var ref: [head_dim]f64 = @splat(0);
        for (0..nkeys) |j| {
            const p = @exp(sc[j] - mx);
            den += p;
            for (0..head_dim) |i| ref[i] += p * @as(f64, @floatFromInt(vc[j * head_dim + i])) * vs[j];
        }
        var err: f64 = 0;
        var mag: f64 = 0;
        for (0..head_dim) |i| {
            const got = o[i] / l;
            const want = ref[i] / den;
            err = @max(err, @abs(got - want));
            mag = @max(mag, @abs(want));
        }
        try t.expect(err <= 1e-5 * @max(mag, 1e-3));
    }
}
