//! Host checks of the XPU_FAST_PREFILL=1|2 kernels (zig/kernels/xpu/flashnext/fn_prefill_fast.cl) for rows > 16.
//! Mode 1 (BF16): CPU mirrors of the seven GEMMs run their loops on packed Q4-G32 weights in the device layout: the
//! launch grid (with the qmm L2 swizzle), 64-row tiles (64 pairs for the routed MoE, over pair rows gathered once),
//! PF_KC-group SLM chunks with a zero tail, the permuted DPAS operands, the sums in registers over the whole K loop,
//! and the epilogues. Every output must be written exactly once over the full grids of qwen4_35b and qwen4_125b at
//! TP 1/2/4. Each computed sum must equal one ascending chain of group updates from 0 bit for bit (so a row gets the
//! same bits in a prompt chunk of any size), stay within 1e-5 of the exact Q4 dot relative to its magnitude, and stay
//! within 5e-5 (and 1 BF16 step once |sum| >= 1/4) of the stock arithmetic (BF16 q, a 4-way split) and of the
//! fn_q4_fast.cl 1..16-row sum (its K partitions). The epilogues must give the BF16 outputs of their input sums.
//! Both modes: fn_moe_compact64 (its sub-group and work-group scans) against a serial prefix, the 64-pair tiling, and
//! fn_moe_combine_bf16 against the stock f32 combine of the same BF16 routed outputs.
//! Mode 2 (W4A8): mirrors of fn_act_q8_g32 (the permuted int8 bytes, scales and split xsum tiles), the int8 DPAS on
//! centered nibbles (bit for bit the integer dot), the bias DPAS and the per-group fma, and every W4A8 kernel's grid
//! and epilogue. Every output and scratch entry is written exactly once (R = 17 .. 512, both shapes, TP 1/2/4), tiles
//! read only inside their scratch, and every W4A8 sum equals its quantized math (int8 activations, split xsum terms)
//! in f64 to 1e-5 of its magnitude, with no NaN or Inf. The error against the exact and stock Q4 math of dense qmm,
//! hyper-connection down / up-mix and the routed up + down chain, for normal and heavy-tail (20 sigma outlier)
//! activations, is the int8 rounding of the activations, within the bounds of the int8 G32 floor (Bound), no NaN or Inf.
const std = @import("std");
const ld = @import("xpu_load.zig");
const q4f = @import("xpu_q4fast.zig");
const pf = @import("xpu_prefill.zig");
const t = std.testing;
const gpa = t.allocator;

fn toBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(f: f32) f32 {
    return fromBf16(toBf16(f));
}

fn bsilu(x: f32) f32 {
    return rbf(x / (1.0 + @exp(-x)));
}

fn bsig(x: f32) f32 {
    return rbf(1.0 / (1.0 + @exp(-x)));
}

fn swiglu(g: f32, u: f32) f32 {
    return rbf(bsilu(rbf(g)) * rbf(u));
}

/// fn_prefill_fast.cl hcd_store: (column < low ? ACT : INJ value, as the stored BF16).
fn hcdValue(sum: f32, act: bool) f32 {
    const y = rbf(rbf(sum) * 0.25);
    return if (act) bsilu(y) else rbf(2.0 * bsig(y));
}

/// One stream's up-mix term (hcu_term): rbf(bsig(rbf(acc)) * norm).
fn hcuTerm(acc: f32, norm: u16) f32 {
    return rbf(bsig(rbf(acc)) * fromBf16(norm));
}

fn ulps(a: f32, b: f32) u32 {
    const x: i32 = toBf16(a);
    const y: i32 = toBf16(b);
    return @abs(x - y);
}

/// PF_KPERM: the K slot (within a 16-K half) that lane l of the DPAS A operand holds.
fn kperm(l: usize) usize {
    return ((l >> 3) << 3) | ((l & 1) << 2) | ((l & 7) >> 1);
}

/// q4_pair: nibbles i and i + 4 of a word as the BF16 pair (128 + q_i, 128 + q_(i+4)).
fn q4Pair(w: u32, i: u5) u32 {
    return ((w >> (4 * i)) & 0x000F000F) | 0x43004300;
}

/// q4_unpack of one lane: the 16 DPAS B pairs of a group (b0 = pairs 0..7 for K 0-15, b1 = 8..15 for K 16-31).
fn q4Unpack(wv: [4]u32) [16]u32 {
    var b: [16]u32 = undefined;
    for (0..4) |i| {
        b[i] = q4Pair(wv[0], @intCast(i));
        b[i + 4] = q4Pair(wv[1], @intCast(i));
        b[8 + i] = q4Pair(wv[2], @intCast(i));
        b[8 + i + 4] = q4Pair(wv[3], @intCast(i));
    }
    return b;
}

/// The BF16 B value at DPAS K slot kappa (0..31) of an unpacked group, and the K of the A value it meets.
fn bAt(b: [16]u32, kappa: usize) u16 {
    return @truncate(b[kappa / 2] >> @intCast(16 * (kappa % 2)));
}

fn aK(kappa: usize) usize {
    return (kappa / 16) * 16 + kperm(kappa % 16);
}

/// One lane's weights at a tile group: 4 words (K 0-7 .. 24-31, nibble i at bits 4i), BF16 scale and bias.
const Wt = struct { wv: [4]u32, sc: u16, bi: u16 };

/// Packed Q4-G32 matrix: `tiles` 16-column tiles of `groups` 32-K groups, tile group tg = tile * groups + g.
const Packed = struct {
    groups: usize,
    tiles: usize,
    w: []u32,
    s: []u16,
    b: []u16,

    fn init(r: std.Random, k: usize, tiles: usize) !Packed {
        const n_tg = tiles * (k / 32);
        const p: Packed = .{ .groups = k / 32, .tiles = tiles, .w = try gpa.alloc(u32, n_tg * 64), .s = try gpa.alloc(u16, n_tg * 16), .b = try gpa.alloc(u16, n_tg * 16) };
        for (p.w) |*w| w.* = r.int(u32);
        for (p.s, p.b) |*s, *b| {
            const sc = rbf(std.math.ldexp(1.0 + r.float(f32), r.intRangeAtMost(i32, -9, -5)));
            s.* = toBf16(sc);
            b.* = toBf16(-sc * 16.0 * r.float(f32));
        }
        return p;
    }

    fn deinit(p: Packed) void {
        gpa.free(p.w);
        gpa.free(p.s);
        gpa.free(p.b);
    }

    fn count(p: Packed) usize {
        return p.tiles * p.groups;
    }

    fn at(p: *const Packed, tg: usize, l: usize) Wt {
        var wt: Wt = .{ .wv = undefined, .sc = p.s[tg * 16 + l], .bi = p.b[tg * 16 + l] };
        for (0..4) |j| wt.wv[j] = p.w[tg * 64 + j * 16 + l];
        return wt;
    }
};

fn randomRows(r: std.Random, n: usize) ![]u16 {
    const x = try gpa.alloc(u16, n);
    for (x) |*v| v.* = toBf16(r.floatNorm(f32) * 0.25);
    return x;
}

/// The group update of fn_prefill_fast.cl PF_GROUP: DPAS as exact BF16 products summed in f32 over the K slots
/// (A at K aK(kappa), B the unpacked magic-bias pair 128 + q) and the row sum xs against ONES, then
/// q = fma(d, sc, fma(xs, fma(-128, sc, bi), q)).
fn fastStep(q: f32, a: []const u16, wt: Wt) f32 {
    const b = q4Unpack(wt.wv);
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |kappa| {
        const av = fromBf16(a[aK(kappa)]);
        xs += av;
        d += av * fromBf16(bAt(b, kappa));
    }
    const sc = fromBf16(wt.sc);
    const ba = @mulAdd(f32, -128.0, sc, fromBf16(wt.bi));
    return @mulAdd(f32, d, sc, @mulAdd(f32, xs, ba, q));
}

fn nibble(wt: Wt, k: usize) f32 {
    return @floatFromInt((wt.wv[k / 8] >> @intCast(4 * (k % 8))) & 15);
}

/// The fn_q4_fast.cl group update: K order, q = fma(xs, fma(-128, sc, bi), fma(d, sc, q)).
fn k2Step(q: f32, a: []const u16, wt: Wt) f32 {
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |k| {
        const av = fromBf16(a[k]);
        xs += av;
        d += av * (128.0 + nibble(wt, k));
    }
    const sc = fromBf16(wt.sc);
    return @mulAdd(f32, xs, @mulAdd(f32, -128.0, sc, fromBf16(wt.bi)), @mulAdd(f32, d, sc, q));
}

/// The stock update (fn_dpas.cl, fn_moe_head.cl): B = BF16 q, q = fma(xs, bi, fma(d, sc, q)).
fn stockStep(q: f32, a: []const u16, wt: Wt) f32 {
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |k| {
        const av = fromBf16(a[k]);
        xs += av;
        d += av * nibble(wt, k);
    }
    return @mulAdd(f32, xs, fromBf16(wt.bi), @mulAdd(f32, d, fromBf16(wt.sc), q));
}

/// One ascending chain of fast group updates from 0: the sum of every fast prefill tile, for any tile and chunk.
fn chainSum(p: *const Packed, tgb: usize, ng: usize, x: []const u16, l: usize) f32 {
    var q: f32 = 0;
    for (0..ng) |g| q = fastStep(q, x[g * 32 ..][0..32], p.at(tgb + g, l));
    return q;
}

/// fn_q4_fast.cl 1..16-row sum of one output: `parts` K partitions, each from q = 0 in ascending groups, left fold.
fn k2Sum(p: *const Packed, tgb: usize, ng: usize, parts: usize, x: []const u16, l: usize) f32 {
    const gps = ng / parts;
    var acc: f32 = 0;
    for (0..parts) |pi| {
        var q: f32 = 0;
        for (pi * gps..(pi + 1) * gps) |g| q = k2Step(q, x[g * 32 ..][0..32], p.at(tgb + g, l));
        acc = if (pi == 0) q else acc + q;
    }
    return acc;
}

fn stockSum(p: *const Packed, tgb: usize, ng: usize, x: []const u16, l: usize) f32 {
    const parts: usize = if (ng >= 16 and ng % 4 == 0) 4 else 1;
    const gps = ng / parts;
    var acc: f32 = 0;
    for (0..parts) |pi| {
        var q: f32 = 0;
        for (pi * gps..(pi + 1) * gps) |g| q = stockStep(q, x[g * 32 ..][0..32], p.at(tgb + g, l));
        acc = if (pi == 0) q else acc + q;
    }
    return acc;
}

/// The exact dequantized dot sum(a * (sc * q + bi)) and sum(|a * (sc * q + bi)|), in f64.
fn exactSum(p: *const Packed, tgb: usize, ng: usize, x: []const u16, l: usize) struct { dot: f64, norm: f64 } {
    var dot: f64 = 0;
    var norm: f64 = 0;
    for (0..ng) |g| {
        const wt = p.at(tgb + g, l);
        for (0..32) |k| {
            const v = @as(f64, fromBf16(x[g * 32 + k])) * (@as(f64, fromBf16(wt.sc)) * nibble(wt, k) + @as(f64, fromBf16(wt.bi)));
            dot += v;
            norm += @abs(v);
        }
    }
    return .{ .dot = dot, .norm = norm };
}

/// A sum against its references: the one-chain bits, exact within 1e-5 of its magnitude, the stock and fn_q4_fast.cl
/// within 5e-5 and within 1 BF16 step once |reference| >= 1/4 (where a BF16 step is above the f32 rounding of these
/// sums).
const Ref = struct {
    n: usize = 0,
    max_stock: f32 = 0,
    max_k2: f32 = 0,
    max_rel: f64 = 0,
    max_ulp: u32 = 0,

    /// Checks `got` and returns the one-chain sum (equal to it).
    fn sum(c: *Ref, got: f32, p: *const Packed, tgb: usize, ng: usize, parts: usize, x: []const u16, l: usize) !f32 {
        const ch = chainSum(p, tgb, ng, x, l);
        try t.expectEqual(@as(u32, @bitCast(ch)), @as(u32, @bitCast(got)));
        const st = stockSum(p, tgb, ng, x, l);
        c.max_stock = @max(c.max_stock, @abs(got - st));
        if (@abs(st) >= 0.25) c.max_ulp = @max(c.max_ulp, ulps(got, st));
        const k2 = k2Sum(p, tgb, ng, parts, x, l);
        c.max_k2 = @max(c.max_k2, @abs(got - k2));
        if (@abs(k2) >= 0.25) c.max_ulp = @max(c.max_ulp, ulps(got, k2));
        const ex = exactSum(p, tgb, ng, x, l);
        c.max_rel = @max(c.max_rel, @abs(@as(f64, got) - ex.dot) / @max(ex.norm, 1e-30));
        c.n += 1;
        return ch;
    }

    fn done(c: Ref, comptime what: []const u8, args: anytype) !void {
        std.debug.print("xpu prefill " ++ what ++ ": {d} sums equal one chain; max_abs_err vs stock {e:.2}, vs fn_q4_fast.cl {e:.2}, max {d} bf16 steps; vs exact max rel {e:.2}\n", args ++ .{ c.n, c.max_stock, c.max_k2, c.max_ulp, c.max_rel });
        try t.expect(c.n > 0);
        try t.expect(c.max_stock <= 5e-5);
        try t.expect(c.max_k2 <= 5e-5);
        try t.expect(c.max_ulp <= 1);
        try t.expect(c.max_rel <= 1e-5);
    }
};

/// An output buffer: values, write counts, and which values the mirror computed (geometry-only tiles write null).
const Out = struct {
    val: []f32,
    hits: []u8,
    done: []bool,

    fn init(n: usize) !Out {
        const o: Out = .{ .val = try gpa.alloc(f32, n), .hits = try gpa.alloc(u8, n), .done = try gpa.alloc(bool, n) };
        @memset(o.hits, 0);
        @memset(o.done, false);
        return o;
    }

    fn deinit(o: Out) void {
        gpa.free(o.val);
        gpa.free(o.hits);
        gpa.free(o.done);
    }

    fn put(o: *Out, i: usize, v: ?f32) void {
        o.hits[i] += 1;
        if (v) |x| {
            o.val[i] = x;
            o.done[i] = true;
        }
    }

    fn once(o: Out) !void {
        for (o.hits) |h| try t.expectEqual(@as(u8, 1), h);
    }

    fn never(o: Out) !void {
        for (o.hits) |h| try t.expectEqual(@as(u8, 0), h);
    }
};

const Rows = [pf.tile_rows]?[]const u16;

fn rowsOf(x: []const u16, stride: usize, m0: usize, vrows: usize) Rows {
    var rows: Rows = @splat(null);
    for (0..vrows) |j| rows[j] = x[(m0 + j) * stride ..][0..stride];
    return rows;
}

fn has(list: []const usize, v: usize) bool {
    return std.mem.indexOfScalar(usize, list, v) != null;
}

/// Row blocks a tile runs: PF_KLOOP_WIDE (and W8_TILE) take 8, 4 or 2, whichever covers nblk.
fn blocks(nblk: usize) usize {
    return if (nblk > 4) 8 else if (nblk > 2) 4 else 2;
}

/// W8_TILE32 (tiles of at most 32 rows): 4 or 2 row blocks.
fn blocks32(nblk: usize) usize {
    return if (nblk > 2) 4 else 2;
}

/// fn_prefill_fast.cl PF_KLOOP of one active sub-group: every chunk runs chunk_groups group steps (a step past ng sees
/// zero rows and zero row sums with the weights of group ng - 1), each updating the sums of its blocks. Rows past the
/// valid ones are zero in the kernel (their sums stay 0 and are never stored), so the mirror skips them.
fn kloop(kernel: pf.Kernel, p: *const Packed, tgb: usize, ng: usize, nblk: usize, rows: *const Rows, q: *[pf.tile_rows][16]f32) !void {
    const nb = blocks(nblk);
    try t.expect(nb >= nblk and nb * 8 <= pf.tileRows(kernel));
    q.* = @splat(@splat(0));
    const zero: [32]u16 = @splat(0);
    const nch = (ng + pf.chunk_groups - 1) / pf.chunk_groups;
    for (0..nch * pf.chunk_groups) |g| {
        const wg = @min(g, ng - 1);
        for (0..16) |l| {
            const wt = p.at(tgb + wg, l);
            for (0..nb * 8) |j| {
                if (rows[j]) |x| q[j][l] = fastStep(q[j][l], if (g < ng) x[g * 32 ..][0..32] else &zero, wt);
            }
        }
    }
}

const Tile = struct { m0: usize, vrows: usize, nblk: usize };

fn rowTile(gy: usize, rows: usize) Tile {
    const m0 = gy * pf.tile_rows;
    const vrows = @min(pf.tile_rows, rows - m0);
    return .{ .m0 = m0, .vrows = vrows, .nblk = (vrows + 7) / 8 };
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel mirrors. `p == null` (or a tile outside `want`) runs the geometry only: grid, guards, reads and writes.

/// fn_qmm_bf16_fast / fn_qmm_f32_fast: Y (rows x n) sums, work-groups mapped to tiles by the L2 swizzle.
fn runQmm(p: ?*const Packed, tg_total: usize, x: []const u16, k: usize, n: usize, rows: usize, want: []const usize, y: *Out) !void {
    const groups = k / 32;
    const nbt = (n + 15) / 16;
    const nx: usize = pf.qmmX(n);
    const ny: usize = pf.rowTiles(rows);
    for (0..nx) |gx| {
        for (0..ny) |gy| {
            const tile = pf.qmmTile(nx, ny, gx, gy);
            try t.expect(tile.col < nx and tile.row < ny);
            const rt = rowTile(tile.row, rows);
            for (0..pf.qmm_tiles) |sg| {
                const nb = tile.col * pf.qmm_tiles + sg;
                if (nb >= nbt) continue;
                try t.expect((nb + 1) * groups <= tg_total);
                const comp = p != null and has(want, nb);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) try kloop(.qmm, p.?, nb * groups, groups, rt.nblk, &rowsOf(x, k, rt.m0, rt.vrows), &acc);
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= n) continue;
                    for (0..rt.vrows) |j| y.put((rt.m0 + j) * n + col, if (comp) acc[j][l] else null);
                }
            }
        }
    }
}

/// fn_hc_down_wide_fast: sums (rows x ndn), ACT (rows x low), INJ (rows x 4).
fn runHcDown(ms: ld.ModelShape, p: ?*const Packed, tg_total: usize, x: []const u16, rows: usize, ndn: usize, has_inj: bool, want: []const usize, sums: *Out, act: *Out, inj: *Out) !void {
    const per_wg = pf.hcDownTilesPerWg(ms.low);
    const ng = ms.wide / 32;
    for (0..pf.hcDownX(ndn, per_wg)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            for (0..per_wg) |sg| {
                const nb = gx * per_wg + sg;
                if (nb >= (ndn + 15) / 16) continue;
                try t.expect((nb + 1) * ng <= tg_total);
                const comp = p != null and has(want, nb);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) try kloop(.hc_down, p.?, nb * ng, ng, rt.nblk, &rowsOf(x, ms.wide, rt.m0, rt.vrows), &acc);
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= ndn) continue;
                    for (0..rt.vrows) |j| {
                        const r = rt.m0 + j;
                        const v: ?f32 = if (comp) acc[j][l] else null;
                        sums.put(r * ndn + col, v);
                        if (col < ms.low) {
                            act.put(r * ms.low + col, if (v) |s| hcdValue(s, true) else null);
                        } else if (has_inj) {
                            try t.expect(col - ms.low < ld.streams);
                            inj.put(r * ld.streams + (col - ms.low), if (v) |s| hcdValue(s, false) else null);
                        }
                    }
                }
            }
        }
    }
}

/// fn_hc_upmix_dpas_fast: sums (rows x 4 * dims, stream-major) and MIXED (rows x dims). Streams 1..3 hand their BF16
/// terms to stream 0 through SLM ([column tile][stream 1..3][block][row][lane]); stream 0 adds 0, t0, t1, t2, t3.
fn runHcUpmix(ms: ld.ModelShape, p: ?*const Packed, tg_total: usize, x: []const u16, norm: []const u16, rows: usize, want: []const usize, sums: *Out, mixed: *Out) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.low / 32;
    const ex_len = pf.hc_upmix_tiles * 3 * pf.tile_rows * 16;
    try t.expectEqual(pf.exchangeBytes(.hc_upmix), ex_len * 2);
    for (0..pf.hcUpmixX(ld.streams * ms.dims)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            const comp = p != null and has(want, gx);
            var accs: [4 * pf.hc_upmix_tiles][pf.tile_rows][16]f32 = undefined;
            var ex: [ex_len]?u16 = @splat(null);
            for (0..4 * pf.hc_upmix_tiles) |sg| {
                const s = sg & 3;
                const ct = sg >> 2;
                const nb0 = gx * pf.hc_upmix_tiles + ct;
                const tgb = (s * d_tiles + nb0) * ng;
                try t.expect(tgb + ng <= tg_total);
                if (comp) try kloop(.hc_upmix, p.?, tgb, ng, rt.nblk, &rowsOf(x, ms.low, rt.m0, rt.vrows), &accs[sg]);
                for (0..16) |l| {
                    const col = nb0 * 16 + l;
                    for (0..rt.vrows) |j| sums.put((rt.m0 + j) * ld.streams * ms.dims + s * ms.dims + col, if (comp) accs[sg][j][l] else null);
                }
                if (s == 0) continue;
                for (0..pf.tile_rows) |j| {
                    for (0..16) |l| {
                        const i = (((ct * 3 + s - 1) * (pf.tile_rows / 8) + j / 8) * 8 + j % 8) * 16 + l;
                        try t.expect(ex[i] == null);
                        const r = rt.m0 + j;
                        ex[i] = if (comp and j < rt.vrows) toBf16(hcuTerm(accs[sg][j][l], norm[r * ms.wide + s * ms.dims + nb0 * 16 + l])) else 0;
                    }
                }
            }
            for (0..pf.hc_upmix_tiles) |ct| {
                for (0..rt.vrows) |j| {
                    for (0..16) |l| {
                        const col = (gx * pf.hc_upmix_tiles + ct) * 16 + l;
                        const r = rt.m0 + j;
                        var total: f32 = 0;
                        if (comp) {
                            total += hcuTerm(accs[ct * 4][j][l], norm[r * ms.wide + col]);
                            for (1..4) |s| total += fromBf16(ex[(((ct * 3 + s - 1) * (pf.tile_rows / 8) + j / 8) * 8 + j % 8) * 16 + l].?);
                        }
                        mixed.put(r * ms.dims + col, if (comp) rbf(total * 0.25) else null);
                    }
                }
            }
        }
    }
}

const Grp = struct { le: usize, m: usize, p0: usize };

/// An EXP_GRP64 entry of fn_moe_compact64 (G64_LE, G64_M, G64_P0).
fn grpDecode(e: i32) Grp {
    const g: u32 = @bitCast(e);
    return .{ .le = g >> 23, .m = (g >> 16) & 0x7F, .p0 = g & 0xFFFF };
}

/// fn_moe_gather_bf16: XG row p = X row of pair p, for the n_pairs pairs (work-groups past N_ACT[1] return).
fn gatherBf16(x: []const u16, dims: usize, active: []const i32, n_pairs: usize, grid: usize, xg: []u16, hits: []u8) !void {
    for (0..grid) |p| {
        if (p >= n_pairs) continue;
        const row: usize = @intCast((active[p] >> 14) & 0x3FFF);
        if (x.len > 0) @memcpy(xg[p * dims ..][0..dims], x[row * dims ..][0..dims]);
        hits[p] += 1;
    }
}

/// fn_moe_up_dpas_fast: gate and up sums and MOE_ACT (pairs x moe_w) on the gathered pair rows XG.
fn runMoeUp(ms: ld.ModelShape, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, xg: []const u16, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, gs: *Out, us: *Out, moe_act: *Out) !void {
    const moe_tiles = ms.moe_w / 16;
    const ng = ms.dims / 32;
    for (0..pf.moeUpX(ms.moe_w)) |gx| {
        for (0..grid_y) |gy| {
            if (gy >= n_act) continue;
            const e = grpDecode(exp_grp[gy]);
            try t.expect(e.m >= 1 and e.m <= pf.moe_rows);
            var rows: Rows = @splat(null);
            if (gate != null) rows = rowsOf(xg, ms.dims, e.p0, e.m);
            const nblk = (e.m + 7) / 8;
            for (0..pf.moe_up_tiles) |ct| {
                const nb_col = gx * pf.moe_up_tiles + ct;
                const tgb = (e.le * moe_tiles + nb_col) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = gate != null and has(want, nb_col);
                var ga: [pf.tile_rows][16]f32 = undefined;
                var ua: [pf.tile_rows][16]f32 = undefined;
                if (comp) {
                    try kloop(.moe_up, gate.?, tgb, ng, nblk, &rows, &ga);
                    try kloop(.moe_up, up.?, tgb, ng, nblk, &rows, &ua);
                }
                for (0..16) |l| {
                    for (0..e.m) |j| {
                        const i = (e.p0 + j) * ms.moe_w + nb_col * 16 + l;
                        gs.put(i, if (comp) ga[j][l] else null);
                        us.put(i, if (comp) ua[j][l] else null);
                        moe_act.put(i, if (comp) swiglu(ga[j][l], rbf(ua[j][l])) else null);
                    }
                }
            }
        }
    }
}

/// fn_moe_down_dpas_fast: the sums and MOE_DOWN (pairs x dims), BF16.
fn runMoeDown(ms: ld.ModelShape, p: ?*const Packed, tg_total: usize, moe_act: []const u16, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, sums: *Out, down: *Out) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.moe_w / 32;
    for (0..pf.moeDownX(ms.dims)) |gx| {
        for (0..grid_y) |gy| {
            if (gy >= n_act) continue;
            const e = grpDecode(exp_grp[gy]);
            try t.expect(e.m >= 1 and e.m <= pf.moe_rows);
            const nblk = (e.m + 7) / 8;
            for (0..pf.moe_down_tiles) |sg| {
                const nb_col = gx * pf.moe_down_tiles + sg;
                const tgb = (e.le * d_tiles + nb_col) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = p != null and has(want, nb_col);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) try kloop(.moe_down, p.?, tgb, ng, nblk, &rowsOf(moe_act, ms.moe_w, e.p0, e.m), &acc);
                for (0..16) |l| {
                    for (0..e.m) |j| {
                        const i = (e.p0 + j) * ms.dims + nb_col * 16 + l;
                        sums.put(i, if (comp) acc[j][l] else null);
                        down.put(i, if (comp) rbf(acc[j][l]) else null);
                    }
                }
            }
        }
    }
}

/// fn_moe_sh_up_dpas_fast: gate and up sums and SH_ACT (rows x sh_w).
fn runShUp(ms: ld.ModelShape, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, x: []const u16, rows: usize, sh_w: usize, want: []const usize, gs: *Out, us: *Out, sh_act: *Out) !void {
    const ng = ms.dims / 32;
    for (0..pf.shUpX(sh_w)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            for (0..pf.sh_up_tiles) |ct| {
                const nb = gx * pf.sh_up_tiles + ct;
                if (nb >= sh_w / 16) continue;
                try t.expect((nb + 1) * ng <= tg_total);
                const comp = gate != null and has(want, nb);
                var ga: [pf.tile_rows][16]f32 = undefined;
                var ua: [pf.tile_rows][16]f32 = undefined;
                if (comp) {
                    const tr = rowsOf(x, ms.dims, rt.m0, rt.vrows);
                    try kloop(.sh_up, gate.?, nb * ng, ng, rt.nblk, &tr, &ga);
                    try kloop(.sh_up, up.?, nb * ng, ng, rt.nblk, &tr, &ua);
                }
                for (0..16) |l| {
                    for (0..rt.vrows) |j| {
                        const i = (rt.m0 + j) * sh_w + nb * 16 + l;
                        gs.put(i, if (comp) ga[j][l] else null);
                        us.put(i, if (comp) ua[j][l] else null);
                        sh_act.put(i, if (comp) swiglu(ga[j][l], rbf(ua[j][l])) else null);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// fn_moe_compact64 and fn_moe_combine_bf16 (both modes).

/// The outputs of fn_moe_compact64.
const Compact = struct {
    active: []i32,
    exp_grp: []i32,
    row_list: []i32,
    n_tiles: usize,
    n_pairs: usize,

    fn deinit(c: Compact) void {
        gpa.free(c.active);
        gpa.free(c.exp_grp);
        gpa.free(c.row_list);
    }
};

/// Mirror of fn_moe_compact64 (WG 256, FN_E_PER experts a thread): per-expert counts, each thread's pair and tile
/// sums, the sub-group exclusive scans plus the scan of the 16 sub-group totals, the EXP_GRP64 tiles of each expert,
/// then the pairs of each row in ascending slot order (rows in ascending order: one of the atomic orders).
fn compact64(picks: []const i32, rows: usize, slots: usize, topk: usize, experts: usize, first_e: usize, local_e: usize) !Compact {
    const e_per = (experts + 255) / 256;
    const cnt = try gpa.alloc(usize, experts);
    defer gpa.free(cnt);
    @memset(cnt, 0);
    for (0..rows) |r| for (0..topk) |k| {
        const le = picks[r * slots + k] - @as(i32, @intCast(first_e));
        if (le >= 0 and le < local_e) cnt[@intCast(le)] += 1;
    };
    var cs: [256]usize = undefined;
    var gs: [256]usize = undefined;
    for (0..256) |tid| {
        cs[tid] = 0;
        gs[tid] = 0;
        for (0..e_per) |i| {
            const e = tid * e_per + i;
            const c = if (e < local_e) cnt[e] else 0;
            cs[tid] += c;
            gs[tid] += (c + 63) / 64;
        }
    }
    var sg_c: [16]usize = @splat(0);
    var sg_g: [16]usize = @splat(0);
    for (0..256) |tid| {
        sg_c[tid / 16] += cs[tid];
        sg_g[tid / 16] += gs[tid];
    }
    var n_pairs: usize = 0;
    var n_tiles: usize = 0;
    for (0..16) |i| {
        n_pairs += sg_c[i];
        n_tiles += sg_g[i];
    }
    const out: Compact = .{
        .active = try gpa.alloc(i32, @max(n_pairs, 1)),
        .exp_grp = try gpa.alloc(i32, @max(n_tiles, 1)),
        .row_list = try gpa.alloc(i32, rows * slots),
        .n_tiles = n_tiles,
        .n_pairs = n_pairs,
    };
    @memset(out.active, -7);
    @memset(out.exp_grp, -7);
    @memset(out.row_list, -7);
    const cur = try gpa.alloc(usize, experts);
    defer gpa.free(cur);
    const tile_hits = try gpa.alloc(u8, @max(n_tiles, 1));
    defer gpa.free(tile_hits);
    @memset(tile_hits, 0);
    for (0..256) |tid| {
        const sg = tid / 16;
        const lane = tid % 16;
        var p0: usize = 0;
        var g0: usize = 0;
        for (0..lane) |l2| {
            p0 += cs[sg * 16 + l2];
            g0 += gs[sg * 16 + l2];
        }
        for (0..sg) |i| {
            p0 += sg_c[i];
            g0 += sg_g[i];
        }
        for (0..e_per) |i| {
            const e = tid * e_per + i;
            const c = if (e < local_e) cnt[e] else 0;
            if (c == 0) continue;
            cur[e] = p0;
            var tt: usize = 0;
            while (tt * 64 < c) : (tt += 1) {
                out.exp_grp[g0 + tt] = @bitCast(pf.expGrp64(e, @min(64, c - tt * 64), p0 + tt * 64));
                tile_hits[g0 + tt] += 1;
            }
            g0 += (c + 63) / 64;
            p0 += c;
        }
    }
    for (tile_hits[0..n_tiles]) |h| try t.expectEqual(@as(u8, 1), h);
    for (0..rows) |r| {
        var rc: usize = 0;
        for (0..topk) |k| {
            const le = picks[r * slots + k] - @as(i32, @intCast(first_e));
            if (le >= 0 and le < local_e) {
                const e: usize = @intCast(le);
                const pair = cur[e];
                cur[e] += 1;
                out.active[pair] = @intCast((r << 14) | (k << 10) | e);
                out.row_list[r * slots + rc] = @intCast(pair);
                rc += 1;
            }
        }
        out.row_list[r * slots + rc] = -1;
    }
    return out;
}

/// fn_moe_combine_bf16 of one output: the fma chain in ascending ROW_LIST order (live flags, pair 0 for the
/// dead ones) over the BF16 routed outputs, then the shared expert.
fn combineBf16(md: []const u16, sh: []const f32, active: []const i32, row_list: []const i32, wts: []const f32, slots: usize, topk: usize, dims: usize, has_sh: bool, row: usize, col: usize) f32 {
    var pair: [16]usize = undefined;
    var live: [16]bool = undefined;
    var on = true;
    for (0..topk) |c| {
        const p = row_list[row * slots + c];
        on = on and p >= 0;
        live[c] = on;
        pair[c] = if (on) @intCast(p) else 0;
    }
    var total: f32 = 0;
    for (0..topk) |c| {
        const slot: usize = @intCast((active[pair[c]] >> 10) & 0xF);
        const w = wts[row * slots + (if (live[c]) slot else 0)];
        if (live[c]) total = @mulAdd(f32, fromBf16(md[pair[c] * dims + col]), w, total);
    }
    if (has_sh) total = @mulAdd(f32, sh[row * dims + col], wts[row * slots + topk], total);
    return total;
}

/// The stock fn_moe_combine (fn_moe_head.cl) over f32 routed outputs.
fn combineStock(md: []const f32, sh: []const f32, active: []const i32, row_list: []const i32, wts: []const f32, slots: usize, topk: usize, dims: usize, has_sh: bool, row: usize, col: usize) f32 {
    var total: f32 = 0;
    for (0..topk) |c| {
        const p = row_list[row * slots + c];
        if (p < 0) break;
        const pi: usize = @intCast(p);
        const slot: usize = @intCast((active[pi] >> 10) & 0xF);
        total = @mulAdd(f32, md[pi * dims + col], wts[row * slots + slot], total);
    }
    if (has_sh) total = @mulAdd(f32, sh[row * dims + col], wts[row * slots + topk], total);
    return total;
}

/// Random top-k picks of `rows` rows (distinct experts per row) in a [rows][slots] PICK buffer.
fn randomPicks(r: std.Random, rows: usize, ms: ld.ModelShape, hot: usize) ![]i32 {
    const picks = try gpa.alloc(i32, rows * ms.slots);
    @memset(picks, -1);
    for (0..rows) |row| {
        var chosen: std.StaticBitSet(512) = .empty;
        var got: usize = 0;
        while (got < ms.topk) {
            // `hot` > 0: most picks fall on the first `hot` experts (tiles of 64 and more pairs)
            const ex = if (hot > 0 and r.uintLessThan(usize, 4) != 0) r.uintLessThan(usize, hot) else r.uintLessThan(usize, ms.experts_n);
            if (chosen.isSet(ex)) continue;
            chosen.set(ex);
            picks[row * ms.slots + got] = @intCast(ex);
            got += 1;
        }
    }
    return picks;
}

// ---------------------------------------------------------------------------------------------------------------
// XPU_FAST_PREFILL=2 (W4A8) mirrors.

/// Q8_SLOT_K: the K (in a group) of activation byte slot s = 8 j + 4 h + b: 8 j + 2 b + h.
fn slotK(s: usize) usize {
    return (s / 8) * 8 + (s % 4) * 2 + (s / 4) % 2;
}

/// convert_int_rte(x * inv) clamped to -127..127.
fn q8Round(x: f32, inv: f32) i32 {
    const y = x * inv;
    var rr = @round(y);
    if (@abs(y - @trunc(y)) == 0.5) rr = 2.0 * @round(y / 2.0);
    return @intFromFloat(std.math.clamp(rr, -127.0, 127.0));
}

/// q4_i8: dword d = 2 j + h of a lane's B operand: nibbles h, h + 2, h + 4, h + 6 of word j as bytes u - 8.
fn q4I8(wv: [4]u32) [32]i8 {
    var b: [32]i8 = undefined;
    for (0..8) |d| {
        const w = wv[d / 2];
        const v = (((w >> @intCast(4 * (d % 2))) & 0x0F0F0F0F) +% 0x78787878) ^ 0x80808080;
        for (0..4) |bb| b[4 * d + bb] = @bitCast(@as(u8, @truncate(v >> @intCast(8 * bb))));
    }
    return b;
}

/// intel_sub_group_i8_i8_matrix_mad_k32 of one output: the 32 byte slots of the A row against the B column.
fn i8Dot(a: []const u8, wv: [4]u32) i32 {
    const b = q4I8(wv);
    var d: i32 = 0;
    for (0..32) |sl| d += @as(i32, @as(i8, @bitCast(a[sl]))) * @as(i32, b[sl]);
    return d;
}

/// A quantized activation (fn_prefill_fast.cl: XQ [ms][k], XS [k/32][ms], XB [gt][4][ms][16]) with write counts.
/// XS and XB start as NaN and XQ as 0x5A, so a read of an entry nobody wrote shows up in a result.
const Q8Buf = struct {
    ms: usize,
    k: usize,
    xq: []u8,
    xs: []f32,
    xb: []u16,
    hq: []u8, // per (row, group)
    hs: []u8,
    hb: []u8,

    fn init(ms: usize, k: usize) !Q8Buf {
        const g = k / 32;
        const gt = (g + 15) / 16;
        const q: Q8Buf = .{
            .ms = ms,
            .k = k,
            .xq = try gpa.alloc(u8, ms * k),
            .xs = try gpa.alloc(f32, g * ms),
            .xb = try gpa.alloc(u16, gt * 4 * ms * 16),
            .hq = try gpa.alloc(u8, ms * g),
            .hs = try gpa.alloc(u8, g * ms),
            .hb = try gpa.alloc(u8, gt * 4 * ms * 16),
        };
        @memset(q.xq, 0x5A);
        @memset(q.xs, std.math.nan(f32));
        @memset(q.xb, 0x7FC0);
        @memset(q.hq, 0);
        @memset(q.hs, 0);
        @memset(q.hb, 0);
        return q;
    }

    fn deinit(q: Q8Buf) void {
        gpa.free(q.xq);
        gpa.free(q.xs);
        gpa.free(q.xb);
        gpa.free(q.hq);
        gpa.free(q.hs);
        gpa.free(q.hb);
    }

    fn groups(q: Q8Buf) usize {
        return q.k / 32;
    }

    /// Q8_XB(row, g / 16, ms) + part ms 16 + g % 16.
    fn bIdx(q: Q8Buf, row: usize, g: usize, part: usize) usize {
        return ((g / 16 * 4 + part) * q.ms + row) * 16 + g % 16;
    }

    /// Store one quantized group (q in K order) of a row: bytes in slot order, the scale, the 4 split xsum parts.
    fn store(q: *Q8Buf, row: usize, g: usize, qk: [32]i32, sx: f32, xsum: f32, comp: bool) void {
        q.hq[row * q.groups() + g] += 1;
        q.hs[g * q.ms + row] += 1;
        for (0..4) |part| q.hb[q.bIdx(row, g, part)] += 1;
        if (!comp) return;
        for (0..32) |sl| q.xq[row * q.k + g * 32 + sl] = @bitCast(@as(i8, @intCast(qk[slotK(sl)])));
        q.xs[g * q.ms + row] = sx;
        const parts = splitXsum(xsum);
        for (0..4) |part| q.xb[q.bIdx(row, g, part)] = parts[part];
    }

    /// XQ and XS of rows 0 .. rows - 1 written once and no other. XB: the same, or with `padded` (fn_act_q8_g32) every
    /// group slot of the 16-group tiles of rows 0 .. 8 ceil(rows / 8) - 1.
    fn once(q: Q8Buf, rows: usize, padded: bool) !void {
        const gt = (q.groups() + 15) / 16;
        for (0..q.ms) |row| {
            for (0..q.groups()) |g| {
                const want: u8 = if (row < rows) 1 else 0;
                try t.expectEqual(want, q.hq[row * q.groups() + g]);
                try t.expectEqual(want, q.hs[g * q.ms + row]);
            }
            for (0..gt * 16) |g| {
                const want: u8 = if (padded) @intFromBool(row < (rows + 7) / 8 * 8) else @intFromBool(row < rows and g < q.groups());
                for (0..4) |part| try t.expectEqual(want, q.hb[q.bIdx(row, g, part)]);
            }
        }
    }
};

/// The XB parts of one (row, group): bf16(xsum), bf16(xsum - hi), and the same two of 8 xsum.
fn splitXsum(xsum: f32) [4]u16 {
    const x8 = 8.0 * xsum;
    const h = toBf16(xsum);
    const h8 = toBf16(x8);
    return .{ h, toBf16(xsum - fromBf16(h)), h8, toBf16(x8 - fromBf16(h8)) };
}

/// One row group of fn_act_q8_g32: amax and xsum in K order, sx = amax / 127, q = rte(x 127 / amax).
fn quantGroup(x: []const u16) struct { q: [32]i32, sx: f32, xsum: f32 } {
    var amax: f32 = 0;
    var xsum: f32 = 0;
    for (x) |v| {
        amax = @max(amax, @abs(fromBf16(v)));
        xsum += fromBf16(v);
    }
    const inv: f32 = if (amax > 0) 127.0 / amax else 0;
    var q: [32]i32 = undefined;
    for (0..32) |k| q[k] = q8Round(fromBf16(x[k]), inv);
    return .{ .q = q, .sx = amax / 127.0, .xsum = xsum };
}

/// fn_act_q8_g32: grid (actQ8X(k), actQ8Y(m)); a work-group writes groups 16 gx .. of rows 8 gy .. 8 gy + 7, and the
/// XB tiles of the whole 8 x 16 block (0 for missing rows and groups). `x` empty: the geometry only.
fn runActQ8(x: []const u16, m: usize, qb: *Q8Buf) !void {
    const g_n = qb.groups();
    for (0..pf.actQ8X(qb.k)) |gt| for (0..pf.actQ8Y(m)) |rb| {
        try t.expect(rb * 8 + 8 <= qb.ms);
        for (0..8) |r| for (0..16) |lane| {
            const row = rb * 8 + r;
            const g = gt * 16 + lane;
            if (row < m and g < g_n) {
                if (x.len == 0) {
                    qb.store(row, g, undefined, 0, 0, false);
                } else {
                    const qg = quantGroup(x[row * qb.k + g * 32 ..][0..32]);
                    qb.store(row, g, qg.q, qg.sx, qg.xsum, true);
                }
            } else {
                // the zero XB entries of missing rows and groups of the block (no XQ or XS)
                for (0..4) |part| {
                    const i = qb.bIdx(row, g, part);
                    qb.hb[i] += 1;
                    qb.xb[i] = 0;
                }
            }
        };
    };
}

/// fn_moe_gather_q8: scratch row p of `dst` = scratch row of pair p's token in `src`, for the n_pairs pairs.
fn runGatherQ8(src: *const Q8Buf, active: []const i32, n_pairs: usize, grid: usize, dst: *Q8Buf, comp: bool) !void {
    for (0..grid) |p| {
        if (p >= n_pairs) continue;
        try t.expect(p < dst.ms);
        const row: usize = @intCast((active[p] >> 14) & 0x3FFF);
        for (0..src.groups()) |g| {
            dst.hq[p * dst.groups() + g] += 1;
            dst.hs[g * dst.ms + p] += 1;
            for (0..4) |part| dst.hb[dst.bIdx(p, g, part)] += 1;
            if (!comp) continue;
            @memcpy(dst.xq[p * dst.k + g * 32 ..][0..32], src.xq[row * src.k + g * 32 ..][0..32]);
            dst.xs[g * dst.ms + p] = src.xs[g * src.ms + row];
            for (0..4) |part| dst.xb[dst.bIdx(p, g, part)] = src.xb[src.bIdx(row, g, part)];
        }
    }
}

/// One W4A8 sum (W8_BIAS then W8_KLOOP) of scratch row `row`, column lane l of the tile at tgb: per 16 groups, the
/// bf16 DPAS chain xsum hi, lo against the bias and 8 xsum hi, lo against the scale from 0 (groups past ng are 0 on
/// both sides), added to acc; then per group acc = fma(d, sx s, acc) with d the int8 DPAS.
fn w8Sum(qb: *const Q8Buf, p: *const Packed, tgb: usize, ng: usize, row: usize, l: usize) f32 {
    var acc: f32 = 0;
    for (0..(ng + 15) / 16) |gt| {
        var tt: f32 = 0;
        for (0..4) |part| {
            for (0..16) |kk| {
                const g = gt * 16 + kk;
                if (g >= ng) continue;
                const wt = p.at(tgb + g, l);
                tt += fromBf16(qb.xb[qb.bIdx(row, g, part)]) * fromBf16(if (part < 2) wt.bi else wt.sc);
            }
        }
        acc += tt;
    }
    for (0..ng) |g| {
        const wt = p.at(tgb + g, l);
        const d = i8Dot(qb.xq[row * qb.k + g * 32 ..][0..32], wt.wv);
        acc = @mulAdd(f32, @floatFromInt(d), qb.xs[g * qb.ms + row] * fromBf16(wt.sc), acc);
    }
    return acc;
}

/// fn_qmm_{bf16,f32}_w4a8 (2 x 4 sub-groups for rows > 64) and _64 (1 x 4): Y (rows x n) sums. A sub-group owns 64
/// rows x 2 column tiles from row m0 = (tile row * WG_M + sg % WG_M) * 64.
fn runQmmW8(qb: *const Q8Buf, p: ?*const Packed, tg_total: usize, k: usize, n: usize, rows: usize, want: []const usize, y: *Out) !void {
    const groups = k / 32;
    const nbt = (n + 15) / 16;
    const wg_m: usize = pf.qmmW8Rows(rows) / 64;
    const nx: usize = pf.qmmW8X(n);
    const ny: usize = pf.qmmW8Y(rows);
    for (0..nx) |gx| for (0..ny) |gy| {
        const tile = pf.qmmTile(nx, ny, gx, gy);
        for (0..4 * wg_m) |sg| {
            const m0 = (tile.row * wg_m + sg % wg_m) * 64;
            if (m0 >= rows) continue;
            const vrows = @min(64, rows - m0);
            const nb0 = (tile.col * 4 + sg / wg_m) * 2;
            if (nb0 >= nbt) continue;
            try t.expect(m0 + 8 * blocks((vrows + 7) / 8) <= qb.ms);
            for (0..2) |c| {
                const nb = nb0 + c;
                if (nb >= nbt) continue;
                try t.expect((nb + 1) * groups <= tg_total);
                const comp = p != null and has(want, nb);
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= n) continue;
                    for (0..vrows) |j| y.put((m0 + j) * n + col, if (comp) w8Sum(qb, p.?, nb * groups, groups, m0 + j, l) else null);
                }
            }
        }
    };
}

/// fn_hc_down_w4a8: the grid of fn_hc_down_wide_fast (64 rows x 16 columns a sub-group) on the quantized norm.
fn runHcDownW8(ms: ld.ModelShape, qb: *const Q8Buf, p: ?*const Packed, tg_total: usize, rows: usize, ndn: usize, has_inj: bool, want: []const usize, sums: *Out, act: *Out, inj: *Out) !void {
    const per_wg = pf.hcDownTilesPerWg(ms.low);
    const ng = ms.wide / 32;
    for (0..pf.hcDownX(ndn, per_wg)) |gx| for (0..pf.rowTiles(rows)) |gy| {
        const rt = rowTile(gy, rows);
        try t.expect(rt.m0 + 8 * blocks(rt.nblk) <= qb.ms);
        for (0..per_wg) |sg| {
            const nb = gx * per_wg + sg;
            if (nb >= (ndn + 15) / 16) continue;
            try t.expect((nb + 1) * ng <= tg_total);
            const comp = p != null and has(want, nb);
            for (0..16) |l| {
                const col = nb * 16 + l;
                if (col >= ndn) continue;
                for (0..rt.vrows) |j| {
                    const r = rt.m0 + j;
                    const v: ?f32 = if (comp) w8Sum(qb, p.?, nb * ng, ng, r, l) else null;
                    sums.put(r * ndn + col, v);
                    if (col < ms.low) {
                        act.put(r * ms.low + col, if (v) |sv| hcdValue(sv, true) else null);
                    } else if (has_inj) {
                        inj.put(r * ld.streams + (col - ms.low), if (v) |sv| hcdValue(sv, false) else null);
                    }
                }
            }
        }
    };
}

/// fn_hc_upmix_w4a8: grid (dims / 64, row tiles); sub-group sg owns rows m0 = 64 gy + 32 (sg & 1), 16 columns of
/// tile 4 gx + sg / 2 for all 4 streams, and adds 0 + t0 + t1 + t2 + t3 in registers.
fn runHcUpmixW8(ms: ld.ModelShape, qb: *const Q8Buf, p: ?*const Packed, tg_total: usize, norm: []const u16, rows: usize, want: []const usize, sums: *Out, mixed: *Out) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.low / 32;
    for (0..pf.hcUpmixW8X(ld.streams * ms.dims)) |gx| for (0..pf.rowTiles(rows)) |gy| {
        for (0..8) |sg| {
            const m0 = gy * 64 + (sg & 1) * 32;
            if (m0 >= rows) continue;
            const vrows = @min(32, rows - m0);
            try t.expect(m0 + 8 * blocks32((vrows + 7) / 8) <= qb.ms);
            const nb = gx * 4 + sg / 2;
            const comp = p != null and has(want, nb);
            for (0..16) |l| {
                const col = nb * 16 + l;
                for (0..vrows) |j| {
                    const r = m0 + j;
                    var total: f32 = 0;
                    for (0..ld.streams) |s| {
                        const tgb = (s * d_tiles + nb) * ng;
                        try t.expect(tgb + ng <= tg_total);
                        const v: ?f32 = if (comp) w8Sum(qb, p.?, tgb, ng, r, l) else null;
                        sums.put(r * ld.streams * ms.dims + s * ms.dims + col, v);
                        if (v) |sv| total += hcuTerm(sv, norm[r * ms.wide + s * ms.dims + col]);
                    }
                    mixed.put(r * ms.dims + col, if (comp) rbf(total * 0.25) else null);
                }
            }
        }
    };
}

/// q8_store_row: one SwiGLU row of a 32-column group (a[0..16] at columns lane, a[16..32] at 16 + lane) quantized
/// like fn_act_q8_g32, but amax and xsum from sub-group reductions (here: a pairwise tree over the lanes).
fn quantRow32(a: [32]f32) struct { q: [32]i32, sx: f32, xsum: f32 } {
    var amax: f32 = 0;
    var part: [16]f32 = undefined;
    for (0..16) |l| {
        amax = @max(amax, @max(@abs(a[l]), @abs(a[16 + l])));
        part[l] = a[l] + a[16 + l];
    }
    var w: usize = 16;
    while (w > 1) : (w /= 2) {
        for (0..w / 2) |i| part[i] = part[i] + part[i + w / 2];
    }
    const inv: f32 = if (amax > 0) 127.0 / amax else 0;
    var q: [32]i32 = undefined;
    for (0..32) |k| q[k] = q8Round(a[k], inv);
    return .{ .q = q, .sx = amax / 127.0, .xsum = part[0] };
}

/// Gate (column tiles 0, 1) and up (2, 3) sums of one 32-column group cg, row `row`, all 16 lanes.
fn gateUp(qb: *const Q8Buf, gate: *const Packed, up: *const Packed, tgb: [2]usize, ng: usize, row: usize) [32]f32 {
    var a: [32]f32 = undefined;
    for (0..2) |h| for (0..16) |l| {
        const g = w8Sum(qb, gate, tgb[h], ng, row, l);
        const u = w8Sum(qb, up, tgb[h], ng, row, l);
        a[h * 16 + l] = rbf(swiglu(g, u));
    };
    return a;
}

/// fn_moe_up_w4a8: grid (moe_w / 128, groups); sub-group sg owns pairs p0 + 32 (sg & 1) .. (up to 32) and column
/// group 4 gx + sg / 2 (gate tiles 2 cg, 2 cg + 1, the same of up); the quantized SwiGLU rows go to `aq`.
fn runMoeUpW8(ms: ld.ModelShape, gq: *const Q8Buf, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, aq: *Q8Buf) !void {
    const moe_tiles = ms.moe_w / 16;
    const ng = ms.dims / 32;
    for (0..pf.moeUpW8X(ms.moe_w)) |gx| for (0..grid_y) |gy| {
        if (gy >= n_act) continue;
        const e = grpDecode(exp_grp[gy]);
        try t.expect(e.m >= 1 and e.m <= pf.moe_rows);
        for (0..8) |sg| {
            const j0 = (sg & 1) * 32;
            if (j0 >= e.m) continue;
            const vrows = @min(32, e.m - j0);
            try t.expect(e.p0 + j0 + 8 * blocks32((vrows + 7) / 8) <= gq.ms);
            const cg = gx * 4 + sg / 2;
            const tgb = [2]usize{ (e.le * moe_tiles + 2 * cg) * ng, (e.le * moe_tiles + 2 * cg + 1) * ng };
            try t.expect(tgb[1] + ng <= tg_total);
            const comp = gate != null and has(want, cg);
            for (0..vrows) |j| {
                const prow = e.p0 + j0 + j;
                if (comp) {
                    const qr = quantRow32(gateUp(gq, gate.?, up.?, tgb, ng, prow));
                    aq.store(prow, cg, qr.q, qr.sx, qr.xsum, true);
                } else {
                    aq.store(prow, cg, undefined, 0, 0, false);
                }
            }
        }
    };
}

/// fn_moe_down_w4a8: grid (dims / 256, groups); sub-group sg owns the pairs of the entry x column tiles
/// 2 (8 gx + sg), + 1. MOE_DOWN BF16.
fn runMoeDownW8(ms: ld.ModelShape, aq: *const Q8Buf, p: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, down: *Out) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.moe_w / 32;
    for (0..pf.moeDownW8X(ms.dims)) |gx| for (0..grid_y) |gy| {
        if (gy >= n_act) continue;
        const e = grpDecode(exp_grp[gy]);
        try t.expect(e.p0 + 8 * blocks((e.m + 7) / 8) <= aq.ms);
        for (0..8) |sg| {
            for (0..2) |c| {
                const nb = (gx * 8 + sg) * 2 + c;
                const tgb = (e.le * d_tiles + nb) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = p != null and has(want, nb);
                for (0..16) |l| {
                    for (0..e.m) |j| down.put((e.p0 + j) * ms.dims + nb * 16 + l, if (comp) rbf(w8Sum(aq, p.?, tgb, ng, e.p0 + j, l)) else null);
                }
            }
        }
    };
}

/// fn_moe_sh_up_w4a8: grid (ceil(sh_w / 128), row tiles); sub-group sg owns rows 64 gy + 32 (sg & 1) .. and column
/// group 4 gx + sg / 2 (groups past sh_w / 32 return). SH_ACT BF16.
fn runShUpW8(ms: ld.ModelShape, qb: *const Q8Buf, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, rows: usize, sh_w: usize, want: []const usize, sh_act: *Out) !void {
    const ng = ms.dims / 32;
    for (0..pf.moeUpW8X(sh_w)) |gx| for (0..pf.rowTiles(rows)) |gy| {
        for (0..8) |sg| {
            const m0 = gy * 64 + (sg & 1) * 32;
            const cg = gx * 4 + sg / 2;
            if (m0 >= rows or cg >= sh_w / 32) continue;
            const vrows = @min(32, rows - m0);
            try t.expect(m0 + 8 * blocks32((vrows + 7) / 8) <= qb.ms);
            const tgb = [2]usize{ 2 * cg * ng, (2 * cg + 1) * ng };
            try t.expect(tgb[1] + ng <= tg_total);
            const comp = gate != null and has(want, cg);
            for (0..vrows) |j| {
                const a: ?[32]f32 = if (comp) gateUp(qb, gate.?, up.?, tgb, ng, m0 + j) else null;
                for (0..32) |c| sh_act.put((m0 + j) * sh_w + cg * 32 + c, if (a) |v| v[c] else null);
            }
        }
    };
}

/// Accuracy of a set of outputs against exact references: rel_l2, cosine, the worst relative error, NaN or Inf.
const Acc = struct {
    dd: f64 = 0,
    rr: f64 = 0,
    gr: f64 = 0,
    gg: f64 = 0,
    nonfinite: usize = 0,
    n: usize = 0,

    fn add(a: *Acc, got: f32, ref: f64) void {
        if (!std.math.isFinite(got)) {
            a.nonfinite += 1;
            return;
        }
        const g: f64 = got;
        a.dd += (g - ref) * (g - ref);
        a.rr += ref * ref;
        a.gr += g * ref;
        a.gg += g * g;
        a.n += 1;
    }

    fn relL2(a: Acc) f64 {
        return @sqrt(a.dd / @max(a.rr, 1e-300));
    }

    fn cos(a: Acc) f64 {
        return a.gr / @sqrt(@max(a.gg * a.rr, 1e-300));
    }

    fn show(a: Acc, comptime what: []const u8, args: anytype) void {
        std.debug.print("xpu prefill w4a8 " ++ what ++ ": n={d} rel_l2={e:.3} cos={d:.7} nonfinite={d} (not gated)\n", args ++ .{ a.n, a.relL2(), a.cos(), a.nonfinite });
    }

    fn done(a: Acc, b: Bound, comptime what: []const u8, args: anytype) !void {
        std.debug.print("xpu prefill w4a8 " ++ what ++ ": n={d} rel_l2={e:.3} cos={d:.7} nonfinite={d} (bounds rel_l2 <= {e:.1}, cos >= {d})\n", args ++ .{ a.n, a.relL2(), a.cos(), a.nonfinite, b.rel_l2, b.cos });
        try t.expect(a.n > 0);
        try t.expectEqual(@as(usize, 0), a.nonfinite);
        try t.expect(a.relL2() <= b.rel_l2);
        try t.expect(a.cos() >= b.cos);
    }
};

// Bounds at the int8 G32 floor: symmetric int8 per group of 32 gives rel_l2 ~0.0053 on Gaussian X (amax / (127 sqrt 12)).
const Bound = struct { rel_l2: f64, cos: f64 };
const dense_normal: Bound = .{ .rel_l2 = 7e-3, .cos = 0.99995 };
const dense_heavy: Bound = .{ .rel_l2 = 1.5e-2, .cos = 0.99985 };
const moe_chain: Bound = .{ .rel_l2 = 2.0e-2, .cos = 0.9998 };

/// A packed matrix of MLX-style weights: per (tile, group, lane) 32 normal values, s = (max - min) / 15, b = min,
/// u = round((w - b) / s), so the dequantized weights are about zero-mean (the model's projections).
fn packedGauss(r: std.Random, k: usize, tiles: usize) !Packed {
    const p = try Packed.init(r, k, tiles);
    for (0..p.count()) |tg| for (0..16) |l| {
        var w: [32]f32 = undefined;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (&w) |*v| {
            v.* = r.floatNorm(f32) * 0.02;
            lo = @min(lo, v.*);
            hi = @max(hi, v.*);
        }
        const sc = rbf((hi - lo) / 15.0);
        const bi = rbf(lo);
        p.s[tg * 16 + l] = toBf16(sc);
        p.b[tg * 16 + l] = toBf16(bi);
        for (0..4) |j| p.w[tg * 64 + j * 16 + l] = 0;
        for (0..32) |kk| {
            const u: u32 = @intFromFloat(std.math.clamp(@round((w[kk] - bi) / sc), 0.0, 15.0));
            p.w[tg * 64 + (kk / 8) * 16 + l] |= u << @intCast(4 * (kk % 8));
        }
    };
    return p;
}

/// Activations: normal (sigma 0.25), or heavy-tail: the same plus a 20 sigma outlier in channels 37 and 1000 + 37 row
/// (persistent outlier channels, as in LLM residual streams).
fn activations(r: std.Random, rows: usize, k: usize, heavy: bool) ![]u16 {
    const x = try gpa.alloc(u16, rows * k);
    for (x) |*v| v.* = toBf16(r.floatNorm(f32) * 0.25);
    if (heavy) for (0..rows) |row| {
        x[row * k + 37] = toBf16(20.0 * 0.25);
        x[row * k + (1000 + 37 * row) % k] = toBf16(-20.0 * 0.25);
    };
    return x;
}

// ---------------------------------------------------------------------------------------------------------------

const shapes = [_]ld.ModelShape{ ld.ModelShape.qwen4_35b, ld.ModelShape.fn125b };
const row_counts = [_]usize{ 17, 32, 33, 64, 65, 128, 129, 256, 512 };

test "flashnext xpu prefill: work-group and SLM sizes match fn_prefill_fast.cl and its ocloc BMG build" {
    // reqd_work_group_size, and slm_size from `ocloc -device bmg` zeinfo of flashnext{,35}_prefillfast.bin
    const Want = struct { k: pf.Kernel, wg35: u32, wg125: u32, slm: usize };
    for ([_]Want{
        .{ .k = .qmm, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .hc_down, .wg35 = 96, .wg125 = 112, .slm = 17408 },
        .{ .k = .hc_upmix, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .moe_up, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .moe_down, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .sh_up, .wg35 = 128, .wg125 = 128, .slm = 17408 },
    }) |w| {
        for (shapes, [_]u32{ w.wg35, w.wg125 }) |ms, wg| {
            try t.expectEqual(@as(usize, wg), 16 * pf.subGroups(w.k, ms.low));
        }
        try t.expectEqual(w.slm, pf.slmBytes(w.k));
        try t.expect(w.slm <= 20 << 10);
        try t.expect(pf.exchangeBytes(w.k) <= pf.exchangeRoom(w.k));
    }
    try t.expectEqual(@as(usize, 64), pf.tileRows(.qmm));
    try t.expectEqual(@as(usize, 64), pf.tileRows(.moe_up));
    try t.expectEqual(@as(usize, 64), pf.tileRows(.moe_down));
    try t.expectEqual(@as(u32, 128), pf.wg_qmm);
    try t.expectEqual(@as(u32, 128), pf.wg_hc_upmix);
    try t.expectEqual(@as(u32, 128), pf.wg_moe_up);
    try t.expectEqual(@as(u32, 128), pf.wg_moe_down);
    try t.expectEqual(@as(u32, 128), pf.wg_sh_up);
    try t.expectEqual(@as(u32, 96), pf.wgHcDown(ld.ModelShape.qwen4_35b.low));
    try t.expectEqual(@as(u32, 112), pf.wgHcDown(ld.ModelShape.fn125b.low));
    for (row_counts) |rows| try t.expectEqual(@as(u32, @intCast((rows + 63) / 64)), pf.rowTiles(rows));
}

test "flashnext xpu prefill: DPAS operands, chunk staging, the zero tail and the qmm swizzle" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0005);
    const r = prng.random();
    // the unpacked B value at every K slot meets the A value of the same K (PF_KPERM), and A lanes are a permutation
    for (0..256) |_| {
        var wt: Wt = .{ .wv = undefined, .sc = 0, .bi = 0 };
        for (&wt.wv) |*w| w.* = r.int(u32);
        const b = q4Unpack(wt.wv);
        var seen: [32]bool = @splat(false);
        for (0..32) |kappa| {
            const k = aK(kappa);
            try t.expect(!seen[k]);
            seen[k] = true;
            try t.expectEqual(128.0 + nibble(wt, k), fromBf16(bAt(b, kappa)));
        }
    }
    // PF_KLOOP staging: sub-group sg stages slots sg, sg + NSG, ... of the chunk's PF_KC x NB (group, block) slots
    for ([_]usize{ 6, 7, 8 }) |nsg| {
        for ([_]usize{ 1, 2, 3, 4, 8 }) |nb| {
            var seen: [pf.chunk_groups * 8]u8 = @splat(0);
            for (0..nsg) |sg| {
                var s = sg;
                while (s < pf.chunk_groups * nb) : (s += nsg) seen[s] += 1;
            }
            for (seen[0 .. pf.chunk_groups * nb]) |n| try t.expectEqual(@as(u8, 1), n);
        }
    }
    // the row blocks of every tile size cover its valid rows and stay in the tile
    for (1..pf.tile_rows + 1) |vrows| {
        const nblk = (vrows + 7) / 8;
        try t.expect(blocks(nblk) * 8 >= vrows and blocks(nblk) * 8 <= pf.tile_rows);
        if (vrows <= 32) try t.expect(blocks32(nblk) * 8 >= vrows and blocks32(nblk) * 8 <= 32);
    }
    // a step on zero rows (the tail of an odd group count) leaves a sum unchanged
    for (0..256) |_| {
        var wt: Wt = .{ .wv = undefined, .sc = toBf16(rbf(std.math.ldexp(1.0 + r.float(f32), -7))), .bi = toBf16(-r.float(f32) * 0.1) };
        for (&wt.wv) |*w| w.* = r.int(u32);
        const q = r.floatNorm(f32) * 4;
        const zero: [32]u16 = @splat(0);
        try t.expectEqual(@as(u32, @bitCast(q)), @as(u32, @bitCast(fastStep(q, &zero, wt))));
    }
    // qmm_tile is a bijection of every grid and keeps bands of qmm_swizzle row tiles on one column work-group
    for (1..20) |nx| {
        for (1..40) |ny| {
            const seen = try gpa.alloc(bool, nx * ny);
            defer gpa.free(seen);
            @memset(seen, false);
            for (0..ny) |gy| {
                for (0..nx) |gx| {
                    const tile = pf.qmmTile(nx, ny, gx, gy);
                    try t.expect(tile.col < nx and tile.row < ny);
                    try t.expect(!seen[tile.row * nx + tile.col]);
                    seen[tile.row * nx + tile.col] = true;
                    const id = gy * nx + gx;
                    try t.expectEqual(id / (pf.qmm_swizzle * nx), tile.row / pf.qmm_swizzle);
                }
            }
        }
    }
}

test "flashnext xpu prefill: grids write every output once for qwen4_35b and qwen4_125b at TP 1/2/4" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0001);
    const r = prng.random();
    for (shapes) |base| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, base);
            const ms = shp.ms;
            const projections = [_][2]usize{
                .{ ms.dims, shp.gdn_pw }, // GDN in-projection
                .{ ms.dims, shp.attn_pw }, // attention in-projection
                .{ shp.gdn_vdim, ms.dims }, // GDN out
                .{ shp.attn_odim, ms.dims }, // attention out
                .{ shp.sh_w, ms.dims }, // shared expert down
                .{ ms.dims, ms.dims }, // MTP fc_embedding
            };
            for (row_counts) |rows| {
                for (projections) |kn| {
                    var y = try Out.init(rows * kn[1]);
                    defer y.deinit();
                    try runQmm(null, ((kn[1] + 15) / 16) * (kn[0] / 32), &.{}, kn[0], kn[1], rows, &.{}, &y);
                    try y.once();
                }
                for ([_]usize{ ms.low, ms.low + ld.streams }) |ndn| {
                    for ([_]bool{ false, true }) |inj_on| {
                        if (inj_on and ndn == ms.low) continue;
                        var sums = try Out.init(rows * ndn);
                        defer sums.deinit();
                        var act = try Out.init(rows * ms.low);
                        defer act.deinit();
                        var inj = try Out.init(rows * ld.streams);
                        defer inj.deinit();
                        try runHcDown(ms, null, ((ndn + 15) / 16) * (ms.wide / 32), &.{}, rows, ndn, inj_on, &.{}, &sums, &act, &inj);
                        try sums.once();
                        try act.once();
                        if (inj_on) try inj.once() else try inj.never();
                    }
                }
                {
                    var sums = try Out.init(rows * ld.streams * ms.dims);
                    defer sums.deinit();
                    var mixed = try Out.init(rows * ms.dims);
                    defer mixed.deinit();
                    try runHcUpmix(ms, null, ld.streams * (ms.dims / 16) * (ms.low / 32), &.{}, &.{}, rows, &.{}, &sums, &mixed);
                    try sums.once();
                    try mixed.once();
                }
                {
                    var gs = try Out.init(rows * shp.sh_w);
                    defer gs.deinit();
                    var us = try Out.init(rows * shp.sh_w);
                    defer us.deinit();
                    var sh = try Out.init(rows * shp.sh_w);
                    defer sh.deinit();
                    try runShUp(ms, null, null, (shp.sh_w / 16) * (ms.dims / 32), &.{}, rows, shp.sh_w, &.{}, &gs, &us, &sh);
                    try gs.once();
                    try us.once();
                    try sh.once();
                }
                // routed experts: random top-k picks compacted by fn_moe_compact64 (64-pair tiles per local expert)
                const picks = try randomPicks(r, rows, ms, 0);
                defer gpa.free(picks);
                const cp = try compact64(picks, rows, ms.slots, ms.topk, ms.experts_n, 0, shp.local_e);
                defer cp.deinit();
                const grid_y = pf.moeGroups(rows, ms.topk, shp.local_e);
                try t.expect(cp.n_tiles <= grid_y);
                const grid_p = pf.moePairs(rows, ms.topk, shp.local_e);
                const g_hits = try gpa.alloc(u8, grid_p);
                defer gpa.free(g_hits);
                @memset(g_hits, 0);
                try gatherBf16(&.{}, ms.dims, cp.active, cp.n_pairs, grid_p, &.{}, g_hits);
                for (g_hits, 0..) |h, i| try t.expectEqual(@as(u8, @intFromBool(i < cp.n_pairs)), h);
                var gs = try Out.init(cp.n_pairs * ms.moe_w);
                defer gs.deinit();
                var us = try Out.init(cp.n_pairs * ms.moe_w);
                defer us.deinit();
                var moe_act = try Out.init(cp.n_pairs * ms.moe_w);
                defer moe_act.deinit();
                try runMoeUp(ms, null, null, shp.local_e * (ms.moe_w / 16) * (ms.dims / 32), &.{}, cp.exp_grp, cp.n_tiles, grid_y, &.{}, &gs, &us, &moe_act);
                try gs.once();
                try us.once();
                try moe_act.once();
                var sums = try Out.init(cp.n_pairs * ms.dims);
                defer sums.deinit();
                var down = try Out.init(cp.n_pairs * ms.dims);
                defer down.deinit();
                try runMoeDown(ms, null, shp.local_e * (ms.dims / 16) * (ms.moe_w / 32), &.{}, cp.exp_grp, cp.n_tiles, grid_y, &.{}, &sums, &down);
                try sums.once();
                try down.once();
            }
        }
    }
}

test "flashnext xpu prefill: generic linear is one chain per row, exact to 1e-5 and within 5e-5 of the stock" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0002);
    const r = prng.random();
    const Case = struct { k: usize, n: usize, rows: []const usize };
    for ([_]Case{
        .{ .k = 2048, .n = 260, .rows = &.{ 17, 33, 65, 129 } },
        .{ .k = 2560, .n = 260, .rows = &.{ 17, 32, 64 } },
        .{ .k = 160, .n = 260, .rows = &.{ 17, 33, 128 } }, // 5 groups: a zero step at the chunk tail
        .{ .k = 2048, .n = 12352, .rows = &.{17} },
    }) |cs| {
        const nbt = (cs.n + 15) / 16;
        const p = try Packed.init(r, cs.k, nbt);
        defer p.deinit();
        const ks = q4f.qmvPlan(cs.k, cs.n).ks;
        const want = [_]usize{ 0, pf.qmm_tiles - 1, pf.qmm_tiles, nbt - 1 };
        for (cs.rows) |rows| {
            const x = try randomRows(r, rows * cs.k);
            defer gpa.free(x);
            var y = try Out.init(rows * cs.n);
            defer y.deinit();
            try runQmm(&p, p.count(), x, cs.k, cs.n, rows, &want, &y);
            try y.once();
            var ref: Ref = .{};
            for (0..rows) |row| {
                for (want) |nb| {
                    for (0..16) |l| {
                        const col = nb * 16 + l;
                        if (col >= cs.n) continue;
                        const i = row * cs.n + col;
                        try t.expect(y.done[i]);
                        _ = try ref.sum(y.val[i], &p, nb * p.groups, p.groups, ks, x[row * cs.k ..][0..cs.k], l);
                    }
                }
            }
            try ref.done("qmm K={d} N={d} R={d}", .{ cs.k, cs.n, rows });
        }
    }
}

test "flashnext xpu prefill: hyper-connection down and up-mix are one chain per row with exact epilogues" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0003);
    const r = prng.random();
    for (shapes) |ms| {
        const low_t = ms.low / 16;
        const ng = ms.wide / 32;
        const Case = struct { rows: usize, ndn: usize, inj: bool };
        for ([_]Case{
            .{ .rows = 65, .ndn = ms.low + ld.streams, .inj = true },
            .{ .rows = 17, .ndn = ms.low, .inj = false },
        }) |cs| {
            const p = try Packed.init(r, ms.wide, (cs.ndn + 15) / 16);
            defer p.deinit();
            const x = try randomRows(r, cs.rows * ms.wide);
            defer gpa.free(x);
            var sums = try Out.init(cs.rows * cs.ndn);
            defer sums.deinit();
            var act = try Out.init(cs.rows * ms.low);
            defer act.deinit();
            var inj = try Out.init(cs.rows * ld.streams);
            defer inj.deinit();
            const want: []const usize = if (cs.inj) &.{ 0, low_t - 1, low_t } else &.{ 0, low_t - 1 };
            try runHcDown(ms, &p, p.count(), x, cs.rows, cs.ndn, cs.inj, want, &sums, &act, &inj);
            var ref: Ref = .{};
            for (0..cs.rows) |row| {
                for (want) |nb| {
                    for (0..16) |l| {
                        const col = nb * 16 + l;
                        if (col >= cs.ndn) continue;
                        const xr = x[row * ms.wide ..][0..ms.wide];
                        const ch = try ref.sum(sums.val[row * cs.ndn + col], &p, nb * ng, ng, q4f.hc_down_ks, xr, l);
                        if (col < ms.low) {
                            try t.expectEqual(hcdValue(ch, true), act.val[row * ms.low + col]);
                        } else {
                            try t.expectEqual(hcdValue(ch, false), inj.val[row * ld.streams + col - ms.low]);
                        }
                    }
                }
            }
            try ref.done("hc_down D={d} R={d} N={d} has_inj={}", .{ ms.dims, cs.rows, cs.ndn, cs.inj });
        }

        // up-mix: 4 streams x D from K = low, two 64-row tiles
        const rows: usize = 65;
        const d_tiles = ms.dims / 16;
        const lg = ms.low / 32;
        const p = try Packed.init(r, ms.low, ld.streams * d_tiles);
        defer p.deinit();
        const x = try randomRows(r, rows * ms.low);
        defer gpa.free(x);
        const norm = try randomRows(r, rows * ms.wide);
        defer gpa.free(norm);
        var sums = try Out.init(rows * ld.streams * ms.dims);
        defer sums.deinit();
        var mixed = try Out.init(rows * ms.dims);
        defer mixed.deinit();
        const last = pf.hcUpmixX(ld.streams * ms.dims) - 1;
        const want = [_]usize{ 0, last };
        try runHcUpmix(ms, &p, p.count(), x, norm, rows, &want, &sums, &mixed);
        try sums.once();
        try mixed.once();
        var ref: Ref = .{};
        for (0..rows) |row| {
            const xr = x[row * ms.low ..][0..ms.low];
            for (want) |gx| {
                for (0..pf.hc_upmix_tiles) |ct| {
                    const nb0 = gx * pf.hc_upmix_tiles + ct;
                    for (0..16) |l| {
                        const col = nb0 * 16 + l;
                        var total: f32 = 0;
                        for (0..ld.streams) |s| {
                            const tgb = (s * d_tiles + nb0) * lg;
                            const ch = try ref.sum(sums.val[row * ld.streams * ms.dims + s * ms.dims + col], &p, tgb, lg, q4f.hc_upmix_ks, xr, l);
                            total += hcuTerm(ch, norm[row * ms.wide + s * ms.dims + col]);
                        }
                        try t.expect(mixed.done[row * ms.dims + col]);
                        try t.expectEqual(rbf(total * 0.25), mixed.val[row * ms.dims + col]);
                    }
                }
            }
        }
        try ref.done("hc_upmix D={d} R={d}", .{ ms.dims, rows });
    }
}

test "flashnext xpu prefill: routed and shared experts are one chain per pair for m = 1, 7, 8, 17, 33, 64" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0004);
    const r = prng.random();
    for (shapes) |ms| {
        const local_e: usize = 3;
        const moe_tiles = ms.moe_w / 16;
        const d_tiles = ms.dims / 16;
        const dg = ms.dims / 32;
        const mg = ms.moe_w / 32;
        const gate = try Packed.init(r, ms.dims, local_e * moe_tiles);
        defer gate.deinit();
        const up = try Packed.init(r, ms.dims, local_e * moe_tiles);
        defer up.deinit();
        const dw = try Packed.init(r, ms.moe_w, local_e * d_tiles);
        defer dw.deinit();
        const rows: usize = 80;
        const x = try randomRows(r, rows * ms.dims);
        defer gpa.free(x);
        // EXP_GRP64 entries as fn_moe_compact64 writes them: expert le, m pairs from p0, rows from ACTIVE
        const ms_list = [_]usize{ 1, 7, 8, 17, 33, 64 };
        var exp_grp: [ms_list.len + 2]i32 = @splat(0);
        var pair_le: [130]usize = undefined;
        var active: [130]i32 = undefined;
        var p0: usize = 0;
        for (ms_list, 0..) |m, gi| {
            const le = gi % local_e;
            exp_grp[gi] = @bitCast(pf.expGrp64(le, m, p0));
            for (0..m) |j| {
                pair_le[p0 + j] = le;
                active[p0 + j] = @intCast((r.uintLessThan(usize, rows) << 14) | le);
            }
            p0 += m;
        }
        const n_pairs = p0;
        const n_act = ms_list.len;
        const grid_y = n_act + 2; // work-groups past N_ACT return
        const xg = try gpa.alloc(u16, n_pairs * ms.dims);
        defer gpa.free(xg);
        var g_hits: [134]u8 = @splat(0);
        try gatherBf16(x, ms.dims, active[0..n_pairs], n_pairs, n_pairs + 4, xg, g_hits[0 .. n_pairs + 4]);
        for (g_hits[0 .. n_pairs + 4], 0..) |h, i| try t.expectEqual(@as(u8, @intFromBool(i < n_pairs)), h);
        var gs = try Out.init(n_pairs * ms.moe_w);
        defer gs.deinit();
        var us = try Out.init(n_pairs * ms.moe_w);
        defer us.deinit();
        var moe_act = try Out.init(n_pairs * ms.moe_w);
        defer moe_act.deinit();
        const want_up = [_]usize{ 0, pf.moe_up_tiles - 1, moe_tiles - 1 };
        try runMoeUp(ms, &gate, &up, gate.count(), xg, &exp_grp, n_act, grid_y, &want_up, &gs, &us, &moe_act);
        try moe_act.once();
        var ref: Ref = .{};
        for (0..n_pairs) |pi| {
            const row: usize = @intCast((active[pi] >> 14) & 0x3FFF);
            const xr = x[row * ms.dims ..][0..ms.dims];
            for (want_up) |nb_col| {
                const tgb = (pair_le[pi] * moe_tiles + nb_col) * dg;
                for (0..16) |l| {
                    const i = pi * ms.moe_w + nb_col * 16 + l;
                    const g = try ref.sum(gs.val[i], &gate, tgb, dg, q4f.moe_up_ks, xr, l);
                    const u = try ref.sum(us.val[i], &up, tgb, dg, q4f.moe_up_ks, xr, l);
                    try t.expectEqual(swiglu(g, u), moe_act.val[i]);
                }
            }
        }
        try ref.done("moe_up D={d} m=1,7,8,17,33,64", .{ms.dims});

        const act_in = try randomRows(r, n_pairs * ms.moe_w);
        defer gpa.free(act_in);
        var dsum = try Out.init(n_pairs * ms.dims);
        defer dsum.deinit();
        var down = try Out.init(n_pairs * ms.dims);
        defer down.deinit();
        const want_down = [_]usize{ 0, pf.moe_down_tiles - 1, d_tiles - 1 };
        try runMoeDown(ms, &dw, dw.count(), act_in, &exp_grp, n_act, grid_y, &want_down, &dsum, &down);
        try down.once();
        var dref: Ref = .{};
        for (0..n_pairs) |pi| {
            for (want_down) |nb_col| {
                for (0..16) |l| {
                    const i = pi * ms.dims + nb_col * 16 + l;
                    try t.expect(down.done[i]);
                    try t.expectEqual(rbf(dsum.val[i]), down.val[i]);
                    _ = try dref.sum(dsum.val[i], &dw, (pair_le[pi] * d_tiles + nb_col) * mg, mg, q4f.moe_down_ks, act_in[pi * ms.moe_w ..][0..ms.moe_w], l);
                }
            }
        }
        try dref.done("moe_down D={d} m=1,7,8,17,33,64", .{ms.dims});

        // shared expert at TP 1/2/4 widths (moe_w, moe_w / 2, moe_w / 4)
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const sh_w = ms.moe_w / tp;
            const sh_rows: usize = if (tp == 4) 65 else 17;
            const shg = try Packed.init(r, ms.dims, sh_w / 16);
            defer shg.deinit();
            const su = try Packed.init(r, ms.dims, sh_w / 16);
            defer su.deinit();
            var sgs = try Out.init(sh_rows * sh_w);
            defer sgs.deinit();
            var sus = try Out.init(sh_rows * sh_w);
            defer sus.deinit();
            var sh = try Out.init(sh_rows * sh_w);
            defer sh.deinit();
            const want_sh = [_]usize{ 0, sh_w / 16 - 1 };
            try runShUp(ms, &shg, &su, shg.count(), x, sh_rows, sh_w, &want_sh, &sgs, &sus, &sh);
            try sh.once();
            var sref: Ref = .{};
            for (0..sh_rows) |row| {
                const xr = x[row * ms.dims ..][0..ms.dims];
                for (want_sh) |nb| {
                    for (0..16) |l| {
                        const i = row * sh_w + nb * 16 + l;
                        const g = try sref.sum(sgs.val[i], &shg, nb * dg, dg, q4f.sh_up_ks, xr, l);
                        const u = try sref.sum(sus.val[i], &su, nb * dg, dg, q4f.sh_up_ks, xr, l);
                        try t.expectEqual(swiglu(g, u), sh.val[i]);
                    }
                }
            }
            try sref.done("sh_up D={d} sh_w={d} R={d}", .{ ms.dims, sh_w, sh_rows });
        }
    }
}

test "flashnext xpu prefill: fn_moe_compact64 tiles every pair once, within the grid bounds, and the BF16 combine" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0006);
    const r = prng.random();
    var max_rel: f64 = 0;
    var n_cmp: usize = 0;
    for (shapes) |base| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, base);
            const ms = shp.ms;
            for ([_]usize{ 17, 33, 65, 129, 512, 2048 }) |rows| {
                for ([_]usize{ 0, 3 }) |hot| {
                    const picks = try randomPicks(r, rows, ms, hot);
                    defer gpa.free(picks);
                    for ([_]usize{ 0, tp - 1 }) |rank| {
                        const first_e = rank * shp.local_e;
                        const cp = try compact64(picks, rows, ms.slots, ms.topk, ms.experts_n, first_e, shp.local_e);
                        defer cp.deinit();
                        try t.expect(cp.n_tiles <= pf.moeGroups(rows, ms.topk, shp.local_e));
                        try t.expect(cp.n_pairs <= pf.moePairs(rows, ms.topk, shp.local_e));
                        const lay = pf.W8Layout.init(ms.dims, ms.moe_w, ms.wide, ms.topk, rows, 0);
                        // every pair in one tile of its expert; tiles of 1..64 pairs; a tile's 64 rows inside ms_p
                        const seen = try gpa.alloc(u8, @max(cp.n_pairs, 1));
                        defer gpa.free(seen);
                        @memset(seen, 0);
                        for (cp.exp_grp[0..cp.n_tiles]) |eg| {
                            const e = grpDecode(eg);
                            try t.expect(e.m >= 1 and e.m <= 64 and e.le < shp.local_e);
                            try t.expect(e.p0 + 64 <= lay.ms_p and e.p0 < 1 << 16);
                            for (e.p0..e.p0 + e.m) |p| {
                                seen[p] += 1;
                                try t.expectEqual(@as(i32, @intCast(e.le)), cp.active[p] & 0x3FF);
                            }
                        }
                        for (seen[0..cp.n_pairs]) |h| try t.expectEqual(@as(u8, 1), h);
                        // ACTIVE names the row and slot of a pick of its expert; ROW_LIST lists a row's pairs by slot
                        var listed: usize = 0;
                        for (0..rows) |row| {
                            var last: i32 = -1;
                            var c: usize = 0;
                            while (cp.row_list[row * ms.slots + c] >= 0) : (c += 1) {
                                const p: usize = @intCast(cp.row_list[row * ms.slots + c]);
                                const a = cp.active[p];
                                const slot = (a >> 10) & 0xF;
                                try t.expectEqual(@as(i32, @intCast(row)), (a >> 14) & 0x3FFF);
                                try t.expect(slot > last);
                                last = slot;
                                try t.expectEqual(picks[row * ms.slots + @as(usize, @intCast(slot))] - @as(i32, @intCast(first_e)), a & 0x3FF);
                                listed += 1;
                            }
                            try t.expect(c <= ms.topk);
                        }
                        try t.expectEqual(cp.n_pairs, listed);
                        if (rows > 129 or hot == 0) continue;
                        // combine: bit for bit the stock fn_moe_combine of the BF16 routed outputs, and within the
                        // BF16 rounding of the f32 outputs
                        const md32 = try gpa.alloc(f32, @max(cp.n_pairs, 1) * ms.dims);
                        defer gpa.free(md32);
                        const md16 = try gpa.alloc(u16, md32.len);
                        defer gpa.free(md16);
                        const md_rt = try gpa.alloc(f32, md32.len);
                        defer gpa.free(md_rt);
                        for (md32, md16, md_rt) |*a, *b, *c| {
                            a.* = r.floatNorm(f32) * 0.5;
                            b.* = toBf16(a.*);
                            c.* = fromBf16(b.*);
                        }
                        const sh = try gpa.alloc(f32, rows * ms.dims);
                        defer gpa.free(sh);
                        for (sh) |*v| v.* = r.floatNorm(f32) * 0.5;
                        const wts = try gpa.alloc(f32, rows * ms.slots);
                        defer gpa.free(wts);
                        for (wts) |*v| v.* = r.float(f32) * 0.3;
                        for (0..rows) |row| {
                            for ([_]usize{ 0, 1, 2, 3, ms.dims - 4, ms.dims - 1 }) |col| {
                                for ([_]bool{ false, true }) |has_sh| {
                                    const got = combineBf16(md16, sh, cp.active, cp.row_list, wts, ms.slots, ms.topk, ms.dims, has_sh, row, col);
                                    const st = combineStock(md_rt, sh, cp.active, cp.row_list, wts, ms.slots, ms.topk, ms.dims, has_sh, row, col);
                                    try t.expectEqual(@as(u32, @bitCast(st)), @as(u32, @bitCast(got)));
                                    const ex = combineStock(md32, sh, cp.active, cp.row_list, wts, ms.slots, ms.topk, ms.dims, has_sh, row, col);
                                    var bound: f64 = 1e-6;
                                    var c: usize = 0;
                                    while (cp.row_list[row * ms.slots + c] >= 0) : (c += 1) {
                                        const p: usize = @intCast(cp.row_list[row * ms.slots + c]);
                                        bound += @abs(md32[p * ms.dims + col]) * wts[row * ms.slots + @as(usize, @intCast((cp.active[p] >> 10) & 0xF))] / 256.0;
                                    }
                                    try t.expect(@abs(@as(f64, got) - ex) <= bound);
                                    max_rel = @max(max_rel, @abs(@as(f64, got) - ex) / bound);
                                    n_cmp += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std.debug.print("xpu prefill compact64 + combine_bf16: {d} outputs bit-equal to fn_moe_combine of the BF16 outputs; vs f32 outputs at most {d:.3} of the BF16 bound\n", .{ n_cmp, max_rel });
}

test "flashnext xpu prefill: W4A8 grids write every output and scratch entry once and read inside their scratch" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0007);
    const r = prng.random();
    for (shapes) |base| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, base);
            const ms = shp.ms;
            for (row_counts) |rows| {
                const lay = pf.W8Layout.init(ms.dims, ms.moe_w, ms.wide, ms.topk, rows, 0);
                try t.expect(!lay.shared);
                // dense: fn_act_q8_g32 into the dense scratch, then the GEMM of each K
                const projections = [_][2]usize{
                    .{ ms.dims, shp.gdn_pw },
                    .{ ms.dims, shp.attn_pw },
                    .{ shp.gdn_vdim, ms.dims },
                    .{ shp.attn_odim, ms.dims },
                    .{ shp.sh_w, ms.dims },
                    .{ ms.dims, ms.dims },
                };
                for (projections) |kn| {
                    try t.expect(lay.denseFits(rows, kn[0]));
                    var qb = try Q8Buf.init(lay.ms_d, kn[0]);
                    defer qb.deinit();
                    try runActQ8(&.{}, rows, &qb);
                    try qb.once(rows, true);
                    try t.expect(pf.Q8.bytes(.{ .ms = lay.ms_d, .k = kn[0] }) <= lay.dq.bytes());
                    var y = try Out.init(rows * kn[1]);
                    defer y.deinit();
                    try runQmmW8(&qb, null, ((kn[1] + 15) / 16) * (kn[0] / 32), kn[0], kn[1], rows, &.{}, &y);
                    try y.once();
                }
                {
                    var qb = try Q8Buf.init(lay.ms_d, ms.wide);
                    defer qb.deinit();
                    try runActQ8(&.{}, rows, &qb);
                    try qb.once(rows, true);
                    for ([_]usize{ ms.low, ms.low + ld.streams }) |ndn| {
                        var sums = try Out.init(rows * ndn);
                        defer sums.deinit();
                        var act = try Out.init(rows * ms.low);
                        defer act.deinit();
                        var inj = try Out.init(rows * ld.streams);
                        defer inj.deinit();
                        const inj_on = ndn > ms.low;
                        try runHcDownW8(ms, &qb, null, ((ndn + 15) / 16) * (ms.wide / 32), rows, ndn, inj_on, &.{}, &sums, &act, &inj);
                        try sums.once();
                        try act.once();
                        if (inj_on) try inj.once() else try inj.never();
                    }
                }
                {
                    var qb = try Q8Buf.init(lay.ms_d, ms.low);
                    defer qb.deinit();
                    try runActQ8(&.{}, rows, &qb);
                    var sums = try Out.init(rows * ld.streams * ms.dims);
                    defer sums.deinit();
                    var mixed = try Out.init(rows * ms.dims);
                    defer mixed.deinit();
                    try runHcUpmixW8(ms, &qb, null, ld.streams * (ms.dims / 16) * (ms.low / 32), &.{}, rows, &.{}, &sums, &mixed);
                    try sums.once();
                    try mixed.once();
                }
                // routed and shared experts: the mixed rows quantized (K = dims), gathered per pair, up, down
                var dq = try Q8Buf.init(lay.ms_d, ms.dims);
                defer dq.deinit();
                try runActQ8(&.{}, rows, &dq);
                {
                    var sh = try Out.init(rows * shp.sh_w);
                    defer sh.deinit();
                    try runShUpW8(ms, &dq, null, null, (shp.sh_w / 16) * (ms.dims / 32), rows, shp.sh_w, &.{}, &sh);
                    try sh.once();
                }
                const picks = try randomPicks(r, rows, ms, if (rows >= 128) 3 else 0);
                defer gpa.free(picks);
                const cp = try compact64(picks, rows, ms.slots, ms.topk, ms.experts_n, 0, shp.local_e);
                defer cp.deinit();
                const grid_y = pf.moeGroups(rows, ms.topk, shp.local_e);
                var gq = try Q8Buf.init(lay.ms_p, ms.dims);
                defer gq.deinit();
                try runGatherQ8(&dq, cp.active, cp.n_pairs, pf.moePairs(rows, ms.topk, shp.local_e), &gq, false);
                try gq.once(cp.n_pairs, false);
                var aq = try Q8Buf.init(lay.ms_p, ms.moe_w);
                defer aq.deinit();
                try runMoeUpW8(ms, &gq, null, null, shp.local_e * (ms.moe_w / 16) * (ms.dims / 32), cp.exp_grp, cp.n_tiles, grid_y, &.{}, &aq);
                try aq.once(cp.n_pairs, false);
                var down = try Out.init(cp.n_pairs * ms.dims);
                defer down.deinit();
                try runMoeDownW8(ms, &aq, null, shp.local_e * (ms.dims / 16) * (ms.moe_w / 32), cp.exp_grp, cp.n_tiles, grid_y, &.{}, &down);
                try down.once();
            }
        }
    }
}

test "flashnext xpu prefill: W4A8 layout fits next to MOE_DOWN or in its own buffer, for every shape, TP and chunk" {
    for (shapes) |ms| {
        {
            for ([_]usize{ 17, 64, 65, 256, 512, 2048 }) |cap| {
                const md_bytes = cap * ms.topk * ms.dims * 4;
                const l = pf.W8Layout.init(ms.dims, ms.moe_w, ms.wide, ms.topk, cap, md_bytes);
                const pairs = cap * ms.topk;
                try t.expect(l.ms_p % 64 == 0 and l.ms_p >= pairs + 64);
                try t.expect(l.ms_d % 64 == 0 and l.ms_d >= cap);
                try t.expect(l.gq_off % 64 == 0 and l.aq_off % 64 == 0 and l.dq_off % 64 == 0);
                try t.expectEqual(l.gq.bytes(), pf.Q8.bytes(.{ .ms = l.ms_p, .k = ms.dims }));
                if (l.shared) {
                    // gq overlaps only the BF16 MOE_DOWN (dead by the time fn_moe_down_w4a8 writes it); aq and dq
                    // start past both, and everything stays inside the moe_down buffer
                    try t.expect(l.aq_off >= pairs * ms.dims * 2 and l.aq_off >= l.gq.bytes());
                    try t.expect(l.dq_off >= l.aq_off + l.aq.bytes());
                    try t.expect(l.total <= md_bytes);
                } else {
                    try t.expect(l.aq_off >= l.gq.bytes() and l.dq_off >= l.aq_off + l.aq.bytes());
                }
                try t.expectEqual(l.dq_off + l.dq.bytes(), l.total);
                std.debug.print("xpu prefill w4a8 layout D={d} cap={d}: {s} {d} MiB (moe_down {d} MiB)\n", .{ ms.dims, cap, if (l.shared) "in moe_down" else "own buffer", l.total >> 20, md_bytes >> 20 });
            }
        }
    }
}

test "flashnext xpu prefill: W4A8 int8 operands are bit for bit the integer dot of the quantized group" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0008);
    const r = prng.random();
    // the slot permutation is a bijection, and the B byte at each slot is the nibble of the same K, centered
    var seen: [32]bool = @splat(false);
    for (0..32) |sl| {
        try t.expect(!seen[slotK(sl)]);
        seen[slotK(sl)] = true;
    }
    for (0..512) |_| {
        var wv: [4]u32 = undefined;
        for (&wv) |*w| w.* = r.int(u32);
        const b = q4I8(wv);
        for (0..32) |sl| {
            const wt: Wt = .{ .wv = wv, .sc = 0, .bi = 0 };
            try t.expectEqual(@as(i32, @intFromFloat(nibble(wt, slotK(sl)))) - 8, @as(i32, b[sl]));
        }
    }
    // fn_act_q8_g32 bytes against the integer dot in K order, for normal, heavy-tail, zero, tie and clamp groups
    var n: usize = 0;
    for (0..4096) |it| {
        var x: [32]u16 = undefined;
        for (&x, 0..) |*v, k| {
            v.* = switch (it % 5) {
                0 => toBf16(r.floatNorm(f32) * 0.25),
                1 => toBf16(if (k == it % 32) 5.0 else r.floatNorm(f32) * 0.25),
                2 => 0,
                3 => if (k == 31) toBf16(127.0) else toBf16(@as(f32, @floatFromInt(k % 8)) + 0.5), // inv = 1: ties to even
                else => toBf16(if (k % 2 == 0) 1.0 else -1.0),
            };
        }
        var qb = try Q8Buf.init(64, 32);
        defer qb.deinit();
        try runActQ8(&x, 1, &qb);
        const qg = quantGroup(&x);
        for (0..32) |k| {
            const xv = fromBf16(x[k]);
            try t.expect(qg.q[k] >= -127 and qg.q[k] <= 127);
            try t.expect(@abs(@as(f32, @floatFromInt(qg.q[k])) * qg.sx - xv) <= 0.5001 * qg.sx + 1e-30);
        }
        try t.expectEqual(@as(u32, @bitCast(qg.sx)), @as(u32, @bitCast(qb.xs[0])));
        try t.expectEqual(splitXsum(qg.xsum), [4]u16{ qb.xb[qb.bIdx(0, 0, 0)], qb.xb[qb.bIdx(0, 0, 1)], qb.xb[qb.bIdx(0, 0, 2)], qb.xb[qb.bIdx(0, 0, 3)] });
        for (0..8) |_| {
            var wv: [4]u32 = undefined;
            for (&wv) |*w| w.* = r.int(u32);
            const wt: Wt = .{ .wv = wv, .sc = 0, .bi = 0 };
            var want: i32 = 0;
            for (0..32) |k| want += qg.q[k] * (@as(i32, @intFromFloat(nibble(wt, k))) - 8);
            try t.expectEqual(want, i8Dot(qb.xq[0..32], wv));
            n += 1;
        }
    }
    // the split xsum terms: hi + lo within 2^-16 of xsum, so b xsum + s 8 xsum keep f32-level accuracy
    for (0..4096) |_| {
        const xs = r.floatNorm(f32) * 8;
        const p = splitXsum(xs);
        try t.expect(@abs(fromBf16(p[0]) + fromBf16(p[1]) - xs) <= @abs(xs) * 0x1p-16);
        try t.expect(@abs(fromBf16(p[2]) + fromBf16(p[3]) - 8 * xs) <= @abs(8 * xs) * 0x1p-16);
    }
    std.debug.print("xpu prefill w4a8 act_q8: 32-slot permutation matches q4_i8; {d} int8 DPAS dots equal the integer dot\n", .{n});
}

/// The exact f64 dot of an f32 row against packed column l (dequantized weights).
fn exactDot(p: *const Packed, tgb: usize, ng: usize, x: []const f64, l: usize) f64 {
    var dot: f64 = 0;
    for (0..ng) |g| {
        const wt = p.at(tgb + g, l);
        for (0..32) |k| dot += x[g * 32 + k] * (@as(f64, fromBf16(wt.sc)) * nibble(wt, k) + @as(f64, fromBf16(wt.bi)));
    }
    return dot;
}

fn toF64(x: []const u16) ![]f64 {
    const y = try gpa.alloc(f64, x.len);
    for (y, x) |*a, b| a.* = fromBf16(b);
    return y;
}

fn silu64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

test "flashnext xpu prefill: W4A8 is its quantized math to 1e-5 and within the int8 floor bounds of exact and stock, normal and heavy-tail X" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0009);
    const r = prng.random();
    var model: Model = .{};
    for (shapes) |ms| {
        for ([_]bool{ false, true }) |heavy| {
            const tag: []const u8 = if (heavy) "heavy-tail" else "normal";
            // dense qmm: K = dims and K = wide (hc_down), both kernels (17..64 and > 64 rows)
            for ([_]usize{ 33, 129 }) |rows| {
                const k = ms.dims;
                const n: usize = 260;
                const p = try packedGauss(r, k, (n + 15) / 16);
                defer p.deinit();
                const x = try activations(r, rows, k, heavy);
                defer gpa.free(x);
                var qb = try Q8Buf.init((rows + 63) / 64 * 64, k);
                defer qb.deinit();
                try runActQ8(x, rows, &qb);
                var y = try Out.init(rows * n);
                defer y.deinit();
                const want = [_]usize{ 0, 1, 7, 8, (n + 15) / 16 - 1 };
                try runQmmW8(&qb, &p, p.count(), k, n, rows, &want, &y);
                try y.once();
                var ex: Acc = .{};
                var st: Acc = .{};
                const xf = try toF64(x);
                defer gpa.free(xf);
                for (0..rows) |row| for (want) |nb| for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= n) continue;
                    const got = y.val[row * n + col];
                    try model.check(got, 0, &qb, &p, nb * p.groups, p.groups, row, l);
                    ex.add(got, exactDot(&p, nb * p.groups, p.groups, xf[row * k ..][0..k], l));
                    st.add(got, stockSum(&p, nb * p.groups, p.groups, x[row * k ..][0..k], l));
                };
                try ex.done(if (heavy) dense_heavy else dense_normal, "qmm D={d} R={d} {s} vs exact", .{ ms.dims, rows, tag });
                try st.done(if (heavy) dense_heavy else dense_normal, "qmm D={d} R={d} {s} vs stock", .{ ms.dims, rows, tag });
            }
            // hyper-connection down (K = wide) and up-mix (K = low): the f32 sums of every stream
            {
                const rows: usize = 65;
                const ndn = ms.low + ld.streams;
                const p = try packedGauss(r, ms.wide, (ndn + 15) / 16);
                defer p.deinit();
                const x = try activations(r, rows, ms.wide, heavy);
                defer gpa.free(x);
                const xf = try toF64(x);
                defer gpa.free(xf);
                var qb = try Q8Buf.init(128, ms.wide);
                defer qb.deinit();
                try runActQ8(x, rows, &qb);
                var sums = try Out.init(rows * ndn);
                defer sums.deinit();
                var act = try Out.init(rows * ms.low);
                defer act.deinit();
                var inj = try Out.init(rows * ld.streams);
                defer inj.deinit();
                const low_t = ms.low / 16;
                const want = [_]usize{ 0, low_t - 1, low_t };
                try runHcDownW8(ms, &qb, &p, p.count(), rows, ndn, true, &want, &sums, &act, &inj);
                var ex: Acc = .{};
                var st: Acc = .{};
                for (0..rows) |row| for (want) |nb| for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= ndn) continue;
                    const got = sums.val[row * ndn + col];
                    if (col < ms.low) try t.expectEqual(hcdValue(got, true), act.val[row * ms.low + col]) else try t.expectEqual(hcdValue(got, false), inj.val[row * ld.streams + col - ms.low]);
                    try model.check(got, 0, &qb, &p, nb * p.groups, p.groups, row, l);
                    ex.add(got, exactDot(&p, nb * p.groups, p.groups, xf[row * ms.wide ..][0..ms.wide], l));
                    st.add(got, stockSum(&p, nb * p.groups, p.groups, x[row * ms.wide ..][0..ms.wide], l));
                };
                try ex.done(if (heavy) dense_heavy else dense_normal, "hc_down D={d} {s} vs exact", .{ ms.dims, tag });
                try st.done(if (heavy) dense_heavy else dense_normal, "hc_down D={d} {s} vs stock", .{ ms.dims, tag });
            }
            {
                const rows: usize = 65;
                const d_tiles = ms.dims / 16;
                const lg = ms.low / 32;
                const p = try packedGauss(r, ms.low, ld.streams * d_tiles);
                defer p.deinit();
                const x = try activations(r, rows, ms.low, heavy);
                defer gpa.free(x);
                const xf = try toF64(x);
                defer gpa.free(xf);
                const norm = try randomRows(r, rows * ms.wide);
                defer gpa.free(norm);
                var qb = try Q8Buf.init(128, ms.low);
                defer qb.deinit();
                try runActQ8(x, rows, &qb);
                var sums = try Out.init(rows * ld.streams * ms.dims);
                defer sums.deinit();
                var mixed = try Out.init(rows * ms.dims);
                defer mixed.deinit();
                const want = [_]usize{ 0, 5, d_tiles - 1 };
                try runHcUpmixW8(ms, &qb, &p, p.count(), norm, rows, &want, &sums, &mixed);
                try mixed.once();
                var ex: Acc = .{};
                var st: Acc = .{};
                for (0..rows) |row| for (want) |nb| for (0..16) |l| {
                    const col = nb * 16 + l;
                    var total: f32 = 0;
                    for (0..ld.streams) |s| {
                        const tgb = (s * d_tiles + nb) * lg;
                        const got = sums.val[row * ld.streams * ms.dims + s * ms.dims + col];
                        total += hcuTerm(got, norm[row * ms.wide + s * ms.dims + col]);
                        try model.check(got, 0, &qb, &p, tgb, lg, row, l);
                        ex.add(got, exactDot(&p, tgb, lg, xf[row * ms.low ..][0..ms.low], l));
                        st.add(got, stockSum(&p, tgb, lg, x[row * ms.low ..][0..ms.low], l));
                    }
                    try t.expectEqual(rbf(total * 0.25), mixed.val[row * ms.dims + col]);
                };
                try ex.done(if (heavy) dense_heavy else dense_normal, "hc_upmix D={d} {s} vs exact", .{ ms.dims, tag });
                try st.done(if (heavy) dense_heavy else dense_normal, "hc_upmix D={d} {s} vs stock", .{ ms.dims, tag });
            }
            // routed experts, up + down chain: gathered quantized rows, SwiGLU quantized in the up epilogue, BF16 out
            {
                const rows: usize = 40;
                const local_e: usize = 2;
                const moe_tiles = ms.moe_w / 16;
                const d_tiles = ms.dims / 16;
                const dg = ms.dims / 32;
                const mg = ms.moe_w / 32;
                const gate = try packedGauss(r, ms.dims, local_e * moe_tiles);
                defer gate.deinit();
                const up = try packedGauss(r, ms.dims, local_e * moe_tiles);
                defer up.deinit();
                const dw = try packedGauss(r, ms.moe_w, local_e * d_tiles);
                defer dw.deinit();
                const x = try activations(r, rows, ms.dims, heavy);
                defer gpa.free(x);
                const xf = try toF64(x);
                defer gpa.free(xf);
                // picks: every row on expert 0 (a 40-pair tile), every other row on expert 1 (20 pairs)
                const picks = try gpa.alloc(i32, rows * ms.slots);
                defer gpa.free(picks);
                @memset(picks, -1);
                for (0..rows) |row| {
                    for (0..ms.topk) |k| picks[row * ms.slots + k] = @intCast(2 + k + 16 * (row % 3));
                    picks[row * ms.slots + 1] = 0;
                    if (row % 2 == 0) picks[row * ms.slots + 4] = 1;
                }
                const cp = try compact64(picks, rows, ms.slots, ms.topk, ms.experts_n, 0, local_e);
                defer cp.deinit();
                try t.expectEqual(@as(usize, 2), cp.n_tiles);
                const lay = pf.W8Layout.init(ms.dims, ms.moe_w, ms.wide, ms.topk, rows, 0);
                var dq = try Q8Buf.init(lay.ms_d, ms.dims);
                defer dq.deinit();
                try runActQ8(x, rows, &dq);
                var gq = try Q8Buf.init(lay.ms_p, ms.dims);
                defer gq.deinit();
                try runGatherQ8(&dq, cp.active, cp.n_pairs, cp.n_pairs + 3, &gq, true);
                var aq = try Q8Buf.init(lay.ms_p, ms.moe_w);
                defer aq.deinit();
                var all_cg: [32]usize = undefined;
                for (&all_cg, 0..) |*c, i| c.* = i;
                try runMoeUpW8(ms, &gq, &gate, &up, gate.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, all_cg[0..mg], &aq);
                try aq.once(cp.n_pairs, false);
                var down = try Out.init(cp.n_pairs * ms.dims);
                defer down.deinit();
                const want_down = [_]usize{ 0, 1, 17, d_tiles - 1 };
                try runMoeDownW8(ms, &aq, &dw, dw.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, &want_down, &down);
                try down.once();
                var ex_up: Acc = .{};
                var ex: Acc = .{};
                var st: Acc = .{};
                const act_ex = try gpa.alloc(f64, ms.moe_w);
                defer gpa.free(act_ex);
                const act_st = try gpa.alloc(u16, ms.moe_w);
                defer gpa.free(act_st);
                for (0..cp.n_pairs) |pi| {
                    const row: usize = @intCast((cp.active[pi] >> 14) & 0x3FFF);
                    const le: usize = @intCast(cp.active[pi] & 0x3FF);
                    // exact chain in f64, and the stock chain (stock sums, BF16 SwiGLU, stock down)
                    for (0..ms.moe_w) |c| {
                        const tgb = (le * moe_tiles + c / 16) * dg;
                        const g = exactDot(&gate, tgb, dg, xf[row * ms.dims ..][0..ms.dims], c % 16);
                        const u = exactDot(&up, tgb, dg, xf[row * ms.dims ..][0..ms.dims], c % 16);
                        act_ex[c] = silu64(g) * u;
                        const xr = x[row * ms.dims ..][0..ms.dims];
                        act_st[c] = toBf16(swiglu(stockSum(&gate, tgb, dg, xr, c % 16), stockSum(&up, tgb, dg, xr, c % 16)));
                        // the dequantized W4A8 SwiGLU input of fn_moe_down_w4a8
                        const g32 = c / 32;
                        const q: i32 = @as(i8, @bitCast(aq.xq[pi * ms.moe_w + g32 * 32 + slotOf(c % 32)]));
                        ex_up.add(@as(f32, @floatFromInt(q)) * aq.xs[g32 * aq.ms + pi], act_ex[c]);
                    }
                    for (want_down) |nb| for (0..16) |l| {
                        const tgb = (le * d_tiles + nb) * mg;
                        const got = down.val[pi * ms.dims + nb * 16 + l];
                        try model.check(got, @abs(got) * 0x1p-8, &aq, &dw, tgb, mg, pi, l);
                        ex.add(got, exactDot(&dw, tgb, mg, act_ex, l));
                        st.add(got, stockSum(&dw, tgb, mg, act_st, l));
                    };
                }
                ex_up.show("moe_up SwiGLU (dequantized) D={d} {s} vs exact", .{ ms.dims, tag });
                try ex.done(moe_chain, "moe_up+down D={d} {s} vs exact", .{ ms.dims, tag });
                try st.done(moe_chain, "moe_up+down D={d} {s} vs stock", .{ ms.dims, tag });
            }
        }
    }
    std.debug.print("xpu prefill w4a8: {d} outputs equal the quantized math (max rel {e:.2} of its magnitude)\n", .{ model.n, model.max_rel });
    try t.expect(model.max_rel <= 1e-5);
}

/// The W4A8 result as its quantized math in f64, from the stored scratch: per group sx s sum q (u - 8) plus the split
/// xsum terms b (hi + lo) + s (8 xsum hi + lo). A kernel sum must match it within 1e-5 of the magnitude (f32
/// accumulation), plus `slack` (the BF16 rounding of a stored output): then all its error against exact is the int8
/// rounding of the activations.
const Model = struct {
    n: usize = 0,
    max_rel: f64 = 0,

    fn check(m: *Model, got: f32, slack: f64, qb: *const Q8Buf, p: *const Packed, tgb: usize, ng: usize, row: usize, l: usize) !void {
        var dot: f64 = 0;
        var norm: f64 = 0;
        for (0..ng) |g| {
            const wt = p.at(tgb + g, l);
            const sx: f64 = qb.xs[g * qb.ms + row];
            const sc: f64 = fromBf16(wt.sc);
            for (0..32) |sl| {
                const q: f64 = @floatFromInt(@as(i8, @bitCast(qb.xq[row * qb.k + g * 32 + sl])));
                const v = sx * sc * q * (nibble(wt, slotK(sl)) - 8.0);
                dot += v;
                norm += @abs(v);
            }
            for (0..4) |part| {
                const v = @as(f64, fromBf16(qb.xb[qb.bIdx(row, g, part)])) * fromBf16(if (part < 2) wt.bi else wt.sc);
                dot += v;
                norm += @abs(v);
            }
        }
        const err = @max(@abs(@as(f64, got) - dot) - slack, 0);
        m.max_rel = @max(m.max_rel, err / @max(norm, 1e-30));
        m.n += 1;
    }
};

/// The byte slot of K k in a group (the inverse of slotK).
fn slotOf(k: usize) usize {
    for (0..32) |s| if (slotK(s) == k) return s;
    unreachable;
}

// ===============================================================================================================
// XPU_PREFILL_V2=1 CPU mirrors and parity tests.

/// q8_store_row_exact: ascending K xsum (identical to fn_act_q8_g32 / quantGroup), stored into `qb`.
fn storeRowExact(qb: *Q8Buf, row: usize, cg: usize, a: [32]u16) void {
    const qg = quantGroup(&a);
    qb.store(row, cg, qg.q, qg.sx, qg.xsum, true);
}

/// Compare every valid (row < rows, g in `want_g`, or all groups if `want_g` empty) entry of XQ, XS and XB bit for bit.
fn expectQ8Equal(want: *const Q8Buf, got: *const Q8Buf, rows: usize, want_g: []const usize) !void {
    try t.expectEqual(want.k, got.k);
    const ng = want.groups();
    for (0..rows) |row| {
        for (0..ng) |g| {
            if (want_g.len > 0 and !has(want_g, g)) continue;
            try t.expectEqualSlices(u8, want.xq[row * want.k + g * 32 ..][0..32], got.xq[row * got.k + g * 32 ..][0..32]);
            try t.expectEqual(@as(u32, @bitCast(want.xs[g * want.ms + row])), @as(u32, @bitCast(got.xs[g * got.ms + row])));
            for (0..4) |part| {
                try t.expectEqual(want.xb[want.bIdx(row, g, part)], got.xb[got.bIdx(row, g, part)]);
            }
        }
    }
}

/// fn_qmm_{bf16,f32}_w4a8_v2: grid (qmmV2X(n), qmmV2Y(rows)), QMM2_PANEL=8 swizzle, 32 SGs (4 M x 8 N), each
/// 64 rows x 32 cols.
fn runQmmW8V2(qb: *const Q8Buf, p: ?*const Packed, tg_total: usize, k: usize, n: usize, rows: usize, want: []const usize, y: *Out) !void {
    const groups = k / 32;
    const nbt = (n + 15) / 16;
    const nx: usize = pf.qmmV2X(n);
    const ny: usize = pf.qmmV2Y(rows);
    for (0..nx) |gx| for (0..ny) |gy| {
        const tile = pf.qmmV2Tile(nx, ny, gx, gy);
        for (0..32) |sg| {
            const m0 = tile.row * 256 + (sg >> 3) * 64;
            if (m0 >= rows) continue;
            const vrows = @min(64, rows - m0);
            const nb0 = (tile.col * 8 + (sg & 7)) * 2;
            if (nb0 >= nbt) continue;
            try t.expect(m0 + 8 * blocks((vrows + 7) / 8) <= qb.ms);
            for (0..2) |c| {
                const nb = nb0 + c;
                if (nb >= nbt) continue;
                try t.expect((nb + 1) * groups <= tg_total);
                const comp = p != null and has(want, nb);
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= n) continue;
                    for (0..vrows) |j| y.put((m0 + j) * n + col, if (comp) w8Sum(qb, p.?, nb * groups, groups, m0 + j, l) else null);
                }
            }
        }
    };
}

/// fn_moe_up_w4a8_v2 with parameterized `moe_w` (512 for 35B, 256 for 35B ishard=2, 640 for 125B).
fn runMoeUpW8V2(dims: usize, moe_w: usize, gq: *const Q8Buf, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, aq: *Q8Buf) !void {
    const moe_tiles = moe_w / 16;
    const ng = dims / 32;
    const mu2_cg = pf.moeUpV2Groups(moe_w);
    for (0..pf.moeUpV2X(moe_w)) |gx| for (0..grid_y) |gy| {
        if (gy >= n_act) continue;
        const e = grpDecode(exp_grp[gy]);
        try t.expect(e.m >= 1 and e.m <= pf.moe_rows);
        for (0..2 * mu2_cg) |sg| {
            const j0 = (sg & 1) * 32;
            if (j0 >= e.m) continue;
            const vrows = @min(32, e.m - j0);
            try t.expect(e.p0 + j0 + 8 * blocks32((vrows + 7) / 8) <= gq.ms);
            const cg = gx * mu2_cg + sg / 2;
            const tgb = [2]usize{ (e.le * moe_tiles + 2 * cg) * ng, (e.le * moe_tiles + 2 * cg + 1) * ng };
            try t.expect(tgb[1] + ng <= tg_total);
            const comp = gate != null and has(want, cg);
            for (0..vrows) |j| {
                const prow = e.p0 + j0 + j;
                if (comp) {
                    const qr = quantRow32(gateUp(gq, gate.?, up.?, tgb, ng, prow));
                    aq.store(prow, cg, qr.q, qr.sx, qr.xsum, true);
                } else {
                    aq.store(prow, cg, undefined, 0, 0, false);
                }
            }
        }
    };
}

/// fn_moe_up_w4a8 with parameterized `moe_w` (for 35B ishard=2 comparison).
fn runMoeUpW8Par(dims: usize, moe_w: usize, gq: *const Q8Buf, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, aq: *Q8Buf) !void {
    const moe_tiles = moe_w / 16;
    const ng = dims / 32;
    for (0..pf.moeUpW8X(moe_w)) |gx| for (0..grid_y) |gy| {
        if (gy >= n_act) continue;
        const e = grpDecode(exp_grp[gy]);
        for (0..8) |sg| {
            const j0 = (sg & 1) * 32;
            if (j0 >= e.m) continue;
            const vrows = @min(32, e.m - j0);
            const cg = gx * 4 + sg / 2;
            const tgb = [2]usize{ (e.le * moe_tiles + 2 * cg) * ng, (e.le * moe_tiles + 2 * cg + 1) * ng };
            try t.expect(tgb[1] + ng <= tg_total);
            const comp = gate != null and has(want, cg);
            for (0..vrows) |j| {
                const prow = e.p0 + j0 + j;
                if (comp) {
                    const qr = quantRow32(gateUp(gq, gate.?, up.?, tgb, ng, prow));
                    aq.store(prow, cg, qr.q, qr.sx, qr.xsum, true);
                } else {
                    aq.store(prow, cg, undefined, 0, 0, false);
                }
            }
        }
    };
}

/// fn_moe_down_w4a8_v2: 2 EXP_GRP64 entries per WG (2 x 8 SGs), grid (dims / 256, moeDownV2Y(groups)).
fn runMoeDownW8V2(dims: usize, moe_w: usize, aq: *const Q8Buf, p: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, down: *Out) !void {
    const d_tiles = dims / 16;
    const ng = moe_w / 32;
    for (0..pf.moeDownW8X(dims)) |gx| for (0..pf.moeDownV2Y(@intCast(grid_y))) |gy| {
        for (0..16) |sg| {
            const grp_idx = gy * 2 + (sg >> 3);
            if (grp_idx >= n_act) continue;
            const e = grpDecode(exp_grp[grp_idx]);
            try t.expect(e.p0 + 8 * blocks((e.m + 7) / 8) <= aq.ms);
            for (0..2) |c| {
                const nb = (gx * 8 + (sg & 7)) * 2 + c;
                const tgb = (e.le * d_tiles + nb) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = p != null and has(want, nb);
                for (0..16) |l| {
                    for (0..e.m) |j| down.put((e.p0 + j) * dims + nb * 16 + l, if (comp) rbf(w8Sum(aq, p.?, tgb, ng, e.p0 + j, l)) else null);
                }
            }
        }
    };
}

/// fn_moe_down_w4a8 with parameterized `moe_w`.
fn runMoeDownW8Par(dims: usize, moe_w: usize, aq: *const Q8Buf, p: ?*const Packed, tg_total: usize, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, down: *Out) !void {
    const d_tiles = dims / 16;
    const ng = moe_w / 32;
    for (0..pf.moeDownW8X(dims)) |gx| for (0..grid_y) |gy| {
        if (gy >= n_act) continue;
        const e = grpDecode(exp_grp[gy]);
        for (0..8) |sg| {
            for (0..2) |c| {
                const nb = (gx * 8 + sg) * 2 + c;
                const tgb = (e.le * d_tiles + nb) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = p != null and has(want, nb);
                for (0..16) |l| {
                    for (0..e.m) |j| down.put((e.p0 + j) * dims + nb * 16 + l, if (comp) rbf(w8Sum(aq, p.?, tgb, ng, e.p0 + j, l)) else null);
                }
            }
        }
    };
}

/// fn_moe_sh_up_w4a8_q8: grid (moeUpW8X(sh_w), rowTiles(rows)), writes quantized SwiGLU via q8_store_row_exact.
fn runShUpW8Q8(dims: usize, qb: *const Q8Buf, gate: *const Packed, up: *const Packed, rows: usize, sh_w: usize, want_cg: []const usize, aq: *Q8Buf) !void {
    const ng = dims / 32;
    for (0..pf.moeUpW8X(sh_w)) |gx| for (0..pf.rowTiles(rows)) |gy| {
        for (0..8) |sg| {
            const m0 = gy * 64 + (sg & 1) * 32;
            const cg = gx * 4 + sg / 2;
            if (m0 >= rows or cg >= sh_w / 32) continue;
            const vrows = @min(32, rows - m0);
            try t.expect(m0 + 8 * blocks32((vrows + 7) / 8) <= qb.ms);
            const tgb = [2]usize{ 2 * cg * ng, (2 * cg + 1) * ng };
            const comp = has(want_cg, cg);
            for (0..vrows) |j| {
                if (comp) {
                    const vals = gateUp(qb, gate, up, tgb, ng, m0 + j);
                    var bv: [32]u16 = undefined;
                    for (0..32) |k| bv[k] = toBf16(vals[k]);
                    storeRowExact(aq, m0 + j, cg, bv);
                } else {
                    aq.store(m0 + j, cg, undefined, 0, 0, false);
                }
            }
        }
    };
}

/// fn_moe_combine_inv_bf16: grid (dims / 512, rows), WG 64, 8 cols a thread, preloads all FN_TOPK pair rows.
fn runCombineInvBf16(md: []const u16, sh: []const f32, active: []const i32, row_list: []const i32, wts: []const f32, slots: usize, topk: usize, dims: usize, has_sh: bool, rows: usize, out: *Out) !void {
    for (0..pf.combineInvX(dims)) |gx| for (0..rows) |r| {
        for (0..pf.wg_combine_inv) |lid| {
            const col0 = (gx * pf.wg_combine_inv + lid) * 8;
            if (col0 >= dims) continue;
            var pair: [16]usize = undefined;
            var live: [16]bool = undefined;
            var on = true;
            for (0..topk) |c| {
                const p = row_list[r * slots + c];
                on = on and p >= 0;
                live[c] = on;
                pair[c] = if (on) @intCast(p) else 0;
            }
            var mdv: [16][8]u16 = undefined;
            var wv: [16]f32 = undefined;
            for (0..topk) |c| {
                for (0..8) |u| mdv[c][u] = md[pair[c] * dims + col0 + u];
                const slot: usize = @intCast((active[pair[c]] >> 10) & 0xF);
                wv[c] = wts[r * slots + (if (live[c]) slot else 0)];
            }
            var tot: [8]f32 = @splat(0.0);
            for (0..topk) |c| {
                if (live[c]) {
                    for (0..8) |u| tot[u] = @mulAdd(f32, fromBf16(mdv[c][u]), wv[c], tot[u]);
                }
            }
            if (has_sh) {
                const sw = wts[r * slots + topk];
                for (0..8) |u| tot[u] = @mulAdd(f32, sh[r * dims + col0 + u], sw, tot[u]);
            }
            for (0..8) |u| out.put(r * dims + col0 + u, tot[u]);
        }
    };
}

/// fn_hc_down_w4a8_v2: grid (1, rowTiles(rows)), HCD2_T = low/32 + 1 SGs (2 col tiles each), writes ACT, INJ and
/// quantized ACT (`aq`) via q8_store_row_exact.
fn runHcDownW8V2(ms: ld.ModelShape, qb: *const Q8Buf, p: *const Packed, rows: usize, ndn: usize, has_inj: bool, want_cg: []const usize, act: *Out, inj: *Out, aq: *Q8Buf) !void {
    const ng = ms.wide / 32;
    const nbt = (ndn + 15) / 16;
    const hcd2_t = pf.hcDownV2Tiles(ms.low);
    for (0..pf.rowTiles(rows)) |gy| {
        const m0 = gy * 64;
        const vrows = @min(64, rows - m0);
        try t.expect(m0 + 8 * blocks((vrows + 7) / 8) <= qb.ms);
        for (0..hcd2_t) |sg| {
            const nb0 = 2 * sg;
            if (nb0 >= nbt) continue;
            if (nb0 * 16 < ms.low) {
                const cg = sg;
                const comp = has(want_cg, cg);
                for (0..vrows) |j| {
                    var row32: [32]u16 = undefined;
                    for (0..16) |l| {
                        if (comp) {
                            const s0 = w8Sum(qb, p, nb0 * ng, ng, m0 + j, l);
                            const s1 = w8Sum(qb, p, (nb0 + 1) * ng, ng, m0 + j, l);
                            const h0 = toBf16(bsilu(rbf(rbf(s0) * 0.25)));
                            const h1 = toBf16(bsilu(rbf(rbf(s1) * 0.25)));
                            act.put((m0 + j) * ms.low + cg * 32 + l, fromBf16(h0));
                            act.put((m0 + j) * ms.low + cg * 32 + 16 + l, fromBf16(h1));
                            row32[l] = h0;
                            row32[16 + l] = h1;
                        } else {
                            act.put((m0 + j) * ms.low + cg * 32 + l, null);
                            act.put((m0 + j) * ms.low + cg * 32 + 16 + l, null);
                        }
                    }
                    if (comp) storeRowExact(aq, m0 + j, cg, row32) else aq.store(m0 + j, cg, undefined, 0, 0, false);
                }
            } else if (has_inj) {
                for (0..vrows) |j| {
                    for (0..4) |l| {
                        const s0 = w8Sum(qb, p, nb0 * ng, ng, m0 + j, l);
                        inj.put((m0 + j) * ld.streams + l, hcdValue(s0, false));
                    }
                }
            }
        }
    }
}

/// fn_hc_upmix_w4a8_v2: grid (hcUpmixW8X(4 * D), rowTiles(rows)), WG 128; computes 32 rows x 16 cols per SG, swaps
/// through SLM ex[8][32][16] and quantizes MIXED via q8_store_row_exact (each SG handles 16 rows of its 32-col group).
fn runHcUpmixW8V2(ms: ld.ModelShape, aq: *const Q8Buf, p: *const Packed, norm: []const u16, rows: usize, want_cg: []const usize, mixed: *Out, mq: *Q8Buf) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.low / 32;
    for (0..pf.hcUpmixW8X(ms.wide)) |gx| for (0..pf.rowTiles(rows)) |gy| {
        var ex: [8][32][16]u16 = @splat(@splat(@splat(0x7FC0)));
        for (0..8) |sg| {
            const hh = sg & 1;
            const tt = sg >> 1;
            const m0 = gy * 64 + hh * 32;
            const nb = gx * 4 + tt;
            if (m0 >= rows) continue;
            const vrows = @min(32, rows - m0);
            try t.expect(m0 + 8 * blocks32((vrows + 7) / 8) <= aq.ms);
            const cg = gx * 2 + (tt >> 1);
            const comp = has(want_cg, cg);
            for (0..vrows) |j| {
                const r = m0 + j;
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (comp) {
                        var total: f32 = 0;
                        for (0..ld.streams) |s| {
                            const tgb = (s * d_tiles + nb) * ng;
                            total += hcuTerm(w8Sum(aq, p, tgb, ng, r, l), norm[r * ms.wide + s * ms.dims + col]);
                        }
                        const o = toBf16(total * 0.25);
                        mixed.put(r * ms.dims + col, fromBf16(o));
                        ex[sg][j][l] = o;
                    } else {
                        mixed.put(r * ms.dims + col, null);
                    }
                }
            }
        }
        // barrier: swap pairs of 16-col tiles through SLM and quantize 16 rows per SG
        for (0..8) |sg| {
            const hh = sg & 1;
            const tt = sg >> 1;
            const m0 = gy * 64 + hh * 32;
            if (m0 >= rows) continue;
            const vrows = @min(32, rows - m0);
            const c = tt >> 1;
            const e = tt & 1;
            const sa = 4 * c + hh;
            const sb = 4 * c + 2 + hh;
            const cg = gx * 2 + c;
            const comp = has(want_cg, cg);
            var j = 16 * e;
            const j_end = @min(16 * e + 16, vrows);
            while (j < j_end) : (j += 1) {
                if (comp) {
                    var row32: [32]u16 = undefined;
                    for (0..16) |l| {
                        row32[l] = ex[sa][j][l];
                        row32[16 + l] = ex[sb][j][l];
                    }
                    storeRowExact(mq, m0 + j, cg, row32);
                } else {
                    mq.store(m0 + j, cg, undefined, 0, 0, false);
                }
            }
        }
    };
}

/// Mirror of fn_hc_writeback_norm_fast (1 row/WG, WG 256, exact per-SG wg_sum order).
fn runHcWritebackNormFast(d: usize, h: []u16, br: []const f32, inj: []const u16, scale: []const f32, norm: []u16, eps: f32, has_br: bool, rows: usize) void {
    const tail = d > 2048;
    for (0..4) |s| for (0..rows) |r| {
        const hrow = h[r * 4 * d + s * d ..][0..d];
        const nrow = norm[r * 4 * d + s * d ..][0..d];
        const brow = br[r * d ..][0..d];
        const srow = scale[s * d ..][0..d];
        const inj_v: f32 = if (has_br) fromBf16(inj[r * 4 + s]) else 0.0;
        var hv0: [256][4]f32 = undefined;
        var hv1: [256][4]f32 = undefined;
        var hv2: [256][2]f32 = undefined;
        var red: [16]f32 = @splat(0.0);
        for (0..16) |sg| {
            var sg_ss: f32 = 0.0;
            for (0..16) |lane| {
                const lid = sg * 16 + lane;
                for (0..4) |k| {
                    hv0[lid][k] = fromBf16(hrow[4 * lid + k]);
                    hv1[lid][k] = fromBf16(hrow[1024 + 4 * lid + k]);
                }
                if (tail) for (0..2) |k| {
                    hv2[lid][k] = fromBf16(hrow[2048 + 2 * lid + k]);
                };
                if (has_br) {
                    for (0..4) |k| {
                        hv0[lid][k] = rbf(@mulAdd(f32, rbf(brow[4 * lid + k]), inj_v, hv0[lid][k]));
                        hv1[lid][k] = rbf(@mulAdd(f32, rbf(brow[1024 + 4 * lid + k]), inj_v, hv1[lid][k]));
                        hrow[4 * lid + k] = toBf16(hv0[lid][k]);
                        hrow[1024 + 4 * lid + k] = toBf16(hv1[lid][k]);
                    }
                    if (tail) for (0..2) |k| {
                        hv2[lid][k] = rbf(@mulAdd(f32, rbf(brow[2048 + 2 * lid + k]), inj_v, hv2[lid][k]));
                        hrow[2048 + 2 * lid + k] = toBf16(hv2[lid][k]);
                    };
                }
                var ss: f32 = 0.0;
                for (0..4) |k| ss = @mulAdd(f32, hv0[lid][k], hv0[lid][k], ss);
                for (0..4) |k| ss = @mulAdd(f32, hv1[lid][k], hv1[lid][k], ss);
                if (tail) for (0..2) |k| {
                    ss = @mulAdd(f32, hv2[lid][k], hv2[lid][k], ss);
                };
                sg_ss += ss;
            }
            red[sg] = sg_ss;
        }
        var tot: f32 = 0.0;
        for (red) |v| tot += v;
        const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);
        for (0..256) |lid| {
            for (0..4) |k| {
                nrow[4 * lid + k] = toBf16((hv0[lid][k] * rinv) * srow[4 * lid + k]);
                nrow[1024 + 4 * lid + k] = toBf16((hv1[lid][k] * rinv) * srow[1024 + 4 * lid + k]);
            }
            if (tail) for (0..2) |k| {
                nrow[2048 + 2 * lid + k] = toBf16((hv2[lid][k] * rinv) * srow[2048 + 2 * lid + k]);
            };
        }
    };
}

/// Mirror of fn_hc_writeback_norm_pre4 / fn_hc_writeback_norm_pre4_q8 (4 rows/WG, WG 256, SCALE loaded once per WG,
/// hq8_group4 for 0..2047 and hq8_group2 for 2048..2559 when D=2560).
fn runHcWritebackNormPre4(d: usize, h: []u16, br: []const f32, inj: []const u16, scale: []const f32, norm: []u16, eps: f32, has_br: bool, rows: usize, qb: ?*Q8Buf) !void {
    const tail = d > 2048;
    for (0..4) |s| {
        const srow = scale[s * d ..][0..d];
        const g0 = (s * d) >> 5;
        for (0..pf.hcPre4Y(rows)) |gy| {
            // SCALE loaded once into registers for the 4 rows of the work-group
            var sc0: [256][4]f32 = undefined;
            var sc1: [256][4]f32 = undefined;
            var sc2: [256][2]f32 = undefined;
            for (0..256) |lid| {
                for (0..4) |k| {
                    sc0[lid][k] = srow[4 * lid + k];
                    sc1[lid][k] = srow[1024 + 4 * lid + k];
                }
                if (tail) for (0..2) |k| {
                    sc2[lid][k] = srow[2048 + 2 * lid + k];
                };
            }
            for (0..pf.hc_pre4_rows) |rr| {
                const r = gy * pf.hc_pre4_rows + rr;
                if (r >= rows) break;
                const hrow = h[r * 4 * d + s * d ..][0..d];
                const nrow = norm[r * 4 * d + s * d ..][0..d];
                const brow = br[r * d ..][0..d];
                const inj_v: f32 = if (has_br) fromBf16(inj[r * 4 + s]) else 0.0;
                var hv0: [256][4]f32 = undefined;
                var hv1: [256][4]f32 = undefined;
                var hv2: [256][2]f32 = undefined;
                var red: [16]f32 = @splat(0.0);
                for (0..16) |sg| {
                    var sg_ss: f32 = 0.0;
                    for (0..16) |lane| {
                        const lid = sg * 16 + lane;
                        for (0..4) |k| {
                            hv0[lid][k] = fromBf16(hrow[4 * lid + k]);
                            hv1[lid][k] = fromBf16(hrow[1024 + 4 * lid + k]);
                        }
                        if (tail) for (0..2) |k| {
                            hv2[lid][k] = fromBf16(hrow[2048 + 2 * lid + k]);
                        };
                        if (has_br) {
                            for (0..4) |k| {
                                hv0[lid][k] = rbf(@mulAdd(f32, rbf(brow[4 * lid + k]), inj_v, hv0[lid][k]));
                                hv1[lid][k] = rbf(@mulAdd(f32, rbf(brow[1024 + 4 * lid + k]), inj_v, hv1[lid][k]));
                                hrow[4 * lid + k] = toBf16(hv0[lid][k]);
                                hrow[1024 + 4 * lid + k] = toBf16(hv1[lid][k]);
                            }
                            if (tail) for (0..2) |k| {
                                hv2[lid][k] = rbf(@mulAdd(f32, rbf(brow[2048 + 2 * lid + k]), inj_v, hv2[lid][k]));
                                hrow[2048 + 2 * lid + k] = toBf16(hv2[lid][k]);
                            };
                        }
                        var ss: f32 = 0.0;
                        for (0..4) |k| ss = @mulAdd(f32, hv0[lid][k], hv0[lid][k], ss);
                        for (0..4) |k| ss = @mulAdd(f32, hv1[lid][k], hv1[lid][k], ss);
                        if (tail) for (0..2) |k| {
                            ss = @mulAdd(f32, hv2[lid][k], hv2[lid][k], ss);
                        };
                        sg_ss += ss;
                    }
                    red[sg] = sg_ss;
                }
                var tot: f32 = 0.0;
                for (red) |v| tot += v;
                const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);
                var o0: [256][4]u16 = undefined;
                var o1: [256][4]u16 = undefined;
                var o2: [256][2]u16 = undefined;
                for (0..256) |lid| {
                    for (0..4) |k| {
                        o0[lid][k] = toBf16((hv0[lid][k] * rinv) * sc0[lid][k]);
                        o1[lid][k] = toBf16((hv1[lid][k] * rinv) * sc1[lid][k]);
                        nrow[4 * lid + k] = o0[lid][k];
                        nrow[1024 + 4 * lid + k] = o1[lid][k];
                    }
                    if (tail) for (0..2) |k| {
                        o2[lid][k] = toBf16((hv2[lid][k] * rinv) * sc2[lid][k]);
                        nrow[2048 + 2 * lid + k] = o2[lid][k];
                    };
                }
                if (qb) |q| {
                    // hq8_group4: 8 lanes x 4 values per group -> 32 groups in [0, 1024) and 32 in [1024, 2048)
                    for (0..32) |gh| {
                        var v0: [32]u16 = undefined;
                        var v1: [32]u16 = undefined;
                        for (0..8) |m| for (0..4) |k| {
                            v0[4 * m + k] = o0[gh * 8 + m][k];
                            v1[4 * m + k] = o1[gh * 8 + m][k];
                        };
                        storeRowExact(q, r, g0 + gh, v0);
                        storeRowExact(q, r, g0 + 32 + gh, v1);
                    }
                    // hq8_group2: 16 lanes x 2 values per group -> 16 groups in [2048, 2560)
                    if (tail) {
                        for (0..16) |gt| {
                            var v2: [32]u16 = undefined;
                            for (0..16) |l| {
                                v2[2 * l] = o2[gt * 16 + l][0];
                                v2[2 * l + 1] = o2[gt * 16 + l][1];
                            }
                            storeRowExact(q, r, g0 + 64 + gt, v2);
                        }
                    }
                }
            }
        }
    }
}

test "flashnext xpu prefill v2: geometry, L2 panel swizzle, V2Layout and off-by-default flags" {
    // qmmV2 gate and grid
    try t.expect(!pf.qmmV2(255, 256));
    try t.expect(!pf.qmmV2(256, 255));
    try t.expect(pf.qmmV2(256, 256));
    try t.expect(pf.qmmV2(512, 12288));
    try t.expectEqual(@as(u32, 1), pf.qmmV2X(256));
    try t.expectEqual(@as(u32, 8), pf.qmmV2X(2048));
    try t.expectEqual(@as(u32, 48), pf.qmmV2X(12288));
    try t.expectEqual(@as(u32, 2), pf.qmmV2Y(300));
    try t.expectEqual(@as(u32, 2), pf.qmmV2Y(512));

    // qmmV2Tile bijection across panel boundaries
    for ([_]usize{ 1, 2, 7, 8, 9, 16, 17, 48 }) |nx| {
        for ([_]usize{ 1, 2, 3, 5, 8 }) |ny| {
            const seen = try gpa.alloc(u8, nx * ny);
            defer gpa.free(seen);
            @memset(seen, 0);
            for (0..ny) |gy| for (0..nx) |gx| {
                const tl = pf.qmmV2Tile(nx, ny, gx, gy);
                try t.expect(tl.col < nx and tl.row < ny);
                seen[tl.row * nx + tl.col] += 1;
            };
            for (seen) |h| try t.expectEqual(@as(u8, 1), h);
        }
    }

    // WG sizes and grid helpers for 35B, 35B ishard=2, and 125B
    try t.expectEqual(@as(u32, 144), pf.wgHcDownV2(ld.ModelShape.qwen4_35b.low));
    try t.expectEqual(@as(u32, 176), pf.wgHcDownV2(ld.ModelShape.fn125b.low));
    try t.expectEqual(@as(u32, 512), pf.wgMoeUpV2(512));
    try t.expectEqual(@as(u32, 1), pf.moeUpV2X(512));
    try t.expectEqual(@as(u32, 256), pf.wgMoeUpV2(256));
    try t.expectEqual(@as(u32, 1), pf.moeUpV2X(256));
    try t.expectEqual(@as(u32, 320), pf.wgMoeUpV2(640));
    try t.expectEqual(@as(u32, 2), pf.moeUpV2X(640));
    try t.expectEqual(@as(u32, 4), pf.combineInvX(2048));
    try t.expectEqual(@as(u32, 5), pf.combineInvX(2560));
    try t.expectEqual(@as(u32, 1), pf.moeDownV2Y(1));
    try t.expectEqual(@as(u32, 1), pf.moeDownV2Y(2));
    try t.expectEqual(@as(u32, 2), pf.moeDownV2Y(3));
    try t.expectEqual(@as(u32, 1), pf.hcPre4Y(4));
    try t.expectEqual(@as(u32, 2), pf.hcPre4Y(5));
    try t.expectEqual(@as(usize, 4), pf.gdnSubCount(2048));
    try t.expectEqual(@as(usize, 2), pf.gdnSubCount(513));
    try t.expectEqual(@as(usize, 512), pf.gdnScratchRows(2048));
    try t.expectEqual(@as(usize, 256), pf.gdnScratchRows(256));

    // V2Layout alignment and non-overlap
    for (shapes) |ms| {
        const sh_w = ms.moe_w;
        for ([_]usize{ 17, 64, 256, 512, 2048 }) |cap| {
            const vl = pf.V2Layout.init(ms.dims, ms.low, sh_w, cap);
            try t.expect(vl.ms_d % 64 == 0 and vl.ms_d >= cap);
            try t.expectEqual(@as(usize, 0), vl.aq_off);
            try t.expect(vl.mq_off % 64 == 0 and vl.mq_off >= vl.aq.bytes());
            try t.expect(vl.mq_bytes >= vl.mq(ms.dims).bytes());
            try t.expect(vl.mq_bytes >= vl.mq(sh_w).bytes());
            try t.expectEqual(vl.mq_off + vl.mq_bytes, vl.total);
        }
    }

    // XPU_PREFILL_V2=0 off by default
    const eng = @import("xpu_engine.zig");
    const fwd = @import("xpu_forward.zig");
    const default_opts: eng.Options = .{};
    try t.expect(!default_opts.prefill_v2);
    inline for (@typeInfo(ld.Dev).@"struct".field_names, @typeInfo(ld.Dev).@"struct".field_attrs) |n, a| {
        if (comptime std.mem.eql(u8, n, "kf_v2")) try t.expect(a.defaultValue(@FieldType(ld.Dev, "kf_v2")).? == null);
    }
    inline for (@typeInfo(fwd.Runner).@"struct".field_names, @typeInfo(fwd.Runner).@"struct".field_attrs) |n, a| {
        if (comptime std.mem.eql(u8, n, "prefill_v2")) try t.expect(!a.defaultValue(@FieldType(fwd.Runner, "prefill_v2")).?);
    }
}

test "flashnext xpu prefill v2: fn_qmm_*_w4a8_v2 (R=256,300,512; N=256,2048,12288) bit-exact vs fn_qmm_*_w4a8" {
    var prng = std.Random.DefaultPrng.init(0xd2_0001);
    const r = prng.random();
    const k: usize = 64;
    const rows_list = [_]usize{ 256, 300, 512 };
    const n_list = [_]usize{ 256, 2048, 12288 };
    var total_checked: usize = 0;

    for (n_list) |n| {
        const nbt = (n + 15) / 16;
        const pw = try Packed.init(r, k, nbt);
        defer pw.deinit();
        // Sample first, mid-panel, panel-8 boundary, and last column tiles
        var want_buf: [8]usize = undefined;
        var wn: usize = 0;
        for ([_]usize{ 0, 1, 7, 15, nbt / 2, nbt - 1 }) |nb| {
            if (nb < nbt and !has(want_buf[0..wn], nb)) {
                want_buf[wn] = nb;
                wn += 1;
            }
        }
        const want = want_buf[0..wn];

        for (rows_list) |rows| {
            const ms = (rows + 63) / 64 * 64;
            const x = try gpa.alloc(u16, rows * k);
            defer gpa.free(x);
            for (x) |*v| v.* = toBf16(r.floatNorm(f32) * 0.5);
            var qb = try Q8Buf.init(ms, k);
            defer qb.deinit();
            try runActQ8(x, rows, &qb);

            var y_v1 = try Out.init(rows * n);
            defer y_v1.deinit();
            var y_v2 = try Out.init(rows * n);
            defer y_v2.deinit();
            try runQmmW8(&qb, &pw, pw.count(), k, n, rows, want, &y_v1);
            try runQmmW8V2(&qb, &pw, pw.count(), k, n, rows, want, &y_v2);
            try y_v1.once();
            try y_v2.once();
            for (want) |nb| {
                for (0..16) |l| {
                    const col = nb * 16 + l;
                    if (col >= n) continue;
                    for (0..rows) |row| {
                        const idx = row * n + col;
                        const a = y_v1.val[idx];
                        const b = y_v2.val[idx];
                        try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                        try t.expectEqual(toBf16(a), toBf16(b));
                        total_checked += 1;
                    }
                }
            }
        }
    }
    std.debug.print("xpu prefill v2 qmm: {d} outputs across R=256,300,512 x N=256,2048,12288 bit-exact vs v1 (max_abs=0.0)\n", .{total_checked});
}

test "flashnext xpu prefill v2: MoE up_v2, down_v2, sh_up_q8, combine_inv_bf16 bit-exact (35B, 35B ishard=2, 125B)" {
    var prng = std.Random.DefaultPrng.init(0xd2_0002);
    const r = prng.random();

    const MoeCase = struct { ms: ld.ModelShape, moe_w: usize, sh_w: usize, tag: []const u8 };
    const mcases = [_]MoeCase{
        .{ .ms = ld.ModelShape.qwen4_35b, .moe_w = 512, .sh_w = 512, .tag = "35B-ishard1" },
        .{ .ms = ld.ModelShape.qwen4_35b, .moe_w = 256, .sh_w = 512, .tag = "35B-ishard2" },
        .{ .ms = ld.ModelShape.fn125b, .moe_w = 640, .sh_w = 640, .tag = "125B-ishard1" },
    };

    for (mcases) |mc| {
        const ms = mc.ms;
        const rows: usize = 80;
        const local_e: usize = 16; // > ms.topk (10 on 125B), with hot expert 0 to trigger >64 pair tiles (2+ entries/expert)
        const mg = mc.moe_w / 32;
        const moe_tiles = mc.moe_w / 16;
        const d_tiles = ms.dims / 16;

        const picks = try gpa.alloc(i32, rows * ms.slots);
        defer gpa.free(picks);
        @memset(picks, -1);
        for (0..rows) |row| {
            // Mix full local, partial local (TP sharded), and hot expert 0 (>64 pairs -> 2 consecutive EXP_GRP64 tiles)
            var got: usize = 0;
            if (row < 70) {
                picks[row * ms.slots + got] = 0;
                got += 1;
            }
            var ex: usize = 1;
            while (got < ms.topk) : (ex += 1) {
                const target: i32 = if (row % 5 == 0 and got >= 3) @intCast(local_e + got) else @intCast((row + ex) % (local_e - 1) + 1);
                var dup = false;
                for (0..got) |g| if (picks[row * ms.slots + g] == target) {
                    dup = true;
                };
                if (dup) continue;
                picks[row * ms.slots + got] = target;
                got += 1;
            }
        }
        const cp = try compact64(picks, rows, ms.slots, ms.topk, ms.experts_n, 0, local_e);
        defer cp.deinit();
        try t.expect(cp.n_tiles >= 3);

        const lay = pf.W8Layout.init(ms.dims, mc.moe_w, ms.wide, ms.topk, rows, rows * ms.topk * ms.dims * 4);
        const x = try gpa.alloc(u16, rows * ms.dims);
        defer gpa.free(x);
        for (x) |*v| v.* = toBf16(r.floatNorm(f32) * 0.4);
        var dq = try Q8Buf.init(lay.ms_d, ms.dims);
        defer dq.deinit();
        try runActQ8(x, rows, &dq);

        var gq = try Q8Buf.init(lay.ms_p, ms.dims);
        defer gq.deinit();
        try runGatherQ8(&dq, cp.active, cp.n_pairs, cp.n_pairs + 5, &gq, true);

        const gate = try Packed.init(r, ms.dims, local_e * moe_tiles);
        defer gate.deinit();
        const up = try Packed.init(r, ms.dims, local_e * moe_tiles);
        defer up.deinit();
        const dw = try Packed.init(r, mc.moe_w, local_e * d_tiles);
        defer dw.deinit();

        const want_cg = [_]usize{ 0, mg - 1 };
        var aq_v1 = try Q8Buf.init(lay.ms_p, mc.moe_w);
        defer aq_v1.deinit();
        var aq_v2 = try Q8Buf.init(lay.ms_p, mc.moe_w);
        defer aq_v2.deinit();
        try runMoeUpW8Par(ms.dims, mc.moe_w, &gq, &gate, &up, gate.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, &want_cg, &aq_v1);
        try runMoeUpW8V2(ms.dims, mc.moe_w, &gq, &gate, &up, gate.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, &want_cg, &aq_v2);
        try aq_v1.once(cp.n_pairs, false);
        try aq_v2.once(cp.n_pairs, false);
        try expectQ8Equal(&aq_v1, &aq_v2, cp.n_pairs, &want_cg);

        // Full quantized input for moe_down_v2 vs moe_down_v1 (all mg groups populated)
        const act_in = try gpa.alloc(u16, cp.n_pairs * mc.moe_w);
        defer gpa.free(act_in);
        for (act_in) |*v| v.* = toBf16(r.floatNorm(f32) * 0.4);
        var aq_full = try Q8Buf.init(lay.ms_p, mc.moe_w);
        defer aq_full.deinit();
        try runActQ8(act_in, cp.n_pairs, &aq_full);

        const want_down = [_]usize{ 0, 16, d_tiles - 1 };
        var dn_v1 = try Out.init(cp.n_pairs * ms.dims);
        defer dn_v1.deinit();
        var dn_v2 = try Out.init(cp.n_pairs * ms.dims);
        defer dn_v2.deinit();
        try runMoeDownW8Par(ms.dims, mc.moe_w, &aq_full, &dw, dw.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, &want_down, &dn_v1);
        try runMoeDownW8V2(ms.dims, mc.moe_w, &aq_full, &dw, dw.count(), cp.exp_grp, cp.n_tiles, cp.n_tiles + 1, &want_down, &dn_v2);
        try dn_v1.once();
        try dn_v2.once();
        for (want_down) |nb| for (0..16) |l| for (0..cp.n_pairs) |pi| {
            const idx = pi * ms.dims + nb * 16 + l;
            try t.expectEqual(@as(u32, @bitCast(dn_v1.val[idx])), @as(u32, @bitCast(dn_v2.val[idx])));
        };

        // Shared expert fused sh_up_w4a8_q8 vs sh_up_w4a8 + act_q8_g32
        const sh_tiles = mc.sh_w / 16;
        const sh_ng = mc.sh_w / 32;
        const want_sg = [_]usize{ 0, sh_ng - 1 };
        const sh_g = try Packed.init(r, ms.dims, sh_tiles);
        defer sh_g.deinit();
        const sh_u = try Packed.init(r, ms.dims, sh_tiles);
        defer sh_u.deinit();
        var sh_out = try Out.init(rows * mc.sh_w);
        defer sh_out.deinit();
        try runShUpW8(ms, &dq, &sh_g, &sh_u, sh_g.count(), rows, mc.sh_w, &want_sg, &sh_out);
        try sh_out.once();
        const sh_bf16 = try gpa.alloc(u16, rows * mc.sh_w);
        defer gpa.free(sh_bf16);
        for (sh_out.val, 0..) |v, i| sh_bf16[i] = if (std.math.isNan(v)) 0 else toBf16(v);
        var sq_ref = try Q8Buf.init(lay.ms_d, mc.sh_w);
        defer sq_ref.deinit();
        try runActQ8(sh_bf16, rows, &sq_ref);
        var sq_v2 = try Q8Buf.init(lay.ms_d, mc.sh_w);
        defer sq_v2.deinit();
        try runShUpW8Q8(ms.dims, &dq, &sh_g, &sh_u, rows, mc.sh_w, &want_sg, &sq_v2);
        try sq_v2.once(rows, false);
        try expectQ8Equal(&sq_ref, &sq_v2, rows, &want_sg);

        // fn_moe_combine_inv_bf16 vs fn_moe_combine_bf16 (with and without shared expert)
        const md_bf = try gpa.alloc(u16, @max(cp.n_pairs, 1) * ms.dims);
        defer gpa.free(md_bf);
        for (md_bf) |*v| v.* = toBf16(r.floatNorm(f32) * 0.5);
        const sh_f32 = try gpa.alloc(f32, rows * ms.dims);
        defer gpa.free(sh_f32);
        for (sh_f32) |*v| v.* = r.floatNorm(f32) * 0.5;
        const wts = try gpa.alloc(f32, rows * ms.slots);
        defer gpa.free(wts);
        for (wts) |*v| v.* = rbf(r.float(f32) * 0.4 + 0.05);

        for ([_]bool{ false, true }) |has_sh| {
            var comb = try Out.init(rows * ms.dims);
            defer comb.deinit();
            try runCombineInvBf16(md_bf, sh_f32, cp.active, cp.row_list, wts, ms.slots, ms.topk, ms.dims, has_sh, rows, &comb);
            try comb.once();
            for (0..rows) |row| for (0..ms.dims) |col| {
                const want_v = combineBf16(md_bf, sh_f32, cp.active, cp.row_list, wts, ms.slots, ms.topk, ms.dims, has_sh, row, col);
                try t.expectEqual(@as(u32, @bitCast(want_v)), @as(u32, @bitCast(comb.val[row * ms.dims + col])));
            };
        }
        std.debug.print("xpu prefill v2 moe ({s}): pairs={d} tiles={d} up_v2/down_v2/sh_up_q8/combine_inv bit-exact\n", .{ mc.tag, cp.n_pairs, cp.n_tiles });
    }
}

test "flashnext xpu prefill v2: HC writeback_norm_pre4(_q8), hc_down_w4a8_v2, hc_upmix_w4a8_v2 bit-exact (35B, 125B)" {
    var prng = std.Random.DefaultPrng.init(0xd2_0003);
    const r = prng.random();
    const eps: f32 = 1e-6;

    for (shapes) |ms| {
        // 1. fn_hc_writeback_norm_pre4 & _pre4_q8 vs fn_hc_writeback_norm_fast + fn_act_q8_g32
        for ([_]usize{ 1, 3, 4, 5, 17, 65 }) |rows| {
            const ms_d = (rows + 63) / 64 * 64;
            const h_init = try gpa.alloc(u16, rows * ms.wide);
            defer gpa.free(h_init);
            const br = try gpa.alloc(f32, rows * ms.dims);
            defer gpa.free(br);
            const inj = try gpa.alloc(u16, rows * 4);
            defer gpa.free(inj);
            const scale = try gpa.alloc(f32, ms.wide);
            defer gpa.free(scale);
            for (h_init) |*v| v.* = toBf16(r.floatNorm(f32) * 0.7);
            for (br) |*v| v.* = r.floatNorm(f32) * 0.5;
            for (inj) |*v| v.* = toBf16(r.float(f32) * 1.5);
            for (scale) |*v| v.* = 0.5 + r.float(f32);

            for ([_]bool{ false, true }) |has_br| {
                const h_ref = try gpa.dupe(u16, h_init);
                defer gpa.free(h_ref);
                const n_ref = try gpa.alloc(u16, rows * ms.wide);
                defer gpa.free(n_ref);
                runHcWritebackNormFast(ms.dims, h_ref, br, inj, scale, n_ref, eps, has_br, rows);

                const h_p4 = try gpa.dupe(u16, h_init);
                defer gpa.free(h_p4);
                const n_p4 = try gpa.alloc(u16, rows * ms.wide);
                defer gpa.free(n_p4);
                try runHcWritebackNormPre4(ms.dims, h_p4, br, inj, scale, n_p4, eps, has_br, rows, null);
                try t.expectEqualSlices(u16, h_ref, h_p4);
                try t.expectEqualSlices(u16, n_ref, n_p4);

                const h_q8 = try gpa.dupe(u16, h_init);
                defer gpa.free(h_q8);
                const n_q8 = try gpa.alloc(u16, rows * ms.wide);
                defer gpa.free(n_q8);
                var q_v2 = try Q8Buf.init(ms_d, ms.wide);
                defer q_v2.deinit();
                try runHcWritebackNormPre4(ms.dims, h_q8, br, inj, scale, n_q8, eps, has_br, rows, &q_v2);
                try t.expectEqualSlices(u16, h_ref, h_q8);
                try t.expectEqualSlices(u16, n_ref, n_q8);
                try q_v2.once(rows, false);

                var q_ref = try Q8Buf.init(ms_d, ms.wide);
                defer q_ref.deinit();
                try runActQ8(n_ref, rows, &q_ref);
                try expectQ8Equal(&q_ref, &q_v2, rows, &.{});
            }
        }

        // 2. fn_hc_down_w4a8_v2 + fn_hc_upmix_w4a8_v2 vs v1 + fn_act_q8_g32 across SLM-swap row boundaries
        const ndn = ms.low + ld.streams;
        const dn_w = try Packed.init(r, ms.wide, (ndn + 15) / 16);
        defer dn_w.deinit();
        const up_w = try Packed.init(r, ms.low, ld.streams * (ms.dims / 16));
        defer up_w.deinit();

        const low_g = ms.low / 32;
        const want_dn_cg = [_]usize{ 0, low_g - 1 };
        const want_dn_nb = [_]usize{ 0, 1, 2 * (low_g - 1), 2 * (low_g - 1) + 1, ms.low / 16 };
        const d_groups = ms.dims / 32;
        const want_up_cg = [_]usize{ 0, d_groups - 1 };
        const want_up_nb = [_]usize{ 0, 1, 2 * (d_groups - 1), 2 * (d_groups - 1) + 1 };

        // hc_down_w4a8_v2 vs hc_down_w4a8 + act_q8_g32(act) on R = 17 (partial) and R = 65 (2 row tiles)
        for ([_]usize{ 17, 65 }) |rows| {
            const ms_d = (rows + 63) / 64 * 64;
            const norm = try gpa.alloc(u16, rows * ms.wide);
            defer gpa.free(norm);
            for (norm) |*v| v.* = toBf16(r.floatNorm(f32) * 0.5);

            var nq = try Q8Buf.init(ms_d, ms.wide);
            defer nq.deinit();
            try runActQ8(norm, rows, &nq);

            const dn_cg_slice: []const usize = if (rows == 17) &want_dn_cg else want_dn_cg[0..1];
            const dn_nb_slice: []const usize = if (rows == 17) &want_dn_nb else &.{ 0, 1, ms.low / 16 };

            var sums_v1 = try Out.init(rows * ndn);
            defer sums_v1.deinit();
            var act_v1 = try Out.init(rows * ms.low);
            defer act_v1.deinit();
            var inj_v1 = try Out.init(rows * ld.streams);
            defer inj_v1.deinit();
            try runHcDownW8(ms, &nq, &dn_w, dn_w.count(), rows, ndn, true, dn_nb_slice, &sums_v1, &act_v1, &inj_v1);
            try act_v1.once();
            try inj_v1.once();

            var act_v2 = try Out.init(rows * ms.low);
            defer act_v2.deinit();
            var inj_v2 = try Out.init(rows * ld.streams);
            defer inj_v2.deinit();
            var aq_v2 = try Q8Buf.init(ms_d, ms.low);
            defer aq_v2.deinit();
            try runHcDownW8V2(ms, &nq, &dn_w, rows, ndn, true, dn_cg_slice, &act_v2, &inj_v2, &aq_v2);
            try act_v2.once();
            try inj_v2.once();
            try aq_v2.once(rows, false);

            const act_bf = try gpa.alloc(u16, rows * ms.low);
            defer gpa.free(act_bf);
            @memset(act_bf, 0);
            for (dn_cg_slice) |cg| for (0..rows) |row| for (0..32) |k| {
                const idx = row * ms.low + cg * 32 + k;
                try t.expectEqual(@as(u32, @bitCast(act_v1.val[idx])), @as(u32, @bitCast(act_v2.val[idx])));
                act_bf[idx] = toBf16(act_v1.val[idx]);
            };
            for (0..rows * ld.streams) |i| {
                try t.expectEqual(@as(u32, @bitCast(inj_v1.val[i])), @as(u32, @bitCast(inj_v2.val[i])));
            }
            var aq_ref = try Q8Buf.init(ms_d, ms.low);
            defer aq_ref.deinit();
            try runActQ8(act_bf, rows, &aq_ref);
            try expectQ8Equal(&aq_ref, &aq_v2, rows, dn_cg_slice);
        }

        // hc_upmix_w4a8_v2 vs hc_upmix_w4a8 + act_q8_g32(mixed) across all SLM-swap row boundaries
        for ([_]usize{ 17, 31, 32, 33, 48, 49, 64, 65 }) |rows| {
            const ms_d = (rows + 63) / 64 * 64;
            const norm = try gpa.alloc(u16, rows * ms.wide);
            defer gpa.free(norm);
            for (norm) |*v| v.* = toBf16(r.floatNorm(f32) * 0.5);
            const act_bf = try gpa.alloc(u16, rows * ms.low);
            defer gpa.free(act_bf);
            for (act_bf) |*v| v.* = toBf16(r.floatNorm(f32) * 0.5);
            var aq = try Q8Buf.init(ms_d, ms.low);
            defer aq.deinit();
            try runActQ8(act_bf, rows, &aq);

            var sums_u1 = try Out.init(rows * ms.wide);
            defer sums_u1.deinit();
            var mix_v1 = try Out.init(rows * ms.dims);
            defer mix_v1.deinit();
            try runHcUpmixW8(ms, &aq, &up_w, up_w.count(), norm, rows, &want_up_nb, &sums_u1, &mix_v1);
            try mix_v1.once();

            var mix_v2 = try Out.init(rows * ms.dims);
            defer mix_v2.deinit();
            var mq_v2 = try Q8Buf.init(ms_d, ms.dims);
            defer mq_v2.deinit();
            try runHcUpmixW8V2(ms, &aq, &up_w, norm, rows, &want_up_cg, &mix_v2, &mq_v2);
            try mix_v2.once();
            try mq_v2.once(rows, false);

            const mix_bf = try gpa.alloc(u16, rows * ms.dims);
            defer gpa.free(mix_bf);
            @memset(mix_bf, 0);
            for (want_up_cg) |cg| for (0..rows) |row| for (0..32) |k| {
                const idx = row * ms.dims + cg * 32 + k;
                try t.expectEqual(@as(u32, @bitCast(mix_v1.val[idx])), @as(u32, @bitCast(mix_v2.val[idx])));
                mix_bf[idx] = toBf16(mix_v1.val[idx]);
            };
            var mq_ref = try Q8Buf.init(ms_d, ms.dims);
            defer mq_ref.deinit();
            try runActQ8(mix_bf, rows, &mq_ref);
            try expectQ8Equal(&mq_ref, &mq_v2, rows, &want_up_cg);
        }
        std.debug.print("xpu prefill v2 hc (D={d} low={d}): writeback_norm_pre4(_q8), hc_down_v2, hc_upmix_v2 bit-exact\n", .{ ms.dims, ms.low });
    }
}
