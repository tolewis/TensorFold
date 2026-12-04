//! Host checks of the XPU_FAST_PREFILL=1 kernels (zig/kernels/xpu/flashnext/fn_prefill_fast.cl) for rows > 16.
//! CPU mirrors of the seven kernels run their loops on packed Q4-G32 weights in the device layout: the launch grid
//! (with the qmm L2 swizzle), 64-row tiles (32 for the routed MoE), PF_KC-group SLM chunks with a zero tail, the
//! permuted DPAS operands, the sums in registers over the whole K loop, and the epilogues. Every output must be
//! written exactly once over the full grids of qwen4_35b and qwen4_125b at TP 1/2/4. Each computed sum must equal one
//! ascending chain of group updates from 0 bit for bit (so a row gets the same bits in a prompt chunk of any size),
//! stay within 1e-5 of the exact Q4 dot relative to its magnitude, and stay within 5e-5 (and 1 BF16 step once
//! |sum| >= 1/4) of the stock arithmetic (BF16 q, a 4-way split) and of the fn_q4_fast.cl 1..16-row sum (its K
//! partitions). The epilogues must give the BF16 outputs of their input sums.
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

/// Row blocks a tile runs: PF_KLOOP_WIDE takes 8, 4 or 2 (whichever covers nblk), PF_KLOOP_MOE exactly nblk.
fn blocks(kernel: pf.Kernel, nblk: usize) usize {
    if (kernel == .moe_up or kernel == .moe_down) return nblk;
    return if (nblk > 4) 8 else if (nblk > 2) 4 else 2;
}

/// fn_prefill_fast.cl PF_KLOOP of one active sub-group: every chunk runs chunk_groups group steps (a step past ng sees
/// zero rows and zero row sums with the weights of group ng - 1), each updating the sums of its blocks. Rows past the
/// valid ones are zero in the kernel (their sums stay 0 and are never stored), so the mirror skips them.
fn kloop(kernel: pf.Kernel, p: *const Packed, tgb: usize, ng: usize, nblk: usize, rows: *const Rows, q: *[pf.tile_rows][16]f32) !void {
    const nb = blocks(kernel, nblk);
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

fn grpDecode(e: i32) Grp {
    const g: u32 = @bitCast(e);
    return .{ .le = (g >> 22) & 0x1FF, .m = (g >> 16) & 0x3F, .p0 = g & 0xFFFF };
}

/// fn_moe_up_dpas_fast: gate and up sums and MOE_ACT (pairs x moe_w).
fn runMoeUp(ms: ld.ModelShape, gate: ?*const Packed, up: ?*const Packed, tg_total: usize, x: []const u16, active: []const i32, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, gs: *Out, us: *Out, moe_act: *Out) !void {
    const moe_tiles = ms.moe_w / 16;
    const ng = ms.dims / 32;
    for (0..pf.moeUpX(ms.moe_w)) |gx| {
        for (0..grid_y) |gy| {
            if (gy >= n_act) continue;
            const e = grpDecode(exp_grp[gy]);
            try t.expect(e.m >= 1 and e.m <= pf.moe_rows);
            var rows: Rows = @splat(null);
            if (gate != null) {
                for (0..e.m) |j| {
                    const row: usize = @intCast((active[e.p0 + j] >> 14) & 0x3FFF);
                    rows[j] = x[row * ms.dims ..][0..ms.dims];
                }
            }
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

/// fn_moe_down_dpas_fast: MOE_DOWN (pairs x dims) f32.
fn runMoeDown(ms: ld.ModelShape, p: ?*const Packed, tg_total: usize, moe_act: []const u16, exp_grp: []const i32, n_act: usize, grid_y: usize, want: []const usize, down: *Out) !void {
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
                    for (0..e.m) |j| down.put((e.p0 + j) * ms.dims + nb_col * 16 + l, if (comp) acc[j][l] else null);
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

const shapes = [_]ld.ModelShape{ ld.ModelShape.qwen4_35b, ld.ModelShape.fn125b };
const row_counts = [_]usize{ 17, 32, 33, 64, 65, 128, 129 };

test "flashnext xpu prefill: work-group and SLM sizes match fn_prefill_fast.cl and its ocloc BMG build" {
    // reqd_work_group_size, and slm_size from `ocloc -device bmg` zeinfo of flashnext{,35}_prefillfast.bin
    const Want = struct { k: pf.Kernel, wg35: u32, wg125: u32, slm: usize };
    for ([_]Want{
        .{ .k = .qmm, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .hc_down, .wg35 = 96, .wg125 = 112, .slm = 17408 },
        .{ .k = .hc_upmix, .wg35 = 128, .wg125 = 128, .slm = 17408 },
        .{ .k = .moe_up, .wg35 = 128, .wg125 = 128, .slm = 9344 },
        .{ .k = .moe_down, .wg35 = 128, .wg125 = 128, .slm = 9216 },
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
    try t.expectEqual(@as(usize, 32), pf.tileRows(.moe_up));
    try t.expectEqual(@as(usize, 32), pf.tileRows(.moe_down));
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
        try t.expect(blocks(.qmm, nblk) * 8 >= vrows and blocks(.qmm, nblk) * 8 <= pf.tile_rows);
        if (vrows <= pf.moe_rows) try t.expectEqual(nblk, blocks(.moe_up, nblk));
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
                // routed experts: random top-k picks compacted like fn_moe_compact (32-pair groups per local expert)
                const pairs_max = rows * ms.topk;
                const grid_y = pf.moeGroups(rows, ms.topk, shp.local_e);
                const counts = try gpa.alloc(usize, shp.local_e);
                defer gpa.free(counts);
                @memset(counts, 0);
                const picks = try gpa.alloc(usize, pairs_max);
                defer gpa.free(picks);
                var n_pairs: usize = 0;
                for (0..rows) |_| {
                    var chosen: std.StaticBitSet(512) = .empty;
                    var got: usize = 0;
                    while (got < ms.topk) {
                        const ex = r.uintLessThan(usize, ms.experts_n);
                        if (chosen.isSet(ex)) continue;
                        chosen.set(ex);
                        got += 1;
                        if (ex / shp.local_e == 0) { // rank 0's experts
                            picks[n_pairs] = ex;
                            counts[ex] += 1;
                            n_pairs += 1;
                        }
                    }
                }
                const exp_grp = try gpa.alloc(i32, grid_y);
                defer gpa.free(exp_grp);
                var n_act: usize = 0;
                var p0: usize = 0;
                for (counts, 0..) |c, le| {
                    var left = c;
                    while (left > 0) {
                        const m: usize = @min(left, pf.moe_rows);
                        try t.expect(n_act < grid_y);
                        exp_grp[n_act] = @bitCast(@as(u32, @intCast((le << 22) | (m << 16) | p0)));
                        n_act += 1;
                        p0 += m;
                        left -= m;
                    }
                }
                try t.expectEqual(n_pairs, p0);
                const active = try gpa.alloc(i32, @max(n_pairs, 1));
                defer gpa.free(active);
                for (active, 0..) |*a, i| a.* = @intCast(((i % rows) << 14) | (if (i < n_pairs) picks[i] else 0));
                var gs = try Out.init(n_pairs * ms.moe_w);
                defer gs.deinit();
                var us = try Out.init(n_pairs * ms.moe_w);
                defer us.deinit();
                var moe_act = try Out.init(n_pairs * ms.moe_w);
                defer moe_act.deinit();
                try runMoeUp(ms, null, null, shp.local_e * (ms.moe_w / 16) * (ms.dims / 32), &.{}, active, exp_grp, n_act, grid_y, &.{}, &gs, &us, &moe_act);
                try gs.once();
                try us.once();
                try moe_act.once();
                var down = try Out.init(n_pairs * ms.dims);
                defer down.deinit();
                try runMoeDown(ms, null, shp.local_e * (ms.dims / 16) * (ms.moe_w / 32), &.{}, exp_grp, n_act, grid_y, &.{}, &down);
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

test "flashnext xpu prefill: routed and shared experts are one chain per pair for m = 1, 7, 8, 17, 32" {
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
        // EXP_GRP entries as fn_moe_compact writes them: expert le, m pairs from p0, rows from ACTIVE
        const ms_list = [_]usize{ 1, 7, 8, 17, 32 };
        var exp_grp: [ms_list.len + 2]i32 = @splat(0);
        var pair_le: [65]usize = undefined;
        var active: [65]i32 = undefined;
        var p0: usize = 0;
        for (ms_list, 0..) |m, gi| {
            const le = gi % local_e;
            exp_grp[gi] = @bitCast(@as(u32, @intCast((le << 22) | (m << 16) | p0)));
            for (0..m) |j| {
                pair_le[p0 + j] = le;
                active[p0 + j] = @intCast((r.uintLessThan(usize, rows) << 14) | le);
            }
            p0 += m;
        }
        const n_pairs = p0;
        const n_act = ms_list.len;
        const grid_y = n_act + 2; // work-groups past N_ACT return
        var gs = try Out.init(n_pairs * ms.moe_w);
        defer gs.deinit();
        var us = try Out.init(n_pairs * ms.moe_w);
        defer us.deinit();
        var moe_act = try Out.init(n_pairs * ms.moe_w);
        defer moe_act.deinit();
        const want_up = [_]usize{ 0, pf.moe_up_tiles - 1, moe_tiles - 1 };
        try runMoeUp(ms, &gate, &up, gate.count(), x, &active, &exp_grp, n_act, grid_y, &want_up, &gs, &us, &moe_act);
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
        try ref.done("moe_up D={d} m=1,7,8,17,32", .{ms.dims});

        const act_in = try randomRows(r, n_pairs * ms.moe_w);
        defer gpa.free(act_in);
        var down = try Out.init(n_pairs * ms.dims);
        defer down.deinit();
        const want_down = [_]usize{ 0, pf.moe_down_tiles - 1, d_tiles - 1 };
        try runMoeDown(ms, &dw, dw.count(), act_in, &exp_grp, n_act, grid_y, &want_down, &down);
        try down.once();
        var dref: Ref = .{};
        for (0..n_pairs) |pi| {
            for (want_down) |nb_col| {
                for (0..16) |l| {
                    const i = pi * ms.dims + nb_col * 16 + l;
                    try t.expect(down.done[i]);
                    _ = try dref.sum(down.val[i], &dw, (pair_le[pi] * d_tiles + nb_col) * mg, mg, q4f.moe_down_ks, act_in[pi * ms.moe_w ..][0..ms.moe_w], l);
                }
            }
        }
        try dref.done("moe_down D={d} m=1,7,8,17,32", .{ms.dims});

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
