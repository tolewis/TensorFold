//! Host checks of the XPU_FAST_PREFILL=1 kernels (zig/kernels/xpu/flashnext/fn_prefill_fast.cl) for rows > 16.
//! CPU mirrors of the seven kernels run their loops on packed Q4-G32 weights in the device layout: the launch grid,
//! 32-row tiles, 2-group SLM chunks, the partition counter and left fold, and the epilogues. Every output must be
//! written exactly once over the full grids of qwen4_35b and qwen4_125b at TP 1/2/4. Each computed sum must equal the
//! fn_q4_fast.cl 1..16-row mirror bit for bit (the same row in a verify window), stay within 1e-3 of the stock
//! arithmetic (BF16 q, a 4-way split) and within 1e-5 of the exact Q4 dot relative to its magnitude. BF16 results
//! stay within 1 ULP of the stock: plain stores directly, epilogues at their BF16 input.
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

/// One stream's up-mix term: rbf(bsig(rbf(acc)) * norm).
fn hcuTerm(acc: f32, norm: u16) f32 {
    return rbf(bsig(rbf(acc)) * fromBf16(norm));
}

fn ulps(a: f32, b: f32) u32 {
    const x: i32 = toBf16(a);
    const y: i32 = toBf16(b);
    return @abs(x - y);
}

fn q4Pair(w: u32, p: u5) u32 {
    const b = w >> (8 * p);
    return ((b & 0x0F) | ((b & 0xF0) << 12)) | 0x43004300;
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

/// The fast group update of fn_q4_fast.cl / fn_prefill_fast.cl: DPAS as exact BF16 products summed in f32 (K 0..31)
/// against the magic-bias pairs (128 + q) and ONES, then q = fma(xs, fma(-128, sc, bi), fma(d, sc, q)).
fn fastStep(q: f32, a: []const u16, wt: Wt) f32 {
    var xs: f32 = 0;
    var d: f32 = 0;
    for (0..32) |k| {
        const pair = q4Pair(wt.wv[k / 8], @intCast((k % 8) / 2));
        const half: u16 = @truncate(if (k % 2 == 0) pair else pair >> 16);
        const av = fromBf16(a[k]);
        xs += av;
        d += av * fromBf16(half);
    }
    const sc = fromBf16(wt.sc);
    return @mulAdd(f32, xs, @mulAdd(f32, -128.0, sc, fromBf16(wt.bi)), @mulAdd(f32, d, sc, q));
}

fn nibble(wt: Wt, k: usize) f32 {
    return @floatFromInt((wt.wv[k / 8] >> @intCast(4 * (k % 8))) & 15);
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

/// fn_q4_fast.cl 1..16-row sum of one output: `parts` K partitions, each from q = 0 in ascending groups, left fold.
fn k2Sum(p: *const Packed, tgb: usize, ng: usize, parts: usize, x: []const u16, l: usize) f32 {
    const gps = ng / parts;
    var acc: f32 = 0;
    for (0..parts) |pi| {
        var q: f32 = 0;
        for (pi * gps..(pi + 1) * gps) |g| q = fastStep(q, x[g * 32 ..][0..32], p.at(tgb + g, l));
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

/// A sum against its references: fn_q4_fast.cl bits, stock within 1e-3 (and within 1 BF16 ULP once |stock| >= 1/4,
/// where a BF16 ULP is above the f32 rounding of these sums), exact within 1e-5 of its magnitude.
const Ref = struct {
    n: usize = 0,
    max_stock: f32 = 0,
    max_rel: f64 = 0,
    max_ulp: u32 = 0,

    /// Checks `got` and returns the fn_q4_fast.cl sum (equal to it).
    fn sum(c: *Ref, got: f32, p: *const Packed, tgb: usize, ng: usize, parts: usize, x: []const u16, l: usize) !f32 {
        const k2 = k2Sum(p, tgb, ng, parts, x, l);
        try t.expectEqual(@as(u32, @bitCast(k2)), @as(u32, @bitCast(got)));
        const st = stockSum(p, tgb, ng, x, l);
        c.max_stock = @max(c.max_stock, @abs(got - st));
        if (@abs(st) >= 0.25) c.max_ulp = @max(c.max_ulp, ulps(got, st));
        const ex = exactSum(p, tgb, ng, x, l);
        c.max_rel = @max(c.max_rel, @abs(@as(f64, got) - ex.dot) / @max(ex.norm, 1e-30));
        c.n += 1;
        return k2;
    }

    fn done(c: Ref, comptime what: []const u8, args: anytype) !void {
        std.debug.print("xpu prefill " ++ what ++ ": {d} sums equal fn_q4_fast.cl bits; vs stock max_abs_err {e:.2}, max {d} bf16 steps; vs exact max rel {e:.2}\n", args ++ .{ c.n, c.max_stock, c.max_ulp, c.max_rel });
        try t.expect(c.n > 0);
        try t.expect(c.max_stock <= 1e-3);
        try t.expect(c.max_ulp <= 1);
        try t.expect(c.max_rel < 1e-5);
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

fn tileRows(x: []const u16, stride: usize, m0: usize, vrows: usize) Rows {
    var rows: Rows = @splat(null);
    for (0..vrows) |j| rows[j] = x[(m0 + j) * stride ..][0..stride];
    return rows;
}

fn has(list: []const usize, v: usize) bool {
    return std.mem.indexOfScalar(usize, list, v) != null;
}

/// fn_prefill_fast.cl PF_KLOOP of one active sub-group: chunks of PF_KC groups, the 4 row blocks below nblk, the
/// partial restarting every gps groups and folding left into acc. Rows past the valid ones are zero in the kernel
/// (their sums stay 0 and are never stored), so the mirror skips them.
fn kloop(p: *const Packed, tgb: usize, ng: usize, gps: usize, nblk: usize, rows: *const Rows, acc: *[pf.tile_rows][16]f32) void {
    var q: [pf.tile_rows][16]f32 = @splat(@splat(0));
    var pg: usize = 0;
    var first = true;
    const nch = (ng + pf.chunk_groups - 1) / pf.chunk_groups;
    for (0..nch) |c| {
        const gb = c * pf.chunk_groups;
        const kc = @min(pf.chunk_groups, ng - gb);
        for (0..kc) |gl| {
            const g = gb + gl;
            for (0..16) |l| {
                const wt = p.at(tgb + g, l);
                for (0..4) |blk| {
                    if (blk >= nblk) continue;
                    for (0..8) |r| {
                        const j = blk * 8 + r;
                        if (rows[j]) |x| q[j][l] = fastStep(q[j][l], x[g * 32 ..][0..32], wt);
                    }
                }
            }
            pg += 1;
            if (pg == gps) {
                for (0..pf.tile_rows) |j| {
                    for (0..16) |l| {
                        acc[j][l] = if (first) q[j][l] else acc[j][l] + q[j][l];
                        q[j][l] = 0;
                    }
                }
                pg = 0;
                first = false;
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

/// fn_qmm_bf16_fast / fn_qmm_f32_fast: Y (rows x n) sums.
fn runQmm(p: ?*const Packed, tg_total: usize, x: []const u16, k: usize, n: usize, rows: usize, want: []const usize, y: *Out) !void {
    const groups = k / 32;
    const nbt = (n + 15) / 16;
    const gps = groups / q4f.qmvPlan(k, n).ks;
    for (0..pf.qmmX(n)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            for (0..pf.qmm_tiles) |sg| {
                const nb = gx * pf.qmm_tiles + sg;
                if (nb >= nbt) continue;
                try t.expect((nb + 1) * groups <= tg_total);
                const comp = p != null and has(want, nb);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) kloop(p.?, nb * groups, groups, gps, rt.nblk, &tileRows(x, k, rt.m0, rt.vrows), &acc);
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
    const gps = ng / q4f.hc_down_ks;
    for (0..pf.hcDownX(ndn, per_wg)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            for (0..per_wg) |sg| {
                const nb = gx * per_wg + sg;
                if (nb >= (ndn + 15) / 16) continue;
                try t.expect((nb + 1) * ng <= tg_total);
                const comp = p != null and has(want, nb);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) kloop(p.?, nb * ng, ng, gps, rt.nblk, &tileRows(x, ms.wide, rt.m0, rt.vrows), &acc);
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

/// fn_hc_upmix_dpas_fast: sums (rows x 4 * dims, stream-major) and MIXED (rows x dims).
fn runHcUpmix(ms: ld.ModelShape, p: ?*const Packed, tg_total: usize, x: []const u16, norm: []const u16, rows: usize, want: []const usize, sums: *Out, mixed: *Out) !void {
    const d_tiles = ms.dims / 16;
    const ng = ms.low / 32;
    const gps = ng / q4f.hc_upmix_ks;
    for (0..pf.hcUpmixX(ld.streams * ms.dims)) |gx| {
        for (0..pf.rowTiles(rows)) |gy| {
            const rt = rowTile(gy, rows);
            const comp = p != null and has(want, gx);
            var terms: [4 * pf.hc_upmix_tiles][pf.tile_rows][16]f32 = undefined;
            for (0..4 * pf.hc_upmix_tiles) |sg| {
                const s = sg & 3;
                const nb0 = gx * pf.hc_upmix_tiles + (sg >> 2);
                const tgb = (s * d_tiles + nb0) * ng;
                try t.expect(tgb + ng <= tg_total);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) kloop(p.?, tgb, ng, gps, rt.nblk, &tileRows(x, ms.low, rt.m0, rt.vrows), &acc);
                for (0..16) |l| {
                    const col = nb0 * 16 + l;
                    for (0..rt.vrows) |j| {
                        const r = rt.m0 + j;
                        sums.put(r * ld.streams * ms.dims + s * ms.dims + col, if (comp) acc[j][l] else null);
                        if (comp) terms[sg][j][l] = hcuTerm(acc[j][l], norm[r * ms.wide + s * ms.dims + col]);
                    }
                }
            }
            for (0..pf.hc_upmix_tiles * pf.tile_rows * 16) |it| {
                const c = it / (pf.tile_rows * 16);
                const j = (it >> 4) & (pf.tile_rows - 1);
                const l = it & 15;
                if (j >= rt.vrows) continue;
                var total: f32 = 0;
                if (comp) {
                    for (0..4) |s| total += terms[c * 4 + s][j][l];
                }
                mixed.put((rt.m0 + j) * ms.dims + (gx * pf.hc_upmix_tiles + c) * 16 + l, if (comp) rbf(total * 0.25) else null);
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
    const gps = ng / q4f.moe_up_ks;
    for (0..pf.moeUpX(ms.moe_w)) |gx| {
        for (0..grid_y) |gy| {
            if (gy >= n_act) continue;
            const e = grpDecode(exp_grp[gy]);
            try t.expect(e.m >= 1 and e.m <= pf.tile_rows);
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
                    kloop(gate.?, tgb, ng, gps, nblk, &rows, &ga);
                    kloop(up.?, tgb, ng, gps, nblk, &rows, &ua);
                }
                for (0..16) |l| {
                    for (0..e.m) |j| {
                        const i = (e.p0 + j) * ms.moe_w + nb_col * 16 + l;
                        gs.put(i, if (comp) ga[j][l] else null);
                        us.put(i, if (comp) ua[j][l] else null);
                        moe_act.put(i, if (comp) swiglu(ga[j][l], ua[j][l]) else null);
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
    const gps = ng / q4f.moe_down_ks;
    for (0..pf.moeDownX(ms.dims)) |gx| {
        for (0..grid_y) |gy| {
            if (gy >= n_act) continue;
            const e = grpDecode(exp_grp[gy]);
            const nblk = (e.m + 7) / 8;
            for (0..pf.moe_down_tiles) |sg| {
                const nb_col = gx * pf.moe_down_tiles + sg;
                const tgb = (e.le * d_tiles + nb_col) * ng;
                try t.expect(tgb + ng <= tg_total);
                const comp = p != null and has(want, nb_col);
                var acc: [pf.tile_rows][16]f32 = undefined;
                if (comp) kloop(p.?, tgb, ng, gps, nblk, &tileRows(moe_act, ms.moe_w, e.p0, e.m), &acc);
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
    const gps = ng / q4f.sh_up_ks;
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
                    const tr = tileRows(x, ms.dims, rt.m0, rt.vrows);
                    kloop(gate.?, nb * ng, ng, gps, rt.nblk, &tr, &ga);
                    kloop(up.?, nb * ng, ng, gps, rt.nblk, &tr, &ua);
                }
                for (0..16) |l| {
                    for (0..rt.vrows) |j| {
                        const i = (rt.m0 + j) * sh_w + nb * 16 + l;
                        gs.put(i, if (comp) ga[j][l] else null);
                        us.put(i, if (comp) ua[j][l] else null);
                        sh_act.put(i, if (comp) swiglu(ga[j][l], ua[j][l]) else null);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------

const shapes = [_]ld.ModelShape{ ld.ModelShape.qwen4_35b, ld.ModelShape.fn125b };
const row_counts = [_]usize{ 17, 32, 33, 64, 65, 128 };

test "flashnext xpu prefill: work-group and SLM sizes match fn_prefill_fast.cl and its ocloc BMG build" {
    // reqd_work_group_size, and slm_size from `ocloc -device bmg` zeinfo of flashnext{,35}_prefillfast.bin
    const Want = struct { k: pf.Kernel, wg35: u32, wg125: u32, slm35: usize, slm125: usize };
    for ([_]Want{
        .{ .k = .qmm, .wg35 = 128, .wg125 = 128, .slm35 = 25088, .slm125 = 25088 },
        .{ .k = .hc_down, .wg35 = 96, .wg125 = 112, .slm35 = 20992, .slm125 = 23040 },
        .{ .k = .hc_upmix, .wg35 = 128, .wg125 = 128, .slm35 = 25088, .slm125 = 25088 },
        .{ .k = .moe_up, .wg35 = 128, .wg125 = 128, .slm35 = 25216, .slm125 = 25216 },
        .{ .k = .moe_down, .wg35 = 128, .wg125 = 128, .slm35 = 25088, .slm125 = 25088 },
        .{ .k = .sh_up, .wg35 = 128, .wg125 = 128, .slm35 = 25088, .slm125 = 25088 },
    }) |w| {
        for (shapes, [_]u32{ w.wg35, w.wg125 }, [_]usize{ w.slm35, w.slm125 }) |ms, wg, slm| {
            try t.expectEqual(@as(usize, wg), 16 * pf.subGroups(w.k, ms.low));
            try t.expectEqual(slm, pf.slmBytes(w.k, ms.low));
            try t.expect(slm <= 64 << 10);
        }
    }
    try t.expectEqual(@as(u32, 128), pf.wg_qmm);
    try t.expectEqual(@as(u32, 128), pf.wg_hc_upmix);
    try t.expectEqual(@as(u32, 128), pf.wg_moe_up);
    try t.expectEqual(@as(u32, 128), pf.wg_moe_down);
    try t.expectEqual(@as(u32, 128), pf.wg_sh_up);
    try t.expectEqual(@as(u32, 96), pf.wgHcDown(ld.ModelShape.qwen4_35b.low));
    try t.expectEqual(@as(u32, 112), pf.wgHcDown(ld.ModelShape.fn125b.low));
}

test "flashnext xpu prefill: K partitions equal fn_q4_fast.cl's and every chunk slot is staged once" {
    for (shapes) |ms| {
        const qb = q4f.batch(ms.dims);
        try t.expectEqual(2 * qb, pf.partition(.hc_down, ms.wide, ms.low));
        try t.expectEqual(qb, pf.partition(.hc_upmix, ms.low, ms.dims));
        try t.expectEqual(qb, pf.partition(.sh_up, ms.dims, ms.moe_w));
        try t.expectEqual(2 * qb, pf.partition(.moe_up, ms.dims, ms.moe_w));
        try t.expectEqual(qb, pf.partition(.moe_down, ms.moe_w, ms.dims));
        // 3 hc_down work-groups cover low + 4 columns; the up-mix, routed and shared grids divide their widths
        const per_wg = pf.hcDownTilesPerWg(ms.low);
        try t.expectEqual(@as(u32, 3), pf.hcDownX(ms.low + ld.streams, per_wg));
        try t.expect(3 * per_wg >= ms.low / 16 + 1);
        try t.expectEqual(ms.dims / 16, @as(usize, pf.hcUpmixX(ld.streams * ms.dims)) * pf.hc_upmix_tiles);
        try t.expectEqual(ms.moe_w / 16, @as(usize, pf.moeUpX(ms.moe_w)) * pf.moe_up_tiles);
        try t.expectEqual(ms.dims / 16, @as(usize, pf.moeDownX(ms.dims)) * pf.moe_down_tiles);
    }
    // PF_KLOOP staging: sub-group sg stages slots sg, sg + NSG, ... of the chunk's (group, block) slots
    for ([_]usize{ 6, 7, 8 }) |nsg| {
        for (1..pf.chunk_groups + 1) |kc| {
            var seen: [pf.chunk_groups * 4]u8 = @splat(0);
            for (0..nsg) |sg| {
                var s = sg;
                while (s < kc * 4) : (s += nsg) seen[s] += 1;
            }
            for (seen[0 .. kc * 4]) |n| try t.expectEqual(@as(u8, 1), n);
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
                        const m: usize = @min(left, pf.tile_rows);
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

test "flashnext xpu prefill: generic linear matches fn_q4_fast.cl bits and the stock within tolerance" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0002);
    const r = prng.random();
    const Case = struct { k: usize, n: usize, rows: []const usize };
    for ([_]Case{
        .{ .k = 2048, .n = 260, .rows = &.{ 17, 33, 65 } },
        .{ .k = 2560, .n = 260, .rows = &.{ 17, 32, 64 } },
        .{ .k = 160, .n = 260, .rows = &.{ 17, 33, 128 } }, // 5 groups: ks 1, a partition across the chunk tail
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

test "flashnext xpu prefill: hyper-connection down and up-mix match fn_q4_fast.cl bits" {
    var prng = std.Random.DefaultPrng.init(0x9f8a_0003);
    const r = prng.random();
    for (shapes) |ms| {
        const low_t = ms.low / 16;
        const ng = ms.wide / 32;
        const Case = struct { rows: usize, ndn: usize, inj: bool };
        for ([_]Case{
            .{ .rows = 33, .ndn = ms.low + ld.streams, .inj = true },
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
                        const k2 = try ref.sum(sums.val[row * cs.ndn + col], &p, nb * ng, ng, q4f.hc_down_ks, xr, l);
                        if (col < ms.low) {
                            try t.expectEqual(hcdValue(k2, true), act.val[row * ms.low + col]);
                        } else {
                            try t.expectEqual(hcdValue(k2, false), inj.val[row * ld.streams + col - ms.low]);
                        }
                    }
                }
            }
            try ref.done("hc_down D={d} R={d} N={d} has_inj={}", .{ ms.dims, cs.rows, cs.ndn, cs.inj });
        }

        // up-mix: 4 streams x D from K = low, two 32-row tiles
        const rows: usize = 33;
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
                            const k2 = try ref.sum(sums.val[row * ld.streams * ms.dims + s * ms.dims + col], &p, tgb, lg, q4f.hc_upmix_ks, xr, l);
                            total += hcuTerm(k2, norm[row * ms.wide + s * ms.dims + col]);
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

test "flashnext xpu prefill: routed and shared experts match fn_q4_fast.cl bits for m = 1, 7, 8, 17, 32" {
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
        const rows: usize = 40;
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
            const sh_rows: usize = if (tp == 4) 33 else 17;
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
