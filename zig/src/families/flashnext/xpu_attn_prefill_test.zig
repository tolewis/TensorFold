//! Host checks of the XPU_ATTN_PREFILL=1 one-pass GQA-8 prefill attention (zig/kernels/xpu/flashnext/fn_attn_prefill.cl)
//! against fn_attn_sparse_gqa8_int8 + fn_attn_merge_gate (fn_mixers_fast.cl), on CPU mirrors of the three kernels:
//! - fn_attn_prefill_gqa8_int8 runs work-group by work-group: 16 sub-groups of 16 lanes, the kernel's row order, key
//!   index math, DPAS tile layouts and SLM layouts (partials [head][key][17], P^T columns of 9 dwords). Each phase
//!   between two barriers runs whole before the next one. SLM and AG start as NaN, so a read of a slot that no phase
//!   wrote, or an output that no lane wrote, shows up as a NaN. A dense launch gets no IDS, NKR or SPR at all.
//! - DPAS adds the bf16 x bf16 products (exact in f32) in K order to the f32 accumulator.
//! - The reference: fn_attn_sparse_gqa8_int8 slices of 32 keys in chunks of 8 (lane fma chains, sub-group sums), then
//!   fn_attn_merge_gate's ascending merge in log2 units and its bf16 gate. native_exp2 is exp2 in both mirrors.
//! Cases (Qwen4-35B-A3B shards: TP1 16 / 2, TP2 8 / 1 query / KV heads; TP4 4 / 1 for the masked heads):
//! dense causal chunks (pos0 = 0, R = 2048; pos0 = 1003, R = 1048, whose last row has 2051 keys), a sparse 64-row
//! tile at pos0 = 6000 (IDS from a top-512 block select, NKR = 2048 .. 2051) and the 64-row tile across the
//! dense / sparse boundary (pos0 = 2020). Data: L2-scale q and k with per-head norm weights and a retrieval needle,
//! v with outlier dims, bf16 gates.
//! Acceptance (WP-K9b): AG max_abs_err <= 2e-3 and cosine >= 0.99999, no NaN or Inf, and the f32 attention output
//! o / l before the bf16 rounding within 1e-5 of the largest reference value. The kernel's split pv (hi + lo bf16) is
//! also compared with a 1-pass bf16 pv, which the kernel does not use.
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");

const head_dim = ld.head_dim;
const idw = ld.index_idw;
const log2e: f32 = 1.4426950408889634;
const V16 = @Vector(16, f32);
const nan_f32 = std.math.nan(f32);
const nan_bf: u16 = 0x7FC0;
const ps: usize = 17; // PS: SLM stride of one (head, key) row of partials
const pvs: usize = 9; // PVS: SLM stride (dwords) of one P^T column

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s +%= 0x9E3779B97F4A7C15;
        var z = r.s;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
    /// Uniform in [lo, hi).
    fn uniform(r: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(r.next() >> 40)) / @as(f32, 1 << 24);
        return lo + (hi - lo) * u;
    }
    fn normal(r: *Rng) f32 {
        const a = @max(r.uniform(0, 1), 1e-7);
        const b = r.uniform(0, 1);
        return @sqrt(-2.0 * @log(a)) * @cos(2.0 * std.math.pi * b);
    }
    fn below(r: *Rng, n: usize) usize {
        return @intCast(r.next() % n);
    }
};

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// intel_convert_bfloat16_as_ushort: round to nearest even.
fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn rbf(f: f32) f32 {
    return bf(toBf(f));
}

/// tf_sigmoid of both kernels: 1 / (1 + exp(-x)) in f32.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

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

// ---- Inputs: the fn_attn_prep_int8 cache and the select outputs ----

const Data = struct {
    nq: usize,
    nkv: usize,
    pw: usize,
    rows: usize, // R of the launch
    pos0: usize,
    dense: bool, // a dense launch: no IDS, NKR or SPR
    q: []u16, // [R, nq, 256] bf16
    p: []u16, // [R, pw] bf16 (the gates)
    kc: []i8, // [cap, nkv, 256]
    ks: []f32, // [cap, nkv]
    vc: []i8,
    vs: []f32,
    ids: []i32, // [R, 2052] (empty when dense)
    nkr: []i32, // [R]
    spr: []i32, // [R]

    const Opts = struct {
        tp: usize,
        pos0: usize,
        rows: usize,
        dense: bool,
        v_sigma: f32 = 0.12,
        seed: u64,
    };

    fn init(gpa: std.mem.Allocator, o: Opts) !Data {
        const shp = try ld.TpShape.forTpShape(o.tp, .qwen4_35b);
        const nq = shp.nq;
        const nkv = shp.nkv;
        const gqa = nq / nkv;
        const cap = o.pos0 + o.rows;
        var rng: Rng = .{ .s = o.seed };
        var d: Data = .{
            .nq = nq,
            .nkv = nkv,
            .pw = shp.attn_pw,
            .rows = o.rows,
            .pos0 = o.pos0,
            .dense = o.dense,
            .q = try gpa.alloc(u16, o.rows * nq * head_dim),
            .p = try gpa.alloc(u16, o.rows * shp.attn_pw),
            .kc = try gpa.alloc(i8, cap * nkv * head_dim),
            .ks = try gpa.alloc(f32, cap * nkv),
            .vc = try gpa.alloc(i8, cap * nkv * head_dim),
            .vs = try gpa.alloc(f32, cap * nkv),
            .ids = if (o.dense) &.{} else try gpa.alloc(i32, o.rows * idw),
            .nkr = if (o.dense) &.{} else try gpa.alloc(i32, o.rows),
            .spr = if (o.dense) &.{} else try gpa.alloc(i32, o.rows),
        };
        // norm weights of the key heads and query heads, two outlier value dims a KV head
        var wk: [2][head_dim]f32 = undefined;
        var wq: [16][head_dim]f32 = undefined;
        var vout: [2][2]usize = undefined;
        for (0..nkv) |h| {
            for (&wk[h]) |*w| w.* = rng.uniform(0.6, 1.6);
            vout[h] = .{ rng.below(head_dim), rng.below(head_dim) };
        }
        for (0..nq) |h| for (&wq[h]) |*w| {
            w.* = rng.uniform(0.6, 1.6);
        };
        var row: [head_dim]f32 = undefined;
        for (0..cap) |pos| for (0..nkv) |h| {
            const at = pos * nkv + h;
            for (&row, 0..) |*x, i| x.* = wk[h][i] * rng.normal();
            d.ks[at] = quantRow(&row, d.kc[at * head_dim ..][0..head_dim]);
            for (&row, 0..) |*x, i| x.* = o.v_sigma * rng.normal() * (if (i == vout[h][0] or i == vout[h][1]) @as(f32, 4) else 1);
            d.vs[at] = quantRow(&row, d.vc[at * head_dim ..][0..head_dim]);
        };
        for (d.p) |*x| x.* = toBf(1.5 * rng.normal());
        // the select: complete blocks of 4 keys beyond 512 make a row sparse (fn_qsa_select)
        if (!o.dense) {
            @memset(d.ids, -1); // slots past NKR, and every slot of a dense row, are never read
            for (0..o.rows) |r| {
                const end = o.pos0 + r + 1;
                const complete = end / ld.index_ratio;
                if (complete <= ld.index_top) {
                    d.nkr[r] = @intCast(end);
                    d.spr[r] = 0;
                    continue;
                }
                const ids = d.ids[r * idw ..][0..idw];
                const pick = try gpa.alloc(u32, complete);
                defer gpa.free(pick);
                for (pick, 0..) |*b, i| b.* = @intCast(i);
                for (0..ld.index_top) |i| std.mem.swap(u32, &pick[i], &pick[i + rng.below(complete - i)]);
                // blocks above the cut in block order, then the ties at the cut (fn_qsa_select's order)
                const sel = pick[0..ld.index_top];
                const ties = 16;
                std.mem.sort(u32, sel[0 .. ld.index_top - ties], {}, std.sort.asc(u32));
                std.mem.sort(u32, sel[ld.index_top - ties ..], {}, std.sort.asc(u32));
                for (sel, 0..) |b, i| for (0..4) |j| {
                    ids[i * 4 + j] = @intCast(b * 4 + j);
                };
                const tail = end - 4 * complete;
                for (0..tail) |j| ids[ld.index_top * 4 + j] = @intCast(4 * complete + j);
                d.nkr[r] = @intCast(ld.index_top * 4 + tail);
                d.spr[r] = 1;
            }
        }
        // queries: per-head temperature; head 0 of each KV head carries a needle on one of the row's keys
        for (0..o.rows) |r| for (0..nq) |qh| {
            const hk = qh / gqa;
            const temp: f32 = switch (qh % gqa) {
                0 => 0.6,
                1 => 0.5,
                2 => 1.0,
                3 => 2.0,
                else => 1.4,
            };
            for (&row, 0..) |*x, i| x.* = temp * wq[qh][i] * rng.normal();
            if (qh % gqa == 0) {
                const nk = if (o.dense) o.pos0 + r + 1 else @as(usize, @intCast(d.nkr[r]));
                const slot = rng.below(nk);
                const pos = if (o.dense or d.spr[r] == 0) slot else @as(usize, @intCast(d.ids[r * idw + slot]));
                const kv = (pos * nkv + hk) * head_dim;
                const ksc = d.ks[pos * nkv + hk];
                for (&row, 0..) |*x, i| x.* += 0.35 * @as(f32, @floatFromInt(d.kc[kv + i])) * ksc;
            }
            for (row, 0..) |x, i| d.q[(r * nq + qh) * head_dim + i] = toBf(x);
        };
        return d;
    }

    fn deinit(d: Data, gpa: std.mem.Allocator) void {
        gpa.free(d.q);
        gpa.free(d.p);
        gpa.free(d.kc);
        gpa.free(d.ks);
        gpa.free(d.vc);
        gpa.free(d.vs);
        if (!d.dense) {
            gpa.free(d.ids);
            gpa.free(d.nkr);
            gpa.free(d.spr);
        }
    }

    fn keysOf(d: *const Data, r: usize) usize {
        return if (d.dense) d.pos0 + r + 1 else @intCast(d.nkr[r]);
    }

    /// The cache row (position * nkv + hk) of slot j of row r.
    fn keyAt(d: *const Data, r: usize, j: usize, hk: usize) usize {
        const sparse = !d.dense and d.spr[r] != 0;
        const pos: usize = if (sparse) @intCast(d.ids[r * idw + j]) else j;
        return pos * d.nkv + hk;
    }
};

// ---- The reference: fn_attn_sparse_gqa8_int8 + fn_attn_merge_gate ----

const split_keys = 32; // SPLIT
const chunk_keys = 8; // CHUNK

/// fn_attn_sparse_gqa8_int8 for every slice of row r and KV head hk, then fn_attn_merge_gate for its query heads.
/// Lane L of a query head holds dims 16 L .. 16 L + 15 (load_q16): vector element L.
fn refGroup(d: *const Data, r: usize, hk: usize, ag: []u16, raw: []f32) void {
    const gqa = d.nq / d.nkv;
    const nkeys = d.keysOf(r);
    const used = (nkeys + split_keys - 1) / split_keys;
    const k_mul: f32 = log2e / 16.0;
    var qv: [8][16]V16 = undefined; // [head][i][lane]
    for (0..gqa) |h| for (0..16) |i| {
        var x: [16]f32 = undefined;
        for (&x, 0..) |*v, lane| v.* = bf(d.q[(r * d.nq + hk * gqa + h) * head_dim + lane * 16 + i]);
        qv[h][i] = x;
    };
    // merged state of each query head over the slices in ascending order (fn_attn_merge_gate), slice partials first
    var pm: [8][65]f32 = undefined;
    var pl: [8][65]f32 = undefined;
    var po: [8][65][16]V16 = undefined; // [head][slice][i][lane]: dim 16 lane + i
    for (0..used) |sp| {
        const j0 = sp * split_keys;
        const j1 = @min(j0 + split_keys, nkeys);
        var m: [8]f32 = @splat(-std.math.inf(f32));
        var l: [8]f32 = @splat(0);
        var o: [8][16]V16 = @splat(@splat(@splat(0)));
        var jb = j0;
        while (jb < j1) : (jb += chunk_keys) {
            const bk = @min(chunk_keys, j1 - jb);
            var kv: [chunk_keys][16]V16 = undefined;
            var vv: [chunk_keys][16]V16 = undefined;
            var ksc: [chunk_keys]f32 = undefined;
            var vsc: [chunk_keys]f32 = undefined;
            for (0..bk) |tt| {
                const at = d.keyAt(r, jb + tt, hk);
                for (0..16) |i| {
                    var kx: [16]f32 = undefined;
                    var vx: [16]f32 = undefined;
                    for (0..16) |lane| {
                        kx[lane] = @floatFromInt(d.kc[at * head_dim + lane * 16 + i]);
                        vx[lane] = @floatFromInt(d.vc[at * head_dim + lane * 16 + i]);
                    }
                    kv[tt][i] = kx;
                    vv[tt][i] = vx;
                }
                ksc[tt] = d.ks[at] * k_mul;
                vsc[tt] = d.vs[at];
            }
            for (0..gqa) |h| {
                var s: [chunk_keys]f32 = undefined;
                var mn = m[h];
                for (0..bk) |tt| {
                    // dot16_i8: one fma chain a lane, then the sub-group sum
                    var dd: V16 = qv[h][0] * kv[tt][0];
                    for (1..16) |i| dd = @mulAdd(V16, qv[h][i], kv[tt][i], dd);
                    s[tt] = @reduce(.Add, dd) * ksc[tt];
                    mn = @max(mn, s[tt]);
                }
                const al: f32 = if (m[h] == -std.math.inf(f32)) 0 else std.math.exp2(m[h] - mn);
                l[h] *= al;
                for (&o[h]) |*x| x.* *= @as(V16, @splat(al));
                for (0..bk) |tt| {
                    const p = std.math.exp2(s[tt] - mn);
                    l[h] += p;
                    const pv: V16 = @splat(p * vsc[tt]);
                    for (0..16) |i| o[h][i] = @mulAdd(V16, pv, vv[tt][i], o[h][i]);
                }
                m[h] = mn;
            }
        }
        for (0..gqa) |h| {
            pm[h][sp] = m[h];
            pl[h][sp] = l[h];
            po[h][sp] = o[h];
        }
    }
    // fn_attn_merge_gate: lane L holds dims 16 i + L
    for (0..gqa) |h| {
        const qh = hk * gqa + h;
        var mm: f32 = -std.math.inf(f32);
        for (0..used) |sp| mm = @max(mm, pm[h][sp]);
        var l: f32 = 0;
        var o: [head_dim]f32 = @splat(0);
        for (0..used) |sp| {
            if (pm[h][sp] == -std.math.inf(f32)) continue;
            const w = std.math.exp2(pm[h][sp] - mm);
            l = @mulAdd(f32, pl[h][sp], w, l);
            for (0..16) |i| {
                const x: [16]f32 = po[h][sp][i];
                for (x, 0..) |v, lane| o[lane * 16 + i] = @mulAdd(f32, v, w, o[lane * 16 + i]);
            }
        }
        const inv: f32 = if (l > 0) 1.0 / l else 0;
        const at = (r * d.nq + qh) * head_dim;
        for (0..head_dim) |dim| {
            const g = d.p[r * d.pw + qh * 512 + 256 + dim];
            raw[at + dim] = o[dim] * inv;
            ag[at + dim] = toBf(rbf(o[dim] * inv) * sigmoid(bf(g)));
        }
    }
}

// ---- The new kernel: fn_attn_prefill_gqa8_int8 ----

const ATile = [8][16]u16; // [r][lane]: element r of the lane's short8 (row r, K index lane)
const Acc = [8][16]f32; // [r][lane]: element r of the lane's float8 (row r, column lane)
const BRows = [16]V16; // a B tile as 16 f32 K rows of 16 columns

/// intel_sub_group_bf16_bf16_matrix_mad_k16: acc[r][n] += sum_k A[r][k] B[k][n], in K order.
fn dpas(acc: *Acc, a: *const ATile, b: *const BRows) void {
    for (0..8) |r| {
        var x: V16 = acc[r];
        for (0..16) |k| x += @as(V16, @splat(bf(a[r][k]))) * b[k];
        acc[r] = x;
    }
}

/// A B tile from its 8 dwords a lane: dword p of lane n holds K rows 2p (low half) and 2p + 1 (high half).
fn expandB(b: *const [8][16]u32) BRows {
    var out: BRows = undefined;
    for (0..8) |p| {
        var even: [16]f32 = undefined;
        var odd: [16]f32 = undefined;
        for (0..16) |n| {
            even[n] = bf(@truncate(b[p][n]));
            odd[n] = bf(@truncate(b[p][n] >> 16));
        }
        out[2 * p] = even;
        out[2 * p + 1] = odd;
    }
    return out;
}

/// The bf16 of an int8 code (i8bf): exact.
fn codeBf(c: i8) u16 {
    const f: f32 = @floatFromInt(c);
    const bits = toBf(f);
    std.debug.assert(bf(bits) == f);
    return bits;
}

fn subGroupMax(x: [16]f32) f32 {
    var m = x[0];
    for (x[1..]) |v| m = @max(m, v);
    return m;
}

/// sub_group_reduce_add as a tree: lanes i and i + 8, then i + 4, i + 2, i + 1.
fn subGroupAdd(x: [16]f32) f32 {
    var a = x;
    var w: usize = 8;
    while (w > 0) : (w /= 2) for (0..w) |i| {
        a[i] = a[i] + a[i + w];
    };
    return a[0];
}

/// fn_attn_prefill_gqa8_int8 work-group (gx, hk) of the grid (R, NKV). `split`: the kernel's hi + lo bf16 pv; false
/// runs a 1-pass bf16 pv (lo = 0) for the comparison.
fn prefillGroup(d: *const Data, gx: usize, hk: usize, split: bool, ag: []u16, raw: []f32) void {
    const r = d.rows - 1 - gx;
    const gqa = d.nq / d.nkv;
    const nkr = d.keysOf(r);
    const nt = (nkr + 15) / 16;
    const k_mul: f32 = log2e / 16.0;

    var qa: [16]ATile = undefined; // [sg]
    for (0..16) |sg| for (0..8) |h| for (0..16) |lane| {
        qa[sg][h][lane] = if (h < gqa) d.q[(r * d.nq + hk * gqa + h) * head_dim + sg * 16 + lane] else 0;
    };
    var acc0: [16]Acc = @splat(@splat(@splat(0)));
    var acc1: [16]Acc = @splat(@splat(@splat(0)));
    var m: [8]f32 = @splat(-std.math.inf(f32)); // head owners
    var l: [8]f32 = @splat(0);
    var part: [8 * 16 * ps]f32 = @splat(nan_f32);
    var pvd: [16 * pvs]u32 = @splat(0x7FC07FC0);
    var alph: [8]f32 = @splat(nan_f32);
    var linv: [8]f32 = @splat(nan_f32);

    for (0..nt) |tile| {
        // load_key: lane n reads key tile * 16 + n (zeros past nkr); the K / V bytes of sub-group sg are dims 16 sg ..
        var kb: [16][16][16]i8 = @splat(@splat(@splat(0))); // [sg][lane][byte]
        var vb: [16][16][16]i8 = @splat(@splat(@splat(0)));
        var ksc: [16]f32 = @splat(0);
        var vsc: [16]f32 = @splat(0);
        var valid: [16]bool = undefined;
        for (0..16) |lane| {
            const j = tile * 16 + lane;
            valid[lane] = j < nkr;
            if (!valid[lane]) continue;
            const kv = d.keyAt(r, j, hk);
            for (0..16) |sg| {
                kb[sg][lane] = d.kc[kv * head_dim + sg * 16 ..][0..16].*;
                vb[sg][lane] = d.vc[kv * head_dim + sg * 16 ..][0..16].*;
            }
            ksc[lane] = d.ks[kv] * k_mul;
            vsc[lane] = d.vs[kv];
        }
        // 2. Q . K^T partials of every sub-group into SLM
        for (0..16) |sg| {
            var bt: [8][16]u32 = undefined;
            for (0..8) |p| for (0..16) |lane| {
                bt[p][lane] = @as(u32, codeBf(kb[sg][lane][2 * p])) | (@as(u32, codeBf(kb[sg][lane][2 * p + 1])) << 16);
            };
            var s: Acc = @splat(@splat(0));
            dpas(&s, &qa[sg], &expandB(&bt));
            for (0..8) |h| for (0..16) |lane| {
                part[(h * 16 + lane) * ps + sg] = s[h][lane];
            };
        }
        // barrier; the head owners (sub-groups 0..7)
        for (0..8) |sg| {
            var sc: [16]f32 = undefined;
            for (0..16) |lane| {
                const pr = part[(sg * 16 + lane) * ps ..][0..16];
                var dot = pr[0];
                for (1..16) |i| dot += pr[i];
                sc[lane] = if (valid[lane]) dot * ksc[lane] else -std.math.inf(f32);
            }
            const mn = @max(m[sg], subGroupMax(sc));
            const al: f32 = if (m[sg] == -std.math.inf(f32)) 0 else std.math.exp2(m[sg] - mn);
            var p: [16]f32 = undefined;
            for (0..16) |lane| p[lane] = if (valid[lane]) std.math.exp2(sc[lane] - mn) else 0;
            l[sg] = @mulAdd(f32, l[sg], al, subGroupAdd(p));
            m[sg] = mn;
            var mine: [16]u32 = undefined;
            for (0..16) |lane| {
                const pv = p[lane] * vsc[lane];
                const hi = toBf(pv);
                const lo: u16 = if (split) toBf(pv - bf(hi)) else 0;
                mine[lane] = @as(u32, hi) | (@as(u32, lo) << 16);
            }
            for (0..16) |lane| {
                const other = mine[lane ^ 1];
                if (lane & 1 != 0) {
                    pvd[(8 + sg) * pvs + lane / 2] = (other >> 16) | (mine[lane] & 0xffff0000);
                } else {
                    pvd[sg * pvs + lane / 2] = (mine[lane] & 0xffff) | (other << 16);
                }
            }
            alph[sg] = al;
        }
        // barrier; O^T += V^T . P^T in every sub-group
        for (0..16) |sg| {
            for (0..8) |i| for (0..16) |lane| {
                const a = alph[lane & 7];
                acc0[sg][i][lane] *= a;
                acc1[sg][i][lane] *= a;
            };
            var pb: [8][16]u32 = undefined;
            for (0..8) |pp| for (0..16) |lane| {
                pb[pp][lane] = pvd[lane * pvs + pp];
            };
            const pbr = expandB(&pb);
            var a0: ATile = undefined;
            var a1: ATile = undefined;
            for (0..8) |i| for (0..16) |lane| {
                a0[i][lane] = codeBf(vb[sg][lane][i]);
                a1[i][lane] = codeBf(vb[sg][lane][8 + i]);
            };
            dpas(&acc0[sg], &a0, &pbr);
            dpas(&acc1[sg], &a1, &pbr);
        }
    }
    for (0..8) |sg| linv[sg] = if (l[sg] > 0) 1.0 / l[sg] else 0;
    // barrier; lane h < GQA writes head h: hi column h + lo column h + 8
    for (0..16) |sg| for (0..@min(gqa, 16)) |h| {
        const qh = hk * gqa + h;
        const inv = linv[h];
        for (0..16) |i| {
            const o = if (i < 8) acc0[sg][i][h] + acc0[sg][i][h + 8] else acc1[sg][i - 8][h] + acc1[sg][i - 8][h + 8];
            const dim = sg * 16 + i;
            const g = d.p[r * d.pw + qh * 512 + 256 + dim];
            const at = (r * d.nq + qh) * head_dim + dim;
            raw[at] = o * inv;
            ag[at] = toBf(rbf(o * inv) * sigmoid(bf(g)));
        }
    };
}

// ---- The comparison ----

const Err = struct {
    ag_max: f64 = 0,
    ag_p99: f64 = 0,
    cos: f64 = 1,
    steps: u32 = 0, // the largest distance in bf16 steps (reported: near 0 a step is far below 2e-3)
    raw_max: f64 = 0, // f32 o / l before the bf16 rounding
    raw_rel: f64 = 0, // raw_max / the largest |o / l| of the reference
    nonfinite: usize = 0,
    n: usize = 0,

    fn within(e: Err) bool {
        return e.nonfinite == 0 and e.ag_max <= 2e-3 and e.cos >= 0.99999 and e.raw_rel <= 1e-5;
    }
};

/// The bf16 steps between a and b (sign-magnitude order).
fn steps(a: u16, b: u16) u32 {
    const ka: i32 = if (a & 0x8000 != 0) -@as(i32, a & 0x7fff) else @as(i32, a);
    const kb: i32 = if (b & 0x8000 != 0) -@as(i32, b & 0x7fff) else @as(i32, b);
    return @abs(ka - kb);
}

const Outs = struct {
    ag: []u16,
    raw: []f32,

    fn init(gpa: std.mem.Allocator, d: *const Data) !Outs {
        const ag = try gpa.alloc(u16, d.rows * d.nq * head_dim);
        errdefer gpa.free(ag);
        const raw = try gpa.alloc(f32, d.rows * d.nq * head_dim);
        @memset(ag, nan_bf);
        @memset(raw, nan_f32);
        return .{ .ag = ag, .raw = raw };
    }

    fn deinit(o: Outs, gpa: std.mem.Allocator) void {
        gpa.free(o.ag);
        gpa.free(o.raw);
    }
};

/// The reference and the kernel mirror on rows `rows_at` of `d` (every KV head); returns the error of the kernel.
fn runCase(gpa: std.mem.Allocator, d: *const Data, rows_at: []const usize, split: bool) !Err {
    const ref = try Outs.init(gpa, d);
    defer ref.deinit(gpa);
    const got = try Outs.init(gpa, d);
    defer got.deinit(gpa);
    for (rows_at) |r| for (0..d.nkv) |hk| {
        refGroup(d, r, hk, ref.ag, ref.raw);
        prefillGroup(d, d.rows - 1 - r, hk, split, got.ag, got.raw);
    };
    var e: Err = .{};
    const diffs = try gpa.alloc(f32, rows_at.len * d.nq * head_dim);
    defer gpa.free(diffs);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var mag: f64 = 0;
    for (rows_at) |r| for (0..d.nq * head_dim) |i| {
        const at = r * d.nq * head_dim + i;
        const a = bf(ref.ag[at]);
        const b = bf(got.ag[at]);
        if (!std.math.isFinite(b) or !std.math.isFinite(got.raw[at]) or !std.math.isFinite(a)) e.nonfinite += 1;
        const diff = @abs(a - b);
        diffs[e.n] = diff;
        e.n += 1;
        e.ag_max = @max(e.ag_max, diff);
        e.steps = @max(e.steps, steps(ref.ag[at], got.ag[at]));
        e.raw_max = @max(e.raw_max, @abs(ref.raw[at] - got.raw[at]));
        mag = @max(mag, @abs(ref.raw[at]));
        dot += @as(f64, a) * b;
        na += @as(f64, a) * a;
        nb += @as(f64, b) * b;
    };
    std.mem.sort(f32, diffs[0..e.n], {}, std.sort.asc(f32));
    e.ag_p99 = diffs[@min(e.n - 1, (e.n * 99) / 100)];
    e.cos = if (na > 0 and nb > 0) dot / @sqrt(na * nb) else 1;
    e.raw_rel = if (mag > 0) e.raw_max / mag else e.raw_max;
    return e;
}

fn report(tag: []const u8, d: *const Data, split: bool, e: Err) void {
    std.debug.print("xpu attn prefill {s} nq={d} nkv={d} pos0={d} R={d} pv={s}: AG max_abs_err={e:.3} p99={e:.3} cos={d:.9} steps={d}; o/l f32 max_abs_err={e:.3} rel={e:.3}; nonfinite={d} (n={d})\n", .{
        tag, d.nq, d.nkv, d.pos0, d.rows, if (split) "hi+lo" else "1-pass", e.ag_max, e.ag_p99, e.cos, e.steps, e.raw_max, e.raw_rel, e.nonfinite, e.n,
    });
}

/// The (row, query head, dim) outputs the full grid (R, NKV) x 16 sub-groups x lanes < GQA writes: each exactly once.
fn coverage(gpa: std.mem.Allocator, rows: usize, nq: usize, nkv: usize) !void {
    const gqa = nq / nkv;
    const hits = try gpa.alloc(u8, rows * nq * head_dim);
    defer gpa.free(hits);
    @memset(hits, 0);
    for (0..rows) |gx| for (0..nkv) |hk| for (0..16) |sg| for (0..@min(gqa, 16)) |lane| {
        const r = rows - 1 - gx;
        const qh = hk * gqa + lane;
        for (0..16) |i| hits[(r * nq + qh) * head_dim + sg * 16 + i] += 1;
    };
    for (hits) |h| try t.expectEqual(@as(u8, 1), h);
}

test "xpu attn prefill: dispatch rule, dense switch at 2051 keys, full-grid write-once coverage" {
    // GQA 8 only: Qwen4-35B-A3B at TP 1 and 2; the rest keeps the stock kernels
    const shapes = [_]struct { ms: ld.ModelShape, tp: usize, on: bool }{
        .{ .ms = .qwen4_35b, .tp = 1, .on = true }, // 16 / 2
        .{ .ms = .qwen4_35b, .tp = 2, .on = true }, // 8 / 1
        .{ .ms = .qwen4_35b, .tp = 4, .on = false }, // 4 / 1
        .{ .ms = .fn125b, .tp = 1, .on = false }, // 24 / 2
        .{ .ms = .fn125b, .tp = 2, .on = false }, // 12 / 1
        .{ .ms = .fn125b, .tp = 4, .on = false }, // 6 / 1
    };
    for (shapes) |c| {
        const shp = try ld.TpShape.forTpShape(c.tp, c.ms);
        try t.expectEqual(c.on, ops.attnPrefillShape(shp.nq, shp.nkv));
    }
    // more than 16 rows: the 1..16-row verify windows stay on the stock kernels
    try t.expect(!ops.attnPrefillRows(1));
    try t.expect(!ops.attnPrefillRows(16));
    try t.expect(ops.attnPrefillRows(17));
    try t.expect(ops.attnPrefillRows(2048));
    // one dense launch while the chunk's last row has at most 2051 keys (512 complete blocks of 4 and a 3-key tail)
    try t.expectEqual(@as(usize, 2051), ld.attn_dense_keys);
    try t.expect(ops.attnPrefillDense(0, 2048));
    try t.expect(ops.attnPrefillDense(3, 2048));
    try t.expect(!ops.attnPrefillDense(4, 2048));
    try t.expect(ops.attnPrefillDense(1003, 1048));
    try t.expect(!ops.attnPrefillDense(2020, 64));
    // the select agrees: the last row of a dense chunk has at most 512 complete blocks
    for ([_][2]usize{ .{ 0, 2048 }, .{ 3, 2048 }, .{ 1003, 1048 }, .{ 2000, 51 } }) |c| {
        try t.expect((c[0] + c[1]) / ld.index_ratio <= ld.index_top);
    }
    try t.expect((4 + 2048) / ld.index_ratio > ld.index_top);
    // WG = 256: 16 sub-groups of 16 head dims
    try t.expectEqual(@as(u32, 256), ld.attn_prefill_wg);
    for ([_][3]usize{ .{ 2048, 16, 2 }, .{ 64, 16, 2 }, .{ 1048, 8, 1 }, .{ 17, 4, 1 } }) |c| try coverage(t.allocator, c[0], c[1], c[2]);
}

test "xpu attn prefill: dense causal chunks (pos0 = 0, R = 2048; pos0 = 1003, R = 1048) match the sparse kernel + merge" {
    const gpa = t.allocator;
    {
        const d = try Data.init(gpa, .{ .tp = 1, .pos0 = 0, .rows = 2048, .dense = true, .seed = 0x9b_d0 });
        defer d.deinit(gpa);
        const e = try runCase(gpa, &d, &.{ 0, 1, 2, 14, 15, 16, 17, 31, 32, 33, 255, 777, 1024, 1500, 2046, 2047 }, true);
        report("dense", &d, true, e);
        try t.expect(e.within());
    }
    {
        const d = try Data.init(gpa, .{ .tp = 2, .pos0 = 1003, .rows = 1048, .dense = true, .seed = 0x9b_d1 });
        defer d.deinit(gpa);
        const e = try runCase(gpa, &d, &.{ 0, 1, 500, 1046, 1047 }, true);
        report("dense", &d, true, e);
        try t.expect(e.within());
    }
    {
        // TP4 (GQA 4, not dispatched): the masked heads 4..7 stay out of the result
        const d = try Data.init(gpa, .{ .tp = 4, .pos0 = 0, .rows = 300, .dense = true, .seed = 0x9b_d2 });
        defer d.deinit(gpa);
        const e = try runCase(gpa, &d, &.{ 0, 150, 299 }, true);
        report("dense", &d, true, e);
        try t.expect(e.within());
    }
}

test "xpu attn prefill: sparse 64-row tiles (NKR 2048 .. 2051 with IDS; the dense / sparse boundary) match the sparse kernel + merge" {
    const gpa = t.allocator;
    {
        const d = try Data.init(gpa, .{ .tp = 1, .pos0 = 6000, .rows = 64, .dense = false, .seed = 0x9b_5a });
        defer d.deinit(gpa);
        const rows_at = [_]usize{ 0, 1, 2, 3, 40, 63 };
        var nk_max: i32 = 0;
        for (rows_at) |r| nk_max = @max(nk_max, d.nkr[r]);
        try t.expectEqual(@as(i32, 2051), nk_max);
        const e = try runCase(gpa, &d, &rows_at, true);
        report("sparse", &d, true, e);
        try t.expect(e.within());
        const e1 = try runCase(gpa, &d, &rows_at, false);
        report("sparse", &d, false, e1);
        // the split pv keeps o / l at least 10x closer than a 1-pass bf16 pv
        try t.expect(e.raw_max * 10 <= e1.raw_max);
    }
    {
        const d = try Data.init(gpa, .{ .tp = 1, .pos0 = 2020, .rows = 64, .dense = false, .seed = 0x9b_5b });
        defer d.deinit(gpa);
        try t.expectEqual(@as(i32, 0), d.spr[30]); // 2051 keys: dense
        try t.expectEqual(@as(i32, 1), d.spr[31]); // 2052 keys: 513 complete blocks
        const e = try runCase(gpa, &d, &.{ 0, 30, 31, 32, 63 }, true);
        report("boundary", &d, true, e);
        try t.expect(e.within());
    }
    {
        // TP2 tile, value rows 8x larger: one bf16 step of AG can pass 2e-3, the f32 o / l and the cosine still hold
        const d = try Data.init(gpa, .{ .tp = 2, .pos0 = 9001, .rows = 64, .dense = false, .v_sigma = 1.0, .seed = 0x9b_5c });
        defer d.deinit(gpa);
        const e = try runCase(gpa, &d, &.{ 2, 33 }, true);
        report("sparse-v8x", &d, true, e);
        try t.expect(e.nonfinite == 0 and e.raw_rel <= 1e-5 and e.cos >= 0.99999);
    }
}
