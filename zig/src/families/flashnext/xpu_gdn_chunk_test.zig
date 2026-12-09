//! Host checks of the XPU_GDN_CHUNK=1 chunked-WY Gated DeltaNet prefill (zig/kernels/xpu/flashnext/fn_gdn_chunk.cl)
//! against fn_gdn_rows (fn_mixers.cl), on CPU mirrors of the kernels:
//! - fn_gdn_chunk_prep and fn_gdn_chunk_scan run work-group by work-group, sub-group by sub-group and lane by lane,
//!   with the kernels' index math, DPAS tile layouts, SLM layouts (the skewed AT(i, j) matrix of prep) and scratch
//!   layouts (GdnChunkScratch.bytesFor sizes the scratch). Each phase between two barriers runs whole before the next
//!   one. SLM and the scratch start as NaN, so a read of a slot that no earlier phase wrote shows up as a NaN in the
//!   result. Rows past m load row m - 1, as in the kernels.
//! - DPAS adds the bf16 x bf16 products (exact in f32) in K order to the f32 accumulator; fma is @mulAdd.
//! - H enters W H and (gamma . Q) H as the 2-pass split H (hi = bf16(H), lo = bf16(H - hi), DPAS3), as in the kernel.
//! - fn_gdn_rows: one sub-group per 8 V-rows, lane-order sub-group sums, FP_CONTRACT OFF (as xpu_fuse_test.zig).
//! Cases: R = 32, 64, 65, 127, 128, 193, 512, 2048, 8192; nk 16 / nv 32 (35B), nk 16 / nv 48 (125B) and the TP2 and
//! TP4 shards of both; realistic rows (L2-normalized q and k with a shared key direction, bf16 v and beta, decays in
//! (0.67, 1), a non-zero state) and edge rows (g = 0 mid-chunk, g = 1e-35, whole chunks of g = 1, beta = 0, beta = 1).
//! Acceptance: R = 32 .. 512 within WP-K8b (ys max_abs_err <= 2e-3, median and p99 <= 5e-4, cosine >= 0.99999; state
//! max_abs_err <= 2e-3, rel_l2_err <= 1e-3; no NaN or Inf). R = 2048 and R = 8192 (128 chunks) also meet WP-K9c: ys
//! p99 = 0, f32 before rbf <= 5e-6, cosine >= 0.9999999, state rel_l2_err <= 1e-5. The scan mirror runs the 32-column
//! work-groups of WP-K10d as two 16-column halves (the halves share the A operands only). DPAS2 on the products
//! without H misses these bounds (the last test), so every product keeps DPAS3.
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const ops = @import("xpu_ops.zig");

const ck = ld.gdn_chunk_rows;
const dk: usize = 128;
const wt_ch = st.GdnChunkScratch.wt_slot;
const ut_ch = st.GdnChunkScratch.ut_slot;
const qkt_ch = st.GdnChunkScratch.qkt_slot;
const dv_ch = st.GdnChunkScratch.dv_slot;
const V16 = @Vector(16, f32);
const nan_f32 = std.math.nan(f32);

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

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn rsqrt(x: f32) f32 {
    return 1.0 / @sqrt(x);
}

// ---- Inputs (the fn_gdn_front outputs) ----

const Kind = enum { realistic, edge };

const Data = struct {
    nk: usize,
    nv: usize,
    rows: usize,
    qn: []f32, // [rows, nk, 128], norm 1 / sqrt(128)
    kn: []f32, // [rows, nk, 128], norm 1
    v: []f32, // [rows, nv, 128], bf16 values
    gb: []f32, // [rows, nv, 2]: decay g, beta (a bf16 value)
    s0: []f32, // [nv, 128 V, 128 K]

    fn init(gpa: std.mem.Allocator, nk: usize, nv: usize, rows: usize, kind: Kind, seed: u64) !Data {
        var rng = Rng{ .s = seed };
        const qn = try gpa.alloc(f32, rows * nk * dk);
        errdefer gpa.free(qn);
        const kn = try gpa.alloc(f32, rows * nk * dk);
        errdefer gpa.free(kn);
        const v = try gpa.alloc(f32, rows * nv * dk);
        errdefer gpa.free(v);
        const gb = try gpa.alloc(f32, rows * nv * 2);
        errdefer gpa.free(gb);
        const s0 = try gpa.alloc(f32, nv * dk * dk);
        errdefer gpa.free(s0);
        // one shared direction per key head: the keys of a head correlate (cosine about 0.4)
        var dir: [16][dk]f32 = undefined;
        for (0..nk) |hk| for (0..dk) |i| {
            dir[hk][i] = rng.uniform(-1.0, 1.0);
        };
        for (0..rows) |r| for (0..nk) |hk| {
            var xq: [dk]f32 = undefined;
            var xk: [dk]f32 = undefined;
            var sq: f32 = 0.0;
            var sk: f32 = 0.0;
            for (0..dk) |i| {
                xq[i] = rng.uniform(-1.0, 1.0);
                xk[i] = 0.8 * dir[hk][i] + rng.uniform(-1.0, 1.0);
                sq += xq[i] * xq[i];
                sk += xk[i] * xk[i];
            }
            // fn_gdn_front: q * rsqrt(ss + 1e-6) * rsqrt(128), k * rsqrt(ss + 1e-6)
            const iq = rsqrt(sq + 1e-6) * rsqrt(128.0);
            const ik = rsqrt(sk + 1e-6);
            for (0..dk) |i| {
                qn[(r * nk + hk) * dk + i] = xq[i] * iq;
                kn[(r * nk + hk) * dk + i] = xk[i] * ik;
            }
        };
        for (0..rows) |r| for (0..nv) |hv| {
            for (0..dk) |i| {
                const x = rng.uniform(-3.0, 3.0);
                v[(r * nv + hv) * dk + i] = rbf(x * sigmoid(x)); // gdn_conv_act: rbf(SiLU)
            }
            var g = @exp(-rng.uniform(0.0005, 0.4));
            var beta = rbf(sigmoid(rng.uniform(-3.0, 3.0)));
            if (kind == .edge) {
                if ((r / ck) % 5 == 2) g = 1.0; // a whole chunk without decay
                if (r % 97 == 37) g = 0.0; // a full reset in the middle of a chunk
                if (r % 89 == 11) g = 1e-35; // a decay at the f32 underflow edge
                if (r % 13 == 5) beta = 0.0;
                if (r % 7 == 3) beta = 1.0;
            }
            gb[(r * nv + hv) * 2 + 0] = g;
            gb[(r * nv + hv) * 2 + 1] = beta;
        };
        for (s0) |*x| x.* = rng.uniform(-0.25, 0.25);
        return .{ .nk = nk, .nv = nv, .rows = rows, .qn = qn, .kn = kn, .v = v, .gb = gb, .s0 = s0 };
    }

    fn deinit(d: Data, gpa: std.mem.Allocator) void {
        gpa.free(d.qn);
        gpa.free(d.kn);
        gpa.free(d.v);
        gpa.free(d.gb);
        gpa.free(d.s0);
    }
};

// ---- fn_gdn_rows (the reference) ----

fn laneSum(x: V16) f32 {
    const a: [16]f32 = x;
    var s: f32 = 0.0;
    for (a) |p| s += p;
    return s;
}

/// Mirror of fn_gdn_rows for value head hv: work-group (vb, hv) owns V-rows 8 vb .. 8 vb + 7, lane `lane` K-cols
/// i * 16 + lane (one V16 holds the 16 lanes). `raw` gets the f32 readout before its bf16 rounding.
fn gdnRowsRef(d: *const Data, hv: usize, s_out: []f32, ys: []f32, raw: []f32) void {
    const nk = d.nk;
    const nv = d.nv;
    const hk = hv / (nv / nk);
    for (0..16) |vb| {
        const v0 = vb * 8;
        var s: [8][8]V16 = undefined;
        for (0..8) |j| for (0..8) |i| {
            s[j][i] = d.s0[hv * dk * dk + (v0 + j) * dk + i * 16 ..][0..16].*;
        };
        for (0..d.rows) |r| {
            var q8: [8]V16 = undefined;
            var k8: [8]V16 = undefined;
            for (0..8) |i| {
                q8[i] = d.qn[(r * nk + hk) * dk + i * 16 ..][0..16].*;
                k8[i] = d.kn[(r * nk + hk) * dk + i * 16 ..][0..16].*;
            }
            const g: V16 = @splat(d.gb[(r * nv + hv) * 2 + 0]);
            const beta = d.gb[(r * nv + hv) * 2 + 1];
            for (0..8) |j| {
                var kv: V16 = @splat(0.0);
                for (0..8) |i| {
                    s[j][i] *= g;
                    kv += s[j][i] * k8[i];
                }
                const delta: V16 = @splat((d.v[(r * nv + hv) * dk + v0 + j] - laneSum(kv)) * beta);
                var o: V16 = @splat(0.0);
                for (0..8) |i| {
                    s[j][i] += k8[i] * delta;
                    o += s[j][i] * q8[i];
                }
                const y = laneSum(o);
                raw[(r * nv + hv) * dk + v0 + j] = y;
                ys[(r * nv + hv) * dk + v0 + j] = rbf(y);
            }
        }
        for (0..8) |j| for (0..8) |i| {
            s_out[hv * dk * dk + (v0 + j) * dk + i * 16 ..][0..16].* = s[j][i];
        };
    }
}

// ---- DPAS and the split operands ----

const ATile = [8][16]u16; // [r][lane]: element r of the lane's short8 (row r, K index lane)
const BTile = [8][16]u32; // [p][lane]: dword p of the lane's int8 (K rows 2p, 2p + 1 of column lane)
const Acc = [8][16]f32; // [r][lane]: element r of the lane's float8 (row r, column lane)
const BRows = [16]V16; // a B tile as 16 f32 K rows

const acc_zero: Acc = @splat(@splat(0.0));

fn expandB(b: *const BTile) BRows {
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

/// intel_sub_group_bf16_bf16_matrix_mad_k16: acc[r][n] += sum_k A[r][k] B[k][n].
fn dpas(acc: *Acc, a: *const ATile, b: *const BRows) void {
    for (0..8) |r| {
        var x: V16 = acc[r];
        for (0..16) |k| x += @as(V16, @splat(bf(a[r][k]))) * b[k];
        acc[r] = x;
    }
}

/// DPAS3: ah * bl, al * bh, then ah * bh.
fn dpas3(acc: *Acc, ah: *const ATile, al: *const ATile, bh: *const BRows, bl: *const BRows) void {
    dpas(acc, ah, bl);
    dpas(acc, al, bh);
    dpas(acc, ah, bh);
}

/// The products without H (prep K K^T, Q K^T, W and U; scan QKc Delta and (D . K)^T Delta): DPAS3 as in the kernels,
/// or, for the DPAS2 check, without one cross term.
const NonH = enum { dpas3, no_a_lo, no_b_lo };
var non_h: NonH = .dpas3;

fn dpasNonH(acc: *Acc, ah: *const ATile, al: *const ATile, bh: *const BRows, bl: *const BRows) void {
    if (non_h != .no_b_lo) dpas(acc, ah, bl);
    if (non_h != .no_a_lo) dpas(acc, al, bh);
    dpas(acc, ah, bh);
}

fn loBf(x: f32, hi: u16) u16 {
    return toBf(x - bf(hi));
}

fn hi2(x0: f32, x1: f32) u32 {
    return @as(u32, toBf(x0)) | (@as(u32, toBf(x1)) << 16);
}

fn lo2(x0: f32, x1: f32) u32 {
    return @as(u32, loBf(x0, toBf(x0))) | (@as(u32, loBf(x1, toBf(x1))) << 16);
}

/// intel_sub_group_block_read_us8 / write_us8: element r of lane l at [r * 16 + l].
fn readA(src: []const u16) ATile {
    var a: ATile = undefined;
    for (0..8) |r| for (0..16) |l| {
        a[r][l] = src[r * 16 + l];
    };
    return a;
}

fn writeA(dst: []u16, a: *const ATile) void {
    for (0..8) |r| for (0..16) |l| {
        dst[r * 16 + l] = a[r][l];
    };
}

/// read_b: dword p of lane l at [p * 16 + l].
fn readB(src: []const u32) BRows {
    var b: BTile = undefined;
    for (0..8) |p| for (0..16) |l| {
        b[p][l] = src[p * 16 + l];
    };
    return expandB(&b);
}

// ---- fn_gdn_chunk.cl ----

const Scratch = struct {
    wt: []u16,
    ut: []f32,
    qkt: []u16,
    dv: []f32,

    /// GdnChunkScratch.bytesFor(nv, rows), filled with NaN.
    fn init(gpa: std.mem.Allocator, nv: usize, rows: usize) !Scratch {
        const b = st.GdnChunkScratch.bytesFor(nv, rows);
        const wt = try gpa.alloc(u16, b.wt / 2);
        errdefer gpa.free(wt);
        const ut = try gpa.alloc(f32, b.ut / 4);
        errdefer gpa.free(ut);
        const qkt = try gpa.alloc(u16, b.qkt / 2);
        errdefer gpa.free(qkt);
        const dv = try gpa.alloc(f32, b.dv / 4);
        @memset(wt, 0xFFFF);
        @memset(ut, nan_f32);
        @memset(qkt, 0xFFFF);
        @memset(dv, nan_f32);
        return .{ .wt = wt, .ut = ut, .qkt = qkt, .dv = dv };
    }

    fn deinit(s: Scratch, gpa: std.mem.Allocator) void {
        gpa.free(s.wt);
        gpa.free(s.ut);
        gpa.free(s.qkt);
        gpa.free(s.dv);
    }
};

/// AT(i, j) of fn_gdn_chunk.cl: element (i, j) of the 64 x 64 SLM matrix of fn_gdn_chunk_prep, rows skewed by i.
fn matAt(i: usize, j: usize) usize {
    return i * ck + ((i + j) & (ck - 1));
}

const Mat = [ck * ck]f32;
const Blk = [16][16]f32; // [r][lane]: element r of the lane's float16

/// tmm_acc: x[r][lane] += sum_{p = 0..15} L[16 a + r][16 b + p] T[16 b + p][16 c + lane], p ascending.
fn tmmAcc(x: *Blk, mat: *const Mat, a: usize, b: usize, c: usize) void {
    for (0..16) |lane| {
        var tc: [16]f32 = undefined;
        for (0..16) |p| {
            const s = mat[matAt(16 * c + lane, 16 * b + p)];
            tc[p] = if (b != c or p > lane) s else if (p == lane) 1.0 else 0.0;
        }
        for (0..16) |p| for (0..16) |r| {
            x[r][lane] = @mulAdd(f32, mat[matAt(16 * a + r, 16 * b + p)], tc[p], x[r][lane]);
        };
    }
}

/// tmm_store: T[16 a + r][16 c + lane] = -sum_{p = 0..r} T[16 a + r][16 a + p] x[p][lane] at AT(16 c + lane, 16 a + r).
fn tmmStore(nxt: *Mat, mat: *const Mat, x: *const Blk, a: usize, c: usize) void {
    for (0..16) |lane| for (0..16) |r| {
        var acc: f32 = 0.0;
        for (0..r + 1) |p| {
            const tr: f32 = if (p < r) mat[matAt(16 * a + p, 16 * a + r)] else 1.0;
            acc = @mulAdd(f32, tr, x[p][lane], acc);
        }
        nxt[matAt(16 * c + lane, 16 * a + r)] = -acc;
    };
}

/// Mirror of fn_gdn_chunk_prep, work-group (c, hv): sub-groups sg = 0 .. 7. In each phase between two barriers the
/// SLM reads see `mat` as the last barrier left it, and the SLM writes go to `nxt`, which becomes `mat` at the next
/// barrier: a read of a slot that another sub-group writes in the same phase gets the old value (NaN before the
/// first write).
fn prepGroup(d: *const Data, sc: Scratch, c: usize, hv: usize) void {
    const nk = d.nk;
    const nv = d.nv;
    const hk = hv / (nv / nk);
    const r0 = c * ck;
    const m = @min(ck, d.rows - r0);
    const ch = c * nv + hv;
    const qs = nk * dk;
    const vs = nv * dk;
    const qh = d.qn[(r0 * nk + hk) * dk ..];
    const kh = d.kn[(r0 * nk + hk) * dk ..];
    const vh = d.v[(r0 * nv + hv) * dk ..];
    const dv = sc.dv[ch * dv_ch ..][0..dv_ch];
    var mat: Mat = @splat(nan_f32);
    var nxt = mat;

    // 1. g, beta, gamma (left to right) and beta gamma of the 64 rows, the same in every sub-group; sub-group 0
    // writes gamma
    var gv: [ck]f32 = undefined;
    var bv: [ck]f32 = undefined;
    var cv: [ck]f32 = undefined;
    for (0..ck) |i| {
        const x = d.gb[((r0 + @min(i, m - 1)) * nv + hv) * 2 ..][0..2];
        gv[i] = if (i < m) x[0] else 1.0;
        bv[i] = if (i < m) x[1] else 0.0;
    }
    var gp = gv[0];
    for (0..ck) |i| {
        if (i > 0) gp = gp * gv[i];
        cv[i] = bv[i] * gp;
        dv[i] = gp;
    }

    // 2. column th of D (sub-groups 0 .. 3, th = 16 sg + lane), D[63][th]
    for (0..ck) |th| {
        var dd: f32 = 1.0;
        for (1..ck) |i| {
            if (i > th) dd = dd * gv[i];
            nxt[if (i > th) matAt(i, th) else matAt(th, th)] = dd;
        }
        dv[ck + th] = if (th < m) dd else 0.0;
    }
    mat = nxt; // barrier

    // 3. K K^T and Q K^T: the tiles of row tiles P and 7 - P (P = sg % 4), the first 3 in sub-group P, the last 2 in
    // sub-group P + 4
    for (0..8) |sg| {
        const pr = sg & 3;
        const n0 = pr / 2 + 1;
        var e: usize = if (sg < 4) 0 else 3;
        while (e < @as(usize, if (sg < 4) 3 else 5)) : (e += 1) {
            const ti = if (e < n0) pr else 7 - pr;
            const tj = if (e < n0) e else e - n0;
            var kk = acc_zero;
            var qk = acc_zero;
            for (0..dk / 16) |kc| {
                var akh: ATile = undefined;
                var akl: ATile = undefined;
                var aqh: ATile = undefined;
                var aql: ATile = undefined;
                var bh: BTile = undefined;
                var bl: BTile = undefined;
                for (0..16) |lane| {
                    for (0..8) |r| {
                        const o = @min(ti * 8 + r, m - 1) * qs + kc * 16 + lane;
                        const kx = kh[o];
                        const qx = qh[o];
                        akh[r][lane] = toBf(kx);
                        akl[r][lane] = loBf(kx, akh[r][lane]);
                        aqh[r][lane] = toBf(qx);
                        aql[r][lane] = loBf(qx, aqh[r][lane]);
                    }
                    const kr: [16]f32 = kh[@min(tj * 16 + lane, m - 1) * qs + kc * 16 ..][0..16].*;
                    for (0..8) |p| {
                        bh[p][lane] = hi2(kr[2 * p], kr[2 * p + 1]);
                        bl[p][lane] = lo2(kr[2 * p], kr[2 * p + 1]);
                    }
                }
                const bhx = expandB(&bh);
                const blx = expandB(&bl);
                dpasNonH(&kk, &akh, &akl, &bhx, &blx);
                dpasNonH(&qk, &aqh, &aql, &bhx, &blx);
            }
            var oh: ATile = undefined;
            var ol: ATile = undefined;
            for (0..16) |lane| for (0..8) |r| {
                const i = ti * 8 + r;
                const j = tj * 16 + lane;
                const s = mat[matAt(i, j)];
                const dij: f32 = if (j < i) s else if (j == i) 1.0 else 0.0;
                const l: f32 = if (j < i and i < m) (bv[i] * dij) * kk[r][lane] else 0.0;
                const a: f32 = if (j <= i and i < m) dij * qk[r][lane] else 0.0;
                nxt[if (j < i) matAt(i, j) else matAt(j, j)] = l;
                oh[r][lane] = toBf(a);
                ol[r][lane] = loBf(a, oh[r][lane]);
            };
            const qt = sc.qkt[ch * qkt_ch + (ti * 4 + tj) * 256 ..];
            writeA(qt[0..128], &oh);
            writeA(qt[128..256], &ol);
        }
    }
    mat = nxt; // barrier

    // 4a. diagonal block b = sg < 4 of T by forward substitution, lane l column l
    for (0..4) |sg| {
        const o = 16 * sg;
        for (0..16) |lane| {
            var tc: [16]f32 = undefined;
            for (0..16) |i| {
                var x: f32 = 0.0;
                for (0..i) |p| x = @mulAdd(f32, mat[matAt(o + i, o + p)], tc[p], x);
                tc[i] = if (i > lane) -x else if (i == lane) 1.0 else 0.0;
            }
            for (1..16) |i| nxt[matAt(o + lane, o + (if (i > lane) i else lane))] = tc[i];
        }
    }
    mat = nxt; // barrier

    // 4b. T_ac = -T_aa X_ac, X_ac = sum_{b = c}^{a - 1} L_ab T_bc: one block per sub-group sg < 6, 3 steps
    var xs: [6]Blk = @splat(@splat(@splat(0.0)));
    for (0..3) |s| {
        for (0..6) |sg| {
            const a: usize = if (sg < 3) sg + 1 else if (sg < 5) sg - 1 else 3;
            const cb: usize = if (sg < 3) sg else if (sg < 5) sg - 3 else 0;
            if (cb + s < a) {
                tmmAcc(&xs[sg], &mat, a, cb + s, cb);
                if (cb + s == a - 1) tmmStore(&nxt, &mat, &xs[sg], a, cb);
            }
        }
        mat = nxt; // barrier
    }

    // 5. W = T diag(beta gamma) K (sub-groups 0 .. 3) and U = T diag(beta) V (sub-groups 4 .. 7), row tiles P and
    // 7 - P, V columns in two halves of 4 tiles
    for (0..8) |sg| {
        const pr = sg & 3;
        const isu = sg >= 4;
        const src = if (isu) vh else kh;
        const ss = if (isu) vs else qs;
        const sv: *const [ck]f32 = if (isu) &bv else &cv;
        for (0..2) |w| {
            const ti = if (w == 0) pr else 7 - pr;
            for (0..2) |hf| {
                var acc: [4]Acc = @splat(acc_zero);
                for (0..ti / 2 + 1) |q| {
                    var ah: ATile = undefined;
                    var al: ATile = undefined;
                    for (0..16) |lane| {
                        const p = q * 16 + lane;
                        for (0..8) |r| {
                            const i = ti * 8 + r;
                            const s = mat[matAt(p, i)];
                            const tv: f32 = if (i >= m) 0.0 else if (i == p) 1.0 else if (i > p) s else 0.0;
                            const x = tv * sv[p];
                            ah[r][lane] = toBf(x);
                            al[r][lane] = loBf(x, ah[r][lane]);
                        }
                    }
                    for (0..4) |u| {
                        var bh: BTile = undefined;
                        var bl: BTile = undefined;
                        for (0..8) |pp| for (0..16) |lane| {
                            const p0 = q * 16 + 2 * pp;
                            const x0 = src[hf * 64 + @min(p0, m - 1) * ss + u * 16 + lane];
                            const x1 = src[hf * 64 + @min(p0 + 1, m - 1) * ss + u * 16 + lane];
                            bh[pp][lane] = hi2(x0, x1);
                            bl[pp][lane] = lo2(x0, x1);
                        };
                        dpasNonH(&acc[u], &ah, &al, &expandB(&bh), &expandB(&bl));
                    }
                }
                for (0..4) |u| {
                    const dt = hf * 4 + u;
                    if (isu) {
                        for (0..8) |r| for (0..16) |lane| {
                            sc.ut[ch * ut_ch + (ti * 8 + r) * dk + dt * 16 + lane] = acc[u][r][lane];
                        };
                    } else {
                        var oh: ATile = undefined;
                        var ol: ATile = undefined;
                        for (0..8) |r| for (0..16) |lane| {
                            oh[r][lane] = toBf(acc[u][r][lane]);
                            ol[r][lane] = loBf(acc[u][r][lane], oh[r][lane]);
                        };
                        const wt = sc.wt[ch * wt_ch + (ti * 8 + dt) * 256 ..];
                        writeA(wt[0..128], &oh);
                        writeA(wt[128..256], &ol);
                    }
                }
            }
        }
    }
}

/// pack_h: sub-group sg's H rows (h[u][r] = row 16 sg + 8 u + r) as the split B tile of K tile sg: hi at dst[0 ..
/// 128], lo at dst[128 .. 256].
fn packH(h: *const [2]Acc, dst: *[256]u32) void {
    for (0..4) |p| for (0..16) |lane| {
        dst[p * 16 + lane] = hi2(h[0][2 * p][lane], h[0][2 * p + 1][lane]);
        dst[(4 + p) * 16 + lane] = hi2(h[1][2 * p][lane], h[1][2 * p + 1][lane]);
        dst[128 + p * 16 + lane] = lo2(h[0][2 * p][lane], h[0][2 * p + 1][lane]);
        dst[128 + (4 + p) * 16 + lane] = lo2(h[1][2 * p][lane], h[1][2 * p + 1][lane]);
    };
}

/// Mirror of fn_gdn_chunk_scan, work-group (vt, hv): ld.gdn_chunk_vcols V columns as halves of 16. The halves share
/// every A operand and have their own H and Delta tiles (hb + 8 u tiles, db + 4 u tiles), so each half is the 16-column
/// scan of its columns.
fn scanGroup(d: *const Data, sc: Scratch, vt: usize, hv: usize, s_out: []f32, ys: []f32, raw: []f32) void {
    for (0..ld.gdn_chunk_vcols / 16) |u| scanHalf(d, sc, vt * ld.gdn_chunk_vcols + u * 16, hv, s_out, ys, raw);
}

/// One 16-column half of a scan work-group (V columns v0 .. v0 + 15): sub-groups sg = 0 .. 7, H rows 16 sg + 8 w + r
/// in h[sg][w][r]. `raw` gets the f32 readout before its bf16 rounding.
fn scanHalf(d: *const Data, sc: Scratch, v0: usize, hv: usize, s_out: []f32, ys: []f32, raw: []f32) void {
    const nk = d.nk;
    const nv = d.nv;
    const hk = hv / (nv / nk);
    const qs = nk * dk;
    var hb: [8 * 256]u32 = @splat(0xFFFF_FFFF);
    var db: [4 * 256]u32 = @splat(0xFFFF_FFFF);
    var h: [8][2]Acc = undefined;
    for (0..8) |sg| for (0..16) |lane| {
        const sat = hv * dk * dk + (v0 + lane) * dk + sg * 16;
        for (0..8) |r| {
            h[sg][0][r][lane] = d.s0[sat + r];
            h[sg][1][r][lane] = d.s0[sat + 8 + r];
        }
    };
    for (0..8) |sg| packH(&h[sg], hb[sg * 256 ..][0..256]);
    // barrier

    const nc = (d.rows + ck - 1) / ck;
    for (0..nc) |c| {
        const r0 = c * ck;
        const m = @min(ck, d.rows - r0);
        const ch = c * nv + hv;
        const qh = d.qn[(r0 * nk + hk) * dk ..];
        const kh = d.kn[(r0 * nk + hk) * dk ..];
        const dv = sc.dv[ch * dv_ch ..][0..dv_ch];
        // 1. Delta = U - W H and Y = (gamma . Q) H, rows 8 sg + r, from the H tiles as the barrier left them
        var hx: [8][2]BRows = undefined;
        for (0..8) |kc| for (0..2) |pl| {
            hx[kc][pl] = readB(hb[kc * 256 + pl * 128 ..][0..128]);
        };
        var y: [8]Acc = @splat(acc_zero);
        for (0..8) |sg| {
            var acc = acc_zero;
            for (0..8) |kc| {
                const wt = sc.wt[ch * wt_ch + (sg * 8 + kc) * 256 ..];
                dpas3(&acc, &readA(wt[0..128]), &readA(wt[128..256]), &hx[kc][0], &hx[kc][1]);
                var ah: ATile = undefined;
                var al: ATile = undefined;
                for (0..8) |r| for (0..16) |lane| {
                    const x = dv[sg * 8 + r] * qh[@min(sg * 8 + r, m - 1) * qs + kc * 16 + lane];
                    ah[r][lane] = toBf(x);
                    al[r][lane] = loBf(x, ah[r][lane]);
                };
                dpas3(&y[sg], &ah, &al, &hx[kc][0], &hx[kc][1]);
            }
            var dl: Acc = undefined;
            for (0..8) |r| for (0..16) |lane| {
                dl[r][lane] = sc.ut[ch * ut_ch + (sg * 8 + r) * dk + v0 + lane] - acc[r][lane];
            };
            for (0..4) |p| for (0..16) |lane| {
                db[(sg >> 1) * 256 + ((sg & 1) * 4 + p) * 16 + lane] = hi2(dl[2 * p][lane], dl[2 * p + 1][lane]);
                db[(sg >> 1) * 256 + 128 + ((sg & 1) * 4 + p) * 16 + lane] = lo2(dl[2 * p][lane], dl[2 * p + 1][lane]);
            };
        }
        // barrier
        var dx: [4][2]BRows = undefined;
        for (0..4) |jj| for (0..2) |pl| {
            dx[jj][pl] = readB(db[jj * 256 + pl * 128 ..][0..128]);
        };
        for (0..8) |sg| {
            // 2. Y += QKc Delta, rows 8 sg + r
            for (0..sg / 2 + 1) |jj| {
                const qt = sc.qkt[ch * qkt_ch + (sg * 4 + jj) * 256 ..];
                dpasNonH(&y[sg], &readA(qt[0..128]), &readA(qt[128..256]), &dx[jj][0], &dx[jj][1]);
            }
            for (0..8) |r| for (0..16) |lane| {
                const i = sg * 8 + r;
                if (i < m) {
                    raw[((r0 + i) * nv + hv) * dk + v0 + lane] = y[sg][r][lane];
                    ys[((r0 + i) * nv + hv) * dk + v0 + lane] = rbf(y[sg][r][lane]);
                }
            };
            // 3. H = gamma_63 H + (D[63][.] . K)^T Delta
            const gc = dv[ck - 1];
            var hn: [2]Acc = undefined;
            for (0..2) |u| for (0..8) |r| for (0..16) |lane| {
                hn[u][r][lane] = h[sg][u][r][lane] * gc;
            };
            for (0..4) |jj| {
                var a0h: ATile = undefined;
                var a0l: ATile = undefined;
                var a1h: ATile = undefined;
                var a1l: ATile = undefined;
                for (0..16) |lane| {
                    const j = jj * 16 + lane;
                    const de = dv[ck + j];
                    const kx: [16]f32 = kh[@min(j, m - 1) * qs + sg * 16 ..][0..16].*;
                    for (0..8) |r| {
                        const x0 = de * kx[r];
                        const x1 = de * kx[8 + r];
                        a0h[r][lane] = toBf(x0);
                        a0l[r][lane] = loBf(x0, a0h[r][lane]);
                        a1h[r][lane] = toBf(x1);
                        a1l[r][lane] = loBf(x1, a1h[r][lane]);
                    }
                }
                dpasNonH(&hn[0], &a0h, &a0l, &dx[jj][0], &dx[jj][1]);
                dpasNonH(&hn[1], &a1h, &a1l, &dx[jj][0], &dx[jj][1]);
            }
            h[sg] = hn;
            packH(&h[sg], hb[sg * 256 ..][0..256]);
        }
        // barrier
    }
    for (0..8) |sg| for (0..16) |lane| {
        const sat = hv * dk * dk + (v0 + lane) * dk + sg * 16;
        for (0..8) |r| {
            s_out[sat + r] = h[sg][0][r][lane];
            s_out[sat + 8 + r] = h[sg][1][r][lane];
        }
    };
}

// ---- The comparison ----

const Outs = struct {
    s: []f32, // [nv, 128, 128]
    ys: []f32, // [rows, nv, 128]
    raw: []f32, // [rows, nv, 128]

    fn init(gpa: std.mem.Allocator, d: *const Data) !Outs {
        const s = try gpa.alloc(f32, d.nv * dk * dk);
        errdefer gpa.free(s);
        const ys = try gpa.alloc(f32, d.rows * d.nv * dk);
        errdefer gpa.free(ys);
        const raw = try gpa.alloc(f32, d.rows * d.nv * dk);
        @memset(s, nan_f32);
        @memset(ys, nan_f32);
        @memset(raw, nan_f32);
        return .{ .s = s, .ys = ys, .raw = raw };
    }

    fn deinit(o: Outs, gpa: std.mem.Allocator) void {
        gpa.free(o.s);
        gpa.free(o.ys);
        gpa.free(o.raw);
    }
};

const Err = struct {
    ys_max: f64 = 0.0,
    ys_median: f64 = 0.0,
    ys_p99: f64 = 0.0,
    ys_cos: f64 = 1.0,
    raw_max: f64 = 0.0, // the f32 readout before the bf16 rounding
    st_max: f64 = 0.0,
    st_rel_l2: f64 = 0.0,
    nonfinite: usize = 0,

    fn within(e: Err) bool {
        return e.nonfinite == 0 and e.ys_max <= 2e-3 and e.ys_median <= 5e-4 and e.ys_p99 <= 5e-4 and e.ys_cos >= 0.99999 and e.st_max <= 2e-3 and e.st_rel_l2 <= 1e-3;
    }

    /// WP-K9c (2-pass split H): ys p99 = 0, f32 before rbf <= 5e-6, cosine >= 0.9999999, state rel_l2_err <= 1e-5
    /// (WP-K10d), and `within`.
    fn exact(e: Err) bool {
        return e.within() and e.ys_p99 == 0.0 and e.raw_max <= 5e-6 and e.ys_cos >= 0.9999999 and e.st_rel_l2 <= 1e-5;
    }
};

fn compare(gpa: std.mem.Allocator, d: *const Data, heads: []const usize, ref: Outs, got: Outs) !Err {
    var e: Err = .{};
    const diffs = try gpa.alloc(f32, d.rows * heads.len * dk);
    defer gpa.free(diffs);
    var n: usize = 0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..d.rows) |r| for (heads) |hv| for (0..dk) |i| {
        const at = (r * d.nv + hv) * dk + i;
        const a = ref.ys[at];
        const b = got.ys[at];
        if (!std.math.isFinite(b) or !std.math.isFinite(got.raw[at])) e.nonfinite += 1;
        const diff = @abs(a - b);
        diffs[n] = diff;
        n += 1;
        e.ys_max = @max(e.ys_max, diff);
        e.raw_max = @max(e.raw_max, @abs(ref.raw[at] - got.raw[at]));
        dot += @as(f64, a) * b;
        na += @as(f64, a) * a;
        nb += @as(f64, b) * b;
    };
    std.mem.sort(f32, diffs[0..n], {}, std.sort.asc(f32));
    e.ys_median = diffs[n / 2];
    e.ys_p99 = diffs[@min(n - 1, (n * 99) / 100)];
    e.ys_cos = if (na > 0.0 and nb > 0.0) dot / @sqrt(na * nb) else 1.0;
    var dd: f64 = 0.0;
    var rr: f64 = 0.0;
    for (heads) |hv| for (0..dk * dk) |i| {
        const a = ref.s[hv * dk * dk + i];
        const b = got.s[hv * dk * dk + i];
        if (!std.math.isFinite(b)) e.nonfinite += 1;
        const diff: f64 = @abs(@as(f64, a) - b);
        e.st_max = @max(e.st_max, diff);
        dd += diff * diff;
        rr += @as(f64, a) * a;
    };
    e.st_rel_l2 = if (rr > 0.0) @sqrt(dd / rr) else @sqrt(dd);
    return e;
}

const Case = struct {
    nk: usize,
    nv: usize,
    heads: []const usize, // the value heads the mirrors run (their work-groups of the full NK / NV grid)
};

/// fn_gdn_rows and the chunked-WY prep + scan on `heads` of `d`; returns the error of the chunked outputs.
fn runCase(gpa: std.mem.Allocator, d: *const Data, heads: []const usize) !Err {
    const ref = try Outs.init(gpa, d);
    defer ref.deinit(gpa);
    const got = try Outs.init(gpa, d);
    defer got.deinit(gpa);
    for (heads) |hv| gdnRowsRef(d, hv, ref.s, ref.ys, ref.raw);
    const sc = try Scratch.init(gpa, d.nv, d.rows);
    defer sc.deinit(gpa);
    for (0..ld.gdnChunkCount(d.rows)) |c| for (heads) |hv| prepGroup(d, sc, c, hv);
    for (heads) |hv| for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(d, sc, vt, hv, got.s, got.ys, got.raw);
    return compare(gpa, d, heads, ref, got);
}

fn report(tag: []const u8, c: Case, rows: usize, kind: Kind, e: Err) void {
    std.debug.print("xpu gdn chunk {s} nk={d} nv={d} R={d} {s}: ys max_abs_err={e:.3} median={e:.3} p99={e:.3} cos={d:.9} (f32 before rbf: {e:.3}); state max_abs_err={e:.3} rel_l2_err={e:.3}; nonfinite={d}\n", .{
        tag, c.nk, c.nv, rows, @tagName(kind), e.ys_max, e.ys_median, e.ys_p99, e.ys_cos, e.raw_max, e.st_max, e.st_rel_l2, e.nonfinite,
    });
}

// 35B and 125B at TP 1, 2 and 4: the first and last value heads and both heads of one key head.
const cases = [_]Case{
    .{ .nk = 16, .nv = 32, .heads = &.{ 0, 1, 17, 31 } },
    .{ .nk = 16, .nv = 48, .heads = &.{ 0, 2, 25, 47 } },
    .{ .nk = 8, .nv = 16, .heads = &.{ 0, 15 } },
    .{ .nk = 8, .nv = 24, .heads = &.{ 1, 23 } },
    .{ .nk = 4, .nv = 8, .heads = &.{ 3, 7 } },
    .{ .nk = 4, .nv = 12, .heads = &.{ 0, 11 } },
};

/// The default value of field `name` of struct `T`.
fn fieldDefault(comptime T: type, comptime name: []const u8) @FieldType(T, name) {
    const info = @typeInfo(T).@"struct";
    inline for (info.field_names, info.field_attrs) |n, a| {
        if (comptime std.mem.eql(u8, n, name)) return a.defaultValue(@FieldType(T, name)).?;
    }
    unreachable;
}

test "xpu gdn chunk: scratch bytes, chunk count and the 64-row switch" {
    try t.expectEqual(@as(usize, 64), ck);
    try t.expect(!ops.gdnChunkRows(32));
    try t.expect(!ops.gdnChunkRows(63));
    try t.expect(ops.gdnChunkRows(64));
    try t.expect(ops.gdnChunkRows(2048));
    try t.expectEqual(@as(usize, 1), ld.gdnChunkCount(64));
    try t.expectEqual(@as(usize, 2), ld.gdnChunkCount(65));
    try t.expectEqual(@as(usize, 32), ld.gdnChunkCount(2048));
    // WT_CH, UT_CH, QKT_CH, DV_CH of fn_gdn_chunk.cl
    try t.expectEqual(@as(usize, 8 * 8 * 256), wt_ch);
    try t.expectEqual(@as(usize, 64 * 128), ut_ch);
    try t.expectEqual(@as(usize, 8 * 4 * 256), qkt_ch);
    try t.expectEqual(@as(usize, 128), dv_ch);
    // fn_gdn_chunk_scan: 32 V columns (two halves of 16) a work-group, 4 work-groups a value head
    try t.expectEqual(@as(u32, 32), ld.gdn_chunk_vcols);
    try t.expectEqual(@as(u32, 4), ld.gdn_chunk_vtiles);
    // 35B TP1 at the 2048-row cap: 32 chunks x 32 value heads x 80.5 KiB
    const b35 = st.GdnChunkScratch.bytesFor(32, 2048);
    try t.expectEqual(@as(usize, 32 << 20), b35.wt);
    try t.expectEqual(@as(usize, 32 << 20), b35.ut);
    try t.expectEqual(@as(usize, 16 << 20), b35.qkt);
    try t.expectEqual(@as(usize, 512 << 10), b35.dv);
    try t.expectEqual(@as(usize, (80 << 20) + (512 << 10)), b35.total());
    // 125B TP4 rank, a 100-row cap (not a multiple of 64): 2 chunks x 12 value heads
    const b125 = st.GdnChunkScratch.bytesFor(12, 100);
    try t.expectEqual(@as(usize, 2 * 12 * (32768 + 32768 + 16384 + 512)), b125.total());
    // off (XPU_GDN_CHUNK=0): no image, no scratch, 0 bytes of VRAM; only Runner.loadGdnChunk sets them
    try t.expect(fieldDefault(st.RankActs, "gdn_chunk") == null);
    try t.expect(fieldDefault(ld.Dev, "kf_gdnchunk") == null);
    try t.expect(!fieldDefault(@import("xpu_forward.zig").Runner, "gdn_chunk"));
}

test "xpu gdn chunk: prep + scan match fn_gdn_rows on R = 32 .. 512 (35B, 125B, TP2, TP4; realistic and edge rows)" {
    const gpa = t.allocator;
    for ([_]usize{ 32, 64, 65, 127, 128, 193, 512 }) |rows| {
        for (cases, 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
            const d = try Data.init(gpa, c.nk, c.nv, rows, kind, 0x8b_c4a7 + rows * 16 + ci * 2 + @backingInt(kind));
            defer d.deinit(gpa);
            const e = try runCase(gpa, &d, c.heads);
            if (rows >= 512 or !e.within()) report("prep+scan", c, rows, kind, e);
            try t.expect(e.within());
        };
    }
}

test "xpu gdn chunk: R = 2048, 2-pass split H: ys p99 = 0, f32 before rbf <= 5e-6, cos >= 0.9999999 (35B, 125B)" {
    const gpa = t.allocator;
    for (cases[0..2], 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
        const d = try Data.init(gpa, c.nk, c.nv, 2048, kind, 0x2048_8b + ci * 2 + @backingInt(kind));
        defer d.deinit(gpa);
        const heads = c.heads[0..2];
        const e = try runCase(gpa, &d, heads);
        report("R2048", .{ .nk = c.nk, .nv = c.nv, .heads = heads }, 2048, kind, e);
        try t.expect(e.exact());
    };
}

test "xpu gdn chunk: R = 8192 (128 chunks), 2-pass split H: ys p99 = 0, f32 before rbf <= 5e-6, cos >= 0.9999999 (35B, 125B)" {
    const gpa = t.allocator;
    for (cases[0..2], 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
        const d = try Data.init(gpa, c.nk, c.nv, 8192, kind, 0x8192_9c + ci * 2 + @as(u64, @backingInt(kind)));
        defer d.deinit(gpa);
        // 35B: both heads of one key head; 125B: one head
        const heads = if (ci == 0) c.heads[1..3] else c.heads[2..3];
        const e = try runCase(gpa, &d, heads);
        report("R8192", .{ .nk = c.nk, .nv = c.nv, .heads = heads }, 8192, kind, e);
        try t.expect(e.exact());
    };
}

test "xpu gdn chunk: DPAS2 on the products without H misses the R = 2048 bounds, so they keep DPAS3 (35B, 125B)" {
    const gpa = t.allocator;
    defer non_h = .dpas3;
    for ([_]NonH{ .no_a_lo, .no_b_lo }) |mode| {
        non_h = mode;
        for (cases[0..2], 0..) |c, ci| {
            const d = try Data.init(gpa, c.nk, c.nv, 2048, .realistic, 0x2048_8b + ci * 2);
            defer d.deinit(gpa);
            const heads = c.heads[0..1];
            const e = try runCase(gpa, &d, heads);
            report(@tagName(mode), .{ .nk = c.nk, .nv = c.nv, .heads = heads }, 2048, .realistic, e);
            try t.expect(!e.exact());
        }
    }
}

// ===============================================================================================================
// XPU_PREFILL_V2=1 GDN mirrors: 8-SG parallel Stage 4b (fn_gdn_chunk_prep_v2) and sub-range L2 pipeline
// (fn_gdn_front_r0 -> fn_gdn_chunk_prep_v2 -> fn_gdn_chunk_scan -> fn_gdn_norm_q8).

/// prep_x_acc (fn_gdn_chunk.cl): rows r0 .. r0 + n - 1 of X_ac in xsb[x][row][lane].
fn prepXAcc(xsb: *[6][16][16]f32, mat: *const Mat, x: usize, a: usize, b: usize, c: usize, r0: usize, n: usize, first: bool) void {
    for (0..16) |lane| {
        var acc: [4]f32 = undefined;
        for (0..4) |i| {
            acc[i] = if (first or i >= n) 0.0 else xsb[x][r0 + i][lane];
        }
        var tc: [16]f32 = undefined;
        for (0..16) |p| {
            const s = mat[matAt(16 * c + lane, 16 * b + p)];
            tc[p] = if (b != c or p > lane) s else if (p == lane) 1.0 else 0.0;
        }
        for (0..16) |p| {
            for (0..4) |i| {
                const l_ip = if (i < n) mat[matAt(16 * a + r0 + i, 16 * b + p)] else 0.0;
                acc[i] = @mulAdd(f32, l_ip, tc[p], acc[i]);
            }
        }
        for (0..4) |i| {
            if (i < n) xsb[x][r0 + i][lane] = acc[i];
        }
    }
}

/// prep_x_store (fn_gdn_chunk.cl): rows r0 .. r0 + n - 1 of T_ac = -T_aa X_ac stored into mat[AT(16 c + lane, 16 a + r)].
fn prepXStore(xsb: *const [6][16][16]f32, mat: *const Mat, dst: *Mat, x: usize, a: usize, c: usize, r0: usize, n: usize) void {
    for (0..16) |lane| {
        var xc: [16]f32 = undefined;
        for (0..16) |p| xc[p] = xsb[x][p][lane];
        for (0..4) |i| {
            if (i < n) {
                const r = r0 + i;
                var acc: f32 = 0.0;
                for (0..16) |p| {
                    if (p <= r) {
                        const s = mat[matAt(16 * a + p, 16 * a + r)];
                        const tr = if (p < r) s else if (p == r) @as(f32, 1.0) else @as(f32, 0.0);
                        acc = @mulAdd(f32, tr, xc[p], acc);
                    }
                }
                dst[matAt(16 * c + lane, 16 * a + r)] = -acc;
            }
        }
    }
}

/// Mirror of fn_gdn_chunk_prep_v2: identical to prepGroup except section 4b runs in 6 barrier-separated steps over all
/// 8 sub-groups via `xsb[6][16][16]` (initialized to NaN so any missing write fails).
fn prepGroupV2(d: *const Data, sc: Scratch, c: usize, hv: usize) void {
    const nk = d.nk;
    const nv = d.nv;
    const hk = hv / (nv / nk);
    const r0 = c * ck;
    const m = @min(ck, d.rows - r0);
    const ch = c * nv + hv;
    const qs = nk * dk;
    const vs = nv * dk;
    const qh = d.qn[(r0 * nk + hk) * dk ..];
    const kh = d.kn[(r0 * nk + hk) * dk ..];
    const vh = d.v[(r0 * nv + hv) * dk ..];
    const dv = sc.dv[ch * dv_ch ..][0..dv_ch];
    var mat: Mat = @splat(nan_f32);
    var nxt = mat;

    // 1. g, beta, gamma, beta gamma
    var gv: [ck]f32 = undefined;
    var bv: [ck]f32 = undefined;
    var cv: [ck]f32 = undefined;
    for (0..ck) |i| {
        const x = d.gb[((r0 + @min(i, m - 1)) * nv + hv) * 2 ..][0..2];
        gv[i] = if (i < m) x[0] else 1.0;
        bv[i] = if (i < m) x[1] else 0.0;
    }
    var gp = gv[0];
    for (0..ck) |i| {
        if (i > 0) gp = gp * gv[i];
        cv[i] = bv[i] * gp;
        dv[i] = gp;
    }

    // 2. D
    for (0..ck) |th| {
        var dd: f32 = 1.0;
        for (1..ck) |i| {
            if (i > th) dd = dd * gv[i];
            nxt[if (i > th) matAt(i, th) else matAt(th, th)] = dd;
        }
        dv[ck + th] = if (th < m) dd else 0.0;
    }
    mat = nxt;

    // 3. K K^T and Q K^T
    for (0..8) |sg| {
        const pr = sg & 3;
        const n0 = pr / 2 + 1;
        var e: usize = if (sg < 4) 0 else 3;
        while (e < @as(usize, if (sg < 4) 3 else 5)) : (e += 1) {
            const ti = if (e < n0) pr else 7 - pr;
            const tj = if (e < n0) e else e - n0;
            var kk = acc_zero;
            var qk = acc_zero;
            for (0..dk / 16) |kc| {
                var akh: ATile = undefined;
                var akl: ATile = undefined;
                var aqh: ATile = undefined;
                var aql: ATile = undefined;
                var bh: BTile = undefined;
                var bl: BTile = undefined;
                for (0..16) |lane| {
                    for (0..8) |r| {
                        const o = @min(ti * 8 + r, m - 1) * qs + kc * 16 + lane;
                        const kx = kh[o];
                        const qx = qh[o];
                        akh[r][lane] = toBf(kx);
                        akl[r][lane] = loBf(kx, akh[r][lane]);
                        aqh[r][lane] = toBf(qx);
                        aql[r][lane] = loBf(qx, aqh[r][lane]);
                    }
                    const kr: [16]f32 = kh[@min(tj * 16 + lane, m - 1) * qs + kc * 16 ..][0..16].*;
                    for (0..8) |p| {
                        bh[p][lane] = hi2(kr[2 * p], kr[2 * p + 1]);
                        bl[p][lane] = lo2(kr[2 * p], kr[2 * p + 1]);
                    }
                }
                const bhx = expandB(&bh);
                const blx = expandB(&bl);
                dpasNonH(&kk, &akh, &akl, &bhx, &blx);
                dpasNonH(&qk, &aqh, &aql, &bhx, &blx);
            }
            var oh: ATile = undefined;
            var ol: ATile = undefined;
            for (0..16) |lane| for (0..8) |r| {
                const i = ti * 8 + r;
                const j = tj * 16 + lane;
                const s = mat[matAt(i, j)];
                const dij: f32 = if (j < i) s else if (j == i) 1.0 else 0.0;
                const l: f32 = if (j < i and i < m) (bv[i] * dij) * kk[r][lane] else 0.0;
                const a: f32 = if (j <= i and i < m) dij * qk[r][lane] else 0.0;
                nxt[if (j < i) matAt(i, j) else matAt(j, j)] = l;
                oh[r][lane] = toBf(a);
                ol[r][lane] = loBf(a, oh[r][lane]);
            };
            const qt = sc.qkt[ch * qkt_ch + (ti * 4 + tj) * 256 ..];
            writeA(qt[0..128], &oh);
            writeA(qt[128..256], &ol);
        }
    }
    mat = nxt;

    // 4a. diagonal blocks
    for (0..4) |sg| {
        const o = 16 * sg;
        for (0..16) |lane| {
            var tc: [16]f32 = undefined;
            for (0..16) |i| {
                var x: f32 = 0.0;
                for (0..i) |p| x = @mulAdd(f32, mat[matAt(o + i, o + p)], tc[p], x);
                tc[i] = if (i > lane) -x else if (i == lane) 1.0 else 0.0;
            }
            for (1..16) |i| nxt[matAt(o + lane, o + (if (i > lane) i else lane))] = tc[i];
        }
    }
    mat = nxt;

    // 4b. 8-SG parallel row-sliced off-diagonal blocks (6 barrier-separated steps)
    var xsb: [6][16][16]f32 = @splat(@splat(@splat(nan_f32)));
    const px_a = [6]usize{ 1, 2, 3, 2, 3, 3 };
    const px_c = [6]usize{ 0, 1, 2, 0, 1, 0 };
    // Step 1: term b = c of all 6 blocks (24 slices of 4 rows)
    for (0..8) |sg| {
        var u = sg;
        while (u < 24) : (u += 8) {
            const x = u >> 2;
            prepXAcc(&xsb, &mat, x, px_a[x], px_c[x], px_c[x], (u & 3) * 4, 4, true);
        }
    }
    // Step 2: T of (1, 0), (2, 1), (3, 2) (12 slices)
    for (0..8) |sg| {
        var u = sg;
        while (u < 12) : (u += 8) {
            const x = u >> 2;
            prepXStore(&xsb, &mat, &nxt, x, px_a[x], px_c[x], (u & 3) * 4, 4);
        }
    }
    mat = nxt;
    // Step 3: term b = c + 1 of (2, 0), (3, 1), (3, 0) (12 slices)
    for (0..8) |sg| {
        var u = sg;
        while (u < 12) : (u += 8) {
            const x = 3 + (u >> 2);
            prepXAcc(&xsb, &mat, x, px_a[x], px_c[x] + 1, px_c[x], (u & 3) * 4, 4, false);
        }
    }
    // Step 4: T of (2, 0), (3, 1) (8 slices)
    for (0..8) |sg| {
        const x = 3 + (sg >> 2);
        prepXStore(&xsb, &mat, &nxt, x, px_a[x], px_c[x], (sg & 3) * 4, 4);
    }
    mat = nxt;
    // Step 5: term b = 2 of (3, 0) (8 slices of 2 rows)
    for (0..8) |sg| {
        prepXAcc(&xsb, &mat, 5, 3, 2, 0, sg * 2, 2, false);
    }
    // Step 6: T of (3, 0) (8 slices of 2 rows)
    for (0..8) |sg| {
        prepXStore(&xsb, &mat, &nxt, 5, 3, 0, sg * 2, 2);
    }
    mat = nxt;

    // 5. W and U
    for (0..8) |sg| {
        const pr = sg & 3;
        const isu = sg >= 4;
        const src = if (isu) vh else kh;
        const ss = if (isu) vs else qs;
        const sv: *const [ck]f32 = if (isu) &bv else &cv;
        for (0..2) |w| {
            const ti = if (w == 0) pr else 7 - pr;
            for (0..2) |hf| {
                var acc: [4]Acc = @splat(acc_zero);
                for (0..ti / 2 + 1) |q| {
                    var ah: ATile = undefined;
                    var al: ATile = undefined;
                    for (0..16) |lane| {
                        const p = q * 16 + lane;
                        for (0..8) |r| {
                            const i = ti * 8 + r;
                            const s = mat[matAt(p, i)];
                            const tv: f32 = if (i >= m) 0.0 else if (i == p) 1.0 else if (i > p) s else 0.0;
                            const x = tv * sv[p];
                            ah[r][lane] = toBf(x);
                            al[r][lane] = loBf(x, ah[r][lane]);
                        }
                    }
                    for (0..4) |u| {
                        var bh: BTile = undefined;
                        var bl: BTile = undefined;
                        for (0..8) |pp| for (0..16) |lane| {
                            const p0 = q * 16 + 2 * pp;
                            const x0 = src[hf * 64 + @min(p0, m - 1) * ss + u * 16 + lane];
                            const x1 = src[hf * 64 + @min(p0 + 1, m - 1) * ss + u * 16 + lane];
                            bh[pp][lane] = hi2(x0, x1);
                            bl[pp][lane] = lo2(x0, x1);
                        };
                        dpasNonH(&acc[u], &ah, &al, &expandB(&bh), &expandB(&bl));
                    }
                }
                for (0..4) |u| {
                    const dt = hf * 4 + u;
                    if (isu) {
                        for (0..8) |r| for (0..16) |lane| {
                            sc.ut[ch * ut_ch + (ti * 8 + r) * dk + dt * 16 + lane] = acc[u][r][lane];
                        };
                    } else {
                        var oh: ATile = undefined;
                        var ol: ATile = undefined;
                        for (0..8) |r| for (0..16) |lane| {
                            oh[r][lane] = toBf(acc[u][r][lane]);
                            ol[r][lane] = loBf(acc[u][r][lane], oh[r][lane]);
                        };
                        const wt = sc.wt[ch * wt_ch + (ti * 8 + dt) * 256 ..];
                        writeA(wt[0..128], &oh);
                        writeA(wt[128..256], &ol);
                    }
                }
            }
        }
    }
}

fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn gdnConvAct(p: []const u16, cs: []const u16, cw: []const u16, r: usize, c: usize, conv_w: usize, pw: usize) f32 {
    var acc: f32 = 0.0;
    for (0..4) |tap| {
        const at = r + tap;
        const x = if (at < 3) bf(cs[at * conv_w + c]) else bf(p[(at - 3) * pw + c]);
        acc += bf(cw[c * 4 + tap]) * x;
    }
    return rbf(acc * sigmoid(acc));
}

/// Mirror of fn_gdn_front_r0 (for rows r0 .. r0 + len - 1, writing at absolute row r = r0 + i).
fn runGdnFrontR0(p: []const u16, cs: []const u16, cw: []const u16, a_log: []const f32, dt_bias: []const f32, qn: []f32, kn: []f32, v: []f32, gb: []f32, nk: usize, nv: usize, r0: usize, len: usize) void {
    const conv_w = 2 * nk * dk + nv * dk;
    const pw = conv_w + nv * dk + 2 * nv;
    for (0..len) |ri| {
        const r = r0 + ri;
        for (0..nk) |hk| {
            var qx: [dk]f32 = undefined;
            var kx: [dk]f32 = undefined;
            for (0..dk) |i| {
                qx[i] = gdnConvAct(p, cs, cw, r, hk * dk + i, conv_w, pw);
                kx[i] = gdnConvAct(p, cs, cw, r, nk * dk + hk * dk + i, conv_w, pw);
            }
            var sq: f32 = 0.0;
            var sk: f32 = 0.0;
            for (0..16) |lane| {
                var lq: f32 = 0.0;
                var lk: f32 = 0.0;
                for (0..8) |i| {
                    lq += qx[lane * 8 + i] * qx[lane * 8 + i];
                    lk += kx[lane * 8 + i] * kx[lane * 8 + i];
                }
                sq += lq;
                sk += lk;
            }
            const iq = rsqrt(sq + 1e-6) * rsqrt(128.0);
            const ik = rsqrt(sk + 1e-6);
            for (0..dk) |i| {
                qn[(r * nk + hk) * dk + i] = qx[i] * iq;
                kn[(r * nk + hk) * dk + i] = kx[i] * ik;
            }
        }
        for (0..nv) |hv| {
            for (0..dk) |i| {
                v[(r * nv + hv) * dk + i] = gdnConvAct(p, cs, cw, r, 2 * nk * dk + hv * dk + i, conv_w, pw);
            }
            const b = bf(p[r * pw + conv_w + nv * dk + hv]);
            const a = bf(p[r * pw + conv_w + nv * dk + nv + hv]);
            gb[(r * nv + hv) * 2 + 0] = @exp(-@exp(a_log[hv]) * softplus(a + dt_bias[hv]));
            gb[(r * nv + hv) * 2 + 1] = rbf(sigmoid(b));
        }
    }
}

/// Mirror of shift_window: updates conv[0..3][0..conv_w] with the last 3 rows of (conv ++ p[0..rows]).
fn runShiftWindow(cs: []u16, p: []const u16, pw: usize, rows: usize, conv_w: usize) !void {
    const tmp = try t.allocator.alloc(u16, 3 * conv_w);
    defer t.allocator.free(tmp);
    for (0..3) |t_i| {
        const src_r = rows + t_i;
        for (0..conv_w) |c| {
            tmp[t_i * conv_w + c] = if (src_r < 3) cs[src_r * conv_w + c] else p[(src_r - 3) * pw + c];
        }
    }
    @memcpy(cs, tmp);
}

fn fq8SlotK(s: usize) usize {
    return (s / 8) * 8 + (s % 4) * 2 + (s / 4) % 2;
}

fn fq8Round(x: f32, inv: f32) i32 {
    const y = x * inv;
    var rr = @round(y);
    if (@abs(y - @trunc(y)) == 0.5) rr = 2.0 * @round(y / 2.0);
    return @intFromFloat(std.math.clamp(rr, -127.0, 127.0));
}

fn fq8XbIdx(row: usize, g: usize, part: usize, ms: usize) usize {
    return ((g / 16 * 4 + part) * ms + row) * 16 + g % 16;
}

/// Mirror of fn_gdn_norm_q8 (or fn_gdn_norm when `xq` is null) for rows r0 .. r0 + len - 1.
fn runGdnNorm(ys: []const f32, p: []const u16, norm_w: []const u16, eps: f32, out: []u16, nk: usize, nv: usize, r0: usize, len: usize, xq: ?[]u8, xs: ?[]f32, xb: ?[]u16, ms: usize) void {
    const conv_w = 2 * nk * dk + nv * dk;
    const pw = conv_w + nv * dk + 2 * nv;
    const kv = nv * dk;
    for (0..len) |ri| {
        const r = r0 + ri;
        for (0..nv) |hv| {
            var red: [8]f32 = @splat(0.0);
            for (0..8) |sg| {
                var s_sg: f32 = 0.0;
                for (0..16) |lane| {
                    const y = ys[(r * nv + hv) * dk + sg * 16 + lane];
                    s_sg += y * y;
                }
                red[sg] = s_sg;
            }
            var tot: f32 = 0.0;
            for (red) |rv| tot += rv;
            const rinv = rsqrt(tot / 128.0 + eps);
            var xo: [dk]u16 = undefined;
            for (0..dk) |i| {
                const y = ys[(r * nv + hv) * dk + i];
                const yn = rbf(rbf(y * rinv) * bf(norm_w[i]));
                const z = bf(p[r * pw + conv_w + hv * dk + i]);
                const ob = toBf(rbf(yn * sigmoid(z)));
                out[(r * nv + hv) * dk + i] = ob;
                xo[i] = ob;
            }
            if (xq != null) {
                for (0..4) |sg| {
                    const g = hv * 4 + sg;
                    var amax: f32 = 0.0;
                    var xsum: f32 = 0.0;
                    for (0..32) |k| {
                        const fv = bf(xo[sg * 32 + k]);
                        amax = @max(amax, @abs(fv));
                        xsum += fv;
                    }
                    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    var qk: [32]i32 = undefined;
                    for (0..32) |k| qk[k] = fq8Round(bf(xo[sg * 32 + k]), inv);
                    for (0..32) |sl| xq.?[r * kv + g * 32 + sl] = @bitCast(@as(i8, @intCast(qk[fq8SlotK(sl)])));
                    xs.?[g * ms + r] = amax / 127.0;
                    const x8 = 8.0 * xsum;
                    const hi = toBf(xsum);
                    const h8 = toBf(x8);
                    xb.?[fq8XbIdx(r, g, 0, ms)] = hi;
                    xb.?[fq8XbIdx(r, g, 1, ms)] = toBf(xsum - bf(hi));
                    xb.?[fq8XbIdx(r, g, 2, ms)] = h8;
                    xb.?[fq8XbIdx(r, g, 3, ms)] = toBf(x8 - bf(h8));
                }
            }
        }
    }
}

test "xpu gdn chunk v2: 8-SG parallel Stage 4b (fn_gdn_chunk_prep_v2) bit-exact vs fn_gdn_chunk_prep" {
    const gpa = t.allocator;
    var checked_chunks: usize = 0;
    for ([_]usize{ 32, 64, 65, 127, 128, 193, 512 }) |rows| {
        for (cases[0..2], 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
            const d = try Data.init(gpa, c.nk, c.nv, rows, kind, 0xd2_4b00 + rows * 8 + ci * 2 + @backingInt(kind));
            defer d.deinit(gpa);
            const sc1 = try Scratch.init(gpa, c.nv, rows);
            defer sc1.deinit(gpa);
            const sc2 = try Scratch.init(gpa, c.nv, rows);
            defer sc2.deinit(gpa);
            const nc = ld.gdnChunkCount(rows);
            for (c.heads[0..2]) |hv| {
                for (0..nc) |ch| {
                    prepGroup(&d, sc1, ch, hv);
                    prepGroupV2(&d, sc2, ch, hv);
                    const slot = ch * c.nv + hv;
                    try t.expectEqualSlices(u16, sc1.wt[slot * wt_ch ..][0..wt_ch], sc2.wt[slot * wt_ch ..][0..wt_ch]);
                    try t.expectEqualSlices(u16, sc1.qkt[slot * qkt_ch ..][0..qkt_ch], sc2.qkt[slot * qkt_ch ..][0..qkt_ch]);
                    for (0..ut_ch) |i| {
                        try t.expectEqual(@as(u32, @bitCast(sc1.ut[slot * ut_ch + i])), @as(u32, @bitCast(sc2.ut[slot * ut_ch + i])));
                    }
                    for (0..dv_ch) |i| {
                        try t.expectEqual(@as(u32, @bitCast(sc1.dv[slot * dv_ch + i])), @as(u32, @bitCast(sc2.dv[slot * dv_ch + i])));
                    }
                    checked_chunks += 1;
                }
            }
        };
    }
    std.debug.print("xpu gdn chunk v2 prep_v2: {d} chunks (R=32..512, 35B/125B, realistic+edge) bit-exact vs prep\n", .{checked_chunks});
}

test "xpu gdn chunk v2: sub=256/512 L2 sub-range pipeline matches single-pass R=2048 bit-for-bit (state, conv, ys, gout, q8)" {
    const gpa = t.allocator;
    const pf = @import("xpu_prefill.zig");
    const eps: f32 = 1e-6;

    // Verify L2 scratch shrink: 35B TP1 at cap=2048 drops from 80.5 MiB to 20.125 MiB (sub=512)
    try t.expectEqual(@as(usize, 512), pf.gdnScratchRows(2048));
    const b_sub = st.GdnChunkScratch.bytesFor(32, pf.gdnScratchRows(2048));
    try t.expectEqual(@as(usize, (20 << 20) + (128 << 10)), b_sub.total());

    // Part 1: R = 2048 (35B & 125B, realistic & edge) — single-pass prep+scan vs sub=256 and sub=512 prep_v2+scan
    for (cases[0..2], 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
        const rows: usize = 2048;
        const d = try Data.init(gpa, c.nk, c.nv, rows, kind, 0xd2_2048 + ci * 2 + @backingInt(kind));
        defer d.deinit(gpa);
        const heads = c.heads[0..1];

        const sc_full = try Scratch.init(gpa, c.nv, rows);
        defer sc_full.deinit(gpa);
        const s_full = try gpa.alloc(f32, c.nv * dk * dk);
        defer gpa.free(s_full);
        const y_full = try gpa.alloc(f32, rows * c.nv * dk);
        defer gpa.free(y_full);
        const r_full = try gpa.alloc(f32, rows * c.nv * dk);
        defer gpa.free(r_full);
        @memcpy(s_full, d.s0);

        const nc_full = ld.gdnChunkCount(rows);
        for (heads) |hv| {
            for (0..nc_full) |ch| prepGroup(&d, sc_full, ch, hv);
            for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(&d, sc_full, vt, hv, s_full, y_full, r_full);
        }

        for ([_]usize{ 256, 512 }) |sub| {
            const sc_sub = try Scratch.init(gpa, c.nv, sub);
            defer sc_sub.deinit(gpa);
            const s_cur = try gpa.alloc(f32, c.nv * dk * dk);
            defer gpa.free(s_cur);
            const s_nxt = try gpa.alloc(f32, c.nv * dk * dk);
            defer gpa.free(s_nxt);
            const y_sub = try gpa.alloc(f32, rows * c.nv * dk);
            defer gpa.free(y_sub);
            const r_sub = try gpa.alloc(f32, rows * c.nv * dk);
            defer gpa.free(r_sub);
            @memcpy(s_cur, d.s0);

            var r0: usize = 0;
            while (r0 < rows) : (r0 += sub) {
                const len = @min(sub, rows - r0);
                // Reset scratch to NaN before each sub-range to prove no stale reads across sub-ranges
                @memset(sc_sub.wt, 0x7FC0);
                @memset(sc_sub.ut, nan_f32);
                @memset(sc_sub.qkt, 0x7FC0);
                @memset(sc_sub.dv, nan_f32);
                const sub_d: Data = .{
                    .nk = d.nk,
                    .nv = d.nv,
                    .rows = len,
                    .qn = d.qn[r0 * d.nk * dk ..][0 .. len * d.nk * dk],
                    .kn = d.kn[r0 * d.nk * dk ..][0 .. len * d.nk * dk],
                    .v = d.v[r0 * d.nv * dk ..][0 .. len * d.nv * dk],
                    .gb = d.gb[r0 * d.nv * 2 ..][0 .. len * d.nv * 2],
                    .s0 = if (r0 == 0) s_cur else s_nxt,
                };
                const nc_sub = ld.gdnChunkCount(len);
                for (heads) |hv| {
                    for (0..nc_sub) |ch| prepGroupV2(&sub_d, sc_sub, ch, hv);
                    for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(&sub_d, sc_sub, vt, hv, s_nxt, y_sub[r0 * c.nv * dk ..], r_sub[r0 * c.nv * dk ..]);
                }
            }
            for (heads) |hv| {
                for (0..dk * dk) |i| {
                    const idx = hv * dk * dk + i;
                    try t.expectEqual(@as(u32, @bitCast(s_full[idx])), @as(u32, @bitCast(s_nxt[idx])));
                }
                for (0..rows) |row| for (0..dk) |i| {
                    const idx = (row * c.nv + hv) * dk + i;
                    try t.expectEqual(@as(u32, @bitCast(y_full[idx])), @as(u32, @bitCast(y_sub[idx])));
                    try t.expectEqual(@as(u32, @bitCast(r_full[idx])), @as(u32, @bitCast(r_sub[idx])));
                };
            }
        }
    };

    // Part 2: Full end-to-end front_r0 -> prep_v2 -> scan -> norm_q8 -> shift_window invariant on R = 700 (non-multiple
    // of 512 and 256) and R = 512, testing both 1:2 (35B ratio) and 1:3 (125B ratio) across all heads and full kv width
    for ([_]struct { nk: usize, nv: usize, rows: usize }{
        .{ .nk = 2, .nv = 4, .rows = 700 },
        .{ .nk = 2, .nv = 6, .rows = 512 },
    }) |tc| {
        var rng = Rng{ .s = 0xd2_e2e0 + tc.rows + tc.nv };
        const nk = tc.nk;
        const nv = tc.nv;
        const rows = tc.rows;
        const kv = nv * dk;
        const conv_w = 2 * nk * dk + kv;
        const pw = conv_w + kv + 2 * nv;
        const ms = (rows + 63) / 64 * 64;

        const p_in = try gpa.alloc(u16, rows * pw);
        defer gpa.free(p_in);
        const cs_init = try gpa.alloc(u16, 3 * conv_w);
        defer gpa.free(cs_init);
        const cw = try gpa.alloc(u16, conv_w * 4);
        defer gpa.free(cw);
        const a_log = try gpa.alloc(f32, nv);
        defer gpa.free(a_log);
        const dt_bias = try gpa.alloc(f32, nv);
        defer gpa.free(dt_bias);
        const norm_w = try gpa.alloc(u16, dk);
        defer gpa.free(norm_w);
        const s0 = try gpa.alloc(f32, nv * dk * dk);
        defer gpa.free(s0);

        for (p_in) |*x| x.* = toBf(rng.uniform(-1.5, 1.5));
        for (cs_init) |*x| x.* = toBf(rng.uniform(-1.5, 1.5));
        for (cw) |*x| x.* = toBf(rng.uniform(-0.5, 0.5));
        for (a_log) |*x| x.* = rng.uniform(-2.0, -0.5);
        for (dt_bias) |*x| x.* = rng.uniform(-1.0, 1.0);
        for (norm_w) |*x| x.* = toBf(rng.uniform(0.5, 1.5));
        for (s0) |*x| x.* = rng.uniform(-0.25, 0.25);

        // Reference single-pass
        const qn_ref = try gpa.alloc(f32, rows * nk * dk);
        defer gpa.free(qn_ref);
        const kn_ref = try gpa.alloc(f32, rows * nk * dk);
        defer gpa.free(kn_ref);
        const v_ref = try gpa.alloc(f32, rows * kv);
        defer gpa.free(v_ref);
        const gb_ref = try gpa.alloc(f32, rows * nv * 2);
        defer gpa.free(gb_ref);
        const cs_ref = try gpa.dupe(u16, cs_init);
        defer gpa.free(cs_ref);
        const s_ref = try gpa.alloc(f32, nv * dk * dk);
        defer gpa.free(s_ref);
        const y_ref = try gpa.alloc(f32, rows * kv);
        defer gpa.free(y_ref);
        const raw_ref = try gpa.alloc(f32, rows * kv);
        defer gpa.free(raw_ref);
        const gout_ref = try gpa.alloc(u16, rows * kv);
        defer gpa.free(gout_ref);
        const xq_ref = try gpa.alloc(u8, ms * kv);
        defer gpa.free(xq_ref);
        const xs_ref = try gpa.alloc(f32, (kv / 32) * ms);
        defer gpa.free(xs_ref);
        const xb_ref = try gpa.alloc(u16, ((kv / 32 + 15) / 16) * 4 * ms * 16);
        defer gpa.free(xb_ref);

        runGdnFrontR0(p_in, cs_ref, cw, a_log, dt_bias, qn_ref, kn_ref, v_ref, gb_ref, nk, nv, 0, rows);
        const d_ref: Data = .{ .nk = nk, .nv = nv, .rows = rows, .qn = qn_ref, .kn = kn_ref, .v = v_ref, .gb = gb_ref, .s0 = s0 };
        const sc_ref = try Scratch.init(gpa, nv, rows);
        defer sc_ref.deinit(gpa);
        for (0..nv) |hv| {
            for (0..ld.gdnChunkCount(rows)) |ch| prepGroup(&d_ref, sc_ref, ch, hv);
            for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(&d_ref, sc_ref, vt, hv, s_ref, y_ref, raw_ref);
        }
        runGdnNorm(y_ref, p_in, norm_w, eps, gout_ref, nk, nv, 0, rows, xq_ref, xs_ref, xb_ref, ms);
        try runShiftWindow(cs_ref, p_in, pw, rows, conv_w);

        // Sub-range pipeline (sub = 256 and sub = 512)
        for ([_]usize{ 256, 512 }) |sub| {
            const qn_s = try gpa.alloc(f32, rows * nk * dk);
            defer gpa.free(qn_s);
            const kn_s = try gpa.alloc(f32, rows * nk * dk);
            defer gpa.free(kn_s);
            const v_s = try gpa.alloc(f32, rows * kv);
            defer gpa.free(v_s);
            const gb_s = try gpa.alloc(f32, rows * nv * 2);
            defer gpa.free(gb_s);
            const cs_s = try gpa.dupe(u16, cs_init);
            defer gpa.free(cs_s);
            const s_s = try gpa.alloc(f32, nv * dk * dk);
            defer gpa.free(s_s);
            const y_s = try gpa.alloc(f32, rows * kv);
            defer gpa.free(y_s);
            const raw_s = try gpa.alloc(f32, rows * kv);
            defer gpa.free(raw_s);
            const gout_s = try gpa.alloc(u16, rows * kv);
            defer gpa.free(gout_s);
            const xq_s = try gpa.alloc(u8, ms * kv);
            defer gpa.free(xq_s);
            const xs_s = try gpa.alloc(f32, (kv / 32) * ms);
            defer gpa.free(xs_s);
            const xb_s = try gpa.alloc(u16, ((kv / 32 + 15) / 16) * 4 * ms * 16);
            defer gpa.free(xb_s);
            const sc_s = try Scratch.init(gpa, nv, sub);
            defer sc_s.deinit(gpa);

            var r0: usize = 0;
            while (r0 < rows) : (r0 += sub) {
                const len = @min(sub, rows - r0);
                runGdnFrontR0(p_in, cs_s, cw, a_log, dt_bias, qn_s, kn_s, v_s, gb_s, nk, nv, r0, len);
                const sub_d: Data = .{
                    .nk = nk,
                    .nv = nv,
                    .rows = len,
                    .qn = qn_s[r0 * nk * dk ..][0 .. len * nk * dk],
                    .kn = kn_s[r0 * nk * dk ..][0 .. len * nk * dk],
                    .v = v_s[r0 * kv ..][0 .. len * kv],
                    .gb = gb_s[r0 * nv * 2 ..][0 .. len * nv * 2],
                    .s0 = if (r0 == 0) s0 else s_s,
                };
                for (0..nv) |hv| {
                    for (0..ld.gdnChunkCount(len)) |ch| prepGroupV2(&sub_d, sc_s, ch, hv);
                    for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(&sub_d, sc_s, vt, hv, s_s, y_s[r0 * kv ..], raw_s[r0 * kv ..]);
                }
                runGdnNorm(y_s, p_in, norm_w, eps, gout_s, nk, nv, r0, len, xq_s, xs_s, xb_s, ms);
            }
            try runShiftWindow(cs_s, p_in, pw, rows, conv_w);

            // Exact bit-for-bit parity on state, conv, ys, gout, XQ, XS, XB
            try t.expectEqualSlices(u16, cs_ref, cs_s);
            try t.expectEqualSlices(u16, gout_ref, gout_s);
            for (0..nv * dk * dk) |i| try t.expectEqual(@as(u32, @bitCast(s_ref[i])), @as(u32, @bitCast(s_s[i])));
            for (0..rows * kv) |i| try t.expectEqual(@as(u32, @bitCast(y_ref[i])), @as(u32, @bitCast(y_s[i])));
            for (0..rows) |row| {
                for (0..kv / 32) |g| {
                    try t.expectEqualSlices(u8, xq_ref[row * kv + g * 32 ..][0..32], xq_s[row * kv + g * 32 ..][0..32]);
                    try t.expectEqual(@as(u32, @bitCast(xs_ref[g * ms + row])), @as(u32, @bitCast(xs_s[g * ms + row])));
                    for (0..4) |part| {
                        try t.expectEqual(xb_ref[fq8XbIdx(row, g, part, ms)], xb_s[fq8XbIdx(row, g, part, ms)]);
                    }
                }
            }
        }
    }
    std.debug.print("xpu gdn chunk v2 sub=256/512: R=2048 (35B/125B) + R=512/700 end-to-end (state, conv, ys, gout, q8) bit-exact\n", .{});
}
