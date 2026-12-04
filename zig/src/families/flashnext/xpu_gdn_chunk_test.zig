//! Host checks of the XPU_GDN_CHUNK=1 chunked-WY Gated DeltaNet prefill (zig/kernels/xpu/flashnext/fn_gdn_chunk.cl)
//! against fn_gdn_rows (fn_mixers.cl), on CPU mirrors of the three kernels:
//! - fn_gdn_chunk_prep and fn_gdn_chunk_scan run work-group by work-group, sub-group by sub-group and lane by lane,
//!   with the kernels' index math, DPAS tile layouts, SLM layouts and scratch layouts (GdnChunkScratch.bytesFor
//!   sizes the scratch). Each phase between two barriers runs whole before the next one. SLM and the scratch start
//!   as NaN, so a read of a slot that no phase wrote shows up as a NaN in the result.
//! - DPAS adds the bf16 x bf16 products (exact in f32) in K order to the f32 accumulator.
//! - H enters W H and (gamma . Q) H as 1-pass bf16(H), as in the kernel. `h_split` runs the 2-pass split H
//!   (hi = bf16(H), lo = bf16(H - hi)) that the kernel does not use, for the R = 2048 comparison.
//! - fn_gdn_rows: one sub-group per 8 V-rows, lane-order sub-group sums, FP_CONTRACT OFF (as xpu_fuse_test.zig).
//! Cases: R = 32, 64, 65, 127, 128, 193, 512, 2048; nk 16 / nv 32 (35B), nk 16 / nv 48 (125B) and the TP2 and TP4
//! shards of both; realistic rows (L2-normalized q and k with a shared key direction, bf16 v and beta, decays in
//! (0.67, 1), a non-zero state) and edge rows (g = 0 mid-chunk, g = 1e-35, whole chunks of g = 1, beta = 0, beta = 1).
//! Acceptance (WP-K8b): ys max_abs_err <= 2e-3, median and p99 <= 5e-4, cosine >= 0.99999; state max_abs_err <= 2e-3,
//! rel_l2_err <= 1e-3; no NaN or Inf. The R = 2048 case also reports the 2-pass split H next to the kernel's 1-pass H.
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const ops = @import("xpu_ops.zig");

const ck = ld.gdn_chunk_rows;
const dk: usize = 128;
const ms: usize = 65; // SLM row stride of the 64 x 64 matrix (MS)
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

/// Mirror of fn_gdn_chunk_prep, work-group (c, hv): threads t = 16 sg + lane.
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
    var mat: [ck * ms]f32 = @splat(nan_f32);
    var gs: [ck]f32 = @splat(nan_f32);
    var bs: [ck]f32 = @splat(nan_f32);
    var cs: [ck]f32 = @splat(nan_f32);

    // 1. decay and beta
    for (0..ck) |th| {
        gs[th] = if (th < m) d.gb[((r0 + th) * nv + hv) * 2 + 0] else 1.0;
        bs[th] = if (th < m) d.gb[((r0 + th) * nv + hv) * 2 + 1] else 0.0;
    }
    // 2. column th of D, D[63][th], gamma_th, beta_th gamma_th
    for (0..ck) |th| {
        var dd: f32 = 1.0;
        mat[th * ms + th] = 1.0;
        for (th + 1..ck) |i| {
            dd = dd * gs[i];
            mat[i * ms + th] = dd;
        }
        dv[ck + th] = if (th < m) dd else 0.0;
        var p = gs[0];
        for (1..th + 1) |i| p = p * gs[i];
        dv[th] = p;
        cs[th] = bs[th] * p;
    }
    // 3. K K^T and Q K^T, row tiles {sg, 7 - sg}, column tiles tj <= ti / 2
    for (0..4) |sg| for (0..2) |w| {
        const ti = if (w == 0) sg else 7 - sg;
        for (0..ti / 2 + 1) |tj| {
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
                        const i = ti * 8 + r;
                        const kx = if (i < m) kh[i * qs + kc * 16 + lane] else 0.0;
                        const qx = if (i < m) qh[i * qs + kc * 16 + lane] else 0.0;
                        akh[r][lane] = toBf(kx);
                        akl[r][lane] = loBf(kx, akh[r][lane]);
                        aqh[r][lane] = toBf(qx);
                        aql[r][lane] = loBf(qx, aqh[r][lane]);
                    }
                    const j = tj * 16 + lane;
                    var kr: [16]f32 = @splat(0.0);
                    if (j < m) kr = kh[j * qs + kc * 16 ..][0..16].*;
                    for (0..8) |p| {
                        bh[p][lane] = hi2(kr[2 * p], kr[2 * p + 1]);
                        bl[p][lane] = lo2(kr[2 * p], kr[2 * p + 1]);
                    }
                }
                const bhx = expandB(&bh);
                const blx = expandB(&bl);
                dpas3(&kk, &akh, &akl, &bhx, &blx);
                dpas3(&qk, &aqh, &aql, &bhx, &blx);
            }
            var oh: ATile = undefined;
            var ol: ATile = undefined;
            for (0..16) |lane| for (0..8) |r| {
                const i = ti * 8 + r;
                const j = tj * 16 + lane;
                const dij = if (j <= i) mat[i * ms + j] else 0.0;
                const l = if (j < i and i < m) (bs[i] * dij) * kk[r][lane] else 0.0;
                const a = if (j <= i and i < m) dij * qk[r][lane] else 0.0;
                mat[i * ms + j] = l;
                oh[r][lane] = toBf(a);
                ol[r][lane] = loBf(a, oh[r][lane]);
            };
            const qt = sc.qkt[ch * qkt_ch + (ti * 4 + tj) * 256 ..];
            writeA(qt[0..128], &oh);
            writeA(qt[128..256], &ol);
        }
    };
    // 4. T = (I + L)^-1, column th by thread th, T[i][th] at mat[th * ms + i]
    for (0..ck) |th| {
        const j0 = (th / 16) * 16;
        var i = j0 + 1;
        while (i < m) : (i += 1) {
            var x: f32 = 0.0;
            for (j0..i) |p| {
                const tp: f32 = if (p > th) mat[th * ms + p] else if (p == th) 1.0 else 0.0;
                x = @mulAdd(f32, mat[i * ms + p], tp, x);
            }
            if (i > th) mat[th * ms + i] = -x;
        }
    }
    // 5. W = T diag(beta gamma) K and U = T diag(beta) V, row tiles {sg, 7 - sg}
    for (0..4) |sg| for (0..2) |w| {
        const ti = if (w == 0) sg else 7 - sg;
        for (0..dk / 16) |dt| {
            var wa = acc_zero;
            var ua = acc_zero;
            for (0..ti / 2 + 1) |q| {
                var awh: ATile = undefined;
                var awl: ATile = undefined;
                var auh: ATile = undefined;
                var aul: ATile = undefined;
                var bkh: BTile = undefined;
                var bkl: BTile = undefined;
                var bvh: BTile = undefined;
                var bvl: BTile = undefined;
                for (0..16) |lane| {
                    const p = q * 16 + lane;
                    for (0..8) |r| {
                        const i = ti * 8 + r;
                        const tv: f32 = if (i >= m) 0.0 else if (i == p) 1.0 else if (i > p) mat[p * ms + i] else 0.0;
                        const xw = tv * cs[p];
                        const xu = tv * bs[p];
                        awh[r][lane] = toBf(xw);
                        awl[r][lane] = loBf(xw, awh[r][lane]);
                        auh[r][lane] = toBf(xu);
                        aul[r][lane] = loBf(xu, auh[r][lane]);
                    }
                    for (0..8) |pp| {
                        const p0 = q * 16 + 2 * pp;
                        const k0 = if (p0 < m) kh[p0 * qs + dt * 16 + lane] else 0.0;
                        const k1 = if (p0 + 1 < m) kh[(p0 + 1) * qs + dt * 16 + lane] else 0.0;
                        const v0 = if (p0 < m) vh[p0 * vs + dt * 16 + lane] else 0.0;
                        const v1 = if (p0 + 1 < m) vh[(p0 + 1) * vs + dt * 16 + lane] else 0.0;
                        bkh[pp][lane] = hi2(k0, k1);
                        bkl[pp][lane] = lo2(k0, k1);
                        bvh[pp][lane] = hi2(v0, v1);
                        bvl[pp][lane] = lo2(v0, v1);
                    }
                }
                dpas3(&wa, &awh, &awl, &expandB(&bkh), &expandB(&bkl));
                dpas3(&ua, &auh, &aul, &expandB(&bvh), &expandB(&bvl));
            }
            var oh: ATile = undefined;
            var ol: ATile = undefined;
            for (0..16) |lane| for (0..8) |r| {
                oh[r][lane] = toBf(wa[r][lane]);
                ol[r][lane] = loBf(wa[r][lane], oh[r][lane]);
                sc.ut[ch * ut_ch + (ti * 8 + r) * dk + dt * 16 + lane] = ua[r][lane];
            };
            const wt = sc.wt[ch * wt_ch + (ti * 8 + dt) * 256 ..];
            writeA(wt[0..128], &oh);
            writeA(wt[128..256], &ol);
        }
    };
}

/// pack_h: sub-group sg's H rows (h[u][r] = row 16 sg + 8 u + r) as the bf16 B tile of K tile sg in `hi`. `lo` gets
/// the lo parts of the 2-pass split H (mirror only).
fn packH(h: *const [2]Acc, hi: []u32, lo: []u32) void {
    for (0..4) |p| for (0..16) |lane| {
        hi[p * 16 + lane] = hi2(h[0][2 * p][lane], h[0][2 * p + 1][lane]);
        hi[(4 + p) * 16 + lane] = hi2(h[1][2 * p][lane], h[1][2 * p + 1][lane]);
        lo[p * 16 + lane] = lo2(h[0][2 * p][lane], h[0][2 * p + 1][lane]);
        lo[(4 + p) * 16 + lane] = lo2(h[1][2 * p][lane], h[1][2 * p + 1][lane]);
    };
}

/// A split, B = H: the kernel's DPAS2 (al * bh, then ah * bh) on bf16(H), or with `h_split` the 2-pass DPAS3.
fn dpasH(acc: *Acc, ah: *const ATile, al: *const ATile, h: *const [2]BRows, h_split: bool) void {
    if (h_split) return dpas3(acc, ah, al, &h[0], &h[1]);
    dpas(acc, al, &h[0]);
    dpas(acc, ah, &h[0]);
}

/// Mirror of fn_gdn_chunk_scan, work-group (vt, hv): sub-groups sg = 0 .. 7, H rows 16 sg + 8 u + r in h[sg][u][r].
/// `raw` gets the f32 readout before its bf16 rounding.
fn scanGroup(d: *const Data, sc: Scratch, vt: usize, hv: usize, s_out: []f32, ys: []f32, raw: []f32, h_split: bool) void {
    const nk = d.nk;
    const nv = d.nv;
    const hk = hv / (nv / nk);
    const v0 = vt * 16;
    const qs = nk * dk;
    var hb: [2 * 8 * 128]u32 = @splat(0xFFFF_FFFF);
    var hl: [2 * 8 * 128]u32 = @splat(0xFFFF_FFFF); // the lo parts of the 2-pass split H (not in the kernel)
    var db: [4 * 2 * 128]u32 = @splat(0xFFFF_FFFF);
    var h: [8][2]Acc = undefined;
    for (0..8) |sg| for (0..16) |lane| {
        const sat = hv * dk * dk + (v0 + lane) * dk + sg * 16;
        for (0..8) |r| {
            h[sg][0][r][lane] = d.s0[sat + r];
            h[sg][1][r][lane] = d.s0[sat + 8 + r];
        }
    };
    for (0..8) |sg| packH(&h[sg], hb[sg * 128 ..][0..128], hl[sg * 128 ..][0..128]);

    const nc = (d.rows + ck - 1) / ck;
    for (0..nc) |c| {
        const buf = c & 1;
        const r0 = c * ck;
        const m = @min(ck, d.rows - r0);
        const ch = c * nv + hv;
        const qh = d.qn[(r0 * nk + hk) * dk ..];
        const kh = d.kn[(r0 * nk + hk) * dk ..];
        const dv = sc.dv[ch * dv_ch ..][0..dv_ch];
        const hcur = hb[buf * 1024 ..][0..1024];
        const lcur = hl[buf * 1024 ..][0..1024];
        // the SLM H tiles do not change until the next barrier: read them once for every sub-group
        var hx: [8][2]BRows = undefined;
        for (0..8) |kc| for (0..2) |pl| {
            hx[kc][pl] = readB((if (pl == 0) hcur else lcur)[kc * 128 ..][0..128]);
        };
        // 1. Delta = U - W H, rows 8 sg + r
        for (0..8) |sg| {
            var acc = acc_zero;
            for (0..8) |kc| {
                const wt = sc.wt[ch * wt_ch + (sg * 8 + kc) * 256 ..];
                const ah = readA(wt[0..128]);
                const al = readA(wt[128..256]);
                dpasH(&acc, &ah, &al, &hx[kc], h_split);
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
            // 2. Y = (gamma . Q) H + QKc Delta, rows 8 sg + r
            var y = acc_zero;
            for (0..8) |kc| {
                var ah: ATile = undefined;
                var al: ATile = undefined;
                for (0..8) |r| for (0..16) |lane| {
                    const i = sg * 8 + r;
                    const x = if (i < m) dv[i] * qh[i * qs + kc * 16 + lane] else 0.0;
                    ah[r][lane] = toBf(x);
                    al[r][lane] = loBf(x, ah[r][lane]);
                };
                dpasH(&y, &ah, &al, &hx[kc], h_split);
            }
            for (0..sg / 2 + 1) |jj| {
                const qt = sc.qkt[ch * qkt_ch + (sg * 4 + jj) * 256 ..];
                const ah = readA(qt[0..128]);
                const al = readA(qt[128..256]);
                dpas3(&y, &ah, &al, &dx[jj][0], &dx[jj][1]);
            }
            for (0..8) |r| for (0..16) |lane| {
                const i = sg * 8 + r;
                if (i < m) {
                    raw[((r0 + i) * nv + hv) * dk + v0 + lane] = y[r][lane];
                    ys[((r0 + i) * nv + hv) * dk + v0 + lane] = rbf(y[r][lane]);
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
                    var kx: [16]f32 = @splat(0.0);
                    if (j < m) kx = kh[j * qs + sg * 16 ..][0..16].*;
                    for (0..8) |r| {
                        const x0 = de * kx[r];
                        const x1 = de * kx[8 + r];
                        a0h[r][lane] = toBf(x0);
                        a0l[r][lane] = loBf(x0, a0h[r][lane]);
                        a1h[r][lane] = toBf(x1);
                        a1l[r][lane] = loBf(x1, a1h[r][lane]);
                    }
                }
                dpas3(&hn[0], &a0h, &a0l, &dx[jj][0], &dx[jj][1]);
                dpas3(&hn[1], &a1h, &a1l, &dx[jj][0], &dx[jj][1]);
            }
            h[sg] = hn;
            packH(&h[sg], hb[(buf ^ 1) * 1024 + sg * 128 ..][0..128], hl[(buf ^ 1) * 1024 + sg * 128 ..][0..128]);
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
fn runCase(gpa: std.mem.Allocator, d: *const Data, heads: []const usize, h_split: bool) !Err {
    const ref = try Outs.init(gpa, d);
    defer ref.deinit(gpa);
    const got = try Outs.init(gpa, d);
    defer got.deinit(gpa);
    for (heads) |hv| gdnRowsRef(d, hv, ref.s, ref.ys, ref.raw);
    const sc = try Scratch.init(gpa, d.nv, d.rows);
    defer sc.deinit(gpa);
    for (0..ld.gdnChunkCount(d.rows)) |c| for (heads) |hv| prepGroup(d, sc, c, hv);
    for (heads) |hv| for (0..ld.gdn_chunk_vtiles) |vt| scanGroup(d, sc, vt, hv, got.s, got.ys, got.raw, h_split);
    return compare(gpa, d, heads, ref, got);
}

fn report(tag: []const u8, c: Case, rows: usize, kind: Kind, h_split: bool, e: Err) void {
    std.debug.print("xpu gdn chunk {s} nk={d} nv={d} R={d} {s} H={s}: ys max_abs_err={e:.3} median={e:.3} p99={e:.3} cos={d:.9} (f32 before rbf: {e:.3}); state max_abs_err={e:.3} rel_l2_err={e:.3}; nonfinite={d}\n", .{
        tag, c.nk, c.nv, rows, @tagName(kind), if (h_split) "2-pass" else "1-pass", e.ys_max, e.ys_median, e.ys_p99, e.ys_cos, e.raw_max, e.st_max, e.st_rel_l2, e.nonfinite,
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
            const e = try runCase(gpa, &d, c.heads, false);
            if (rows >= 512 or !e.within()) report("prep+scan", c, rows, kind, false, e);
            try t.expect(e.within());
        };
    }
}

test "xpu gdn chunk: R = 2048 with 1-pass bf16 H within the WP-K8b tolerance of fn_gdn_rows (2-pass split H reported)" {
    const gpa = t.allocator;
    for (cases[0..2], 0..) |c, ci| for ([_]Kind{ .realistic, .edge }) |kind| {
        const d = try Data.init(gpa, c.nk, c.nv, 2048, kind, 0x2048_8b + ci * 2 + @backingInt(kind));
        defer d.deinit(gpa);
        const heads = c.heads[0..2];
        const cs: Case = .{ .nk = c.nk, .nv = c.nv, .heads = heads };
        const e = try runCase(gpa, &d, heads, false);
        report("R2048", cs, 2048, kind, false, e);
        try t.expect(e.within());
        if (kind == .realistic) {
            const e2 = try runCase(gpa, &d, heads, true);
            report("R2048", cs, 2048, kind, true, e2);
            try t.expect(e2.within());
        }
    };
}
