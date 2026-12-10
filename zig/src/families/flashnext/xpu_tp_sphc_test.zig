//! Host unit tests for WP-K15c: XPU_TP_SP_HC=1|2 (TP=2 sequence-parallel HC sublayers over posted P2P writes) and
//! XPU_PF_HC_Q8=1. The kernels are mirrored on the host thread by thread from zig/kernels/xpu/flashnext/fn_hc_prefill.cl
//! (fn_hc_rs_*), fn_ctrl_fast.cl (fn_hc_writeback_norm_fast), fn_prefill_fast.cl (fn_act_q8_g32), flashnext.cl
//! (fn_hc_writeback_only) and tp.cl (tp2_allreduce_f32, tp2_push_f32_to_bf16), with the ReduceScatter slicing of
//! tp.zig (rsPlan, spSlice).
const std = @import("std");
const tp = @import("xpu_tp");
const fwd = @import("xpu_forward.zig");
const env = @import("sys").environment;
const t = std.testing;

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// intel_convert_bfloat16_as_ushort: round to nearest even, NaN stays NaN.
fn toBf(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

fn rbf(f: f32) f32 {
    return bf(toBf(f));
}

/// convert_int_rte.
fn rte(x: f32) i32 {
    const fl = @floor(x);
    const d = x - fl;
    const r = if (d < 0.5) fl else if (d > 0.5) fl + 1.0 else if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
    return @intFromFloat(r);
}

fn q8Round(x: f32, inv: f32) i32 {
    return std.math.clamp(rte(x * inv), -127, 127);
}

/// rsqrt on the host: the device's rsqrt is the same instruction in the fused kernel and its reference, so any one
/// function serves both sides of an equivalence.
fn rsqrtH(x: f32) f32 {
    return 1.0 / @sqrt(x);
}

/// The deterministic wg_sum of a 256-thread work-group: 16 sub-group sums, then the 16 in order.
fn wgSum(v: *const [256]f32) f32 {
    var tot: f32 = 0.0;
    for (0..16) |sg| {
        var s: f32 = 0.0;
        for (0..16) |l| s += v[sg * 16 + l];
        tot += s;
    }
    return tot;
}

const Shape = struct {
    d: usize,
    fn wide(s: Shape) usize {
        return 4 * s.d;
    }
    fn groups(s: Shape) usize {
        return s.wide() / 32;
    }
};

const eps: f32 = 1e-6;

/// The element indices thread `lid` owns of one stream row (fn_hc_writeback_norm_fast thread mapping): d = 4 lid .. +3,
/// 1024 + 4 lid .. +3 and, for D = 2560, 2048 + 2 lid, +1. `n` is how many.
fn threadElems(sh: Shape, lid: usize, out: *[10]usize) usize {
    var n: usize = 0;
    for (0..2) |it| for (0..4) |k| {
        out[n] = it * 1024 + 4 * lid + k;
        n += 1;
    };
    if (sh.d > 2048) for (0..2) |k| {
        out[n] = 2048 + 2 * lid + k;
        n += 1;
    };
    return n;
}

/// The writeback + norm of one (row, stream) given the branch of each element (already the summed FP32 branch):
/// fn_hc_writeback_norm_fast / HC_PRE4_BODY / hcrs_wbn_q8 per row (b = rbf(br), h = rbf(fma(b, inj, h)), fma ss,
/// wg_sum, rinv, (h rinv) sc).
fn wbNormRow(sh: Shape, hrow: []u16, nrow: []u16, br: []const f32, inj: f32, srow: []const f32) void {
    var ss: [256]f32 = undefined;
    var hv: [2560]f32 = undefined;
    var idx: [10]usize = undefined;
    for (0..256) |lid| {
        const n = threadElems(sh, lid, &idx);
        var acc: f32 = 0.0;
        for (idx[0..n]) |d| {
            const v = rbf(@mulAdd(f32, rbf(br[d]), inj, bf(hrow[d])));
            hv[d] = v;
            hrow[d] = toBf(v);
            acc = @mulAdd(f32, v, v, acc);
        }
        ss[lid] = acc;
    }
    const rinv = rsqrtH(wgSum(&ss) / @as(f32, @floatFromInt(sh.d)) + eps);
    for (0..sh.d) |d| nrow[d] = toBf((hv[d] * rinv) * srow[d]);
}

/// A quantized activation scratch: XQ [ms][K] int8, XS [G][ms] f32, XB [GT][4][ms][16] bf16.
const Q8 = struct {
    xq: []u8,
    xs: []f32,
    xb: []u16,
    ms: usize,
    k: usize,

    fn init(gpa: std.mem.Allocator, ms: usize, k: usize) !Q8 {
        const g = k / 32;
        const gt = (g + 15) / 16;
        const q: Q8 = .{ .xq = try gpa.alloc(u8, ms * k), .xs = try gpa.alloc(f32, g * ms), .xb = try gpa.alloc(u16, gt * 4 * ms * 16), .ms = ms, .k = k };
        @memset(q.xq, 0xA5);
        @memset(q.xs, -7.0);
        @memset(q.xb, 0xBEEF);
        return q;
    }
    fn deinit(q: Q8, gpa: std.mem.Allocator) void {
        gpa.free(q.xq);
        gpa.free(q.xs);
        gpa.free(q.xb);
    }
    fn xbAt(q: Q8, row: usize, g: usize, part: usize) usize {
        return ((g >> 4) * 4 * q.ms + row) * 16 + part * q.ms * 16 + (g & 15);
    }
};

/// fn_act_q8_g32 (fn_prefill_fast.cl) of one group: sequential amax / xsum, q8_word slot order.
fn actQ8Group(x: *const [32]f32, row: usize, g: usize, q: Q8) void {
    var amax: f32 = 0.0;
    var xsum: f32 = 0.0;
    for (x) |v| {
        amax = @max(amax, @abs(v));
        xsum += v;
    }
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    var qs: [32]i32 = undefined;
    for (0..32) |k| qs[k] = q8Round(x[k], inv);
    const at = row * q.k + g * 32;
    for (0..4) |j| for (0..2) |h| {
        const w: u32 = (@as(u32, @as(u8, @truncate(@as(u32, @bitCast(qs[8 * j + h]))))) |
            (@as(u32, @as(u8, @truncate(@as(u32, @bitCast(qs[8 * j + h + 2]))))) << 8) |
            (@as(u32, @as(u8, @truncate(@as(u32, @bitCast(qs[8 * j + h + 4]))))) << 16) |
            (@as(u32, @as(u8, @truncate(@as(u32, @bitCast(qs[8 * j + h + 6]))))) << 24));
        std.mem.writeInt(u32, q.xq[at + (2 * j + h) * 4 ..][0..4], w, .little);
    };
    q.xs[g * q.ms + row] = amax / 127.0;
    const x8 = 8.0 * xsum;
    const th = toBf(xsum);
    const t8 = toBf(x8);
    q.xb[q.xbAt(row, g, 0)] = th;
    q.xb[q.xbAt(row, g, 1)] = toBf(xsum - bf(th));
    q.xb[q.xbAt(row, g, 2)] = t8;
    q.xb[q.xbAt(row, g, 3)] = toBf(x8 - bf(t8));
}

fn actQ8Rows(norm: []const u16, rows: usize, q: Q8) void {
    for (0..rows) |r| for (0..q.k / 32) |g| {
        var x: [32]f32 = undefined;
        for (0..32) |k| x[k] = bf(norm[r * q.k + g * 32 + k]);
        actQ8Group(&x, r, g, q);
    };
}

/// hcrs_meta: lanes p < 4 write split-xsum part p, p = 4 writes XS.
fn hcrsMeta(p: usize, amax: f32, xsum: f32, row: usize, g: usize, q: Q8) void {
    const x8 = 8.0 * xsum;
    const hi = toBf(xsum);
    const h8 = toBf(x8);
    const v = switch (p) {
        0 => hi,
        1 => toBf(xsum - bf(hi)),
        2 => h8,
        else => toBf(x8 - bf(h8)),
    };
    if (p < 4) q.xb[q.xbAt(row, g, p)] = v;
    if (p == 4) q.xs[g * q.ms + row] = amax / 127.0;
}

fn byteOf(v: i32) u32 {
    return @as(u8, @truncate(@as(u32, @bitCast(v))));
}

/// hcrs_group4: a half sub-group (8 lanes) holds a group, lane m with K 4m .. 4m + 3 (`v[m]`). Lane shuffles as in the
/// kernel: xor-tree amax, xsum over lanes j = 0..7 and their 4 values, word m from lanes (m & 6), (m & 6) + 1.
fn hcrsGroup4(v: *const [8][4]f32, row: usize, g: usize, q: Q8) void {
    var amax: f32 = 0.0;
    for (v) |lv| for (lv) |x| {
        amax = @max(amax, @abs(x));
    };
    var xsum: f32 = 0.0;
    for (0..8) |j| for (0..4) |c| {
        xsum += v[j][c];
    };
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    var pe: [8]u32 = undefined;
    var po: [8]u32 = undefined;
    for (0..8) |m| {
        pe[m] = byteOf(q8Round(v[m][0], inv)) | (byteOf(q8Round(v[m][2], inv)) << 8);
        po[m] = byteOf(q8Round(v[m][1], inv)) | (byteOf(q8Round(v[m][3], inv)) << 8);
    }
    for (0..8) |m| {
        const src = m & 6;
        const w = if (m & 1 == 1) po[src] | (po[src + 1] << 16) else pe[src] | (pe[src + 1] << 16);
        std.mem.writeInt(u32, q.xq[row * q.k + g * 32 + m * 4 ..][0..4], w, .little);
        hcrsMeta(m, amax, xsum, row, g, q);
    }
}

/// hcrs_group2: a sub-group of 16 lanes holds a group, lane l with K 2l, 2l + 1 (`v[l]`).
fn hcrsGroup2(v: *const [16][2]f32, row: usize, g: usize, q: Q8) void {
    var amax: f32 = 0.0;
    for (v) |lv| for (lv) |x| {
        amax = @max(amax, @abs(x));
    };
    var xsum: f32 = 0.0;
    for (0..16) |j| {
        xsum += v[j][0];
        xsum += v[j][1];
    }
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    for (0..16) |lane| {
        const src = 4 * ((lane & 7) >> 1);
        var w: u32 = 0;
        for (0..4) |b| {
            const e = byteOf(q8Round(v[src + b][0], inv));
            const o = byteOf(q8Round(v[src + b][1], inv));
            w |= (if (lane & 1 == 1) o else e) << @intCast(8 * b);
        }
        if (lane < 8) std.mem.writeInt(u32, q.xq[row * q.k + g * 32 + lane * 4 ..][0..4], w, .little);
        hcrsMeta(lane, amax, xsum, row, g, q);
    }
}

/// The quantize half of hcrs_wbn_q8 for one (row, stream) of NORM: thread lid's float4 chunks go to group
/// g0 + (lid >> 3) and g0 + 32 + (lid >> 3), its tail pair to g0 + 64 + (lid >> 4).
fn hcrsQ8Row(sh: Shape, nrow: []const u16, row: usize, s: usize, q: Q8) void {
    const g0 = (s * sh.d) >> 5;
    for (0..2) |it| for (0..32) |gi| {
        var v: [8][4]f32 = undefined;
        for (0..8) |m| for (0..4) |c| {
            const lid = gi * 8 + m;
            v[m][c] = bf(nrow[it * 1024 + 4 * lid + c]);
        };
        hcrsGroup4(&v, row, g0 + it * 32 + gi, q);
    };
    if (sh.d > 2048) for (0..16) |sg| {
        var v: [16][2]f32 = undefined;
        for (0..16) |l| for (0..2) |c| {
            v[l][c] = bf(nrow[2048 + 2 * (sg * 16 + l) + c]);
        };
        hcrsGroup2(&v, row, g0 + 64 + sg, q);
    };
}

const RankBufs = struct { send: []f32, recv_f32: []f32, recv_bf16: []u16 };

/// Rows and data of one test case: the full chunk H, INJ, SCALE and both ranks' FP32 partials.
const Case = struct {
    sh: Shape,
    rows: usize,
    h: []u16,
    inj: []u16,
    scale: []f32,
    part: [2][]f32,

    fn init(gpa: std.mem.Allocator, sh: Shape, rows: usize, seed: u64) !Case {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const c: Case = .{
            .sh = sh,
            .rows = rows,
            .h = try gpa.alloc(u16, rows * sh.wide()),
            .inj = try gpa.alloc(u16, rows * 4),
            .scale = try gpa.alloc(f32, sh.wide()),
            .part = .{ try gpa.alloc(f32, rows * sh.d), try gpa.alloc(f32, rows * sh.d) },
        };
        for (c.h) |*x| x.* = toBf((rnd.float(f32) - 0.5) * 4.0);
        for (c.inj) |*x| x.* = toBf(rnd.float(f32) * 2.0);
        for (c.scale) |*x| x.* = 0.5 + rnd.float(f32);
        for (c.part) |p| for (p) |*x| {
            // wide dynamic range so a BF16 peer half really rounds
            x.* = (rnd.float(f32) - 0.5) * std.math.pow(f32, 2.0, @floatFromInt(rnd.intRangeAtMost(i32, -6, 6)));
        };
        return c;
    }
    fn deinit(c: Case, gpa: std.mem.Allocator) void {
        gpa.free(c.h);
        gpa.free(c.inj);
        gpa.free(c.scale);
        gpa.free(c.part[0]);
        gpa.free(c.part[1]);
    }
};

/// tp.zig reduceScatterPush{F32,Bf16} on the host: each rank pushes rsPlan's slice of its partial into the peer's
/// receive slot (rounded to BF16 by tp2_push_f32_to_bf16 when `bf16`).
fn pushRs(gpa: std.mem.Allocator, c: Case) ![2]RankBufs {
    const pl = tp.rsPlan(c.rows, c.sh.d);
    var out: [2]RankBufs = undefined;
    for (0..2) |r| out[r] = .{ .send = c.part[r], .recv_f32 = try gpa.alloc(f32, pl.push_n[1 - r]), .recv_bf16 = try gpa.alloc(u16, pl.push_n[1 - r]) };
    for (0..2) |r| {
        const src = c.part[r][pl.src_at[r] .. pl.src_at[r] + pl.push_n[r]];
        @memcpy(out[1 - r].recv_f32, src);
        for (src, out[1 - r].recv_bf16) |x, *y| y.* = toBf(x);
    }
    return out;
}

/// fn_hc_rs_wbn_q8_{f32,bf16} on rank `rk`'s slice (H, INJ at the slice; XQ/XS/XB by slice row).
fn fusedRsWbnQ8(c: Case, h: []u16, norm: []u16, rb: RankBufs, rk: usize, bf16_peer: bool, q: Q8) void {
    const sh = c.sh;
    const sl = tp.spSlice(c.rows, rk);
    const mine = rb.send[tp.rsPlan(c.rows, sh.d).mine_at[rk]..];
    const br = std.heap.page_allocator.alloc(f32, sh.d) catch unreachable;
    defer std.heap.page_allocator.free(br);
    for (0..sl.n) |r| {
        for (0..sh.d) |d| {
            const m = mine[r * sh.d + d];
            const p = if (bf16_peer) bf(rb.recv_bf16[r * sh.d + d]) else rb.recv_f32[r * sh.d + d];
            br[d] = tp.spinSum(rk, m, p);
        }
        const gr = sl.row0 + r;
        for (0..4) |s| {
            const at = gr * sh.wide() + s * sh.d;
            wbNormRow(sh, h[at .. at + sh.d], norm[at .. at + sh.d], br, bf(c.inj[gr * 4 + s]), c.scale[s * sh.d .. (s + 1) * sh.d]);
            hcrsQ8Row(sh, norm[at .. at + sh.d], r, s, q);
        }
    }
}

/// tp2_allreduce_f32 + fn_hc_writeback_norm_fast + fn_act_q8_g32 over all rows (the stock TP=2 prefill readout).
fn refAllReduceWbnQ8(c: Case, h: []u16, norm: []u16, q: Q8) void {
    const sh = c.sh;
    for (0..c.rows) |r| {
        var br: [2560]f32 = undefined;
        for (0..sh.d) |d| br[d] = c.part[0][r * sh.d + d] + c.part[1][r * sh.d + d];
        for (0..4) |s| {
            const at = r * sh.wide() + s * sh.d;
            wbNormRow(sh, h[at .. at + sh.d], norm[at .. at + sh.d], br[0..sh.d], bf(c.inj[r * 4 + s]), c.scale[s * sh.d .. (s + 1) * sh.d]);
        }
    }
    actQ8Rows(norm, c.rows, q);
}

fn expectQ8SliceEq(sh: Shape, ref: Q8, got: Q8, row0: usize, n: usize) !void {
    for (0..n) |r| {
        try t.expectEqualSlices(u8, ref.xq[(row0 + r) * ref.k ..][0..ref.k], got.xq[r * got.k ..][0..got.k]);
        for (0..sh.groups()) |g| {
            try t.expectEqual(@as(u32, @bitCast(ref.xs[g * ref.ms + row0 + r])), @as(u32, @bitCast(got.xs[g * got.ms + r])));
            for (0..4) |p| try t.expectEqual(ref.xb[ref.xbAt(row0 + r, g, p)], got.xb[got.xbAt(r, g, p)]);
        }
    }
}

fn roundUp(x: usize, m: usize) usize {
    return (x + m - 1) / m * m;
}

test "XPU_TP_SP_HC: spSlice splits even and odd rows (64, 65, 512, 8191, 8192) into two disjoint covering slices" {
    for ([_]usize{ 2, 3, 64, 65, 512, 8191, 8192 }) |rows| {
        const s0 = tp.spSlice(rows, 0);
        const s1 = tp.spSlice(rows, 1);
        try t.expectEqual(@as(usize, 0), s0.row0);
        try t.expectEqual((rows + 1) / 2, s0.n);
        try t.expectEqual(s0.n, s1.row0);
        try t.expectEqual(rows, s1.row0 + s1.n);
        try t.expect(s0.n >= s1.n and s0.n - s1.n <= 1);
    }
    try t.expectEqual(tp.SpSlice{ .row0 = 0, .n = 32 }, tp.spSlice(64, 0));
    try t.expectEqual(tp.SpSlice{ .row0 = 32, .n = 32 }, tp.spSlice(64, 1));
    try t.expectEqual(tp.SpSlice{ .row0 = 0, .n = 33 }, tp.spSlice(65, 0));
    try t.expectEqual(tp.SpSlice{ .row0 = 33, .n = 32 }, tp.spSlice(65, 1));
    try t.expectEqual(tp.SpSlice{ .row0 = 0, .n = 256 }, tp.spSlice(512, 0));
    try t.expectEqual(tp.SpSlice{ .row0 = 4096, .n = 4095 }, tp.spSlice(8191, 1));
    try t.expectEqual(tp.SpSlice{ .row0 = 4096, .n = 4096 }, tp.spSlice(8192, 1));
}

test "XPU_TP_SP_HC: rsPlan pushes each rank's partial of the peer's rows and keeps its own rows in place" {
    for ([_]usize{ 64, 65, 512, 8191, 8192 }) |rows| for ([_]usize{ 2048, 2560 }) |dims| {
        const pl = tp.rsPlan(rows, dims);
        const s0 = tp.spSlice(rows, 0);
        const s1 = tp.spSlice(rows, 1);
        // rank 0 pushes rows [s1.row0, rows) of its partial; rank 1 rows [0, s0.n)
        try t.expectEqual(s1.row0 * dims, pl.src_at[0]);
        try t.expectEqual(s1.n * dims, pl.push_n[0]);
        try t.expectEqual(@as(usize, 0), pl.src_at[1]);
        try t.expectEqual(s0.n * dims, pl.push_n[1]);
        // own partial of the own slice
        try t.expectEqual(@as(usize, 0), pl.mine_at[0]);
        try t.expectEqual(s1.row0 * dims, pl.mine_at[1]);
        // every push is whole float4s (tp2_push_f32_to_bf16 n4)
        try t.expect(pl.push_n[0] % 4 == 0 and pl.push_n[1] % 4 == 0);
        // PCIe bytes a rank sends: mode 1 FP32 RS + BF16 AG = 3 bytes an element of its peer half (vs 4 + 4 for a
        // full FP32 AllReduce of both halves), mode 2 BF16 RS + BF16 AG = 2 + 2
        try t.expect(pl.push_n[0] * 4 + s0.n * dims * 2 < rows * dims * 4);
    };
}

test "XPU_TP_SP_HC: TpComm.spFits takes rows whose larger slice fits an rs_buf slot" {
    const dims: usize = 2048;
    const max_bytes = 8192 * dims * 4;
    const c: tp.TpComm = .{ .tp = 2, .max_bytes = max_bytes, .rs_cap = roundUp(max_bytes / 2, 4096) };
    try t.expect(c.spFits(64, dims));
    try t.expect(c.spFits(8191, dims));
    try t.expect(c.spFits(8192, dims));
    try t.expect(!c.spFits(8193, dims));
    try t.expect(!c.spFits(1, dims));
    try t.expect(!c.spFits(64, 2050));
    const c1: tp.TpComm = .{ .tp = 1, .max_bytes = max_bytes, .rs_cap = max_bytes };
    try t.expect(!c1.spFits(64, dims));
    // the send slot ring maps a reset step to the same slot (syncAll at MAX_PIPE_STEPS keeps currentSendBuf)
    try t.expectEqual(@as(usize, 0), tp.MAX_PIPE_STEPS % tp.RING_SLOTS);
    // SP_HC=2 local BF16 convert stages into the upper half of rs_buf[r][slot] and DMAs into peer's lower half
    for ([_]usize{ 64, 65, 512, 8191, 8192 }) |rows| {
        const pl = tp.rsPlan(rows, dims);
        try t.expect(pl.push_n[0] * 2 <= c.rs_cap / 2 and pl.push_n[1] * 2 <= c.rs_cap / 2);
    }
}

/// Host mirror of v4 `hc_wbn_q8_pre8` (fn_hc_prefill.cl): WG = FN_D_GROUPS (64/80), 8 rows/WG, single BR load
/// across 4 streams, SLM-staged coalesced XS/XB flush with zeroed XB tail rows for r0 + rr >= R.
fn wbnQ8Pre8Row(sh: Shape, h: []u16, norm: []u16, br_all: []const f32, inj: []const u16, scale: []const f32, rows: usize, q: Q8) void {
    const d_groups = sh.d / 32;
    const nsg = d_groups / 16;
    const wide_gt = sh.groups() / 16;
    const n_blocks = (rows + 7) / 8;
    for (0..n_blocks) |blk| {
        const r0 = blk * 8;
        const n_valid = @min(@as(usize, 8), rows - r0);
        var slm_xs: [320][8]f32 = @splat(@splat(0));
        var slm_xb: [4][20][8][16]u16 = @splat(@splat(@splat(@splat(0))));
        for (0..n_valid) |rr| {
            const r = r0 + rr;
            for (0..4) |s| {
                var sg_sums: [5]f32 = @splat(0);
                var hv: [2560]f32 = undefined;
                for (0..d_groups) |g_loc| {
                    var ss: f32 = 0.0;
                    for (0..32) |k| {
                        const d = g_loc * 32 + k;
                        const at = r * sh.wide() + s * sh.d + d;
                        const v = rbf(@mulAdd(f32, rbf(br_all[r * sh.d + d]), bf(inj[r * 4 + s]), bf(h[at])));
                        hv[d] = v;
                        h[at] = toBf(v);
                        ss = @mulAdd(f32, v, v, ss);
                    }
                    sg_sums[g_loc / 16] += ss;
                }
                var tot: f32 = 0.0;
                for (0..nsg) |i| tot += sg_sums[i];
                const rinv = rsqrtH(tot / @as(f32, @floatFromInt(sh.d)) + eps);
                for (0..d_groups) |g_loc| {
                    var xv: [32]f32 = undefined;
                    var amax: f32 = 0.0;
                    var xsum: f32 = 0.0;
                    for (0..32) |k| {
                        const d = g_loc * 32 + k;
                        const at = r * sh.wide() + s * sh.d + d;
                        const nb = toBf((hv[d] * rinv) * scale[s * sh.d + d]);
                        norm[at] = nb;
                        const nf = bf(nb);
                        xv[k] = nf;
                        amax = @max(amax, @abs(nf));
                        xsum += nf;
                    }
                    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    var qs: [32]i32 = undefined;
                    for (0..32) |k| qs[k] = q8Round(xv[k], inv);
                    const g = s * d_groups + g_loc;
                    const xq_at = r * q.k + g * 32;
                    for (0..4) |j| for (0..2) |hh| {
                        const w: u32 = (@as(u32, @bitCast(qs[8 * j + hh])) & 0xFF) |
                            ((@as(u32, @bitCast(qs[8 * j + hh + 2])) & 0xFF) << 8) |
                            ((@as(u32, @bitCast(qs[8 * j + hh + 4])) & 0xFF) << 16) |
                            ((@as(u32, @bitCast(qs[8 * j + hh + 6])) & 0xFF) << 24);
                        std.mem.writeInt(u32, q.xq[xq_at + (2 * j + hh) * 4 ..][0..4], w, .little);
                    };
                    slm_xs[g][rr] = amax / 127.0;
                    const gt = s * nsg + (g_loc / 16);
                    const lane = g_loc % 16;
                    const x8 = 8.0 * xsum;
                    const xh = toBf(xsum);
                    const x8h = toBf(x8);
                    slm_xb[0][gt][rr][lane] = xh;
                    slm_xb[1][gt][rr][lane] = toBf(xsum - bf(xh));
                    slm_xb[2][gt][rr][lane] = x8h;
                    slm_xb[3][gt][rr][lane] = toBf(x8 - bf(x8h));
                }
            }
        }
        // Coalesced XS flush
        for (0..sh.groups()) |g| for (0..n_valid) |rr| {
            q.xs[g * q.ms + r0 + rr] = slm_xs[g][rr];
        };
        // Coalesced 8-row XB flush (zeroing tail rows rr >= n_valid)
        for (0..wide_gt) |gt| for (0..4) |p| for (0..8) |rr| for (0..16) |lane| {
            const g = gt * 16 + lane;
            q.xb[q.xbAt(r0 + rr, g, p)] = if (rr < n_valid) slm_xb[p][gt][rr][lane] else 0;
        };
    }
}

test "XPU_PF_HC_Q8=1 / XPU_TP_SP_HC: 8-row coalesced hc_wbn_q8_pre8 matches H bit-for-bit, NORM within 1 BF16 ULP, Q8 bit-for-bit on NORM, and zeroes XB tail rows" {
    const gpa = t.allocator;
    for ([_]Shape{ .{ .d = 2048 }, .{ .d = 2560 } }) |sh| for ([_]usize{ 9, 12 }) |rows| {
        const c = try Case.init(gpa, sh, rows, 0xC0A1 + rows + sh.d);
        defer c.deinit(gpa);
        const ms = roundUp(rows, 64);
        const br = try gpa.alloc(f32, rows * sh.d);
        defer gpa.free(br);
        for (br, c.part[0], c.part[1]) |*b, p0, p1| b.* = p0 + p1;
        const h_ref = try gpa.dupe(u16, c.h);
        defer gpa.free(h_ref);
        const n_ref = try gpa.alloc(u16, rows * sh.wide());
        defer gpa.free(n_ref);
        const q_ref = try Q8.init(gpa, ms, sh.wide());
        defer q_ref.deinit(gpa);
        refAllReduceWbnQ8(c, h_ref, n_ref, q_ref);

        const h_got = try gpa.dupe(u16, c.h);
        defer gpa.free(h_got);
        const n_got = try gpa.alloc(u16, rows * sh.wide());
        defer gpa.free(n_got);
        const q_got = try Q8.init(gpa, ms, sh.wide());
        defer q_got.deinit(gpa);
        wbnQ8Pre8Row(sh, h_got, n_got, br, c.inj, c.scale, rows, q_got);

        // H is bit-identical to reference; NORM matches within 1 BF16 ULP (64/80-thread vs 256-thread ss order)
        try t.expectEqualSlices(u16, h_ref, h_got);
        for (n_ref, n_got) |a, b| {
            const diff = if (a >= b) a - b else b - a;
            try t.expect(diff <= 1);
        }
        // Q8 matches fn_act_q8_g32 bit-for-bit on n_got
        const q_chk = try Q8.init(gpa, ms, sh.wide());
        defer q_chk.deinit(gpa);
        actQ8Rows(n_got, rows, q_chk);
        try expectQ8SliceEq(sh, q_chk, q_got, 0, rows);
        // Padding rows [rows, align8(rows)) of XB are cleanly zeroed
        const pad_end = roundUp(rows, 8);
        for (rows..pad_end) |r| for (0..sh.groups()) |g| for (0..4) |p| {
            try t.expectEqual(@as(u16, 0), q_got.xb[q_got.xbAt(r, g, p)]);
        };
    };
}

test "XPU_TP_SP_HC=1: fn_hc_rs_wbn_q8_f32 on each slice equals tp2_allreduce_f32 + fn_hc_writeback_norm_fast + fn_act_q8_g32 bit for bit" {
    const gpa = t.allocator;
    for ([_]Shape{ .{ .d = 2048 }, .{ .d = 2560 } }) |sh| for ([_]usize{ 9, 12 }) |rows| {
        const c = try Case.init(gpa, sh, rows, 0x5EC0 + rows + sh.d);
        defer c.deinit(gpa);
        const ms = roundUp(rows, 64);
        // reference: full rows
        const h_ref = try gpa.dupe(u16, c.h);
        defer gpa.free(h_ref);
        const n_ref = try gpa.alloc(u16, rows * sh.wide());
        defer gpa.free(n_ref);
        const q_ref = try Q8.init(gpa, ms, sh.wide());
        defer q_ref.deinit(gpa);
        refAllReduceWbnQ8(c, h_ref, n_ref, q_ref);
        // sequence-parallel: each rank's slice from the pushed halves
        const rb = try pushRs(gpa, c);
        defer for (rb) |b| {
            gpa.free(b.recv_f32);
            gpa.free(b.recv_bf16);
        };
        for (0..2) |rk| {
            const h_sp = try gpa.dupe(u16, c.h);
            defer gpa.free(h_sp);
            const n_sp = try gpa.alloc(u16, rows * sh.wide());
            defer gpa.free(n_sp);
            const q_sp = try Q8.init(gpa, ms, sh.wide());
            defer q_sp.deinit(gpa);
            fusedRsWbnQ8(c, h_sp, n_sp, rb[rk], rk, false, q_sp);
            const sl = tp.spSlice(rows, rk);
            const lo = sl.row0 * sh.wide();
            const hi = (sl.row0 + sl.n) * sh.wide();
            try t.expectEqualSlices(u16, h_ref[lo..hi], h_sp[lo..hi]);
            try t.expectEqualSlices(u16, n_ref[lo..hi], n_sp[lo..hi]);
            // rows outside the slice stay untouched on this rank
            try t.expectEqualSlices(u16, c.h[0..lo], h_sp[0..lo]);
            try t.expectEqualSlices(u16, c.h[hi..], h_sp[hi..]);
            try expectQ8SliceEq(sh, q_ref, q_sp, sl.row0, sl.n);
        }
    };
}

test "XPU_PF_HC_Q8=1: the fused NORM quantize (hcrs/hq8 group4 + group2) equals fn_act_q8_g32 on the same NORM" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xA8C7);
    const rnd = prng.random();
    for ([_]Shape{ .{ .d = 2048 }, .{ .d = 2560 } }) |sh| {
        const rows = 5;
        const norm = try gpa.alloc(u16, rows * sh.wide());
        defer gpa.free(norm);
        for (norm, 0..) |*x, i| x.* = if (i % 97 == 0) 0 else toBf((rnd.float(f32) - 0.5) * std.math.pow(f32, 2.0, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))));
        // one all-zero group: amax 0 gives inv 0 and q 0 on both sides
        @memset(norm[64..96], 0);
        const q_ref = try Q8.init(gpa, 64, sh.wide());
        defer q_ref.deinit(gpa);
        const q_got = try Q8.init(gpa, 64, sh.wide());
        defer q_got.deinit(gpa);
        actQ8Rows(norm, rows, q_ref);
        for (0..rows) |r| for (0..4) |s| hcrsQ8Row(sh, norm[r * sh.wide() + s * sh.d ..][0..sh.d], r, s, q_got);
        try expectQ8SliceEq(sh, q_ref, q_got, 0, rows);
    }
}

test "XPU_TP_SP_HC=2: fn_hc_rs_wbn_q8_bf16 stays within the BF16 peer-rounding bound of the FP32 reference" {
    const gpa = t.allocator;
    for ([_]Shape{ .{ .d = 2048 }, .{ .d = 2560 } }) |sh| {
        const rows = 7;
        const c = try Case.init(gpa, sh, rows, 0xB16 + sh.d);
        defer c.deinit(gpa);
        const ms: usize = 64;
        const h_ref = try gpa.dupe(u16, c.h);
        defer gpa.free(h_ref);
        const n_ref = try gpa.alloc(u16, rows * sh.wide());
        defer gpa.free(n_ref);
        const q_ref = try Q8.init(gpa, ms, sh.wide());
        defer q_ref.deinit(gpa);
        refAllReduceWbnQ8(c, h_ref, n_ref, q_ref);
        const rb = try pushRs(gpa, c);
        defer for (rb) |b| {
            gpa.free(b.recv_f32);
            gpa.free(b.recv_bf16);
        };
        var differs = false;
        for (0..2) |rk| {
            const h_sp = try gpa.dupe(u16, c.h);
            defer gpa.free(h_sp);
            const n_sp = try gpa.alloc(u16, rows * sh.wide());
            defer gpa.free(n_sp);
            const q_sp = try Q8.init(gpa, ms, sh.wide());
            defer q_sp.deinit(gpa);
            fusedRsWbnQ8(c, h_sp, n_sp, rb[rk], rk, true, q_sp);
            const sl = tp.spSlice(rows, rk);
            for (sl.row0..sl.row0 + sl.n) |r| for (0..4) |s| {
                const inj = @abs(bf(c.inj[r * 4 + s]));
                var nmax: f32 = 0.0;
                for (0..sh.d) |d| nmax = @max(nmax, @abs(bf(n_ref[r * sh.wide() + s * sh.d + d])));
                for (0..sh.d) |d| {
                    const at = r * sh.wide() + s * sh.d + d;
                    const peer = c.part[1 - rk][r * sh.d + d];
                    const sum = @abs(c.part[0][r * sh.d + d] + c.part[1][r * sh.d + d]);
                    // BF16 peer: |dp| <= 2^-9 |p|; the branch and H each round once more to BF16 (<= 2^-8 relative)
                    const bound = inj * (@abs(peer) * 0x1p-8 + sum * 0x1p-7) + @abs(bf(h_ref[at])) * 0x1p-7 + 1e-30;
                    const dh = @abs(bf(h_sp[at]) - bf(h_ref[at]));
                    if (dh > bound) {
                        std.debug.print("H r={d} s={d} d={d}: {e} vs {e} (bound {e})\n", .{ r, s, d, bf(h_sp[at]), bf(h_ref[at]), bound });
                        return error.TestUnexpectedResult;
                    }
                    if (h_sp[at] != h_ref[at]) differs = true;
                    // NORM: within 2^-5 of the row's largest magnitude
                    try t.expect(@abs(bf(n_sp[at]) - bf(n_ref[at])) <= nmax * 0x1p-5);
                }
            };
        }
        // the BF16 push changed some bits (the test exercises the rounding)
        try t.expect(differs);
    }
}

/// fn_hc_writeback_only (flashnext.cl): H = rbf(fma(rbf(br), inj, H)) for every stream.
fn writebackOnly(sh: Shape, h: []u16, br: []const f32, inj: []const u16, rows: usize) void {
    for (0..rows) |r| for (0..sh.d) |d| {
        const b = rbf(br[r * sh.d + d]);
        for (0..4) |s| {
            const at = r * sh.wide() + s * sh.d + d;
            h[at] = toBf(rbf(@mulAdd(f32, b, bf(inj[r * 4 + s]), bf(h[at]))));
        }
    };
}

/// fn_hc_rs_writeback_only_{f32,bf16} on rank `rk`'s slice.
fn fusedRsWritebackOnly(c: Case, h: []u16, rb: RankBufs, rk: usize, bf16_peer: bool) void {
    const sh = c.sh;
    const sl = tp.spSlice(c.rows, rk);
    const mine = rb.send[tp.rsPlan(c.rows, sh.d).mine_at[rk]..];
    for (0..sl.n) |r| for (0..sh.d) |d| {
        const p = if (bf16_peer) bf(rb.recv_bf16[r * sh.d + d]) else rb.recv_f32[r * sh.d + d];
        const b = rbf(tp.spinSum(rk, mine[r * sh.d + d], p));
        const gr = sl.row0 + r;
        for (0..4) |s| {
            const at = gr * sh.wide() + s * sh.d + d;
            h[at] = toBf(rbf(@mulAdd(f32, b, bf(c.inj[gr * 4 + s]), bf(h[at]))));
        }
    };
}

test "XPU_TP_SP_HC: fn_hc_rs_writeback_only_f32 equals tp2_allreduce_f32 + fn_hc_writeback_only; _bf16 equals it on the BF16-rounded peer half" {
    const gpa = t.allocator;
    for ([_]Shape{ .{ .d = 2048 }, .{ .d = 2560 } }) |sh| for ([_]usize{ 64, 65 }) |rows| {
        const c = try Case.init(gpa, sh, rows, 0xF1A + rows);
        defer c.deinit(gpa);
        const rb = try pushRs(gpa, c);
        defer for (rb) |b| {
            gpa.free(b.recv_f32);
            gpa.free(b.recv_bf16);
        };
        // FP32 reference: the summed branch of every row
        const br = try gpa.alloc(f32, rows * sh.d);
        defer gpa.free(br);
        for (br, c.part[0], c.part[1]) |*b, p0, p1| b.* = p0 + p1;
        const h_ref = try gpa.dupe(u16, c.h);
        defer gpa.free(h_ref);
        writebackOnly(sh, h_ref, br, c.inj, rows);
        // BF16 reference: each rank's rows sum its own FP32 partial and the peer's BF16-rounded one
        const br16 = try gpa.alloc(f32, rows * sh.d);
        defer gpa.free(br16);
        for (0..2) |rk| {
            const sl = tp.spSlice(rows, rk);
            for (sl.row0 * sh.d..(sl.row0 + sl.n) * sh.d) |i| br16[i] = tp.spinSum(rk, c.part[rk][i], bf(toBf(c.part[1 - rk][i])));
        }
        const h_ref16 = try gpa.dupe(u16, c.h);
        defer gpa.free(h_ref16);
        writebackOnly(sh, h_ref16, br16, c.inj, rows);
        for ([_]bool{ false, true }) |b16| {
            // both ranks write their slices into one H: the union is every row
            const h_sp = try gpa.dupe(u16, c.h);
            defer gpa.free(h_sp);
            for (0..2) |rk| fusedRsWritebackOnly(c, h_sp, rb[rk], rk, b16);
            try t.expectEqualSlices(u16, if (b16) h_ref16 else h_ref, h_sp);
        }
        // the last row (row rows - 1, rank 1's) is what spFinish broadcasts into rank 0's last_streams
        try t.expect(tp.spSlice(rows, 1).row0 + tp.spSlice(rows, 1).n - 1 == rows - 1);
    };
}

test "XPU_TP_SP_HC: tp2_push_f32_to_bf16 rounds to nearest even like intel_convert_bfloat16_as_ushort" {
    try t.expectEqual(@as(u16, 0x3F80), toBf(1.0));
    try t.expectEqual(@as(u16, 0x3F80), toBf(@bitCast(@as(u32, 0x3F80_8000)))); // tie, even stays
    try t.expectEqual(@as(u16, 0x3F82), toBf(@bitCast(@as(u32, 0x3F81_8000)))); // tie, odd rounds up
    try t.expectEqual(@as(u16, 0x3F81), toBf(@bitCast(@as(u32, 0x3F80_8001))));
    try t.expect(std.math.isNan(bf(toBf(std.math.nan(f32)))));
}

fn conds(mode: u8, tp_n: usize, rows: usize, graph_rec: bool, sps: bool, lm: fwd.LogitsMode, taps_ok: bool) fwd.SpHcConds {
    return .{ .mode = mode, .tp = tp_n, .rows = rows, .graph_rec = graph_rec, .save_prompt_streams = sps, .logits_mode = lm, .taps_ok = taps_ok, .kernels = true, .fits = true };
}

test "XPU_TP_SP_HC: spHcEligible guard matrix (tp, rows, graph, saved streams, logits mode, drafter tap)" {
    for ([_]u8{ 0, 1, 2 }) |mode| for ([_]usize{ 1, 2 }) |tp_n| for ([_]usize{ 16, 48, 64, 8192 }) |rows| for ([_]bool{ false, true }) |g| for ([_]bool{ false, true }) |sps| for ([_]fwd.LogitsMode{ .none, .last, .all }) |lm| for ([_]bool{ true, false }) |tap_mixed| {
        const want = mode > 0 and tp_n == 2 and rows >= 64 and !g and !sps and lm != .all and tap_mixed;
        try t.expectEqual(want, fwd.spHcEligibleArgs(conds(mode, tp_n, rows, g, sps, lm, tap_mixed)));
    };
    // the base case runs; each single guard turns it off
    try t.expect(fwd.spHcEligibleArgs(conds(1, 2, 8192, false, false, .last, true)));
    try t.expect(fwd.spHcEligibleArgs(conds(2, 2, 64, false, false, .none, true)));
    try t.expect(!fwd.spHcEligibleArgs(conds(1, 2, 63, false, false, .last, true)));
    try t.expect(!fwd.spHcEligibleArgs(conds(1, 2, 8192, false, false, .all, true)));
    var no_k = conds(1, 2, 8192, false, false, .last, true);
    no_k.kernels = false;
    try t.expect(!fwd.spHcEligibleArgs(no_k));
    var no_fit = conds(1, 2, 8192, false, false, .last, true);
    no_fit.fits = false;
    try t.expect(!fwd.spHcEligibleArgs(no_fit));
    try t.expectEqual(@as(usize, 64), fwd.sp_hc_min_rows);
}

test "XPU_PF_HC_Q8 and XPU_TP_SP_HC environment parsing" {
    try t.expect(!try env.value(bool, "XPU_PF_HC_Q8", null, false));
    try t.expect(try env.value(bool, "XPU_PF_HC_Q8", "1", false));
    try t.expect(!try env.value(bool, "XPU_PF_HC_Q8", "0", false));
    try t.expectError(error.InvalidEnvironment, env.parse("XPU_PF_HC_Q8", "2"));
    try t.expectEqual(@as(u32, 0), try env.value(u32, "XPU_TP_SP_HC", null, 0));
    try t.expectEqual(@as(u32, 1), try env.value(u32, "XPU_TP_SP_HC", "1", 0));
    try t.expectEqual(@as(u32, 2), try env.value(u32, "XPU_TP_SP_HC", "2", 0));
    try t.expectError(error.InvalidEnvironment, env.parse("XPU_TP_SP_HC", "3"));
    try t.expectError(error.InvalidEnvironment, env.parse("XPU_TP_SP_HC", "bf16"));
}
