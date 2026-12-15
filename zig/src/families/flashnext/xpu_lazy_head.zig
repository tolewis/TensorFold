//! DCBD Stage 5 (`XPU_LAZY_HEAD=1`): Certified lossless Xe2 XMX 2-bit MSB sketch + sparse Q4-G32
//! rescore for greedy TP=1 LM-head argmax passes (`fn_lazy_head.cl`).
//!
//! Builds a 16-column Xe2 DPAS 2-bit MSB sketch (`q2 = q4 >> 2`, midpoint `4*q2 + 1.5`) directly from
//! TensorFold's tile-packed `Q4` layout (`[nb_total, groups, 4, 16]`), precomputing exact BF16-rounded
//! `(sc_q2, bi_q2)` pairs and upward-padded Cauchy-Schwarz error L2 bounds `err_l2[v]`.
//! All 5 device kernels execute with static grids and zero host syncs, so `XPU_LAZY_HEAD=1` records
//! cleanly inside `XPU_L0_GRAPH=1` single-slot and `XPU_MULTISLOT=1` command lists.
const std = @import("std");
const q4f = @import("xpu_q4fast.zig");

pub const max_supported_rows: usize = 48;
pub const scan_ks: usize = 4;
pub const filter_wgs_x: u32 = 64;
pub const rescore_wgs_x: u32 = 256;

pub fn bfVal(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn rbf(f: f32) f32 {
    return bfVal(toBf(f));
}

pub fn floatToOrd(f: f32) u32 {
    const u: u32 = @bitCast(f);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

pub fn ordToFloat(o: u32) f32 {
    const u: u32 = if ((o & 0x8000_0000) != 0) (o & 0x7FFF_FFFF) else ~o;
    return @bitCast(u);
}

/// Mirrors `q2_pair` in `fn_lazy_head.cl`: unpacks 2-bit pair `(K = 2*p, 2*p+1)` into BF16 `(128 + q2_even, 128 + q2_odd)`.
pub fn q2PairBits(w: u32, p: u5) u32 {
    const b = w >> (@as(u5, 4) * p);
    return ((b & 0x03) | ((b & 0x0C) << 14)) | 0x4300_4300;
}

pub const HostSketch = struct {
    w_q2: []u32, // [nb_total * groups * 32] u32 ([nb_total, groups, 2, 16])
    sb_q2: []u32, // [nb_total * groups * 16] u32 (low16 = sc_q2_bf16, high16 = bi_q2_bf16)
    err_l2: []f32, // [nb_total * 16] f32
    nb_total: usize,
    groups: usize,
    n: usize,
    k: usize,

    pub fn deinit(self: *HostSketch, gpa: std.mem.Allocator) void {
        gpa.free(self.w_q2);
        gpa.free(self.sb_q2);
        gpa.free(self.err_l2);
        self.* = undefined;
    }

    pub fn deviceBytes(self: HostSketch, max_rows: usize) usize {
        return self.w_q2.len * 4 +
            self.sb_q2.len * 4 +
            self.err_l2.len * 4 +
            max_rows * 4 * 3 +
            max_rows * self.nb_total * 4 * 2 +
            max_rows * rescore_wgs_x * 4 * 2;
    }
};

/// Builds the certified 2-bit MSB sketch directly from TensorFold's 16-column DPAS tile-packed Q4 arrays:
/// `w_packed`: `[nb_total * groups * 64]` u32 (`4` words x `16` lanes per tile-group),
/// `s_packed`, `b_packed`: `[nb_total * groups * 16]` u16 (`16` lanes per tile-group).
pub fn buildSketchFromPackedQ4(
    gpa: std.mem.Allocator,
    w_packed: []const u32,
    s_packed: []const u16,
    b_packed: []const u16,
    n: usize,
    k: usize,
) !HostSketch {
    if (n == 0 or k == 0 or (k % (32 * scan_ks)) != 0) return error.UnsupportedLazyHeadShape;
    const groups = k / 32;
    const nb_total = (n + 15) / 16;
    if (w_packed.len < nb_total * groups * 64 or
        s_packed.len < nb_total * groups * 16 or
        b_packed.len < nb_total * groups * 16)
    {
        return error.PackedQ4BufferTooSmall;
    }

    const w_q2 = try gpa.alloc(u32, nb_total * groups * 32);
    errdefer gpa.free(w_q2);
    const sb_q2 = try gpa.alloc(u32, nb_total * groups * 16);
    errdefer gpa.free(sb_q2);
    const err_l2 = try gpa.alloc(f32, nb_total * 16);
    errdefer gpa.free(err_l2);
    @memset(err_l2, 0.0);

    for (0..nb_total) |nb| {
        var err_sq: [16]f64 = @splat(0.0);
        var w_sq: [16]f64 = @splat(0.0);

        for (0..groups) |g| {
            const tg = nb * groups + g;
            const wp = w_packed[tg * 64 ..][0..64];
            const sp = s_packed[tg * 16 ..][0..16];
            const bp = b_packed[tg * 16 ..][0..16];
            const q2p = w_q2[tg * 32 ..][0..32];
            const sbp = sb_q2[tg * 16 ..][0..16];

            for (0..16) |lane| {
                const col = nb * 16 + lane;
                if (col >= n) {
                    q2p[0 + lane] = 0;
                    q2p[16 + lane] = 0;
                    sbp[lane] = 0;
                    continue;
                }

                const sc = bfVal(sp[lane]);
                const bi = bfVal(bp[lane]);
                const sc_q2_bits = toBf(4.0 * sc);
                const bi_q2_bits = toBf(@mulAdd(f32, 1.5, sc, bi));
                const sc_q2 = bfVal(sc_q2_bits);
                const bi_q2 = bfVal(bi_q2_bits);
                sbp[lane] = (@as(u32, bi_q2_bits) << 16) | @as(u32, sc_q2_bits);

                var lo_word: u32 = 0;
                var hi_word: u32 = 0;

                for (0..4) |u| {
                    const w32 = wp[u * 16 + lane];
                    for (0..8) |p| {
                        const c = u * 8 + p;
                        const q4: u32 = (w32 >> @intCast(4 * p)) & 0xF;
                        const q2: u32 = q4 >> 2;
                        if (c < 16) {
                            lo_word |= q2 << @intCast(2 * c);
                        } else {
                            hi_word |= q2 << @intCast(2 * (c - 16));
                        }
                        const w_exact = @mulAdd(f32, @floatFromInt(q4), sc, bi);
                        const w_hat = @mulAdd(f32, @floatFromInt(q2), sc_q2, bi_q2);
                        const diff: f64 = @as(f64, w_exact) - @as(f64, w_hat);
                        err_sq[lane] += diff * diff;
                        w_sq[lane] += @as(f64, w_exact) * @as(f64, w_exact);
                    }
                }
                q2p[0 + lane] = lo_word;
                q2p[16 + lane] = hi_word;
            }
        }

        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col < n) {
                err_l2[col] = @floatCast(@sqrt(err_sq[lane]) * 1.004 + @sqrt(w_sq[lane]) * 1.0e-4 + 1.0e-5);
            } else {
                err_l2[col] = 0.0;
            }
        }
    }

    return .{
        .w_q2 = w_q2,
        .sb_q2 = sb_q2,
        .err_l2 = err_l2,
        .nb_total = nb_total,
        .groups = groups,
        .n = n,
        .k = k,
    };
}

/// Pure-CPU reference matching `fn_qmv1_bf16_fast` (`ks == 1`) + `logits_part` / `logits_best` bit for bit.
pub fn cpuExactQ4FastArgmax(
    w_packed: []const u32,
    s_packed: []const u16,
    b_packed: []const u16,
    x_bf16: []const u16,
    n: usize,
    k: usize,
) u32 {
    const groups = k / 32;
    const nb_total = (n + 15) / 16;
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var have = false;

    for (0..nb_total) |nb| {
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col >= n) continue;
            var q: f32 = 0.0;
            for (0..groups) |g| {
                const tg = nb * groups + g;
                const sc = bfVal(s_packed[tg * 16 + lane]);
                const bi_adj = @mulAdd(f32, -128.0, sc, bfVal(b_packed[tg * 16 + lane]));
                var xs: f32 = 0.0;
                var d: f32 = 0.0;
                for (0..4) |u| {
                    const w32 = w_packed[tg * 64 + u * 16 + lane];
                    for (0..8) |p| {
                        const x_val = bfVal(x_bf16[g * 32 + u * 8 + p]);
                        const q4: f32 = @floatFromInt((w32 >> @intCast(4 * p)) & 0xF);
                        xs += x_val;
                        d = @mulAdd(f32, x_val, 128.0 + q4, d);
                    }
                }
                q = @mulAdd(f32, xs, bi_adj, @mulAdd(f32, d, sc, q));
            }
            const bval = rbf(q);
            if (!have or bval > best_v or (bval == best_v and col < best_i)) {
                best_v = bval;
                best_i = @intCast(col);
                have = true;
            }
        }
    }
    return best_i;
}

pub const SimResult = struct {
    winner: u32,
    survived_tiles: usize,
    total_tiles: usize,
    argmax_tile_survived: bool,
};

/// Pure-CPU simulator of `fn_lazy_head.cl` (Stages 1..5) for deterministic host verification.
pub fn cpuSimulateLazyHead(
    gpa: std.mem.Allocator,
    sketch: HostSketch,
    w_packed: []const u32,
    s_packed: []const u16,
    b_packed: []const u16,
    x_bf16: []const u16,
    true_argmax: u32,
) !SimResult {
    const n = sketch.n;
    const k = sketch.k;
    const groups = sketch.groups;
    const nb_total = sketch.nb_total;
    const gps = groups / scan_ks;

    // Kernel 1: prep
    var ss: f32 = 0.0;
    for (0..k) |idx| {
        const v = bfVal(x_bf16[idx]);
        ss = @mulAdd(f32, v, v, ss);
    }
    const x_l2 = @sqrt(ss) * 1.0005;
    var row_lb_ord: u32 = floatToOrd(-std.math.inf(f32));

    // Kernel 2: 4-way split-K Q2 scan
    const tile_ub = try gpa.alloc(f32, nb_total);
    defer gpa.free(tile_ub);

    for (0..nb_total) |nb| {
        var t_ub: f32 = -std.math.inf(f32);
        var t_lb: f32 = -std.math.inf(f32);
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            var partials: [scan_ks]f32 = @splat(0.0);
            for (0..scan_ks) |sg| {
                var q: f32 = 0.0;
                for (sg * gps .. (sg + 1) * gps) |g| {
                    const tg = nb * groups + g;
                    const w_lo = sketch.w_q2[tg * 32 + lane];
                    const w_hi = sketch.w_q2[tg * 32 + 16 + lane];
                    const sb = sketch.sb_q2[tg * 16 + lane];
                    const sc = bfVal(@truncate(sb));
                    const ba = @mulAdd(f32, -128.0, sc, bfVal(@truncate(sb >> 16)));
                    var xs: f32 = 0.0;
                    var d: f32 = 0.0;
                    for (0..16) |c| {
                        const xv0 = bfVal(x_bf16[g * 32 + c]);
                        const q2_0: f32 = @floatFromInt((w_lo >> @intCast(2 * c)) & 0x3);
                        xs += xv0;
                        d = @mulAdd(f32, xv0, 128.0 + q2_0, d);
                    }
                    for (0..16) |c| {
                        const xv1 = bfVal(x_bf16[g * 32 + 16 + c]);
                        const q2_1: f32 = @floatFromInt((w_hi >> @intCast(2 * c)) & 0x3);
                        xs += xv1;
                        d = @mulAdd(f32, xv1, 128.0 + q2_1, d);
                    }
                    q = @mulAdd(f32, xs, ba, @mulAdd(f32, d, sc, q));
                }
                partials[sg] = q;
            }
            if (col < n) {
                const approx = ((partials[0] + partials[1]) + partials[2]) + partials[3];
                const pad = @mulAdd(f32, x_l2, sketch.err_l2[col], @mulAdd(f32, @abs(approx), 0.015625, 2.0e-3));
                t_ub = @max(t_ub, approx + pad);
                t_lb = @max(t_lb, approx - pad);
            }
        }
        tile_ub[nb] = t_ub;
        const ord = floatToOrd(t_lb);
        if (ord > row_lb_ord) row_lb_ord = ord;
    }

    // Kernel 3: filter
    const lb_max = ordToFloat(row_lb_ord);
    var surv = std.ArrayList(usize).empty;
    defer surv.deinit(gpa);
    var argmax_survived = false;
    const true_tile = true_argmax / 16;
    for (0..nb_total) |nb| {
        if (tile_ub[nb] >= lb_max) {
            try surv.append(gpa, nb);
            if (nb == true_tile) argmax_survived = true;
        }
    }

    // Kernels 4 & 5: exact Q4 rescore over surviving tiles + tie-breaking argmax
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var have = false;
    for (surv.items) |nb| {
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col >= n) continue;
            var q: f32 = 0.0;
            for (0..groups) |g| {
                const tg = nb * groups + g;
                const sc = bfVal(s_packed[tg * 16 + lane]);
                const bi_adj = @mulAdd(f32, -128.0, sc, bfVal(b_packed[tg * 16 + lane]));
                var xs: f32 = 0.0;
                var d: f32 = 0.0;
                for (0..4) |u| {
                    const w32 = w_packed[tg * 64 + u * 16 + lane];
                    for (0..8) |p| {
                        const x_val = bfVal(x_bf16[g * 32 + u * 8 + p]);
                        const q4: f32 = @floatFromInt((w32 >> @intCast(4 * p)) & 0xF);
                        xs += x_val;
                        d = @mulAdd(f32, x_val, 128.0 + q4, d);
                    }
                }
                q = @mulAdd(f32, xs, bi_adj, @mulAdd(f32, d, sc, q));
            }
            const bval = rbf(q);
            if (!have or bval > best_v or (bval == best_v and col < best_i)) {
                best_v = bval;
                best_i = @intCast(col);
                have = true;
            }
        }
    }

    return .{
        .winner = best_i,
        .survived_tiles = surv.items.len,
        .total_tiles = nb_total,
        .argmax_tile_survived = argmax_survived,
    };
}

/// Checks whether a `(k, n, rows)` greedy pass is eligible for `XPU_LAZY_HEAD=1`:
/// `qmvPlan(k, n).ks == 1` guarantees Stage 2 matches `fn_qmv{1,16}_bf16_fast` bit-for-bit.
pub fn eligible(k: usize, n: usize, rows: usize, max_rows: usize) bool {
    if (rows == 0 or rows > max_rows or n == 0 or (k % (32 * scan_ks)) != 0) return false;
    return q4f.qmvPlan(k, n).ks == 1;
}

/// Generic GPU state and launcher (parameterized on `anytype` `Dev` / handle type so pure host tests need no `ze` import).
pub fn Kernels(comptime H: type) type {
    return struct {
        prep: H,
        q2_scan: H,
        filter: H,
        q4_rescore: H,
        best: H,
    };
}

pub const DeviceBuffers = struct {
    w_q2: *anyopaque,
    sb_q2: *anyopaque,
    err_l2: *anyopaque,
    x_l2: *anyopaque,
    row_lb_ord: *anyopaque,
    tile_ub: *anyopaque,
    surv_tiles: *anyopaque,
    surv_cnt: *anyopaque,
    part_v: *anyopaque,
    part_i: *anyopaque,
    nb_total: usize,
    n: usize,
    k: usize,
    max_rows: usize,

    pub fn initFromUploadedHead(gpa: std.mem.Allocator, d: anytype, head_q4: anytype, max_rows: usize) !DeviceBuffers {
        const n = head_q4.n;
        const k = head_q4.k;
        const groups = k / 32;
        const nb_total = (n + 15) / 16;

        const w_host = try gpa.alloc(u32, nb_total * groups * 64);
        defer gpa.free(w_host);
        const s_host = try gpa.alloc(u16, nb_total * groups * 16);
        defer gpa.free(s_host);
        const b_host = try gpa.alloc(u16, nb_total * groups * 16);
        defer gpa.free(b_host);

        const st = @import("xpu_store.zig");
        var sb = st.SaveBatch.init(d, try st.snapStaging(d));
        try sb.add(std.mem.sliceAsBytes(w_host), head_q4.w.?, w_host.len * 4);
        try sb.add(std.mem.sliceAsBytes(s_host), head_q4.s.?, s_host.len * 2);
        try sb.add(std.mem.sliceAsBytes(b_host), head_q4.b.?, b_host.len * 2);
        try sb.flush();

        var sketch = try buildSketchFromPackedQ4(gpa, w_host, s_host, b_host, n, k);
        defer sketch.deinit(gpa);

        return .{
            .w_q2 = try d.upload(std.mem.sliceAsBytes(sketch.w_q2)),
            .sb_q2 = try d.upload(std.mem.sliceAsBytes(sketch.sb_q2)),
            .err_l2 = try d.upload(std.mem.sliceAsBytes(sketch.err_l2)),
            .x_l2 = try d.allocZero(max_rows * 4),
            .row_lb_ord = try d.allocZero(max_rows * 4),
            .tile_ub = try d.allocZero(max_rows * nb_total * 4),
            .surv_tiles = try d.allocZero(((max_rows + 7) / 8) * nb_total * 4),
            .surv_cnt = try d.allocZero(max_rows * 4),
            .part_v = try d.allocZero(max_rows * rescore_wgs_x * 4),
            .part_i = try d.allocZero(max_rows * rescore_wgs_x * 4),
            .nb_total = nb_total,
            .n = n,
            .k = k,
            .max_rows = max_rows,
        };
    }

    pub fn launchGreedyArgmax(
        self: *const DeviceBuffers,
        d: anytype,
        kl: anytype,
        head_q4: anytype,
        x_bf16: *anyopaque,
        rows: usize,
        out_tok: *anyopaque,
    ) !void {
        const r_u: u32 = @intCast(rows);
        const yb_u: u32 = @intCast((rows + 7) / 8);
        const r_i: i32 = @intCast(rows);
        const k_i: i32 = @intCast(self.k);
        const n_i: i32 = @intCast(self.n);
        const nb_i: i32 = @intCast(self.nb_total);

        try d.launch(kl.prep, .{ .x = r_u }, .{ x_bf16, k_i, self.x_l2, self.row_lb_ord, self.surv_cnt });
        try d.launch(kl.q2_scan, .{ .x = @intCast(self.nb_total), .y = yb_u }, .{
            self.w_q2, self.sb_q2, self.err_l2, x_bf16, self.x_l2, k_i, n_i, r_i, self.tile_ub, self.row_lb_ord,
        });
        try d.launch(kl.filter, .{ .x = filter_wgs_x, .y = yb_u }, .{
            self.tile_ub, self.row_lb_ord, nb_i, r_i, self.surv_tiles, self.surv_cnt,
        });
        try d.launch(kl.q4_rescore, .{ .x = rescore_wgs_x, .y = yb_u }, .{
            head_q4.w.?, head_q4.s.?, head_q4.b.?, x_bf16, self.surv_tiles, self.surv_cnt, k_i, n_i, nb_i, r_i, self.part_v, self.part_i,
        });
        try d.launch(kl.best, .{ .x = r_u }, .{ self.part_v, self.part_i, out_tok });
    }
};
