//! Host mirror unit tests for WP-K12b (`XPU_PLE_VRAM=1` sharded VRAM PLE gather + dequant).
const std = @import("std");
const core = @import("core");
const ple = @import("xpu_ple.zig");
const pv = @import("xpu_ple_vram.zig");

const toBf16 = core.bf16_round.bits;

fn bfToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

/// Exact host mirror of `ple_compute_row_id` in `fn_ple_vram.cl`.
fn mirrorComputeRowId(ids: []const i32, hist: []const i64, p: *const pv.PleHashParams, row: usize, head: usize) i64 {
    const n: usize = @intCast(p.n);
    const hlen = n - 1;
    const eos = p.eos;

    var seq: [8]i64 = undefined;
    for (0..hlen) |i| {
        const src_row: isize = @as(isize, @intCast(row)) - @as(isize, @intCast(hlen - i));
        seq[i] = if (src_row >= 0) @as(i64, ids[@intCast(src_row)]) else hist[i + row];
    }
    seq[hlen] = @as(i64, ids[row]);

    var acc: i64 = -1;
    var before_last: i64 = -1;
    for (0..n) |i| {
        if (i == hlen) before_last = acc;
        if (seq[i] == eos) acc = @intCast(i);
    }

    const pos: i64 = @intCast(n - 1);
    const in_segment = pos - (before_last + 1);
    var shifted: [8]i64 = undefined;
    for (0..n) |shift| {
        const source = pos - @as(i64, @intCast(shift));
        const taken = seq[@intCast(@max(source, 0))];
        const keep = (in_segment >= @as(i64, @intCast(shift))) and (source >= 0);
        shifted[shift] = if (keep) taken else eos;
    }

    const ngram = 2 + (head / @as(usize, @intCast(p.per)));
    var mixed: i64 = @bitCast(@as(u64, @bitCast(shifted[0])) *% @as(u64, @bitCast(p.mult[0])));
    for (1..ngram) |k| {
        const prod: i64 = @bitCast(@as(u64, @bitCast(shifted[k])) *% @as(u64, @bitCast(p.mult[k])));
        mixed ^= prod;
    }
    const sz = p.sizes[head];
    var rem = @rem(mixed, sz);
    if (rem < 0) rem += sz;
    return rem + p.offsets[head];
}

/// Exact host mirror of `ple_locate_shard` in `fn_ple_vram.cl`.
fn mirrorLocateShard(p: *const pv.PleHashParams, row_id: i64) struct { shard: usize, local: usize } {
    var lo: usize = 0;
    var hi: usize = @intCast(p.shards);
    while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (p.starts[mid] <= row_id) lo = mid else hi = mid;
    }
    return .{ .shard = lo, .local = @intCast(row_id - p.starts[lo]) };
}

/// Exact host mirror of `ple_dequant_head` in `fn_ple_vram.cl`.
fn mirrorDequantHead(
    shard: usize,
    local_row: usize,
    p: *const pv.PleHashParams,
    w_slabs: [pv.num_slabs][]const u8,
    s_slabs: [pv.num_slabs][]const u8,
    b_slabs: [pv.num_slabs][]const u8,
    out_head: []u16,
) void {
    const dh: usize = @intCast(p.dh);
    if (shard < @as(usize, @intCast(p.shard_lo)) or shard >= @as(usize, @intCast(p.shard_hi))) {
        @memset(out_head, 0);
        return;
    }
    const si: usize = @intCast(p.slab_idx[shard]);
    const words = dh >> 3;
    const groups = dh >> 5;
    const w_base: usize = @intCast(p.w_off[shard] + local_row * words * 4);
    const sb_base: usize = @intCast(p.sb_off[shard] + local_row * groups * 2);
    for (0..dh) |d| {
        const g = d >> 5;
        const word = std.mem.readInt(u32, w_slabs[si][w_base + (d >> 3) * 4 ..][0..4], .little);
        const q: f32 = @floatFromInt((word >> @intCast((d & 7) << 2)) & 0xF);
        const scale = bfToF32(std.mem.readInt(u16, s_slabs[si][sb_base + g * 2 ..][0..2], .little));
        const bias = bfToF32(std.mem.readInt(u16, b_slabs[si][sb_base + g * 2 ..][0..2], .little));
        const raw = toBf16(q * scale + bias);
        out_head[d] = if (p.w_scale == 1.0) raw else toBf16(bfToF32(raw) * p.w_scale);
    }
}

/// Build a synthetic multi-shard Ngram table in host memory (16 shards, 16 heads, dh=128).
fn makeSynthNgram(gpa: std.mem.Allocator, w_scale: f32) !struct {
    ngram: ple.Ngram,
    backing: std.ArrayList([]u8),

    fn deinit(self: *@This()) void {
        for (self.backing.items) |buf| self.ngram.gpa.free(buf);
        self.backing.deinit(self.ngram.gpa);
    }
} {
    const hash = try ple.Hash.init(.{
        .vocab = 1000,
        .ngram = 3,
        .per = 8,
        .base = 31,
        .divisor = 16,
        .shards = 16,
        .seed = 42,
        .eos = 999,
        .ple_dim = 2048,
        .ple_index = 0,
    });
    var ng: ple.Ngram = .{
        .gpa = gpa,
        .io = undefined,
        .hash = hash,
        .scale = w_scale,
    };
    var backing: std.ArrayList([]u8) = .empty;
    errdefer {
        for (backing.items) |buf| gpa.free(buf);
        backing.deinit(gpa);
    }
    var prng = std.Random.DefaultPrng.init(0x5EED_12B);
    const rnd = prng.random();
    const dh = hash.dh;
    const words = dh / 8;
    const groups = dh / 32;
    for (0..hash.shards) |s| {
        const rows_s: usize = @intCast(hash.starts[s + 1] - hash.starts[s]);
        const wb = try gpa.alloc(u8, rows_s * words * 4);
        try backing.append(gpa, wb);
        rnd.bytes(wb);
        const sb = try gpa.alloc(u8, rows_s * groups * 2);
        try backing.append(gpa, sb);
        const bb = try gpa.alloc(u8, rows_s * groups * 2);
        try backing.append(gpa, bb);
        for (0..rows_s * groups) |i| {
            const sc = toBf16((rnd.float(f32) - 0.5) * 0.25);
            const bi = toBf16((rnd.float(f32) - 0.5) * 0.5);
            std.mem.writeInt(u16, sb[i * 2 ..][0..2], sc, .little);
            std.mem.writeInt(u16, bb[i * 2 ..][0..2], bi, .little);
        }
        ng.w[s] = wb;
        ng.s[s] = sb;
        ng.b[s] = bb;
        ng.total_bytes += wb.len + sb.len + bb.len;
    }
    return .{ .ngram = ng, .backing = backing };
}

fn verifyLinearBitExact(gpa: std.mem.Allocator, tp: usize, rows: usize, w_scale: f32) !void {
    var synth = try makeSynthNgram(gpa, w_scale);
    defer synth.deinit();
    const ng = &synth.ngram;
    const heads = ng.hash.heads;
    const dh = ng.hash.dh;
    const dims = heads * dh;

    // Build tokens with EOS (999) resets mid-window
    const tokens = try gpa.alloc(u32, rows);
    defer gpa.free(tokens);
    const ids_i32 = try gpa.alloc(i32, rows);
    defer gpa.free(ids_i32);
    for (0..rows) |i| {
        const tok: u32 = if (i % 7 == 3) 999 else @intCast((i * 37 + 11) % 997);
        tokens[i] = tok;
        ids_i32[i] = @intCast(tok);
    }

    const init_hist = [_]i64{ 17, 999 };
    var ref_hist = init_hist;
    const ref_out = try gpa.alloc(u16, rows * dims);
    defer gpa.free(ref_out);
    try ng.rows(&ref_hist, tokens, ref_out);

    // Build per-rank slabs and run mirror gather + simulated AllReduce
    var w_lens: [ple.max_shards]usize = @splat(0);
    var sb_lens: [ple.max_shards]usize = @splat(0);
    for (0..ng.hash.shards) |s| {
        w_lens[s] = ng.w[s].len;
        sb_lens[s] = ng.s[s].len;
    }

    const accum_f32 = try gpa.alloc(f32, rows * dims);
    defer gpa.free(accum_f32);
    @memset(accum_f32, 0.0);

    const rank_out = try gpa.alloc(u16, rows * dims);
    defer gpa.free(rank_out);

    for (0..tp) |rk| {
        const lay = pv.buildLayout(ng.hash, ng.scale, rk, tp, w_lens[0..ng.hash.shards], sb_lens[0..ng.hash.shards]);
        var w_slabs: [pv.num_slabs][]u8 = undefined;
        var s_slabs: [pv.num_slabs][]u8 = undefined;
        var b_slabs: [pv.num_slabs][]u8 = undefined;
        for (0..pv.num_slabs) |si| {
            w_slabs[si] = try gpa.alloc(u8, @max(lay.w_slab_bytes[si], 1));
            s_slabs[si] = try gpa.alloc(u8, @max(lay.sb_slab_bytes[si], 1));
            b_slabs[si] = try gpa.alloc(u8, @max(lay.sb_slab_bytes[si], 1));
        }
        defer for (0..pv.num_slabs) |si| {
            gpa.free(w_slabs[si]);
            gpa.free(s_slabs[si]);
            gpa.free(b_slabs[si]);
        };
        const rng = pv.shardRange(ng.hash.shards, rk, tp);
        for (rng.lo..rng.hi) |s| {
            const si: usize = @intCast(lay.params.slab_idx[s]);
            const wo: usize = @intCast(lay.params.w_off[s]);
            const sbo: usize = @intCast(lay.params.sb_off[s]);
            @memcpy(w_slabs[si][wo..][0..ng.w[s].len], ng.w[s]);
            @memcpy(s_slabs[si][sbo..][0..ng.s[s].len], ng.s[s]);
            @memcpy(b_slabs[si][sbo..][0..ng.b[s].len], ng.b[s]);
        }

        const wc: [pv.num_slabs][]const u8 = .{ w_slabs[0], w_slabs[1], w_slabs[2], w_slabs[3] };
        const sc: [pv.num_slabs][]const u8 = .{ s_slabs[0], s_slabs[1], s_slabs[2], s_slabs[3] };
        const bc: [pv.num_slabs][]const u8 = .{ b_slabs[0], b_slabs[1], b_slabs[2], b_slabs[3] };

        for (0..rows) |r| {
            for (0..heads) |h| {
                const row_id = mirrorComputeRowId(ids_i32, &init_hist, &lay.params, r, h);
                const loc = mirrorLocateShard(&lay.params, row_id);
                mirrorDequantHead(loc.shard, loc.local, &lay.params, wc, sc, bc, rank_out[(r * heads + h) * dh ..][0..dh]);
            }
        }
        for (0..rows * dims) |i| accum_f32[i] += bfToF32(rank_out[i]);
    }

    for (0..rows * dims) |i| {
        const got = toBf16(accum_f32[i]);
        // Compare f32 values so -0.0 and +0.0 (equivalent in ple_gate) both match; all non-zero bits match identically.
        if (got != ref_out[i]) {
            try std.testing.expectEqual(bfToF32(ref_out[i]), bfToF32(got));
        }
    }
}

test "xpu_ple_vram: bit-exact linear gather across TP=1, 2, 4 and rows=1, 8, 256" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 1, 2, 4 }) |tp| {
        for ([_]usize{ 1, 8, 256 }) |rows| {
            try verifyLinearBitExact(gpa, tp, rows, 1.0);
        }
    }
    // Also verify non-unit w_scale != 1.0
    try verifyLinearBitExact(gpa, 2, 16, 0.75);
}

test "xpu_ple_vram: bit-exact tree gather (fn_ple_gather_ids_vram) on TP=2" {
    const gpa = std.testing.allocator;
    var synth = try makeSynthNgram(gpa, 0.875);
    defer synth.deinit();
    const ng = &synth.ngram;
    const heads = ng.hash.heads;
    const dh = ng.hash.dh;
    const dims = heads * dh;
    const rows: usize = 7;
    const tokens = [_]u32{ 10, 20, 999, 40, 50, 60, 70 };
    const parents = [_]i8{ -1, 0, 0, 1, 1, 2, 3 };
    const hist = [_]i64{ 5, 6 };

    const ref_out = try gpa.alloc(u16, rows * dims);
    defer gpa.free(ref_out);
    try ng.rowsTree(&hist, &tokens, &parents, ref_out);

    const ple_ids = try gpa.alloc(i64, rows * heads);
    defer gpa.free(ple_ids);
    try ple.Ngram.treeIds(ng.hash, &hist, &tokens, &parents, ple_ids);

    var w_lens: [ple.max_shards]usize = @splat(0);
    var sb_lens: [ple.max_shards]usize = @splat(0);
    for (0..ng.hash.shards) |s| {
        w_lens[s] = ng.w[s].len;
        sb_lens[s] = ng.s[s].len;
    }

    const accum_f32 = try gpa.alloc(f32, rows * dims);
    defer gpa.free(accum_f32);
    @memset(accum_f32, 0.0);
    const rank_out = try gpa.alloc(u16, rows * dims);
    defer gpa.free(rank_out);

    for (0..2) |rk| {
        const lay = pv.buildLayout(ng.hash, ng.scale, rk, 2, w_lens[0..ng.hash.shards], sb_lens[0..ng.hash.shards]);
        var w_slabs: [pv.num_slabs][]u8 = undefined;
        var s_slabs: [pv.num_slabs][]u8 = undefined;
        var b_slabs: [pv.num_slabs][]u8 = undefined;
        for (0..pv.num_slabs) |si| {
            w_slabs[si] = try gpa.alloc(u8, @max(lay.w_slab_bytes[si], 1));
            s_slabs[si] = try gpa.alloc(u8, @max(lay.sb_slab_bytes[si], 1));
            b_slabs[si] = try gpa.alloc(u8, @max(lay.sb_slab_bytes[si], 1));
        }
        defer for (0..pv.num_slabs) |si| {
            gpa.free(w_slabs[si]);
            gpa.free(s_slabs[si]);
            gpa.free(b_slabs[si]);
        };
        const rng = pv.shardRange(ng.hash.shards, rk, 2);
        for (rng.lo..rng.hi) |s| {
            const si: usize = @intCast(lay.params.slab_idx[s]);
            const wo: usize = @intCast(lay.params.w_off[s]);
            const sbo: usize = @intCast(lay.params.sb_off[s]);
            @memcpy(w_slabs[si][wo..][0..ng.w[s].len], ng.w[s]);
            @memcpy(s_slabs[si][sbo..][0..ng.s[s].len], ng.s[s]);
            @memcpy(b_slabs[si][sbo..][0..ng.b[s].len], ng.b[s]);
        }
        const wc: [pv.num_slabs][]const u8 = .{ w_slabs[0], w_slabs[1], w_slabs[2], w_slabs[3] };
        const sc: [pv.num_slabs][]const u8 = .{ s_slabs[0], s_slabs[1], s_slabs[2], s_slabs[3] };
        const bc: [pv.num_slabs][]const u8 = .{ b_slabs[0], b_slabs[1], b_slabs[2], b_slabs[3] };
        for (0..rows) |r| {
            for (0..heads) |h| {
                const loc = mirrorLocateShard(&lay.params, ple_ids[r * heads + h]);
                mirrorDequantHead(loc.shard, loc.local, &lay.params, wc, sc, bc, rank_out[(r * heads + h) * dh ..][0..dh]);
            }
        }
        for (0..rows * dims) |i| accum_f32[i] += bfToF32(rank_out[i]);
    }
    for (0..rows * dims) |i| {
        const got = toBf16(accum_f32[i]);
        if (got != ref_out[i]) try std.testing.expectEqual(bfToF32(ref_out[i]), bfToF32(got));
    }
}

test "xpu_ple_vram: VRAM fallback guard refuses insufficient free VRAM" {
    const six_gib: u64 = 6 << 30;
    try std.testing.expect(!pv.checkVramFits(six_gib, 9 << 30)); // 6 + 4 > 9
    try std.testing.expect(!pv.checkVramFits(six_gib, (10 << 30) - 1));
    try std.testing.expect(pv.checkVramFits(six_gib, 10 << 30)); // 6 + 4 == 10
    try std.testing.expect(pv.checkVramFits(six_gib, 16 << 30));
    try std.testing.expect(!pv.checkVramFits(std.math.maxInt(u64), std.math.maxInt(u64))); // overflow safe
}

test "xpu_ple_vram: shardRange partitions 128 shards cleanly across TP=1, 2, 4" {
    for ([_]usize{ 1, 2, 4 }) |tp| {
        var covered: usize = 0;
        for (0..tp) |rk| {
            const r = pv.shardRange(128, rk, tp);
            try std.testing.expectEqual(covered, r.lo);
            try std.testing.expectEqual(@as(usize, 128 / tp), r.hi - r.lo);
            covered = r.hi;
        }
        try std.testing.expectEqual(@as(usize, 128), covered);
    }
}

test "xpu_ple_vram: vectorized dequantRow is bit-exact against scalar reference" {
    const ple = @import("xpu_ple.zig");
    const dims: usize = 2048;
    const groups = dims / 32;
    const words = dims / 8;
    const tok: usize = 17;
    const woff = tok * words * 4;
    const soff = tok * groups * 2;
    const wt = try std.testing.allocator.alloc(u8, woff + words * 4);
    defer std.testing.allocator.free(wt);
    const sc = try std.testing.allocator.alloc(u8, soff + groups * 2);
    defer std.testing.allocator.free(sc);
    const bi = try std.testing.allocator.alloc(u8, soff + groups * 2);
    defer std.testing.allocator.free(bi);
    const out = try std.testing.allocator.alloc(u16, dims);
    defer std.testing.allocator.free(out);
    var seed: u32 = 0x51a13d1;
    for ([_][]u8{ wt, sc, bi }) |buf| for (buf) |*b| {
        seed = seed *% 1664525 +% 1013904223;
        b.* = @truncate(seed >> 8);
    };
    for ([_]f32{ 1.0, 0.5, 0.0625, 1.333 }) |w_scale| {
        try ple.dequantRow(wt, sc, bi, dims, tok, w_scale, out);
        for (0..groups) |g| {
            const scale = @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, sc[soff + g * 2 ..][0..2], .little)) << 16));
            const bias = @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bi[soff + g * 2 ..][0..2], .little)) << 16));
            for (0..4) |i| {
                const word = std.mem.readInt(u32, wt[woff + (g * 4 + i) * 4 ..][0..4], .little);
                for (0..8) |j| {
                    const q: f32 = @floatFromInt((word >> @intCast(j * 4)) & 0xF);
                    const raw = toBf16(q * scale + bias);
                    const want = if (w_scale == 1.0) raw else toBf16(@as(f32, @bitCast(@as(u32, raw) << 16)) * w_scale);
                    try std.testing.expectEqual(want, out[g * 32 + i * 8 + j]);
                }
            }
        }
    }
}
