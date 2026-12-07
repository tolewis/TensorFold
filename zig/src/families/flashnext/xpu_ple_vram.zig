//! WP-K12b: Opt-In Sharded VRAM PLE Table (`XPU_PLE_VRAM=1`).
//! Shards the 128 PLE n-gram shards across `tp` ranks in local VRAM (4 slabs per rank to stay
//! safely under L0's 4 GiB single-allocation limit) and gathers/dequantizes Layer 1 PLE rows on GPU.
const std = @import("std");
const ze = @import("ze");
const xpu_tp = @import("xpu_tp");
const ple = @import("xpu_ple.zig");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");

pub const num_slabs: usize = 4;
/// Minimum free VRAM headroom to preserve after uploading one rank's PLE shards (4 GiB).
pub const vram_headroom_bytes: u64 = 4 << 30;

/// Device parameter block matching `PleHashParams` in `zig/kernels/xpu/flashnext/fn_ple_vram.cl`.
pub const PleHashParams = extern struct {
    sizes: [ple.max_heads]i64 = @splat(0),
    offsets: [ple.max_heads]i64 = @splat(0),
    mult: [ple.max_n]i64 = @splat(0),
    starts: [ple.max_shards + 1]i64 = @splat(0),
    eos: i64 = 0,
    w_off: [ple.max_shards]u64 = @splat(0),
    sb_off: [ple.max_shards]u64 = @splat(0),
    slab_idx: [ple.max_shards]i32 = @splat(0),
    w_scale: f32 = 1.0,
    n: i32 = 0,
    per: i32 = 0,
    heads: i32 = 0,
    dh: i32 = 0,
    shards: i32 = 0,
    shard_lo: i32 = 0,
    shard_hi: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(PleHashParams) == 4720);
}

pub const ShardRange = struct {
    lo: usize,
    hi: usize,
};

/// Partition `shards` across `tp` ranks as evenly as possible (exact 64/rank for 128 shards, TP=2).
pub fn shardRange(shards: usize, rank: usize, tp: usize) ShardRange {
    std.debug.assert(tp >= 1 and rank < tp);
    const base = shards / tp;
    const extra = shards % tp;
    const lo = rank * base + @min(rank, extra);
    const count = base + @as(usize, @intFromBool(rank < extra));
    return .{ .lo = lo, .hi = lo + count };
}

/// Returns true if uploading `per_rank_bytes` leaves at least `vram_headroom_bytes` free.
pub fn checkVramFits(per_rank_bytes: u64, free_bytes: u64) bool {
    const needed = std.math.add(u64, per_rank_bytes, vram_headroom_bytes) catch return false;
    return free_bytes >= needed;
}

pub const SlabLayout = struct {
    params: PleHashParams,
    w_slab_bytes: [num_slabs]usize,
    sb_slab_bytes: [num_slabs]usize,
    total_bytes: usize,
};

/// Build `PleHashParams` and 4-slab byte offsets for `rank` out of `tp`.
pub fn buildLayout(hash: ple.Hash, scale: f32, rank: usize, tp: usize, w_lens: []const usize, sb_lens: []const usize) SlabLayout {
    const rng = shardRange(hash.shards, rank, tp);
    var p: PleHashParams = .{
        .eos = hash.eos,
        .w_scale = scale,
        .n = @intCast(hash.n),
        .per = @intCast(hash.per),
        .heads = @intCast(hash.heads),
        .dh = @intCast(hash.dh),
        .shards = @intCast(hash.shards),
        .shard_lo = @intCast(rng.lo),
        .shard_hi = @intCast(rng.hi),
    };
    for (0..hash.heads) |h| {
        p.sizes[h] = hash.sizes[h];
        p.offsets[h] = hash.offsets[h];
    }
    for (0..hash.n) |i| p.mult[i] = hash.mult[i];
    for (0..hash.shards + 1) |s| p.starts[s] = hash.starts[s];

    var w_slab_bytes: [num_slabs]usize = @splat(0);
    var sb_slab_bytes: [num_slabs]usize = @splat(0);
    const local_count = rng.hi - rng.lo;
    for (rng.lo..rng.hi) |s| {
        const local_idx = s - rng.lo;
        const si: usize = if (local_count <= num_slabs) local_idx else (local_idx * num_slabs) / local_count;
        p.slab_idx[s] = @intCast(si);
        p.w_off[s] = @intCast(w_slab_bytes[si]);
        p.sb_off[s] = @intCast(sb_slab_bytes[si]);
        w_slab_bytes[si] += w_lens[s];
        sb_slab_bytes[si] += sb_lens[s];
    }
    var total_bytes: usize = @sizeOf(PleHashParams);
    for (0..num_slabs) |si| total_bytes += w_slab_bytes[si] + sb_slab_bytes[si] * 2;
    return .{
        .params = p,
        .w_slab_bytes = w_slab_bytes,
        .sb_slab_bytes = sb_slab_bytes,
        .total_bytes = total_bytes,
    };
}

/// Per-rank device-resident PLE shard slabs + `PleHashParams` buffer.
pub const RankTable = struct {
    params_buf: *anyopaque,
    w_slabs: [num_slabs]*anyopaque,
    s_slabs: [num_slabs]*anyopaque,
    b_slabs: [num_slabs]*anyopaque,
    total_bytes: usize,
    shard_lo: usize,
    shard_hi: usize,

    pub fn upload(d: *ld.Dev, ngram: *const ple.Ngram, rank: usize, tp: usize) !RankTable {
        var w_lens: [ple.max_shards]usize = @splat(0);
        var sb_lens: [ple.max_shards]usize = @splat(0);
        for (0..ngram.hash.shards) |s| {
            w_lens[s] = ngram.w[s].len;
            sb_lens[s] = ngram.s[s].len;
        }
        const lay = buildLayout(ngram.hash, ngram.scale, rank, tp, w_lens[0..ngram.hash.shards], sb_lens[0..ngram.hash.shards]);

        const params_buf = try d.allocBuf(@sizeOf(PleHashParams));
        var w_slabs: [num_slabs]*anyopaque = undefined;
        var s_slabs: [num_slabs]*anyopaque = undefined;
        var b_slabs: [num_slabs]*anyopaque = undefined;
        for (0..num_slabs) |si| {
            w_slabs[si] = try d.allocBuf(@max(lay.w_slab_bytes[si], 64));
            s_slabs[si] = try d.allocBuf(@max(lay.sb_slab_bytes[si], 64));
            b_slabs[si] = try d.allocBuf(@max(lay.sb_slab_bytes[si], 64));
        }

        try d.copy(params_buf, std.mem.asBytes(&lay.params).ptr, @sizeOf(PleHashParams));
        const rng = shardRange(ngram.hash.shards, rank, tp);
        for (rng.lo..rng.hi) |s| {
            const si: usize = @intCast(lay.params.slab_idx[s]);
            const w_dst: *anyopaque = @ptrFromInt(@intFromPtr(w_slabs[si]) + @as(usize, @intCast(lay.params.w_off[s])));
            const s_dst: *anyopaque = @ptrFromInt(@intFromPtr(s_slabs[si]) + @as(usize, @intCast(lay.params.sb_off[s])));
            const b_dst: *anyopaque = @ptrFromInt(@intFromPtr(b_slabs[si]) + @as(usize, @intCast(lay.params.sb_off[s])));
            if (ngram.w[s].len > 0) try d.copy(w_dst, ngram.w[s].ptr, ngram.w[s].len);
            if (ngram.s[s].len > 0) try d.copy(s_dst, ngram.s[s].ptr, ngram.s[s].len);
            if (ngram.b[s].len > 0) try d.copy(b_dst, ngram.b[s].ptr, ngram.b[s].len);
        }
        try d.sync();

        return .{
            .params_buf = params_buf,
            .w_slabs = w_slabs,
            .s_slabs = s_slabs,
            .b_slabs = b_slabs,
            .total_bytes = lay.total_bytes,
            .shard_lo = rng.lo,
            .shard_hi = rng.hi,
        };
    }
};

/// Check if all ranks have enough free VRAM to hold their PLE shards + 4 GiB headroom.
pub fn allRanksFit(devs: []ld.Dev, ngram: *const ple.Ngram) bool {
    const tp = devs.len;
    var w_lens: [ple.max_shards]usize = @splat(0);
    var sb_lens: [ple.max_shards]usize = @splat(0);
    for (0..ngram.hash.shards) |s| {
        w_lens[s] = ngram.w[s].len;
        sb_lens[s] = ngram.s[s].len;
    }
    for (devs, 0..) |*d, rk| {
        const lay = buildLayout(ngram.hash, ngram.scale, rk, tp, w_lens[0..ngram.hash.shards], sb_lens[0..ngram.hash.shards]);
        const free_bytes: u64 = blk: {
            if (d.g.memory()) |mem| {
                if (mem.free > 0) break :blk mem.free;
            } else |_| {}
            const total = d.g.coreMemory() catch |err| {
                std.log.warn("XPU_PLE_VRAM=1: rank {d} VRAM query failed ({s}); falling back to host RAM PLE", .{ rk, @errorName(err) });
                return false;
            };
            break :blk total -| @as(u64, @intCast(d.allocated));
        };
        if (!checkVramFits(lay.total_bytes, free_bytes)) {
            std.log.warn(
                "XPU_PLE_VRAM=1: rank {d} needs {d:.2} GiB + 4.0 GiB headroom, only {d:.2} GiB free; falling back to host RAM PLE",
                .{ rk, @as(f64, @floatFromInt(lay.total_bytes)) / (1 << 30), @as(f64, @floatFromInt(free_bytes)) / (1 << 30) },
            );
            return false;
        }
    }
    return true;
}

/// Dispatch linear PLE gather on GPU across `tp` ranks into `acts[rk].ple_emb`.
pub fn gatherLinear(
    devs: []ld.Dev,
    gpus: []ze.Gpu,
    lists: []const ze.H,
    acts: []st.RankActs,
    tables: []const RankTable,
    comm: *xpu_tp.TpComm,
    heads: usize,
    dims: usize,
    rows: usize,
) !void {
    const tp = devs.len;
    const use_spin_f32 = tp > 1 and comm.spin_mode and (rows * dims) <= xpu_tp.SPIN_MAX_F32;
    const out_is_f32: i32 = if (use_spin_f32) 1 else 0;

    var br_dst: [xpu_tp.MAX_TP]*anyopaque = undefined;
    var ple_dst: [xpu_tp.MAX_TP]*anyopaque = undefined;
    for (0..tp) |rk| {
        const d = &devs[rk];
        const a = &acts[rk];
        const t = &tables[rk];
        br_dst[rk] = a.branch;
        ple_dst[rk] = a.ple_emb;
        const out_ptr = if (tp == 1) a.ple_emb else comm.currentSendBuf(rk);
        try d.launch(d.ple_vram.?.gather, .{ .x = @intCast(rows), .y = @intCast(heads) }, .{
            a.ids,
            a.d_ple_hist.?,
            t.params_buf,
            t.w_slabs[0],
            t.w_slabs[1],
            t.w_slabs[2],
            t.w_slabs[3],
            t.s_slabs[0],
            t.s_slabs[1],
            t.s_slabs[2],
            t.s_slabs[3],
            t.b_slabs[0],
            t.b_slabs[1],
            t.b_slabs[2],
            t.b_slabs[3],
            out_ptr,
            out_is_f32,
        });
    }
    if (tp > 1) {
        if (use_spin_f32) {
            try comm.allReduceF32(gpus[0..tp], lists[0..tp], null, br_dst[0..tp], rows * dims);
            const n: u32 = @intCast(rows * dims);
            for (0..tp) |rk| {
                const d = &devs[rk];
                const a = &acts[rk];
                try d.launch(d.ple_vram.?.f32_to_bf16, .{ .x = (n + 255) / 256 }, .{ a.branch, a.ple_emb, @as(i32, @intCast(n)) });
            }
        } else {
            try comm.allReduceBf16(gpus[0..tp], lists[0..tp], null, ple_dst[0..tp], rows * dims);
        }
    }
}

/// Dispatch precomputed-ID PLE gather on GPU (for tree verify `passBodyTree` and batched decode).
pub fn gatherIds(
    devs: []ld.Dev,
    gpus: []ze.Gpu,
    lists: []const ze.H,
    acts: []st.RankActs,
    tables: []const RankTable,
    comm: *xpu_tp.TpComm,
    heads: usize,
    dims: usize,
    rows: usize,
) !void {
    const tp = devs.len;
    const use_spin_f32 = tp > 1 and comm.spin_mode and (rows * dims) <= xpu_tp.SPIN_MAX_F32;
    const out_is_f32: i32 = if (use_spin_f32) 1 else 0;

    var br_dst: [xpu_tp.MAX_TP]*anyopaque = undefined;
    var ple_dst: [xpu_tp.MAX_TP]*anyopaque = undefined;
    for (0..tp) |rk| {
        const d = &devs[rk];
        const a = &acts[rk];
        const t = &tables[rk];
        br_dst[rk] = a.branch;
        ple_dst[rk] = a.ple_emb;
        const out_ptr = if (tp == 1) a.ple_emb else comm.currentSendBuf(rk);
        try d.launch(d.ple_vram.?.gather_ids, .{ .x = @intCast(rows), .y = @intCast(heads) }, .{
            a.d_ple_ids.?,
            t.params_buf,
            t.w_slabs[0],
            t.w_slabs[1],
            t.w_slabs[2],
            t.w_slabs[3],
            t.s_slabs[0],
            t.s_slabs[1],
            t.s_slabs[2],
            t.s_slabs[3],
            t.b_slabs[0],
            t.b_slabs[1],
            t.b_slabs[2],
            t.b_slabs[3],
            out_ptr,
            out_is_f32,
        });
    }
    if (tp > 1) {
        if (use_spin_f32) {
            try comm.allReduceF32(gpus[0..tp], lists[0..tp], null, br_dst[0..tp], rows * dims);
            const n: u32 = @intCast(rows * dims);
            for (0..tp) |rk| {
                const d = &devs[rk];
                const a = &acts[rk];
                try d.launch(d.ple_vram.?.f32_to_bf16, .{ .x = (n + 255) / 256 }, .{ a.branch, a.ple_emb, @as(i32, @intCast(n)) });
            }
        } else {
            try comm.allReduceBf16(gpus[0..tp], lists[0..tp], null, ple_dst[0..tp], rows * dims);
        }
    }
}
