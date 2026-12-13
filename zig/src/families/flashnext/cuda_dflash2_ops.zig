//! Native CUDA launch ABI for flashnext_dflash2.cu (Qwen4-35B-A3B DFlash2 geometry).
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("cuda_dflash2_config.zig");

pub const EmbedArgs = extern struct { rows: u32, width: u32 };
pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };
pub const DraftMeta = extern struct { anchor: u32, from: u32, lo: u32, retained: u32, keys: u32 };
pub const CtxArgs = extern struct { rows: u32, pos0: u32, ring: u32, eps: f32, theta: f32 };
pub const BlockQkvArgs = extern struct { rows: u32, block: u32, eps: f32, theta: f32 };
pub const AttendArgs = extern struct {
    rows: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    block: u32 = cfg.block_size,
    scale: f32,
    causal: u32 = 0,
};
pub const ActArgs = extern struct { count: u32 };
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32 };
/// WP5-1: the graphed absorb's per-call meta, uploaded before each graph launch.
pub const AbsorbMeta = extern struct { start: u64, rows: u32, kp: u32 };
/// The slot bytes a pipelined draft copies into (block_size u32 tokens).
pub const slotBytes = cfg.block_size * 4;
/// The pipelined draft's max slots (a round takes 32 streams at most).
pub const max_slots = 32;
/// TP_FLASHNEXT_DFLASH_STREAMS: one commit per pipelined round (default off).
pub fn streamsFlag() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH_STREAMS", false) catch false;
}
/// TP_FLASHNEXT_DFLASH_GRAPH_ABSORB: per-lane graphed absorb rows (default off).
pub fn graphAbsorbFlag() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH_GRAPH_ABSORB", false) catch false;
}
/// TF_FLASHNEXT_DFLASH_FAST: the fused attention and vectorized conv kernels (default off).
pub fn fastFlag() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH_FAST", false) catch false;
}
/// WP6-5b: TF_FLASHNEXT_DFLASH_MANY: group q/k/v and gate/up into one matmulMany launch (default off).
pub fn manyFlag() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH_MANY", false) catch false;
}
/// WP6-5b: TF_FLASHNEXT_DFLASH_CONV_VEC: always take the vectorized conv, keeping attendFused off (default off).
pub fn convVecFlag() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH_CONV_VEC", false) catch false;
}

pub fn chunks(keys: u32) !u32 {
    if (keys == 0 or keys > cfg.window_size + cfg.block_size) return error.DFlash2Shape;
    return (keys + 127) / 128;
}

pub const Kernels = struct {
    mod: cuda.Module,
    embed_fn: cuda.Function,
    norm16_fn: cuda.Function,
    norm_fn: cuda.Function,
    conv_fn: cuda.Function,
    ctx_kv_fn: cuda.Function,
    block_qkv_fn: cuda.Function,
    attend_fn: cuda.Function,
    merge_fn: cuda.Function,
    silu_fn: cuda.Function,
    topk_fn: cuda.Function,
    topk_part_fn: cuda.Function,
    topk_merge_fn: cuda.Function,
    walk_fn: cuda.Function,
    /// WP5-1: the graphed absorb's ctx_kv_meta kernel (ctx_kv with pos from a device meta buffer).
    ctx_kv_meta_fn: cuda.Function,
    /// WP5-1: the single-pass fused attention when TF_FLASHNEXT_DFLASH_FAST=1.
    fused_fn: cuda.Function,
    /// WP5-1: the vectorized conv when TF_FLASHNEXT_DFLASH_FAST=1.
    conv_vec_fn: cuda.Function,
    /// WP4-D3: TF_FLASHNEXT_PDL opt-in; each block-graph launch carries it.
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.flashnext_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .embed_fn = try mod.function("tf_fn_df2_embed"),
            .norm16_fn = try mod.function("tf_fn_df2_norm16"),
            .norm_fn = try mod.function("tf_fn_df2_norm"),
            .conv_fn = try mod.function("tf_fn_df2_conv"),
            .ctx_kv_fn = try mod.function("tf_fn_df2_ctx_kv"),
            .block_qkv_fn = try mod.function("tf_fn_df2_block_qkv"),
            .attend_fn = try mod.function("tf_fn_df2_attend"),
            .merge_fn = try mod.function("tf_fn_df2_attend_merge"),
            .silu_fn = try mod.function("tf_fn_df2_silu_mul"),
            .topk_fn = try mod.function("tf_fn_df2_topk16"),
            .topk_part_fn = try mod.function("tf_fn_df2_topk16_part"),
            .topk_merge_fn = try mod.function("tf_fn_df2_topk16_merge"),
            .walk_fn = try mod.function("tf_fn_df2_walk"),
            .ctx_kv_meta_fn = try mod.function("tf_fn_df2_ctx_kv_meta"),
            .fused_fn = try mod.function("tf_fn_df2_attend_fused"),
            .conv_vec_fn = try mod.function("tf_fn_df2_conv_vec"),
            .pdl = try @import("cuda_pdl.zig").read(d),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn go(pd: bool, f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .pdl = pd }, s, a);
}

pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, table: u64, out: u64, rows: usize) !void {
    if (rows == 0 or rows > cfg.block_size) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(table);
    a.add(EmbedArgs{ .rows = @intCast(rows), .width = cfg.hidden });
    a.add(out);
    try go(k.pdl, k.embed_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm16(k: *const Kernels, s: cuda.Stream, x: u64, weight: u64, out: u64, rows: usize, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(weight);
    a.add(NormArgs{ .rows = @intCast(rows), .width = cfg.hidden, .eps = c.eps, .add = 0 });
    a.add(out);
    try go(k.pdl, k.norm16_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm(k: *const Kernels, s: cuda.Stream, residual: u64, x: u64, weight: u64, out: u64, rows: usize, add: bool, c: *const cfg.Config) !void {
    if (rows == 0 or rows > cfg.block_size) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(residual);
    a.add(x);
    a.add(weight);
    a.add(NormArgs{ .rows = @intCast(rows), .width = cfg.hidden, .eps = c.eps, .add = @intFromBool(add) });
    a.add(out);
    try go(k.pdl, k.norm_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn conv(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, out: u64, rows: usize, side: u32) !void {
    if (rows == 0 or rows > cfg.block_size or side > 1) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(dyn);
    a.add(base);
    a.add(ConvArgs{ .rows = @intCast(rows), .width = cfg.hidden, .block = cfg.block_size, .groups = cfg.conv_groups, .side = side });
    a.add(out);
    try go(k.pdl, k.conv_fn, s, .{ .x = (cfg.hidden + 255) / 256, .y = @intCast(rows) }, 256, &a);
}

pub fn ctxKv(k: *const Kernels, s: cuda.Stream, kr: u64, vr: u64, kw: u64, ring_k: u64, ring_v: u64, rows: usize, pos0: u64, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256 or pos0 > std.math.maxInt(u32) - rows) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(kr);
    a.add(vr);
    a.add(kw);
    a.add(CtxArgs{ .rows = @intCast(rows), .pos0 = @intCast(pos0), .ring = cfg.ring_size, .eps = c.eps, .theta = c.theta });
    a.add(ring_k);
    a.add(ring_v);
    try go(k.pdl, k.ctx_kv_fn, s, .{ .x = cfg.kv_heads, .y = @intCast(rows) }, 32, &a);
}

/// WP5-1: the graphed absorb's ctx_kv: pos reads the device meta buffer's start + rows, so one
/// captured graph per rows serves every start without re-capturing.
pub fn ctxKvMeta(k: *const Kernels, s: cuda.Stream, kr: u64, vr: u64, kw: u64, meta: u64, ring_k: u64, ring_v: u64, rows: usize, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(kr);
    a.add(vr);
    a.add(kw);
    a.add(CtxArgs{ .rows = @intCast(rows), .pos0 = 0, .ring = cfg.ring_size, .eps = c.eps, .theta = c.theta });
    a.add(meta);
    a.add(ring_k);
    a.add(ring_v);
    try go(k.pdl, k.ctx_kv_meta_fn, s, .{ .x = cfg.kv_heads, .y = @intCast(rows) }, 32, &a);
}

/// WP5-1: one launch, no DRAM partials, no merge pass; each (head, row) CTA holds its warp's
/// online recursion and merges it in shared memory before the one BF16 store (fast mode).
pub fn attendFused(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, ring_k: u64, ring_v: u64, meta: u64, out: u64, a_in: AttendArgs) !void {
    if (a_in.rows == 0 or a_in.rows > cfg.block_size or a_in.chunks == 0) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(ring_k);
    a.add(ring_v);
    a.add(meta);
    a.add(a_in);
    a.add(out);
    try go(k.pdl, k.fused_fn, s, .{ .x = cfg.kv_heads, .y = a_in.rows }, 128, &a);
}

/// WP5-1: the vectorized conv (uint4 pieces, 16 bytes per lane step); same math as tf_fn_df2_conv.
pub fn convVec(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, out: u64, rows: usize, side: u32, width: u32, groups: u32) !void {
    if (rows == 0 or rows > cfg.block_size or side > 1) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(dyn);
    a.add(base);
    a.add(ConvArgs{ .rows = @intCast(rows), .width = width, .block = cfg.block_size, .groups = groups, .side = side });
    a.add(out);
    try go(k.pdl, k.conv_vec_fn, s, .{ .x = (width + 2047) / 2048, .y = @intCast(rows) }, 256, &a);
}

pub fn blockQkv(k: *const Kernels, s: cuda.Stream, qr: u64, kr: u64, vr: u64, qw: u64, kw: u64, meta: u64, q: u64, kb: u64, vb: u64, c: *const cfg.Config) !void {
    var a: cuda.Args = .{};
    a.add(qr);
    a.add(kr);
    a.add(vr);
    a.add(qw);
    a.add(kw);
    a.add(meta);
    a.add(BlockQkvArgs{ .rows = cfg.block_size, .block = cfg.block_size, .eps = c.eps, .theta = c.theta });
    a.add(q);
    a.add(kb);
    a.add(vb);
    try go(k.pdl, k.block_qkv_fn, s, .{ .x = cfg.q_heads + cfg.kv_heads, .y = cfg.block_size }, 32, &a);
}

pub fn attend(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, ring_k: u64, ring_v: u64, meta: u64, part: u64, out: u64, a_in: AttendArgs) !void {
    if (a_in.rows == 0 or a_in.rows > cfg.block_size or a_in.chunks == 0) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(ring_k);
    a.add(ring_v);
    a.add(meta);
    a.add(a_in);
    a.add(part);
    try go(k.pdl, k.attend_fn, s, .{ .x = cfg.kv_heads, .y = a_in.rows, .z = a_in.chunks }, 128, &a);
    var m: cuda.Args = .{};
    m.add(part);
    m.add(a_in);
    m.add(out);
    try go(k.pdl, k.merge_fn, s, .{ .x = cfg.q_heads, .y = a_in.rows }, 32, &m);
}

pub fn silu(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, count: usize) !void {
    if (count == 0) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(gate);
    a.add(up);
    a.add(ActArgs{ .count = @intCast(count) });
    a.add(out);
    try go(k.pdl, k.silu_fn, s, .{ .x = @intCast((count + 255) / 256) }, 256, &a);
}

pub fn topk(k: *const Kernels, s: cuda.Stream, logits: u64, part_vals: u64, part_ids: u64, vals: u64, ids: u64, rows: usize) !void {
    if (rows == 0 or rows != cfg.draft_rows) return error.DFlash2Shape;
    const shape: TopkArgs = .{ .rows = @intCast(rows), .vocab = cfg.vocab, .k = cfg.top_k, .stride = cfg.vocab };
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(shape);
    a.add(part_vals);
    a.add(part_ids);
    try go(k.pdl, k.topk_part_fn, s, .{ .x = cfg.topk_splits, .y = @intCast(rows) }, 256, &a);
    var m: cuda.Args = .{};
    m.add(part_vals);
    m.add(part_ids);
    m.add(shape);
    m.add(vals);
    m.add(ids);
    try go(k.pdl, k.topk_merge_fn, s, .{ .x = @intCast(rows) }, 32, &m);
}

pub fn walk(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, hid: u64, pred_cb: u64, succ_cb: u64, seq: u64, c: *const cfg.Config) !void {
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(hid);
    a.add(pred_cb);
    a.add(succ_cb);
    a.add(WalkArgs{ .slots = cfg.draft_rows, .rank = cfg.rank, .top = cfg.top_k, .vocab = cfg.vocab, .softcap = c.softcap });
    a.add(seq);
    try go(k.pdl, k.walk_fn, s, .{ .x = 1 }, 256, &a);
}

/// Host mirror of tf_fn_df2_attend / tf_fn_df2_attend_fused key visibility mask.
pub fn attendKeyLive(key: u32, in_block: u32, lo: u32, row_lo: u32, retained: u32, causal: bool) bool {
    const is_ctx = key < retained;
    return if (is_ctx) (lo + key) >= row_lo else (!causal or (key - retained) <= in_block);
}

test "Flash Next DFlash2 AttendArgs ABI layout and causal block attention mask" {
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(AttendArgs));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(AttendArgs, "causal"));
    const retained: u32 = 2047;
    const lo: u32 = 100;
    const anchor: u32 = lo + retained;
    const window: u32 = cfg.window_size;
    for (0..cfg.block_size) |r_us| {
        const in_block: u32 = @intCast(r_us);
        const reach = anchor + in_block + 1;
        const row_lo = if (reach > window) reach - window else 0;
        // Context keys: live iff pos_q - pos_k < window
        try std.testing.expectEqual(in_block == 0, attendKeyLive(0, in_block, lo, row_lo, retained, true));
        try std.testing.expect(attendKeyLive(retained - 1, in_block, lo, row_lo, retained, true));
        // Block keys: causal sees only j <= in_block; non-causal sees all block keys
        for (0..cfg.block_size) |j_us| {
            const j: u32 = @intCast(j_us);
            try std.testing.expectEqual(j <= in_block, attendKeyLive(retained + j, in_block, lo, row_lo, retained, true));
            try std.testing.expect(attendKeyLive(retained + j, in_block, lo, row_lo, retained, false));
        }
    }
}
