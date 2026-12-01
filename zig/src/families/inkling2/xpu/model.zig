//! Inkling 2 Mini's resident text model on the XPU backend: checkpoint weights validated by name, dtype and shape,
//! then uploaded to device buffers as stored (experts stay NVFP4 or MXFP8; nothing is decoded or repacked here).
const std = @import("std");
const xpu = @import("xpu");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const st = @import("core").safetensors;
const images = @import("inkling2_xpu_images");
const attention = @import("attention.zig");
const attention_plan = @import("attention_plan.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const loop = @import("loop.zig");
const fuse = @import("fuse.zig");
const runtime = @import("runtime.zig");
const dense = @import("dense.zig");
const dense_q8 = @import("dense_q8.zig");
const dense_nvfp4 = @import("dense_nvfp4.zig");
const prefill_kernels = @import("prefill_kernels.zig");
const prefill_experts = @import("prefill_experts.zig");
const q8 = @import("q8.zig");
const proxy4 = @import("proxy4.zig");
const head_lazy = @import("head_lazy.zig");
const place_mod = @import("place.zig");

const rt = xpu.rt;
const loader = xpu.loader;

pub const DType = st.DType;

/// One checkpoint tensor resident on the device (or in pinned host memory when `host`). The buffer starts at offset 0.
pub const Tensor = struct {
    buf: rt.Buffer,
    bytes: usize,
    dtype: DType,
    shape: [st.max_rank]usize = @splat(1),
    rank: usize = 0,
    host: bool = false,
    /// A dense matrix re-encoded at load to q8.zig's blocks (`dtype` is u8, `shape` the matrix's [n][k]); `bytes` is the codes then the scales.
    q8: bool = false,

    pub fn count(self: Tensor) usize {
        return self.bytes / self.dtype.size();
    }

    /// The tensor's bytes as host memory; only pinned host tensors have one.
    pub fn hostSlice(self: Tensor, comptime T: type) ?[]const T {
        if (!self.host) return null;
        const base: [*]const T = @ptrCast(@alignCast(self.buf.ptr.?));
        return base[0 .. self.bytes / @sizeOf(T)];
    }
};
pub const DynamicConv = struct { static_w: Tensor, projection: Tensor };
pub const Conv = union(enum) { static: Tensor, dynamic: DynamicConv };
pub const Controller = struct { down: Tensor, forget: Tensor, gain: Tensor };
pub const AttentionWeights = struct {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wr: Tensor,
    wo: Tensor,
    gate: Tensor,
    sink: Tensor,
    q_scale: Tensor,
    rel_scale: Tensor,
    rel_projection: Tensor,
    k_conv: Conv,
    v_conv: Conv,
    q_norm: Tensor,
    k_norm: Tensor,
    v_norm: Tensor,
};
/// NVFP4: `weight` u8 pairs, `scale` FP8 E4M3 per 16, `amax` per expert and the outer-scale `denominator`.
/// MXFP8: `weight` FP8 E4M3, `scale` E8M0 bytes per 32; no `amax`, no `denominator`.
pub const ExpertMatrix = struct {
    weight: Tensor,
    scale: Tensor,
    amax: ?Tensor = null,
    denominator: ?Tensor = null,
};
pub const LayerWeights = struct {
    attn: AttentionWeights,
    attn_conv: Tensor,
    mlp_norm: Tensor,
    mlp_conv: Tensor,
    router_weight: Tensor,
    router_bias: Tensor,
    gu: ExpertMatrix,
    down: ExpertMatrix,
    controllers: ?[4]Controller,
};
pub const Weights = struct {
    embed: Tensor,
    embed_norm: Tensor,
    norm: Tensor,
    /// The checkpoint's BF16 head; empty (no buffer) when the Q8 head replaced it (`Options.keep_bf16_head` false).
    unembed: Tensor,
    /// The head's first `unpadded_vocab` rows as Q8_0 blocks, when `Options.dense` is `.q8`.
    unembed_q8: ?Tensor,
    /// The head's first `unpadded_vocab` rows as proxy4.zig's block-32 signed 4-bit proxy, when `XPU_HEAD_LAZY=1` keeps
    /// the bf16 head on the device (the exact rescore reads it). The lazy head's candidate pass reads this.
    unembed_q4: ?Tensor,
    output_query: Tensor,
    cross_queries: Tensor,
    cross_kv_queries: Tensor,
    attn_queries: [23]Tensor,
    mlp_queries: [24]Tensor,
    layers: [24]LayerWeights,
};

/// The production kernels of every slice, built from the embedded images (`inkling2_xpu_images`): the modules own the
/// code, each wrapper holds the kernels made from one of them.
pub const Pipelines = struct {
    modules: [image_count]xpu.Module,
    attention: attention.Kernels,
    glue: glue.Pipelines,
    experts: experts.Kernels,
    /// Same kernels as `experts`, compiled at GRF 128. Verify uses it when rows are greater than 1.
    experts_mrow: experts.Kernels,
    loop: loop.Pipelines,
    fuse: fuse.Pipelines,
    runtime: runtime.Pipelines,
    dense: dense.Kernels,
    dense_q8: dense_q8.Kernels,
    /// WP-4A (TF_DFLASH2_Q4=1): DFlash 2's NVFP4 dense projections, the nGEN image `ink2_dense_nvfp4_ngen`. Loaded
    /// always like the other nGEN images; only a drafter whose weights were encoded with the switch launches it.
    dense_nvfp4: dense_nvfp4.Kernels,
    /// XPU_HEAD_LAZY=1: the proxy head's candidate selection, the bf16 rescore and the pick.
    head_lazy: head_lazy.Kernels,
    prefill: prefill_kernels.Kernels,
    prefill_experts: prefill_experts.Kernels,

    const image_count = 21;

    fn native(ctx: *const xpu.Context, comptime name: []const u8) !xpu.Module {
        return xpu.Module.loadNative(ctx, &@field(images, name));
    }

    pub fn load(ctx: *const xpu.Context) !Pipelines {
        var p: Pipelines = undefined;
        var loaded: usize = 0;
        errdefer for (p.modules[0..loaded]) |*mod| mod.unload();
        inline for (.{ "attention", "prompt", "glue", "experts", "loop", "fuse", "runtime", "dense", "dense_q8", "prefill", "prefill_experts", "experts_mrow", "experts_fast", "ink2_nvfp4_gu_ngen", "ink2_nvfp4_down_ngen", "attention_fast", "head_lazy", "combine_fast", "ink2_nvfp4_gu_ngen_mr", "ink2_nvfp4_down_ngen_mr", "ink2_dense_nvfp4_ngen" }, 0..) |name, i| {
            p.modules[i] = try native(ctx, name);
            loaded += 1;
        }
        p.attention = try attention.Kernels.init(p.modules[0], p.modules[1]);
        errdefer p.attention.deinit();
        p.attention.fast = try attention.FastKernels.init(p.modules[15]);
        errdefer if (p.attention.fast) |*f| f.deinit();
        p.glue = try glue.Pipelines.load(p.modules[2], false);
        errdefer p.glue.deinit();
        p.experts = try experts.Kernels.load(&p.modules[3], experts.default_prefix, null);
        errdefer p.experts.deinit();
        p.experts_mrow = try experts.Kernels.load(&p.modules[11], experts.default_prefix, null);
        errdefer p.experts_mrow.deinit();
        // The factored one-row NVFP4 decode: the switch picks its kernels, 0 leaves them unused (the baseline runs).
        try p.experts.loadFast(&p.modules[12], experts.default_prefix);
        try p.experts.loadNgen(&p.modules[13], &p.modules[14]);
        // WP-3B-2: the grouped 2 to 8 row pair (`XPU_NVFP4_FAST=3` with `XPU_NVFP4_MR=1` picks it; off by default).
        try p.experts.loadNgenMr(&p.modules[18], &p.modules[19]);
        // WP-2B: the slot-order combine pair (`XPU_COMBINE_FAST=1` picks it; 0 leaves it unused).
        try p.experts.loadCombineFast(&p.modules[17]);
        const fast_mode = experts.nvfp4FastMode();
        const fast_name: []const u8 = switch (fast_mode) {
            1 => "bf16",
            2 => "fp16",
            else => "ngen",
        };
        if (fast_mode != 0) std.log.info("inkling2: XPU_NVFP4_FAST={d}: one-row NVFP4 decode takes the factored kernels ({s})", .{ fast_mode, fast_name });
        if (fast_mode == 3 and experts.nvfp4Mr()) std.log.info("inkling2: XPU_NVFP4_MR=1: 2 to 8 row NVFP4 decode takes the grouped nGEN kernels", .{});
        p.loop = try loop.Pipelines.load(p.modules[4]);
        errdefer p.loop.deinit();
        p.fuse = try fuse.Pipelines.load(p.modules[5]);
        errdefer p.fuse.deinit();
        p.runtime = try runtime.Pipelines.load(p.modules[6], false);
        errdefer p.runtime.deinit();
        p.dense = try dense.Kernels.load(p.modules[7], false);
        errdefer p.dense.deinit();
        p.dense_q8 = try dense_q8.Kernels.load(p.modules[8], false);
        errdefer p.dense_q8.deinit();
        p.dense_nvfp4 = try dense_nvfp4.Kernels.load(p.modules[20]);
        errdefer p.dense_nvfp4.deinit();
        p.prefill = try prefill_kernels.Kernels.load(p.modules[9]);
        errdefer p.prefill.deinit();
        p.head_lazy = try head_lazy.Kernels.loadModule(p.modules[16]);
        errdefer p.head_lazy.deinit();
        p.prefill_experts = try prefill_experts.Kernels.load(p.modules[10]);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.prefill_experts.deinit();
        p.head_lazy.deinit();
        p.prefill.deinit();
        p.dense_nvfp4.deinit();
        p.dense_q8.deinit();
        p.dense.deinit();
        p.runtime.deinit();
        p.loop.deinit();
        p.fuse.deinit();
        p.experts_mrow.deinit();
        p.experts.deinit();
        p.glue.deinit();
        p.attention.deinit();
        for (&p.modules) |*mod| mod.unload();
        p.* = undefined;
    }
};

/// How the dense weights (attention projections, the gate, the unembedding head) are held on the device.
pub const DenseFormat = enum {
    /// Re-encoded at load to Q8_0 blocks (q8.zig): int8 codes and one fp16 scale a 32 values, about half the bytes of bf16.
    q8,
    /// As stored: bf16.
    bf16,
};

pub const Options = struct {
    /// Keep the token embedding in pinned host memory instead of VRAM (the plan's S2). Default: on the device.
    embed_host: bool = false,
    /// The dense weights' format on the device. `XPU_DENSE=bf16` (or `q8`) in the environment overrides this at load,
    /// so the format A/B is one flag on any binary.
    dense: DenseFormat = .q8,
    /// With `.q8`, keep the checkpoint's bf16 head on the device as well. DSpark's drafter reads that head (its base
    /// kernel and its one-time fold), so a drafter needs it; without one, `false` gives back about 0.93 GB.
    keep_bf16_head: bool = true,
    /// TP 1 is the full checkpoint. A rank above that loads only its heads and experts.
    place: place_mod.Place = .{},
};

/// `options` with the `XPU_DENSE` environment override applied.
fn withEnvironment(options: Options) Options {
    var out = options;
    if (std.c.getenv("XPU_DENSE")) |v| {
        const text = std.mem.span(v);
        if (std.mem.eql(u8, text, "bf16")) out.dense = .bf16 else if (std.mem.eql(u8, text, "q8")) out.dense = .q8;
    }
    return out;
}

pub fn admitConfig(c: *const cfg.Config) !void {
    const t = c.text;
    const l = t.loop orelse return error.Inkling2NotMini;
    if (l.passes != 3 or l.core_start != 6 or l.core_end != 18 or l.gate_rank != 64)
        return error.UnsupportedInkling2Loop;
    if (t.hidden != 2304 or t.layers != 24 or t.vocab != 201024 or t.unpadded_vocab != 200058 or
        t.window != 1024 or t.d_rel != 16 or t.rel_extent != 1024 or t.log_floor != 8192 or
        t.block != 6 or t.experts != 128 or t.topk != 8 or t.expert_inter != 1152 or
        t.max_context != 1048576) return error.UnsupportedInkling2Geometry;
    for ([_]cfg.Heads{ t.local, t.global }) |h| if (h.q != 24 or h.kv != 8 or h.dim != 128)
        return error.UnsupportedInkling2Geometry;
    if (t.eps != 1e-6 or t.log_alpha != 0.1 or t.qk_clip != 22.627416997969522 or
        t.rel_clip != 8 or t.route_scale != 8 or t.gate_cap != 4 or t.up_cap != 25 or
        t.logit_cap != 30) return error.UnsupportedInkling2Constants;
}

/// Reads tensors by name, checks each one's dtype, shape and byte count, and (unless `dry`) uploads it.
/// A dry pass walks every name and checks it without allocating, so a wrong checkpoint is refused before any upload.
const Source = struct {
    l: *loader.Loader,
    owned: *std.ArrayList(rt.Buffer),
    gpa: std.mem.Allocator,
    dry: bool,
    embed_host: bool,
    options: Options = .{},
    scratch: ?*Scratch = null,

    /// Host buffers one matrix chunk is read into and encoded in.
    const Scratch = struct {
        raw: []u16,
        codes: []u8,
        scales: []u16,
        const values = 2 << 20;
    };

    fn require(s: *const Source, name: []const u8, dtype: DType, dims: []const usize) !loader.Info {
        const inf = s.l.map.get(name) orelse {
            std.log.err("inkling2: tensor missing: {s}", .{name});
            return error.MissingTensor;
        };
        if (inf.dt != dtype or inf.rank != dims.len) return error.UnexpectedInkling2Tensor;
        var count: usize = 1;
        for (dims, 0..) |d, i| {
            if (inf.shape[i] != d) return error.UnexpectedInkling2Tensor;
            count = std.math.mul(usize, count, d) catch return error.UnexpectedInkling2Tensor;
        }
        const want = std.math.mul(usize, count, dtype.size()) catch return error.UnexpectedInkling2Tensor;
        if (inf.len != want) return error.UnexpectedInkling2Tensor;
        return inf;
    }

    fn get(s: *Source, comptime fmt: []const u8, args: anytype, dtype: DType, dims: []const usize) !Tensor {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const inf = try s.require(name, dtype, dims);
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = @intCast(inf.len), .dtype = dtype, .shape = inf.shape, .rank = inf.rank };
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.load(name);
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }

    /// A bf16 matrix [n][k] as the options say: as stored, or (`.q8`) re-encoded to Q8_0 blocks as it streams in.
    /// `rows` limits the encoding to the matrix's first rows (the head's padding rows are never read).
    fn getDense(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, rows: ?usize) !Tensor {
        if (s.options.dense == .bf16) return s.get(fmt, args, .bf16, dims);
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const inf = try s.require(name, .bf16, dims);
        if (dims.len != 2 or !q8.admits(dims[1])) return error.UnexpectedInkling2Tensor;
        const n = rows orelse dims[0];
        const k = dims[1];
        // The head's weight is packed as DPAS tiles only when the tile head runs; the float head reads plane layout.
        const head = rows != null and dense_q8.tileHead();
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = if (head) q8.dpasBytes(n, k) else q8.bytes(n, k), .dtype = .u8, .shape = inf.shape, .rank = inf.rank, .q8 = true };
        t.shape[0] = n;
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.empty(t.bytes);
        errdefer t.buf.free();
        if (head) try s.encodeDpas(t.buf, inf, n, k) else try s.encodeInto(t.buf, inf, n, k);
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }

    /// The head only: plane codes, then one DPAS tile of 16 columns at a time.
    fn encodeDpas(s: *Source, dst: rt.Buffer, inf: loader.Info, n: usize, k: usize) !void {
        try s.ensureScratch();
        const sc = s.scratch.?;
        const nb = k / q8.block;
        const tile = try s.gpa.alloc(u8, q8.dpasBytes(16, k));
        defer s.gpa.free(tile);
        const base: [*]u8 = @ptrCast(dst.ptr.?);
        const sc_base = q8.dpasTiles(n) * nb * 512;
        var row: usize = 0;
        var ti: usize = 0;
        while (row < n) {
            const m = @min(16, n - row);
            try loader.readExact(inf.fd, std.mem.sliceAsBytes(sc.raw[0 .. m * k]), inf.off + @as(u64, row) * k * 2);
            q8.encodeRows(sc.raw[0 .. m * k], m, k, sc.codes[0 .. m * k], sc.scales[0 .. m * nb]);
            q8.repackDpas(sc.codes[0 .. m * k], sc.scales[0 .. m * nb], m, k, tile);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + ti * nb * 512, .len = nb * 512 }, tile[0 .. nb * 512]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + sc_base + ti * nb * 32, .len = nb * 32 }, tile[nb * 512 ..][0 .. nb * 32]);
            try s.l.r.sync();
            row += m;
            ti += 1;
        }
    }

    fn ensureScratch(s: *Source) !void {
        if (s.scratch != null) return;
        const sc = try s.gpa.create(Scratch);
        errdefer s.gpa.destroy(sc);
        sc.raw = try s.gpa.alloc(u16, Scratch.values);
        errdefer s.gpa.free(sc.raw);
        sc.codes = try s.gpa.alloc(u8, Scratch.values);
        errdefer s.gpa.free(sc.codes);
        sc.scales = try s.gpa.alloc(u16, Scratch.values / q8.block);
        s.scratch = sc;
    }

    fn encodeInto(s: *Source, dst: rt.Buffer, inf: loader.Info, n: usize, k: usize) !void {
        try s.ensureScratch();
        const sc = s.scratch.?;
        const nb = k / q8.block;
        const per = @max(1, Scratch.values / k);
        const base: [*]u8 = @ptrCast(dst.ptr.?);
        var row: usize = 0;
        while (row < n) {
            const m = @min(per, n - row);
            try loader.readExact(inf.fd, std.mem.sliceAsBytes(sc.raw[0 .. m * k]), inf.off + @as(u64, row) * k * 2);
            q8.encodeRows(sc.raw[0 .. m * k], m, k, sc.codes[0 .. m * k], sc.scales[0 .. m * nb]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + row * k, .len = m * k }, sc.codes[0 .. m * k]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + q8.scaleOffset(n, k) + row * nb * 2, .len = m * nb * 2 }, std.mem.sliceAsBytes(sc.scales[0 .. m * nb]));
            try s.l.r.sync();
            row += m;
        }
    }

    /// A row range of a bf16 or raw matrix, packed at the start of the device buffer. TP 1 does not call this.
    fn getRows(s: *Source, comptime fmt: []const u8, args: anytype, dtype: DType, dims: []const usize, row0: usize, rows: usize) !Tensor {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const inf = try s.require(name, dtype, dims);
        const k = if (dims.len > 1) dims[1] else 1;
        const stride = k * dtype.size();
        const nbytes = rows * stride;
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = nbytes, .dtype = dtype, .shape = inf.shape, .rank = inf.rank };
        t.shape[0] = rows;
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.empty(nbytes);
        errdefer t.buf.free();
        const host = try s.gpa.alloc(u8, nbytes);
        defer s.gpa.free(host);
        try loader.readExact(inf.fd, host, inf.off + @as(u64, row0) * stride);
        try s.l.r.upload(t.buf, host);
        // the copy reads `host` until a wait covers it (stream.zig): wait before the defer frees it
        try s.l.r.sync();
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }

    /// Q8 of rows [row0, row0+n) of a bf16 matrix. The stored shape stays the checkpoint's; the device shape is the slice.
    fn getDenseAt(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, row0: usize, n: usize) !Tensor {
        if (s.options.dense == .bf16) return s.getRows(fmt, args, .bf16, dims, row0, n);
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const inf = try s.require(name, .bf16, dims);
        const k = dims[1];
        if (!q8.admits(k)) return error.UnexpectedInkling2Tensor;
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = q8.bytes(n, k), .dtype = .u8, .shape = inf.shape, .rank = inf.rank, .q8 = true };
        t.shape[0] = n;
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.empty(t.bytes);
        errdefer t.buf.free();
        try s.encodeRange(t.buf, inf, row0, n, k);
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }

    fn encodeRange(s: *Source, dst: rt.Buffer, inf: loader.Info, row0: usize, n: usize, k: usize) !void {
        if (s.scratch == null) {
            const sc = try s.gpa.create(Scratch);
            errdefer s.gpa.destroy(sc);
            sc.raw = try s.gpa.alloc(u16, Scratch.values);
            errdefer s.gpa.free(sc.raw);
            sc.codes = try s.gpa.alloc(u8, Scratch.values);
            errdefer s.gpa.free(sc.codes);
            sc.scales = try s.gpa.alloc(u16, Scratch.values / q8.block);
            s.scratch = sc;
        }
        const sc = s.scratch.?;
        const nb = k / q8.block;
        const per = @max(1, Scratch.values / k);
        const base: [*]u8 = @ptrCast(dst.ptr.?);
        var row: usize = 0;
        while (row < n) {
            const m = @min(per, n - row);
            try loader.readExact(inf.fd, std.mem.sliceAsBytes(sc.raw[0 .. m * k]), inf.off + @as(u64, row0 + row) * k * 2);
            q8.encodeRows(sc.raw[0 .. m * k], m, k, sc.codes[0 .. m * k], sc.scales[0 .. m * nb]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + row * k, .len = m * k }, sc.codes[0 .. m * k]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + q8.scaleOffset(n, k) + row * nb * 2, .len = m * nb * 2 }, std.mem.sliceAsBytes(sc.scales[0 .. m * nb]));
            try s.l.r.sync();
            row += m;
        }
    }

    /// Proxy4 of rows [0, n) of the bf16 head, when `XPU_HEAD_LAZY=1` keeps the bf16 head on the device. The stored shape
    /// stays the checkpoint's; the device shape is the rows the head computes.
    fn getDenseQ4(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, rows: usize) !Tensor {
        return s.getDenseQ4At(fmt, args, dims, 0, rows);
    }

    /// WP-2A (TP 2): Proxy4 of rows [row0, row0+n) of the bf16 head, so a split rank encodes only its vocabulary slice.
    /// The stored shape stays the checkpoint's; the device shape is the slice (the kernels read it at an offset of 0).
    fn getDenseQ4At(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, row0: usize, n: usize) !Tensor {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const inf = try s.require(name, .bf16, dims);
        if (dims.len != 2 or !proxy4.admits(dims[1])) return error.UnexpectedInkling2Tensor;
        const k = dims[1];
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = proxy4.bytes(n, k), .dtype = .u8, .shape = inf.shape, .rank = inf.rank, .q8 = true };
        t.shape[0] = n;
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.empty(t.bytes);
        errdefer t.buf.free();
        try s.encodeRangeQ4(t.buf, inf, row0, n, k);
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }

    /// The proxy's codes then scales, one chunk of rows at a time (half the codes of Q8, so twice the rows a chunk).
    fn encodeRangeQ4(s: *Source, dst: rt.Buffer, inf: loader.Info, row0: usize, n: usize, k: usize) !void {
        try s.ensureScratch();
        const sc = s.scratch.?;
        const nb = k / proxy4.block;
        const half = k / 2;
        const per = @max(1, Scratch.values / k);
        const base: [*]u8 = @ptrCast(dst.ptr.?);
        var row: usize = 0;
        while (row < n) {
            const m = @min(per, n - row);
            try loader.readExact(inf.fd, std.mem.sliceAsBytes(sc.raw[0 .. m * k]), inf.off + @as(u64, row0 + row) * k * 2);
            proxy4.encodeRows(sc.raw[0 .. m * k], m, k, sc.codes[0 .. m * half], sc.scales[0 .. m * nb]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + row * half, .len = m * half }, sc.codes[0 .. m * half]);
            try s.l.r.upload(.{ .rt = dst.rt, .ptr = base + proxy4.scaleOffset(n, k) + row * nb * 2, .len = m * nb * 2 }, std.mem.sliceAsBytes(sc.scales[0 .. m * nb]));
            try s.l.r.sync();
            row += m;
        }
    }

    fn freeScratch(s: *Source) void {
        if (s.scratch) |sc| {
            s.gpa.free(sc.raw);
            s.gpa.free(sc.codes);
            s.gpa.free(sc.scales);
            s.gpa.destroy(sc);
            s.scratch = null;
        }
    }

    /// As `get`, in pinned host memory when `embed_host` (the table the kernels read a row at a time over PCIe).
    fn getEmbed(s: *Source, comptime name: []const u8, dtype: DType, dims: []const usize) !Tensor {
        if (!s.embed_host) return s.get(name, .{}, dtype, dims);
        const inf = try s.require(name, dtype, dims);
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = @intCast(inf.len), .dtype = dtype, .shape = inf.shape, .rank = inf.rank, .host = true };
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.emptyHost(@intCast(inf.len));
        errdefer t.buf.free();
        const dst: [*]u8 = @ptrCast(t.buf.ptr.?);
        try loader.readExact(inf.fd, dst[0..@intCast(inf.len)], inf.off);
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }
};

fn getCols(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, c0: usize, kc: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const inf = try s.require(name, .bf16, dims);
    const n = dims[0];
    const k = dims[1];
    if (s.options.dense == .bf16) {
        var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = n * kc * 2, .dtype = .bf16, .shape = inf.shape, .rank = inf.rank };
        t.shape[1] = kc;
        if (s.dry) return t;
        try s.owned.ensureUnusedCapacity(s.gpa, 1);
        t.buf = try s.l.empty(t.bytes);
        errdefer t.buf.free();
        const row = try s.gpa.alloc(u16, k);
        defer s.gpa.free(row);
        const out = try s.gpa.alloc(u16, n * kc);
        defer s.gpa.free(out);
        for (0..n) |i| {
            try loader.readExact(inf.fd, std.mem.sliceAsBytes(row), inf.off + @as(u64, i) * k * 2);
            @memcpy(out[i * kc ..][0..kc], row[c0 .. c0 + kc]);
        }
        try s.l.r.upload(t.buf, std.mem.sliceAsBytes(out));
        try s.l.r.sync();
        s.owned.appendAssumeCapacity(t.buf);
        return t;
    }
    if (!q8.admits(kc)) return error.UnexpectedInkling2Tensor;
    var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = q8.bytes(n, kc), .dtype = .u8, .shape = inf.shape, .rank = inf.rank, .q8 = true };
    t.shape[1] = kc;
    if (s.dry) return t;
    try s.owned.ensureUnusedCapacity(s.gpa, 1);
    t.buf = try s.l.empty(t.bytes);
    errdefer t.buf.free();
    const row = try s.gpa.alloc(u16, k);
    defer s.gpa.free(row);
    const slim = try s.gpa.alloc(u16, kc);
    defer s.gpa.free(slim);
    const scales = try s.gpa.alloc(u16, kc / q8.block);
    defer s.gpa.free(scales);
    // the whole device image on the host (codes of every row, then the scales), so no host buffer changes under a
    // queued copy: one upload, then a wait before the defer frees it
    const image = try s.gpa.alloc(u8, t.bytes);
    defer s.gpa.free(image);
    const sb = kc / q8.block * 2;
    for (0..n) |i| {
        try loader.readExact(inf.fd, std.mem.sliceAsBytes(row), inf.off + @as(u64, i) * k * 2);
        @memcpy(slim, row[c0 .. c0 + kc]);
        q8.encodeRows(slim, 1, kc, image[i * kc ..][0..kc], scales);
        @memcpy(image[q8.scaleOffset(n, kc) + i * sb ..][0..sb], std.mem.sliceAsBytes(scales));
    }
    try s.l.r.upload(t.buf, image);
    try s.l.r.sync();
    s.owned.appendAssumeCapacity(t.buf);
    return t;
}

fn expertAt(s: *Source, comptime fmt: []const u8, args: anytype, dtype: DType, dims: []const usize, e0: usize, nexp: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const inf = try s.require(name, dtype, dims);
    const one: usize = if (dims.len == 1) dtype.size() else dims[1] * dims[2] * dtype.size();
    const nbytes = nexp * one;
    var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = nbytes, .dtype = dtype, .shape = inf.shape, .rank = inf.rank };
    t.shape[0] = nexp;
    if (s.dry) return t;
    try s.owned.ensureUnusedCapacity(s.gpa, 1);
    t.buf = try s.l.empty(nbytes);
    errdefer t.buf.free();
    const host = try s.gpa.alloc(u8, nbytes);
    defer s.gpa.free(host);
    try loader.readExact(inf.fd, host, inf.off + @as(u64, e0) * one);
    try s.l.r.upload(t.buf, host);
    try s.l.r.sync();
    s.owned.appendAssumeCapacity(t.buf);
    return t;
}

fn matrixAt(s: *Source, layer: u32, comptime suffix: []const u8, precision: layer_plan.Precision, rows: usize, k: usize, e0: usize, nexp: usize) !ExpertMatrix {
    const base = "model.llm.layers.{d}.mlp.experts." ++ suffix;
    switch (precision) {
        .nvfp4 => return .{
            .weight = try expertAt(s, base ++ "_weight", .{layer}, .u8, &.{ 128, rows, k / 2 }, e0, nexp),
            .scale = try expertAt(s, base ++ "_weight_scale", .{layer}, .f8_e4m3, &.{ 128, rows, k / 16 }, e0, nexp),
            .amax = try expertAt(s, base ++ "_weight_amax", .{layer}, .f32, &.{128}, e0, nexp),
            .denominator = try s.get(base ++ "_weight_outer_scale_denominator", .{layer}, .f32, &.{1}),
        },
        .mxfp8 => return .{
            .weight = try expertAt(s, base ++ "_weight", .{layer}, .f8_e4m3, &.{ 128, rows, k }, e0, nexp),
            .scale = try expertAt(s, base ++ "_weight_scale", .{layer}, .u8, &.{ 128, rows, k / 32 }, e0, nexp),
        },
    }
}

fn matrix(s: *Source, layer: u32, comptime suffix: []const u8, precision: layer_plan.Precision, rows: usize, k: usize) !ExpertMatrix {
    const base = "model.llm.layers.{d}.mlp.experts." ++ suffix;
    const e = 128;
    switch (precision) {
        .nvfp4 => return .{
            .weight = try s.get(base ++ "_weight", .{layer}, .u8, &.{ e, rows, k / 2 }),
            .scale = try s.get(base ++ "_weight_scale", .{layer}, .f8_e4m3, &.{ e, rows, k / 16 }),
            .amax = try s.get(base ++ "_weight_amax", .{layer}, .f32, &.{e}),
            .denominator = try s.get(base ++ "_weight_outer_scale_denominator", .{layer}, .f32, &.{1}),
        },
        .mxfp8 => return .{
            .weight = try s.get(base ++ "_weight", .{layer}, .f8_e4m3, &.{ e, rows, k }),
            .scale = try s.get(base ++ "_weight_scale", .{layer}, .u8, &.{ e, rows, k / 32 }),
        },
    }
}

fn loadConv(s: *Source, layer: u32, comptime role: []const u8, global: bool) !Conv {
    if (!global) return .{ .static = try s.get("model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight", .{layer}, .bf16, &.{ 1024, 1, 4 }) };
    return .{ .dynamic = .{
        .static_w = try s.get("model.llm.layers.{d}.attn." ++ role ++ "_sconv.static_w", .{layer}, .bf16, &.{ 4, 1024 }),
        .projection = try s.get("model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight_proj", .{layer}, .bf16, &.{ 32, 2304 }),
    } };
}

fn loadConvSplit(s: *Source, layer: u32, comptime role: []const u8, global: bool, pl: place_mod.Place) !Conv {
    const kv0: usize = pl.rank * pl.kvWidth();
    const kvn: usize = pl.kvWidth();
    if (!global) {
        const t = try byteSlice(s, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight", .{layer}, .bf16, &.{ 1024, 1, 4 }, kv0 * 8, kvn * 8);
        return .{ .static = t };
    }
    const proj0: usize = @as(usize, pl.rank) * 16;
    return .{ .dynamic = .{
        .static_w = try colSlice(s, "model.llm.layers.{d}.attn." ++ role ++ "_sconv.static_w", .{layer}, &.{ 4, 1024 }, kv0, kvn),
        .projection = try s.getRows("model.llm.layers.{d}.attn." ++ role ++ "_sconv.weight_proj", .{layer}, .bf16, &.{ 32, 2304 }, proj0, 16),
    } };
}

fn byteSlice(s: *Source, comptime fmt: []const u8, args: anytype, dtype: DType, dims: []const usize, off: usize, nbytes: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const inf = try s.require(name, dtype, dims);
    var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = nbytes, .dtype = dtype, .shape = inf.shape, .rank = inf.rank };
    t.shape[0] = nbytes / (dims[1] * dims[2] * dtype.size());
    if (s.dry) return t;
    try s.owned.ensureUnusedCapacity(s.gpa, 1);
    t.buf = try s.l.empty(nbytes);
    errdefer t.buf.free();
    const host = try s.gpa.alloc(u8, nbytes);
    defer s.gpa.free(host);
    try loader.readExact(inf.fd, host, inf.off + off);
    try s.l.r.upload(t.buf, host);
    try s.l.r.sync();
    s.owned.appendAssumeCapacity(t.buf);
    return t;
}

fn colSlice(s: *Source, comptime fmt: []const u8, args: anytype, dims: []const usize, c0: usize, kc: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const inf = try s.require(name, .bf16, dims);
    const n = dims[0];
    const k = dims[1];
    var t: Tensor = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = n * kc * 2, .dtype = .bf16, .shape = inf.shape, .rank = inf.rank };
    t.shape[1] = kc;
    if (s.dry) return t;
    try s.owned.ensureUnusedCapacity(s.gpa, 1);
    t.buf = try s.l.empty(t.bytes);
    errdefer t.buf.free();
    const row = try s.gpa.alloc(u16, k);
    defer s.gpa.free(row);
    const out = try s.gpa.alloc(u16, n * kc);
    defer s.gpa.free(out);
    for (0..n) |i| {
        try loader.readExact(inf.fd, std.mem.sliceAsBytes(row), inf.off + @as(u64, i) * k * 2);
        @memcpy(out[i * kc ..][0..kc], row[c0 .. c0 + kc]);
    }
    try s.l.r.upload(t.buf, std.mem.sliceAsBytes(out));
    try s.l.r.sync();
    s.owned.appendAssumeCapacity(t.buf);
    return t;
}

fn loadWeights(s: *Source, config: *const cfg.Config, wp: *const layer_plan.Plan) !Weights {
    var w: Weights = undefined;
    w.embed = try s.getEmbed("model.llm.embed.weight", .bf16, &.{ 201024, 2304 });
    w.embed_norm = try s.get("model.llm.embed_norm.weight", .{}, .bf16, &.{2304});
    w.norm = try s.get("model.llm.norm.weight", .{}, .bf16, &.{2304});
    w.unembed_q8 = null;
    w.unembed_q4 = null;
    const pl = s.options.place;
    if (s.options.dense == .q8) {
        w.unembed_q8 = if (pl.split())
            try s.getDenseAt("model.llm.unembed.weight", .{}, &.{ 201024, 2304 }, pl.vocabBase(), pl.vocabCount())
        else
            try s.getDense("model.llm.unembed.weight", .{}, &.{ 201024, 2304 }, config.text.unpadded_vocab);
    }
    if (s.options.dense == .q8 and !s.options.keep_bf16_head) {
        // the head's BF16 is validated, not uploaded
        _ = try s.require("model.llm.unembed.weight", .bf16, &.{ 201024, 2304 });
        w.unembed = .{ .buf = .{ .rt = s.l.r, .ptr = null, .len = 0 }, .bytes = 0, .dtype = .bf16 };
    } else if (pl.split()) {
        w.unembed = try s.getRows("model.llm.unembed.weight", .{}, .bf16, &.{ 201024, 2304 }, pl.vocabBase(), pl.vocabCount());
    } else w.unembed = try s.get("model.llm.unembed.weight", .{}, .bf16, &.{ 201024, 2304 });
    // XPU_HEAD_LAZY=1: the proxy of the rows the head computes (the padding rows are never read). The exact rescore reads
    // the bf16 head above, so the proxy comes only with it. WP-2A (TP 2): a split rank encodes its own vocabulary slice
    // (100,029 rows on rank 0, 100,029 on rank 1) and its kernels name candidates at a global id.
    if (head_lazy.on() and s.options.keep_bf16_head) {
        w.unembed_q4 = if (pl.split())
            try s.getDenseQ4At("model.llm.unembed.weight", .{}, &.{ 201024, 2304 }, pl.vocabBase(), pl.vocabCount())
        else
            try s.getDenseQ4("model.llm.unembed.weight", .{}, &.{ 201024, 2304 }, config.text.unpadded_vocab);
    }
    w.output_query = try s.get("model.llm.attn_res.output_query", .{}, .f32, &.{2304});
    w.cross_queries = try s.get("model.llm.middle_cycle_cross_pass_queries", .{}, .f32, &.{ 24, 2304 });
    w.cross_kv_queries = try s.get("model.llm.middle_cycle_cross_pass_kv_queries", .{}, .f32, &.{ 24, 2304 });
    for (&w.attn_queries, 0..) |*q, i| {
        const global = cfg.isGlobal(@intCast(i + 1));
        const dims: []const usize = if (global) &.{ 3, 2304 } else &.{2304};
        q.* = try s.get("model.llm.attn_res.attn_queries.{d}", .{i}, .f32, dims);
    }
    for (&w.mlp_queries, 0..) |*q, i| q.* = try s.get("model.llm.attn_res.mlp_queries.{d}", .{i}, .f32, &.{2304});
    for (&w.layers, 0..) |*l, i| {
        const layer: u32 = @intCast(i);
        const p = wp.at(layer);
        const global = p.kind == .global;
        const q_width: usize = @as(usize, p.heads.q) * p.heads.dim;
        const q0: usize = if (pl.split()) pl.rank * pl.qWidth() else 0;
        const qn: usize = if (pl.split()) pl.qWidth() else q_width;
        const kv0: usize = if (pl.split()) pl.rank * pl.kvWidth() else 0;
        const kvn: usize = if (pl.split()) pl.kvWidth() else 1024;
        const h0: usize = if (pl.split()) pl.rank * pl.qHeads() else 0;
        const hn: usize = if (pl.split()) pl.qHeads() else 24;
        // a sliding layer's three input norms are one stored tensor: uploaded once, shared by q, k and v
        const local_norm = if (!global) try s.get("model.llm.layers.{d}.attn_norm.weight", .{layer}, .bf16, &.{2304}) else undefined;
        l.attn = .{
            .wq = if (pl.split()) try s.getDenseAt("model.llm.layers.{d}.attn.wq_du.weight", .{layer}, &.{ q_width, 2304 }, q0, qn) else try s.getDense("model.llm.layers.{d}.attn.wq_du.weight", .{layer}, &.{ q_width, 2304 }, null),
            .wk = if (pl.split()) try s.getDenseAt("model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, &.{ 1024, 2304 }, kv0, kvn) else try s.getDense("model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, &.{ 1024, 2304 }, null),
            .wv = if (pl.split()) try s.getDenseAt("model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, &.{ 1024, 2304 }, kv0, kvn) else try s.getDense("model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, &.{ 1024, 2304 }, null),
            .wr = if (pl.split()) try s.getDenseAt("model.llm.layers.{d}.attn.wr_du.weight", .{layer}, &.{ 384, 2304 }, pl.rank * pl.relWidth(), pl.relWidth()) else try s.getDense("model.llm.layers.{d}.attn.wr_du.weight", .{layer}, &.{ 384, 2304 }, null),
            .wo = if (pl.split()) try getCols(s, "model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, &.{ 2304, q_width }, q0, qn) else try s.getDense("model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, &.{ 2304, q_width }, null),
            .gate = if (pl.split()) try s.getDenseAt("model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, &.{ q_width, 2304 }, q0, qn) else try s.getDense("model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, &.{ q_width, 2304 }, null),
            .sink = if (pl.split()) try s.getRows("model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}, .bf16, &.{ 24, 2304 }, h0, hn) else try s.get("model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}, .bf16, &.{ 24, 2304 }),
            .q_scale = if (pl.split()) try s.getRows("model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}, .bf16, &.{ 24, 128 }, h0, hn) else try s.get("model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}, .bf16, &.{ 24, 128 }),
            .rel_scale = if (pl.split()) try s.getRows("model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}, .bf16, &.{ 24, 16 }, h0, hn) else try s.get("model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}, .bf16, &.{ 24, 16 }),
            .rel_projection = try s.get("model.llm.layers.{d}.attn.rel_logits_proj.proj", .{layer}, .bf16, &.{ 16, p.extent }),
            .k_conv = if (pl.split()) try loadConvSplit(s, layer, "k", global, pl) else try loadConv(s, layer, "k", global),
            .v_conv = if (pl.split()) try loadConvSplit(s, layer, "v", global, pl) else try loadConv(s, layer, "v", global),
            .q_norm = if (global) try s.get("model.llm.layers.{d}.q_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .k_norm = if (global) try s.get("model.llm.layers.{d}.k_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
            .v_norm = if (global) try s.get("model.llm.layers.{d}.v_input_norm.weight", .{layer}, .bf16, &.{2304}) else local_norm,
        };
        l.attn_conv = try s.get("model.llm.layers.{d}.attn_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.mlp_norm = try s.get("model.llm.layers.{d}.mlp_norm.weight", .{layer}, .bf16, &.{2304});
        l.mlp_conv = try s.get("model.llm.layers.{d}.mlp_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.router_weight = try s.get("model.llm.layers.{d}.mlp.gate.weight", .{layer}, .bf16, &.{ 128, 2304 });
        l.router_bias = try s.get("model.llm.layers.{d}.mlp.gate.bias", .{layer}, .f32, &.{128});
        // tp2-even: with the switch a split rank loads all 128 experts, as TP 1 does (form 2: the NVFP4 layers only)
        const lpl = pl.at(p.precision == .nvfp4);
        l.gu = if (lpl.split() and !lpl.even) try matrixAt(s, layer, "w13", p.precision, 2304, 2304, lpl.expertBase(), lpl.expertCount()) else try matrix(s, layer, "w13", p.precision, 2304, 2304);
        l.down = if (lpl.split() and !lpl.even) try matrixAt(s, layer, "w2", p.precision, 2304, 1152, lpl.expertBase(), lpl.expertCount()) else try matrix(s, layer, "w2", p.precision, 2304, 1152);
        l.controllers = null;
        if (config.text.loop) |lp| if (layer >= lp.core_start and layer < lp.core_end) {
            var controllers: [4]Controller = undefined;
            inline for (.{ "attn", "k", "v", "mlp" }, 0..) |role, j| controllers[j] = .{
                .down = try s.get("model.llm.layers.{d}.controllers." ++ role ++ ".down_weight", .{layer}, .bf16, &.{ 64, 4608 }),
                .forget = try s.get("model.llm.layers.{d}.controllers." ++ role ++ ".forget_weight", .{layer}, .bf16, &.{ 2304, 64 }),
                .gain = try s.get("model.llm.layers.{d}.controllers." ++ role ++ ".gain_weight", .{layer}, .bf16, &.{ 2304, 64 }),
            };
            l.controllers = controllers;
        };
    }
    // tp2-even: one start line on each rank of a split place (the upload pass, not the dry pass), with the switch form and
    // the experts it holds a layer by format
    if (pl.split() and !s.dry) {
        const Held = struct { layers: u32 = 0, base: u32 = 0, count: u32 = 0, bytes: usize = 0 };
        var held = [2]Held{ .{}, .{} }; // NVFP4, MXFP8
        for (0..w.layers.len) |i| {
            const nv = wp.at(@intCast(i)).precision == .nvfp4;
            const lp = pl.at(nv);
            const h = &held[if (nv) 0 else 1];
            const l = &w.layers[i];
            var b: usize = 0;
            for ([_]*const ExpertMatrix{ &l.gu, &l.down }) |m| {
                b += m.weight.bytes + m.scale.bytes;
                if (m.amax) |x| b += x.bytes;
                if (m.denominator) |x| b += x.bytes;
            }
            h.* = .{ .layers = h.layers + 1, .base = lp.expertBase(), .count = lp.expertCount(), .bytes = h.bytes + b };
        }
        std.log.info("inkling2: TP rank {d}: expert even {d}, experts held a layer: NVFP4 {d} (ids {d} to {d}, {d} layers, {d} B), MXFP8 {d} (ids {d} to {d}, {d} layers, {d} B)", .{
            pl.rank,         pl.evenForm(),
            held[0].count,   held[0].base,
            held[0].base + held[0].count -| 1, held[0].layers,
            held[0].bytes,   held[1].count,
            held[1].base,    held[1].base + held[1].count -| 1,
            held[1].layers,  held[1].bytes,
        });
    }
    return w;
}

/// Mini's expert format by layer: NVFP4 for layers 0 to 19, MXFP8 for 20 to 23. `matrix` rechecks every stored tensor.
pub fn precisions() [24]layer_plan.Precision {
    var out: [24]layer_plan.Precision = undefined;
    for (&out, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    return out;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    r: *rt.Runtime,
    config: cfg.Config,
    weights: Weights,
    weight_plan: layer_plan.Plan,
    /// The device context the kernels were made on; set with `pipelines` by `loadKernels`.
    ctx: ?*const xpu.Context = null,
    pipelines: ?Pipelines = null,
    options: Options,
    /// Every device or pinned host buffer the weights own, each once (shared tensors appear once).
    owned: std.ArrayList(rt.Buffer),
    /// Bytes of device memory the weights hold, and bytes of pinned host memory (the embedding with `embed_host`).
    device_bytes: u64,
    host_bytes: u64,

    /// Reads `dir`'s config and checkpoint, admits Mini, validates every tensor, then uploads. `r` must outlive the model.
    pub fn load(gpa: std.mem.Allocator, r: *rt.Runtime, dir: []const u8, requested: Options) !*Model {
        const options = withEnvironment(requested);
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = .{ .gpa = gpa, .r = r, .config = undefined, .weights = undefined, .weight_plan = undefined, .options = options, .owned = .empty, .device_bytes = 0, .host_bytes = 0 };
        errdefer m.freeBuffers();
        const text = try loader.readFile(gpa, dir, "config.json");
        defer gpa.free(text);
        var why: cfg.Why = .{};
        m.config = cfg.parse(gpa, text, &why) catch |err| {
            std.log.err("inkling2_loop: {s}", .{why.text()});
            return err;
        };
        try admitConfig(&m.config);
        var l = try loader.Loader.init(gpa, r, dir);
        defer l.deinit();
        var prec = precisions();
        m.weight_plan = try layer_plan.build(&m.config.text, &prec);
        if (m.weight_plan.n_visits != 48) return error.UnsupportedInkling2Loop;
        var src: Source = .{ .l = &l, .owned = &m.owned, .gpa = gpa, .dry = true, .embed_host = options.embed_host, .options = options };
        defer src.freeScratch();
        _ = try loadWeights(&src, &m.config, &m.weight_plan);
        src.dry = false;
        m.weights = try loadWeights(&src, &m.config, &m.weight_plan);
        try r.sync();
        for (m.owned.items) |b| if (b.host) {
            m.host_bytes += b.len;
        } else {
            m.device_bytes += b.len;
        };
        return m;
    }

    /// Builds the production kernels on `ctx` (the context `r` runs on); the forward needs them.
    pub fn loadKernels(m: *Model, ctx: *const xpu.Context) !void {
        if (m.pipelines != null) return;
        if (!attention_plan.flash_user_set) attention_plan.flash_splits = 128;
        m.pipelines = try Pipelines.load(ctx);
        m.ctx = ctx;
        // the fault word and its one sync here, with nothing queued: the first expert visit's call (forward.zig) then
        // returns at once and never waits mid-stream with exchange waits queued
        try experts.armFault(m.r);
    }

    fn freeBuffers(m: *Model) void {
        for (m.owned.items) |*b| b.free();
        m.owned.deinit(m.gpa);
    }

    pub fn deinit(m: *Model) void {
        if (m.pipelines) |*p| p.deinit();
        m.freeBuffers();
        m.gpa.destroy(m);
    }
};
