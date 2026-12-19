//! Qwen4-VL XPU Vision Tower (Intel Xe2 / Battlemage, BF16 XMX DPAS).
const std = @import("std");
const ze = @import("ze");
const xpu_images = @import("xpu_images");
const safetensors = @import("../../core/safetensors.zig");

pub const max_patches: u32 = 16384;
pub const depth: usize = 27;
pub const hidden_size: u32 = 1152;
pub const num_heads: u32 = 16;
pub const head_dim: u32 = 72;
pub const intermediate_size: u32 = 4304;
pub const in_dim: u32 = 1536;
pub const out_dim: u32 = 2048;
pub const merge_dim: u32 = 4608;
pub const num_pos_embed: u32 = 2304;

pub const VisionConfig = struct {
    hidden_size: u32 = 1152,
    depth: u32 = 27,
    num_heads: u32 = 16,
    intermediate_size: u32 = 4304,
    out_hidden_size: u32 = 2048,
};

pub const BlockW = struct {
    norm1_w: ze.Buffer,
    norm1_b: ze.Buffer,
    qkv_w: ze.Buffer,
    qkv_b: ze.Buffer,
    proj_w: ze.Buffer,
    proj_b: ze.Buffer,
    norm2_w: ze.Buffer,
    norm2_b: ze.Buffer,
    fc1_w: ze.Buffer,
    fc1_b: ze.Buffer,
    fc2_w: ze.Buffer,
    fc2_b: ze.Buffer,

    fn deinit(self: *BlockW) void {
        self.norm1_w.deinit();
        self.norm1_b.deinit();
        self.qkv_w.deinit();
        self.qkv_b.deinit();
        self.proj_w.deinit();
        self.proj_b.deinit();
        self.norm2_w.deinit();
        self.norm2_b.deinit();
        self.fc1_w.deinit();
        self.fc1_b.deinit();
        self.fc2_w.deinit();
        self.fc2_b.deinit();
    }
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    dev: *ze.Device,
    mod: ze.Module,

    k_gemm: ze.Kernel,
    k_flash_attn: ze.Kernel,
    k_pos_embed: ze.Kernel,
    k_layernorm: ze.Kernel,
    k_qkv_rope2d: ze.Kernel,
    k_splice: ze.Kernel,
    k_attn_prep_mrope: ze.Kernel,
    k_idx_pool_mrope: ze.Kernel,

    // Weights
    patch_embed_w: ze.Buffer,
    patch_embed_b: ze.Buffer,
    pos_embed_w: ze.Buffer,
    blocks: [depth]BlockW,
    merger_norm_w: ze.Buffer,
    merger_norm_b: ze.Buffer,
    merger_fc1_w: ze.Buffer,
    merger_fc1_b: ze.Buffer,
    merger_fc2_w: ze.Buffer,
    merger_fc2_b: ze.Buffer,

    // Persistent workspace for up to max_patches
    ws_pixels: ze.Buffer,
    ws_h: ze.Buffer,
    ws_norm: ze.Buffer,
    ws_qkv: ze.Buffer,
    ws_q: ze.Buffer,
    ws_k: ze.Buffer,
    ws_v: ze.Buffer,
    ws_o: ze.Buffer,
    ws_mlp: ze.Buffer,
    ws_merge: ze.Buffer,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dev: *ze.Device, dir: []const u8, cfg: VisionConfig) !Tower {
        _ = cfg;
        const env_path = std.posix.getenv("XPU_VISION_WEIGHTS");
        const sidecar_path = if (env_path) |p|
            try gpa.dupe(u8, p)
        else
            try std.fmt.allocPrint(gpa, "{s}/model-visual.safetensors", .{dir});
        defer gpa.free(sidecar_path);

        var sf = try safetensors.File.open(gpa, io, sidecar_path);
        defer sf.close(io);

        var mod = try dev.createModule(xpu_images.flashnext_vision);
        errdefer mod.deinit();

        var self: Tower = undefined;
        self.gpa = gpa;
        self.dev = dev;
        self.mod = mod;

        self.k_gemm = try mod.createKernel("fn_vis_gemm_dpas");
        self.k_flash_attn = try mod.createKernel("fn_vis_flash_attn_dpas");
        self.k_pos_embed = try mod.createKernel("fn_vis_pos_embed");
        self.k_layernorm = try mod.createKernel("fn_vis_layernorm");
        self.k_qkv_rope2d = try mod.createKernel("fn_vis_qkv_rope2d");
        self.k_splice = try mod.createKernel("fn_vis_splice");
        self.k_attn_prep_mrope = try mod.createKernel("fn_attn_prep_mrope");
        self.k_idx_pool_mrope = try mod.createKernel("fn_idx_pool_mrope");

        self.patch_embed_w = try uploadTensor(dev, &sf, io, gpa, "model.visual.patch_embed.proj.weight");
        self.patch_embed_b = try uploadTensor(dev, &sf, io, gpa, "model.visual.patch_embed.proj.bias");
        self.pos_embed_w = try uploadTensor(dev, &sf, io, gpa, "model.visual.pos_embed.weight");

        for (0..depth) |b| {
            var buf: [128]u8 = undefined;
            self.blocks[b] = .{
                .norm1_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.weight", .{b})),
                .norm1_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.bias", .{b})),
                .qkv_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.weight", .{b})),
                .qkv_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.bias", .{b})),
                .proj_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.weight", .{b})),
                .proj_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.bias", .{b})),
                .norm2_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.weight", .{b})),
                .norm2_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.bias", .{b})),
                .fc1_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{b})),
                .fc1_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{b})),
                .fc2_w = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{b})),
                .fc2_b = try uploadTensor(dev, &sf, io, gpa, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{b})),
            };
        }

        self.merger_norm_w = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.norm.weight");
        self.merger_norm_b = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.norm.bias");
        self.merger_fc1_w = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.linear_fc1.weight");
        self.merger_fc1_b = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.linear_fc1.bias");
        self.merger_fc2_w = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.linear_fc2.weight");
        self.merger_fc2_b = try uploadTensor(dev, &sf, io, gpa, "model.visual.merger.linear_fc2.bias");

        // Pre-allocate persistent workspace
        const mp: usize = max_patches;
        self.ws_pixels = try dev.allocDevice(mp * in_dim * 2);
        self.ws_h = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_norm = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_qkv = try dev.allocDevice(mp * 3 * hidden_size * 2);
        self.ws_q = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_k = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_v = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_o = try dev.allocDevice(mp * hidden_size * 2);
        self.ws_mlp = try dev.allocDevice(mp * intermediate_size * 2);
        self.ws_merge = try dev.allocDevice((mp / 4) * merge_dim * 2);

        return self;
    }

    pub fn deinit(self: *Tower) void {
        self.ws_pixels.deinit();
        self.ws_h.deinit();
        self.ws_norm.deinit();
        self.ws_qkv.deinit();
        self.ws_q.deinit();
        self.ws_k.deinit();
        self.ws_v.deinit();
        self.ws_o.deinit();
        self.ws_mlp.deinit();
        self.ws_merge.deinit();

        self.patch_embed_w.deinit();
        self.patch_embed_b.deinit();
        self.pos_embed_w.deinit();
        for (&self.blocks) |*b| b.deinit();
        self.merger_norm_w.deinit();
        self.merger_norm_b.deinit();
        self.merger_fc1_w.deinit();
        self.merger_fc1_b.deinit();
        self.merger_fc2_w.deinit();
        self.merger_fc2_b.deinit();

        self.k_gemm.deinit();
        self.k_flash_attn.deinit();
        self.k_pos_embed.deinit();
        self.k_layernorm.deinit();
        self.k_qkv_rope2d.deinit();
        self.k_splice.deinit();
        self.k_attn_prep_mrope.deinit();
        self.k_idx_pool_mrope.deinit();
        self.mod.deinit();
    }

    pub fn encode(
        self: *Tower,
        q: *ze.Queue,
        pixels_bf16: []const u16,
        gh: u32,
        gw: u32,
        out_dev_ptr: u64,
    ) !void {
        const n_patches: u32 = gh * gw;
        if (n_patches > max_patches) return error.TooManyPatches;
        if (pixels_bf16.len != @as(usize, n_patches) * in_dim) return error.InvalidPixelCount;

        try q.upload(self.ws_pixels.ptr, std.mem.sliceAsBytes(pixels_bf16));

        // 1. patch_embed
        try self.launchGemm(q, self.ws_pixels.ptr, self.patch_embed_w.ptr, self.patch_embed_b.ptr, self.ws_h.ptr, n_patches, hidden_size, in_dim, 1, 0);

        // 2. pos_embed
        try self.k_pos_embed.setArgs(.{ self.ws_h.ptr, self.pos_embed_w.ptr, @as(i32, @intCast(gh)), @as(i32, @intCast(gw)), @as(i32, hidden_size) });
        try q.launch(&self.k_pos_embed, .{ n_patches, (hidden_size + 255) / 256, 1 }, .{ 256, 1, 1 });

        // 3. 27 ViT blocks
        for (&self.blocks) |*blk| {
            try self.launchLayerNorm(q, self.ws_h.ptr, blk.norm1_w.ptr, blk.norm1_b.ptr, self.ws_norm.ptr, n_patches, hidden_size);
            try self.launchGemm(q, self.ws_norm.ptr, blk.qkv_w.ptr, blk.qkv_b.ptr, self.ws_qkv.ptr, n_patches, 3 * hidden_size, hidden_size, 1, 0);

            try self.k_qkv_rope2d.setArgs(.{ self.ws_qkv.ptr, self.ws_q.ptr, self.ws_k.ptr, self.ws_v.ptr, @as(i32, @intCast(n_patches)), @as(i32, @intCast(gw)) });
            try q.launch(&self.k_qkv_rope2d, .{ n_patches, num_heads, 1 }, .{ 128, 1, 1 });

            try self.k_flash_attn.setArgs(.{ self.ws_q.ptr, self.ws_k.ptr, self.ws_v.ptr, self.ws_o.ptr, @as(i32, @intCast(n_patches)), @as(i32, num_heads) });
            try q.launch(&self.k_flash_attn, .{ (n_patches + 31) / 32, num_heads, 1 }, .{ 64, 1, 1 });

            try self.launchGemm(q, self.ws_o.ptr, blk.proj_w.ptr, blk.proj_b.ptr, self.ws_h.ptr, n_patches, hidden_size, hidden_size, 1, 3);

            try self.launchLayerNorm(q, self.ws_h.ptr, blk.norm2_w.ptr, blk.norm2_b.ptr, self.ws_norm.ptr, n_patches, hidden_size);
            try self.launchGemm(q, self.ws_norm.ptr, blk.fc1_w.ptr, blk.fc1_b.ptr, self.ws_mlp.ptr, n_patches, intermediate_size, hidden_size, 1, 1);
            try self.launchGemm(q, self.ws_mlp.ptr, blk.fc2_w.ptr, blk.fc2_b.ptr, self.ws_h.ptr, n_patches, hidden_size, intermediate_size, 1, 3);
        }

        // 4. Merger
        try self.launchLayerNorm(q, self.ws_h.ptr, self.merger_norm_w.ptr, self.merger_norm_b.ptr, self.ws_norm.ptr, n_patches, hidden_size);
        const n_llm: u32 = n_patches / 4;
        try self.launchGemm(q, self.ws_norm.ptr, self.merger_fc1_w.ptr, self.merger_fc1_b.ptr, self.ws_merge.ptr, n_llm, merge_dim, merge_dim, 1, 2);
        try self.launchGemm(q, self.ws_merge.ptr, self.merger_fc2_w.ptr, self.merger_fc2_b.ptr, out_dev_ptr, n_llm, out_dim, merge_dim, 1, 0);

        try q.finish();
    }

    fn launchGemm(self: *Tower, q: *ze.Queue, a: u64, b: u64, bias: u64, c: u64, m: u32, n: u32, k: u32, has_bias: i32, epilogue: i32) !void {
        try self.k_gemm.setArgs(.{ a, b, bias, c, @as(i32, @intCast(m)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), has_bias, epilogue });
        try q.launch(&self.k_gemm, .{ (n + 63) / 64, (m + 31) / 32, 1 }, .{ 128, 1, 1 });
    }

    fn launchLayerNorm(self: *Tower, q: *ze.Queue, x: u64, w: u64, b: u64, out: u64, n: u32, dim: u32) !void {
        try self.k_layernorm.setArgs(.{ x, w, b, out, @as(i32, @intCast(dim)), @as(f32, 1e-6) });
        try q.launch(&self.k_layernorm, .{ n, 1, 1 }, .{ 256, 1, 1 });
    }
};

fn uploadTensor(dev: *ze.Device, sf: *safetensors.File, io: std.Io, gpa: std.mem.Allocator, name: []const u8) !ze.Buffer {
    const data = try sf.readTensorAlloc(gpa, io, name);
    defer gpa.free(data);
    var buf = try dev.allocDevice(data.len);
    errdefer buf.deinit();
    var q = try dev.createQueue();
    defer q.deinit();
    try q.upload(buf.ptr, data);
    try q.finish();
    return buf;
}
