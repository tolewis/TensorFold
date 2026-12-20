//! Qwen4-VL XPU Vision Tower (Intel Xe2 / Battlemage, BF16 XMX DPAS).
const std = @import("std");
const ze = @import("ze");
const xpu_images = @import("xpu_flashnext_kernels");
const safetensors = @import("core").safetensors;
const ld = @import("xpu_load.zig");

pub const Dev = ld.Dev;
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
    norm1_w: *anyopaque,
    norm1_b: *anyopaque,
    qkv_w: *anyopaque,
    qkv_b: *anyopaque,
    proj_w: *anyopaque,
    proj_b: *anyopaque,
    norm2_w: *anyopaque,
    norm2_b: *anyopaque,
    fc1_w: *anyopaque,
    fc1_b: *anyopaque,
    fc2_w: *anyopaque,
    fc2_b: *anyopaque,

    fn deinit(self: *BlockW, d: *Dev) void {
        d.g.free(self.norm1_w);
        d.g.free(self.norm1_b);
        d.g.free(self.qkv_w);
        d.g.free(self.qkv_b);
        d.g.free(self.proj_w);
        d.g.free(self.proj_b);
        d.g.free(self.norm2_w);
        d.g.free(self.norm2_b);
        d.g.free(self.fc1_w);
        d.g.free(self.fc1_b);
        d.g.free(self.fc2_w);
        d.g.free(self.fc2_b);
    }
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    dev: *Dev,
    mod: ze.H,

    k_gemm: ze.H,
    k_flash_attn: ze.H,
    k_pos_embed: ze.H,
    k_layernorm: ze.H,
    k_qkv_rope2d: ze.H,
    k_splice: ze.H,
    k_attn_prep_mrope: ze.H,
    k_idx_pool_mrope: ze.H,

    // Weights
    patch_embed_w: *anyopaque,
    patch_embed_b: *anyopaque,
    pos_embed_w: *anyopaque,
    blocks: [depth]BlockW,
    merger_norm_w: *anyopaque,
    merger_norm_b: *anyopaque,
    merger_fc1_w: *anyopaque,
    merger_fc1_b: *anyopaque,
    merger_fc2_w: *anyopaque,
    merger_fc2_b: *anyopaque,

    // Persistent workspace for up to max_patches
    ws_pixels: *anyopaque,
    ws_h: *anyopaque,
    ws_norm: *anyopaque,
    ws_qkv: *anyopaque,
    ws_q: *anyopaque,
    ws_k: *anyopaque,
    ws_v: *anyopaque,
    ws_o: *anyopaque,
    ws_mlp: *anyopaque,
    ws_merge: *anyopaque,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *Dev, path: []const u8, cfg: VisionConfig) !Tower {
        _ = cfg;
        const env_path = std.c.getenv("XPU_VISION_WEIGHTS");
        const sidecar_path = if (env_path) |p|
            try gpa.dupe(u8, std.mem.span(p))
        else if (std.mem.endsWith(u8, path, ".safetensors"))
            try gpa.dupe(u8, path)
        else
            try std.fmt.allocPrint(gpa, "{s}/model-visual.safetensors", .{path});
        defer gpa.free(sidecar_path);

        var sf = try safetensors.File.open(gpa, io, sidecar_path);
        defer sf.close(io);

        const mod = if (@hasDecl(xpu_images, "flashnext_vision")) try d.g.module(&xpu_images.flashnext_vision) else return error.MissingVisionKernel;

        var self: Tower = undefined;
        self.gpa = gpa;
        self.dev = d;
        self.mod = mod;

        self.k_gemm = try d.g.kernel(mod, "fn_vis_gemm_dpas");
        self.k_flash_attn = try d.g.kernel(mod, "fn_vis_flash_attn_dpas");
        self.k_pos_embed = try d.g.kernel(mod, "fn_vis_pos_embed");
        self.k_layernorm = try d.g.kernel(mod, "fn_vis_layernorm");
        self.k_qkv_rope2d = try d.g.kernel(mod, "fn_vis_qkv_rope2d");
        self.k_splice = try d.g.kernel(mod, "fn_vis_splice");
        self.k_attn_prep_mrope = try d.g.kernel(mod, "fn_attn_prep_mrope");
        self.k_idx_pool_mrope = try d.g.kernel(mod, "fn_idx_pool_mrope");

        self.patch_embed_w = try uploadTensor(d, &sf, "model.visual.patch_embed.proj.weight");
        self.patch_embed_b = try uploadTensor(d, &sf, "model.visual.patch_embed.proj.bias");
        self.pos_embed_w = try uploadTensor(d, &sf, "model.visual.pos_embed.weight");

        for (0..depth) |b| {
            var buf: [128]u8 = undefined;
            self.blocks[b] = .{
                .norm1_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.weight", .{b})),
                .norm1_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.bias", .{b})),
                .qkv_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.weight", .{b})),
                .qkv_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.bias", .{b})),
                .proj_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.weight", .{b})),
                .proj_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.bias", .{b})),
                .norm2_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.weight", .{b})),
                .norm2_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.bias", .{b})),
                .fc1_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{b})),
                .fc1_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{b})),
                .fc2_w = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{b})),
                .fc2_b = try uploadTensor(d, &sf, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{b})),
            };
        }

        self.merger_norm_w = try uploadTensor(d, &sf, "model.visual.merger.norm.weight");
        self.merger_norm_b = try uploadTensor(d, &sf, "model.visual.merger.norm.bias");
        self.merger_fc1_w = try uploadTensor(d, &sf, "model.visual.merger.linear_fc1.weight");
        self.merger_fc1_b = try uploadTensor(d, &sf, "model.visual.merger.linear_fc1.bias");
        self.merger_fc2_w = try uploadTensor(d, &sf, "model.visual.merger.linear_fc2.weight");
        self.merger_fc2_b = try uploadTensor(d, &sf, "model.visual.merger.linear_fc2.bias");

        // Pre-allocate persistent workspace
        const mp: usize = max_patches;
        self.ws_pixels = try d.allocZero(mp * in_dim * 2);
        self.ws_h = try d.allocZero(mp * hidden_size * 2);
        self.ws_norm = try d.allocZero(mp * hidden_size * 2);
        self.ws_qkv = try d.allocZero(mp * 3 * hidden_size * 2);
        self.ws_q = try d.allocZero(mp * hidden_size * 2);
        self.ws_k = try d.allocZero(mp * hidden_size * 2);
        self.ws_v = try d.allocZero(mp * hidden_size * 2);
        self.ws_o = try d.allocZero(mp * hidden_size * 2);
        self.ws_mlp = try d.allocZero(mp * intermediate_size * 2);
        self.ws_merge = try d.allocZero((mp / 4) * merge_dim * 2);

        try d.sync();
        return self;
    }

    pub fn deinit(self: *Tower) void {
        const d = self.dev;
        d.g.free(self.ws_pixels);
        d.g.free(self.ws_h);
        d.g.free(self.ws_norm);
        d.g.free(self.ws_qkv);
        d.g.free(self.ws_q);
        d.g.free(self.ws_k);
        d.g.free(self.ws_v);
        d.g.free(self.ws_o);
        d.g.free(self.ws_mlp);
        d.g.free(self.ws_merge);

        d.g.free(self.patch_embed_w);
        d.g.free(self.patch_embed_b);
        d.g.free(self.pos_embed_w);
        for (&self.blocks) |*b| b.deinit(d);
        d.g.free(self.merger_norm_w);
        d.g.free(self.merger_norm_b);
        d.g.free(self.merger_fc1_w);
        d.g.free(self.merger_fc1_b);
        d.g.free(self.merger_fc2_w);
        d.g.free(self.merger_fc2_b);
    }

    pub fn encode(
        self: *Tower,
        pixels_bf16: []const u16,
        gh: u32,
        gw: u32,
        out_dev_ptr: *anyopaque,
    ) !void {
        const d = self.dev;
        const n_patches: u32 = gh * gw;
        if (n_patches > max_patches) return error.TooManyPatches;
        if (pixels_bf16.len != @as(usize, n_patches) * in_dim) return error.InvalidPixelCount;

        const prof_on = if (std.c.getenv("XPU_VISION_PROFILE")) |v| std.mem.span(v).len > 0 and v[0] == '1' else false;
        const ns_per_ms: f64 = 1e6;
        var t0: u64 = if (prof_on) nowNs() else 0;
        var t_upload: u64 = 0;
        var t_patch: u64 = 0;
        var t_ln: u64 = 0;
        var t_gemm: u64 = 0;
        var t_rope: u64 = 0;
        var t_attn: u64 = 0;
        var t_merger: u64 = 0;
        const t_total0 = t0;

        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, self.ws_pixels, pixels_bf16.ptr, pixels_bf16.len * 2, null, 0, null));
        if (prof_on) {
            try d.sync();
            const t1 = nowNs();
            t_upload = t1 - t0;
            t0 = t1;
        }

        // 1. patch_embed
        try self.launchGemm(self.ws_pixels, self.patch_embed_w, self.patch_embed_b, self.ws_h, n_patches, hidden_size, in_dim, 1, 0);

        // 2. pos_embed
        try d.launch(self.k_pos_embed, .{ .x = n_patches, .y = (hidden_size + 255) / 256 }, .{
            self.ws_h, self.pos_embed_w, @as(i32, @intCast(gh)), @as(i32, @intCast(gw)), @as(i32, hidden_size),
        });
        if (prof_on) {
            try d.sync();
            const t1 = nowNs();
            t_patch = t1 - t0;
            t0 = t1;
        }

        // 3. 27 ViT blocks
        for (&self.blocks) |*blk| {
            try self.launchLayerNorm(self.ws_h, blk.norm1_w, blk.norm1_b, self.ws_norm, n_patches, hidden_size);
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_ln += t1 - t0;
                t0 = t1;
            }
            try self.launchGemm(self.ws_norm, blk.qkv_w, blk.qkv_b, self.ws_qkv, n_patches, 3 * hidden_size, hidden_size, 1, 0);
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_gemm += t1 - t0;
                t0 = t1;
            }

            try d.launch(self.k_qkv_rope2d, .{ .x = n_patches, .y = num_heads }, .{
                self.ws_qkv, self.ws_q, self.ws_k, self.ws_v, @as(i32, @intCast(n_patches)), @as(i32, @intCast(gw)),
            });
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_rope += t1 - t0;
                t0 = t1;
            }

            try d.launch(self.k_flash_attn, .{ .x = (n_patches + 31) / 32, .y = num_heads }, .{
                self.ws_q, self.ws_k, self.ws_v, self.ws_o, @as(i32, @intCast(n_patches)), @as(i32, num_heads),
            });
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_attn += t1 - t0;
                t0 = t1;
            }

            try self.launchGemm(self.ws_o, blk.proj_w, blk.proj_b, self.ws_h, n_patches, hidden_size, hidden_size, 1, 3);
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_gemm += t1 - t0;
                t0 = t1;
            }

            try self.launchLayerNorm(self.ws_h, blk.norm2_w, blk.norm2_b, self.ws_norm, n_patches, hidden_size);
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_ln += t1 - t0;
                t0 = t1;
            }
            try self.launchGemm(self.ws_norm, blk.fc1_w, blk.fc1_b, self.ws_mlp, n_patches, intermediate_size, hidden_size, 1, 1);
            try self.launchGemm(self.ws_mlp, blk.fc2_w, blk.fc2_b, self.ws_h, n_patches, hidden_size, intermediate_size, 1, 3);
            if (prof_on) {
                try d.sync();
                const t1 = nowNs();
                t_gemm += t1 - t0;
                t0 = t1;
            }
        }

        // 4. Merger
        try self.launchLayerNorm(self.ws_h, self.merger_norm_w, self.merger_norm_b, self.ws_norm, n_patches, hidden_size);
        const n_llm: u32 = n_patches / 4;
        try self.launchGemm(self.ws_norm, self.merger_fc1_w, self.merger_fc1_b, self.ws_merge, n_llm, merge_dim, merge_dim, 1, 2);
        try self.launchGemm(self.ws_merge, self.merger_fc2_w, self.merger_fc2_b, out_dev_ptr, n_llm, out_dim, merge_dim, 1, 0);

        try d.sync();
        if (prof_on) {
            const t1 = nowNs();
            t_merger = t1 - t0;
            const t_total = t1 - t_total0;
            std.debug.print(
                "XPU_VISION_PROFILE patches={d} ({d}x{d}) upload_ms={d:.2} patch_embed_ms={d:.2} blocks_ln_ms={d:.2} blocks_gemm_ms={d:.2} blocks_rope_ms={d:.2} blocks_attn_ms={d:.2} merger_ms={d:.2} total_ms={d:.2}\n",
                .{
                    n_patches,
                    gh,
                    gw,
                    @as(f64, @floatFromInt(t_upload)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_patch)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_ln)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_gemm)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_rope)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_attn)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_merger)) / ns_per_ms,
                    @as(f64, @floatFromInt(t_total)) / ns_per_ms,
                },
            );
        }
    }

    fn launchGemm(self: *Tower, a: *anyopaque, b: *anyopaque, bias: *anyopaque, c: *anyopaque, m: u32, n: u32, k: u32, has_bias: i32, epilogue: i32) !void {
        try self.dev.launch(self.k_gemm, .{ .x = (n + 63) / 64, .y = (m + 31) / 32 }, .{
            a, b, bias, c, @as(i32, @intCast(m)), @as(i32, @intCast(n)), @as(i32, @intCast(k)), has_bias, epilogue,
        });
    }

    fn launchLayerNorm(self: *Tower, x: *anyopaque, w: *anyopaque, b: *anyopaque, out: *anyopaque, n: u32, dim: u32) !void {
        try self.dev.launch(self.k_layernorm, .{ .x = n }, .{
            x, w, b, out, @as(i32, @intCast(dim)), @as(f32, 1e-6),
        });
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn uploadTensor(d: *Dev, sf: *safetensors.File, name: []const u8) !*anyopaque {
    const t = sf.get(name) orelse return error.MissingTensor;
    return try d.upload(t.bytes);
}

pub const VisionKernels = struct {
    dev: *Dev,
    mod: ze.H,
    k_splice: ze.H,
    k_attn_prep_mrope: ze.H,
    k_idx_pool_mrope: ze.H,

    pub fn load(d: *Dev) !VisionKernels {
        const mod = if (@hasDecl(xpu_images, "flashnext_vision")) try d.g.module(&xpu_images.flashnext_vision) else return error.MissingVisionKernel;
        return .{
            .dev = d,
            .mod = mod,
            .k_splice = try d.g.kernel(mod, "fn_vis_splice"),
            .k_attn_prep_mrope = try d.g.kernel(mod, "fn_attn_prep_mrope"),
            .k_idx_pool_mrope = try d.g.kernel(mod, "fn_idx_pool_mrope"),
        };
    }

    pub fn deinit(self: *VisionKernels) void {
        _ = self.dev.g.api.zeModuleDestroy(self.mod);
    }
};
