//! Qwen4-35B-A3B DFlash2 (block-8) checkpoint layout accepted by the CUDA drafter.
//! Standalone: no cuda/core imports, so `zig test` runs it without the module system.
const std = @import("std");

pub const hidden = 2048;
pub const layers_n = 5;
pub const q_heads = 16;
pub const kv_heads = 2;
pub const head_dim = 128;
pub const query_width = q_heads * head_dim; // 2048
pub const kv_width = kv_heads * head_dim; // 256
pub const intermediate = 6144;
pub const conv_group_size = 16;
pub const conv_groups = hidden / conv_group_size; // 128
pub const dyn_width = 2 * conv_groups * 2; // 512
pub const block_size = 8;
pub const rank = 256;
pub const top_k = 16;
/// Vocabulary slices of the drafter's two-pass top-k (tf_fn_df2_topk16_part and _merge): one a lane of the merge.
pub const topk_splits = 32;
pub const window_size = 2048;
pub const ring_size = std.mem.alignForward(usize, window_size + block_size, 128); // 2176
pub const vocab = 248320; // unpadded, exact
pub const taps_n = 5;
/// target_layer_ids from the checkpoint config (target captures s.mixed at tap_id + 1)
pub const default_taps = [taps_n]u32{ 19, 23, 27, 31, 35 };

/// The target layer the drafter captures for tap `tap_id`: attn_hyper_connection's `s.mixed`
/// at the start of layer `tap_id + 1` (SGLang qwen4_exp.py:L1979-1984).
pub fn captureLayer(tap_id: u32) u32 {
    return tap_id + 1;
}

pub const max_target_layer = 40; // capture_layer < 40

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    hidden: u32 = hidden,
    ffn: u32 = intermediate,
    window: u32 = window_size,
    block: u32 = block_size,
    mask: u32 = 248077,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    is_causal: bool = true,
    theta: f32 = 10_000_000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 0.0,
    taps: [taps_n]u32 = default_taps,

    pub const capture_layers = [taps_n]u32{ 20, 24, 28, 32, 36 };

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        var doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return error.BadDFlash2Config;
        defer doc.deinit();
        if (doc.value != .object) return error.BadDFlash2Config;
        const root = doc.value.object;
        const arch = root.get("architectures") orelse return error.NotDFlash2Config;
        if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
            !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotDFlash2Config;
        const dc_val = root.get("dflash_config") orelse return error.BadDFlash2Config;
        if (dc_val != .object) return error.BadDFlash2Config;
        const dc = dc_val.object;
        const read = struct {
            fn int(o: std.json.ObjectMap, key: []const u8) !u32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn float(o: std.json.ObjectMap, key: []const u8) !f32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
        };
        const theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
            if (rp != .object) return error.BadDFlash2Config;
            break :blk try read.float(rp.object, "rope_theta");
        } else try read.float(root, "rope_theta");
        const is_causal: bool = if (root.get("is_causal")) |v| blk: {
            if (v != .bool) return error.BadDFlash2Config;
            break :blk v.bool;
        } else true;
        const softcap: f32 = if (dc.get("final_logit_softcapping")) |v| blk: {
            if (v == .null) break :blk 0.0;
            break :blk try read.float(dc, "final_logit_softcapping");
        } else 0.0;
        var c: Config = .{
            .layers = try read.int(root, "num_hidden_layers"),
            .heads = try read.int(root, "num_attention_heads"),
            .kv_heads = try read.int(root, "num_key_value_heads"),
            .hidden = try read.int(root, "hidden_size"),
            .ffn = try read.int(root, "intermediate_size"),
            .window = try read.int(root, "sliding_window"),
            .block = try read.int(dc, "block_size"),
            .mask = try read.int(dc, "mask_token_id"),
            .rank = try read.int(dc, "selector_rank"),
            .top_k = try read.int(dc, "selector_top_k"),
            .conv_group_size = try read.int(dc, "conv_group_size"),
            .is_causal = is_causal,
            .theta = theta,
            .eps = try read.float(root, "rms_norm_eps"),
            .softcap = softcap,
        };
        const taps_v = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps_v != .array or taps_v.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (taps_v.array.items, &c.taps) |item, *dst| {
            if (item != .integer or item.integer < 0 or item.integer > max_target_layer - 1) return error.BadDFlash2Config;
            dst.* = @intCast(item.integer);
        }
        if ((try read.int(root, "head_dim")) != head_dim or
            (try read.int(root, "vocab_size")) != vocab or
            (try read.int(dc, "conv_kernel_size")) != 2 or
            c.layers != layers_n or c.heads != q_heads or c.kv_heads != kv_heads or
            c.hidden != hidden or c.ffn != intermediate or c.window != window_size or
            c.block != block_size or c.rank != rank or c.top_k != top_k or
            c.conv_group_size != conv_group_size or c.mask >= vocab or
            !std.mem.eql(u32, &c.taps, &default_taps)) return error.UnsupportedDFlash2Config;
        return c;
    }
};

pub fn isDFlash2Dir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (std.mem.endsWith(u8, dir, ".safetensors")) return false;
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch return false;
    defer gpa.free(bytes);
    const c = Config.parse(gpa, bytes) catch return false;
    _ = c;
    return true;
}

// --- Scratch / stream byte accounting (pure math, shared by cuda_dflash2.zig and tests) ---

pub const absorb_rows = 256;
pub const max_chunks = (window_size + block_size + 127) / 128; // 17

pub fn scratchSizes() [29]usize {
    const n = block_size;
    const d = n - 1;
    const a = absorb_rows;
    const bf = 2;
    return .{
        n * 4, // ids
        n * hidden * 4, // resid
        n * hidden * bf, // x
        n * hidden * bf, // xc
        n * dyn_width * bf, // dyn
        n * query_width * bf, // q_raw
        n * kv_width * bf, // k_raw
        n * kv_width * bf, // v_raw
        n * query_width * bf, // q
        n * kv_width * bf, // kb
        n * kv_width * bf, // vb
        n * q_heads * max_chunks * 132 * 4, // part
        n * query_width * bf, // attn
        n * hidden * bf, // y
        n * hidden * bf, // yc
        n * intermediate * bf, // gate
        n * intermediate * bf, // up
        n * intermediate * bf, // act
        d * vocab * bf, // logits
        d * rank * bf, // hid
        d * top_k * 4, // tval
        d * top_k * 4, // tid
        n * 4, // seq
        a * hidden * bf, // fcx
        a * hidden * bf, // hctx
        a * kv_width * bf, // ck
        a * kv_width * bf, // cv
        d * topk_splits * top_k * 4, // tpv: the top-k's slice picks, f32
        d * topk_splits * top_k * 4, // tpi: their ids, u32
    };
}

pub fn scratchBytes() u64 {
    var total: u64 = 0;
    for (scratchSizes()) |size| total += size;
    return total;
}

pub fn streamBytes() u64 {
    return layers_n * 2 * ring_size * kv_width * 2;
}
