// The adapter head: trained weights, applied as dot products on readout hidden rows.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Head = struct {
    weight: []const u8, // bf16 [hidden_size, max_options], row-major
    hidden_size: usize,
    max_options: usize,
};

pub const LoadError = error{ BadHead, OutOfMemory };

/// Loads head_config.json (hidden_size, max_options) and head_weights.safetensors.
pub fn load(a: Allocator) LoadError!Head {
    const cfg_path = std.posix.getenv("TF_ADAPTER_HEAD_CONFIG") orelse return LoadError.BadHead;
    const weight_path = std.posix.getenv("TF_ADAPTER_HEAD_WEIGHTS") orelse return LoadError.BadHead;
    const cfg = std.fs.openFileAbsolute(cfg_path, .{}) catch return LoadError.BadHead;
    defer cfg.close();
    const bytes = try readAll(a, cfg);
    const cfg_json = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return LoadError.BadHead;
    const head_size = asUsize(cfg_json.value.object.get("hidden_size"));
    const n_options = asUsize(cfg_json.value.object.get("max_options"));
    const weight_file = try std.fs.openFileAbsolute(weight_path, .{});
    const weight = try readAll(a, weight_file);
    if (weight.len < head_size * n_options * 2) return LoadError.BadHead;
    return .{ .weight = weight, .hidden_size = head_size, .max_options = n_options };
}

fn asUsize(v: ?std.json.Value) usize {
    if (v) |x| if (x == .integer) return @intCast(x.integer);
    return 0;
}

fn readAll(a: Allocator, f: std.fs.File) LoadError![]u8 {
    const end = f.getEndPos() catch return LoadError.BadHead;
    const buf = try a.alloc(u8, end);
    const n = f.readAll(buf) catch return LoadError.BadHead;
    if (n != buf.len) return LoadError.BadHead;
    return buf;
}

/// logit_o = sum(hidden[i] * W[i * max_options + o]); weight is bf16 [hidden_size, max_options].
pub fn logits(weight: []const u8, max_options: usize, w_dim: usize, hidden: []const u16, out: []f64) void {
    for (0..out.len) |o| {
        var sum: f32 = 0;
        for (0..w_dim) |i| {
            sum += bits(hidden[i]) * bits(std.mem.bytesAsSlice(u16, weight[i * max_options * 2 ..])[0]);
        }
        out[o] = sum;
    }
}

/// A bf16 u16 pair as f32: high 16 bits hold the value, low eight zero.
fn bits(pair: u16) f32 {
    var bytes: [4]u8 = .{ 0, 0, 0, 0 };
    std.mem.writeInt(u32, &bytes, @as(u32, pair) << 16, .little);
    return @as(*const f32, @ptrCast(&bytes)).*;
}
