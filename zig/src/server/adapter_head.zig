// The adapter head: trained weights, applied as dot products on readout hidden rows.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Head = struct {
    weight: []const u8, // bf16 [hidden_size, max_options], row-major
    hidden_size: usize,
    max_options: usize,
};

pub const LoadError = error{ BadHead, OutOfMemory };

/// Loads head_config.json (hidden_size, max_options) and reads head_weight.safetensors
/// (8-byte little-endian header length, json header, tensor data).
pub fn load(a: Allocator) LoadError!Head {
    const cfg_path = if (std.c.getenv("TF_ADAPTER_HEAD_CONFIG")) |v| std.mem.span(v) else return LoadError.BadHead;
    const weight_path = if (std.c.getenv("TF_ADAPTER_HEAD_WEIGHTS")) |v| std.mem.span(v) else return LoadError.BadHead;
    const cfg = std.fs.openFileAbsolute(cfg_path, .{}) catch return LoadError.BadHead;
    defer cfg.close();
    const weight_file = std.fs.openFileAbsolute(weight_path, .{}) catch return LoadError.BadHead;
    defer weight_file.close();
    const cfg_bytes = try readAll(a, cfg);
    const cfg_json = std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{}) catch return LoadError.BadHead;
    const head_size = asUsize(cfg_json.value.object.get("hidden_size"));
    const n_options = asUsize(cfg_json.value.object.get("max_options"));
    const weight = try readWeightData(a, weight_file, "head_weight");
    if (weight.len < head_size * n_options * 2) return LoadError.BadHead;
    return .{ .weight = weight, .hidden_size = head_size, .max_options = n_options };
}

/// The named tensor's bytes from a safetensors file: 8-byte header length, json, then data.
fn readWeightData(a: Allocator, file: std.fs.File, name: []const u8) LoadError![]const u8 {
    const header_len = blk: {
        const len_bytes: [8]u8 = undefined;
        file.readAll(len_bytes) catch return LoadError.BadHead;
        break :blk std.mem.bytesToValue(u64, len_bytes);
    };
    const header = try a.alloc(u8, header_len);
    file.readAll(header) catch return LoadError.BadHead;
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return LoadError.BadHead;
    const tensor = parsed.value.object.get(name) orelse return LoadError.BadHead;
    const dtype = tensor.object.get("dtype") orelse return LoadError.BadHead;
    if (!std.mem.eql(u8, dtype.string, "F32")) return LoadError.BadHead; // the train loop's dtype
    const shape = tensor.object.get("shape") orelse return LoadError.BadHead;
    const total = blk: {
        var total: usize = 1;
        for (shape.array) |dim| total *= @intCast(dim.integer);
        break :blk total * 4;
    };
    const data = try a.alloc(u8, total);
    file.readAll(data) catch return LoadError.BadHead;
    return data;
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

/// logit_o = sum(hidden[i] * rows[i * max_options + o]); rows is f32 [w_dim, max_options].
pub fn logits(weight: []const u8, max_options: usize, w_dim: usize, hidden: []const f32, out: []f64) void {
    const rows = std.mem.bytesAsSlice(f32, weight[0 .. w_dim * max_options * 4]);
    for (0..out.len) |o| {
        var sum: f32 = 0;
        for (0..w_dim) |i| {
            sum += hidden[i] * rows[i * max_options + o];
        }
        out[o] = sum;
    }
}

/// A bf16 u16 pair as f32: high 16 bits hold the value, low eight zero.
pub fn bits(pair: u16) f32 {
    var bytes: [4]u8 = .{ 0, 0, 0, 0 };
    std.mem.writeInt(u32, &bytes, @as(u32, pair) << 16, .little);
    return @as(*const f32, @ptrCast(&bytes)).*;
}
