// The adapter head: bilinear low-rank weights over option text embeddings.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Head = struct {
    q: []const u8, // f32 [hidden_size, rank], row-major
    p: []const u8, // f32 [hidden_size, rank], row-major
    hidden_size: usize,
    rank: usize,
};

pub const LoadError = error{ BadHead, OutOfMemory };

/// Loads head_config.json (hidden_size, rank) and reads head_weight.safetensors
/// (8-byte little-endian header length, json header, tensor data) for head_q/head_p.
pub fn load(a: Allocator, io: std.Io) LoadError!Head {
    const cfg_path = if (std.c.getenv("TF_ADAPTER_HEAD_CONFIG")) |v| std.mem.span(v) else return LoadError.BadHead;
    const weight_path = if (std.c.getenv("TF_ADAPTER_HEAD_WEIGHTS")) |v| std.mem.span(v) else return LoadError.BadHead;
    const cfg = std.Io.Dir.cwd().openFile(io, cfg_path, .{}) catch return LoadError.BadHead;
    defer cfg.close(io);
    const weight_file = std.Io.Dir.cwd().openFile(io, weight_path, .{}) catch return LoadError.BadHead;
    defer weight_file.close(io);
    const cfg_bytes = try readAll(a, io, cfg);
    const cfg_json = std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{}) catch return LoadError.BadHead;
    const head_size = asUsize(cfg_json.value.object.get("hidden_size"));
    const rank = asUsize(cfg_json.value.object.get("rank"));
    if (head_size == 0 or rank == 0) return LoadError.BadHead;
    const q = try readWeightData(a, io, weight_file, "head_q");
    const p = try readWeightData(a, io, weight_file, "head_p");
    if (q.len < head_size * rank * 4 or p.len < head_size * rank * 4) return LoadError.BadHead;
    return .{ .q = q, .p = p, .hidden_size = head_size, .rank = rank };
}

/// The named tensor's bytes from a safetensors file: 8-byte header length, json, then data.
fn readWeightData(a: Allocator, io: std.Io, file: std.Io.File, name: []const u8) LoadError![]const u8 {
    const header_len = blk: {
        var len_bytes: [8]u8 = undefined;
        if ((file.readPositionalAll(io, &len_bytes, 0) catch return LoadError.BadHead) != 8) return LoadError.BadHead;
        break :blk std.mem.readInt(u64, &len_bytes, .little);
    };
    const header = try a.alloc(u8, header_len);
    if ((file.readPositionalAll(io, header, 8) catch return LoadError.BadHead) != header.len) return LoadError.BadHead;
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return LoadError.BadHead;
    const tensor = parsed.value.object.get(name) orelse return LoadError.BadHead;
    const dtype = tensor.object.get("dtype") orelse return LoadError.BadHead;
    if (!std.mem.eql(u8, dtype.string, "F32")) return LoadError.BadHead;
    const shape = tensor.object.get("shape") orelse return LoadError.BadHead;
    const offsets = tensor.object.get("data_offsets") orelse return LoadError.BadHead;
    const start: usize = @intCast(offsets.array.items[0].integer);
    const total = blk: {
        var total: usize = 1;
        for (shape.array.items) |dim| total *= @intCast(dim.integer);
        break :blk total * 4;
    };
    const data = try a.alloc(u8, total);
    if ((file.readPositionalAll(io, data, 8 + header_len + start) catch return LoadError.BadHead) != data.len) return LoadError.BadHead;
    return data;
}

fn asUsize(v: ?std.json.Value) usize {
    if (v) |x| if (x == .integer) return @intCast(x.integer);
    return 0;
}

fn readAll(a: Allocator, io: std.Io, f: std.Io.File) LoadError![]u8 {
    const st = f.stat(io) catch return LoadError.BadHead;
    const end: usize = @intCast(st.size);
    const buf = try a.alloc(u8, end);
    const n = f.readPositionalAll(io, buf, 0) catch return LoadError.BadHead;
    if (n != buf.len) return LoadError.BadHead;
    return buf;
}

/// Bilinear score: logit_o = (hidden @ Q) . (option_emb_o @ P).
/// q/p are f32 [hidden_size, rank]; option_embs is f32 [n_options, hidden_size].
pub fn logits(q_bytes: []const u8, p_bytes: []const u8, hidden_size: usize, rank: usize, hidden: []const f32, option_embs: []const f32, n_options: usize, out: []f64) void {
    const q_rows = std.mem.bytesAsSlice(f32, q_bytes[0 .. hidden_size * rank * 4]);
    const p_rows = std.mem.bytesAsSlice(f32, p_bytes[0 .. hidden_size * rank * 4]);
    var qv: [256]f32 = undefined;
    const r = @min(rank, qv.len);
    for (0..r) |k| {
        var sum: f32 = 0;
        for (0..hidden_size) |i| sum += hidden[i] * q_rows[i * rank + k];
        qv[k] = sum;
    }
    for (0..n_options) |o| {
        const e = option_embs[o * hidden_size ..][0..hidden_size];
        var score: f32 = 0;
        for (0..r) |k| {
            var pv: f32 = 0;
            for (0..hidden_size) |i| pv += e[i] * p_rows[i * rank + k];
            score += qv[k] * pv;
        }
        out[o] = score;
    }
}

/// A bf16 u16 pair as f32: high 16 bits hold the value, low eight zero.
pub fn bits(pair: u16) f32 {
    var bytes: [4]u8 = .{ 0, 0, 0, 0 };
    std.mem.writeInt(u32, &bytes, @as(u32, pair) << 16, .little);
    return @as(*const f32, @ptrCast(&bytes)).*;
}
