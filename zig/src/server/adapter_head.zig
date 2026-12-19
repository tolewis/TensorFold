// The adapter head: bilinear low-rank weights over option text embeddings.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Head = struct {
    format_version: u32 = 2,
    mode: Mode = .bilinear,
    q: []const u8 = &.{}, // f32 [hidden_size, rank], row-major
    p: []const u8 = &.{}, // f32 [hidden_size, rank], row-major
    hidden_size: usize,
    rank: usize = 0,
    // Format 3 slot-linear: logit_o = hidden @ W[:, o] + b[o], o < n_options <= max_options.
    w_slot: []const u8 = &.{}, // f32 [hidden_size, max_options], row-major
    b_slot: []const u8 = &.{}, // f32 [max_options]
    max_options: usize = 0,
    requires_list_options: bool = false,
};

pub const Mode = enum { bilinear, slot_linear };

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
    const version = asUsize(cfg_json.value.object.get("format_version"));
    const head_size = asUsize(cfg_json.value.object.get("hidden_size"));
    if (head_size == 0) return LoadError.BadHead;
    if (version == 3) {
        if (cfg_json.value.object.get("mode")) |mode| {
            if (mode != .string or !std.mem.eql(u8, mode.string, "slot_linear")) return LoadError.BadHead;
        } else return LoadError.BadHead;
        const max_options = asUsize(cfg_json.value.object.get("max_options"));
        if (max_options == 0) return LoadError.BadHead;
        const requires_list_options = if (cfg_json.value.object.get("requires_list_options")) |v| v == .bool and v.bool else false;
        const w_slot = try readWeightData(a, io, weight_file, "head_w_slot");
        const b_slot = try readWeightData(a, io, weight_file, "head_b_slot");
        if (w_slot.len < head_size * max_options * 4 or b_slot.len < max_options * 4) return LoadError.BadHead;
        return .{ .format_version = 3, .mode = .slot_linear, .w_slot = w_slot, .b_slot = b_slot, .hidden_size = head_size, .max_options = max_options, .requires_list_options = requires_list_options };
    }
    const rank = asUsize(cfg_json.value.object.get("rank"));
    if (rank == 0) return LoadError.BadHead;
    const q = try readWeightData(a, io, weight_file, "head_q");
    const p = try readWeightData(a, io, weight_file, "head_p");
    if (q.len < head_size * rank * 4 or p.len < head_size * rank * 4) return LoadError.BadHead;
    return .{ .format_version = 2, .mode = .bilinear, .q = q, .p = p, .hidden_size = head_size, .rank = rank };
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

/// Score options with the loaded head: bilinear (format 2) over option embeddings, or the
/// slot-linear head (format 3) over the fixed A..Z slots.
pub fn scoreOptions(head: *const Head, hidden: []const f32, option_embs: []const f32, n_options: usize, out: []f64) void {
    if (head.mode == .slot_linear) {
        if (n_options > head.max_options) return;
        const w = std.mem.bytesAsSlice(f32, head.w_slot[0 .. head.hidden_size * head.max_options * 4]);
        const b = std.mem.bytesAsSlice(f32, head.b_slot[0 .. head.max_options * 4]);
        for (0..n_options) |o| {
            var sum: f32 = b[o];
            for (0..head.hidden_size) |i| sum += hidden[i] * w[i * head.max_options + o];
            out[o] = sum;
        }
        return;
    }
    logits(head.q, head.p, head.hidden_size, head.rank, hidden, option_embs, n_options, out);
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

test "photograph format 3 slot-linear score" {
    var w = [6]f32{ 1, 2, 3, 4, 5, 6 };
    var b = [3]f32{ 0.5, -0.5, 0 };
    var h = [2]f32{ 1, 2 };
    var out = [3]f64{ 0, 0, 0 };
    const head = Head{
        .format_version = 3,
        .mode = .slot_linear,
        .hidden_size = 2,
        .max_options = 3,
        .w_slot = std.mem.sliceAsBytes(&w),
        .b_slot = std.mem.sliceAsBytes(&b),
        .requires_list_options = true,
    };
    scoreOptions(&head, &h, &.{}, 3, &out);
    try std.testing.expectApproxEqAbs(@as(f64, 9.5), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 11.5), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 15.0), out[2], 1e-6);
}
