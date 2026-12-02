//! The dump mode of tf-dsv41-dump (Loop Adapter v2 training rows): Model.dump's capture of one prompt's states on
//! rank 0, the FP4 cache formats of L20's shared state, and the row file (safetensors) that
//! Ascent-DS41-Recipe harness/loop_v2/train_loop_v2.py load_rows reads:
//!   input_ids I32 [S+1], loss_start I32 [1], ce I32 [1],
//!   anchor_h BF16 [S, hc, D] (L23's output, posted: L24's pass-0 input), anchor_pre F32 [S, hc] (L24's pre_lag),
//!   shared_kv BF16 [S, head_dim] (L20's compressed latents, RoPE'd, as the FP4 cache holds them: ratio 1, C = S),
//!   index_keys BF16 [S, index_head_dim] (L20's index keys, as the FP4 cache holds them),
//!   s0_h BF16 [S, hc, D], s0_pre F32 [S, hc] (L35's posted output and FFN pre_out on pass 0),
//!   with the loop: r5a_h BF16 [S, hc, D], r5a_pre F32 [S, hc] (the same on the loop's last pass, before LoopCD).
//! Model.dump null (every serving path): fillChunk runs as before, no capture and no extra launch.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");

/// The captured fields, in the row file's order of the states.
pub const Field = enum(u8) { anchor_h, anchor_pre, kv, ik, s0_h, s0_pre, r_h, r_pre };
const n_fields = std.enums.values(Field).len;

/// One prompt's states on the host, filled chunk by chunk (fillChunk's hooks) for positions [0, S).
pub const Capture = struct {
    gpa: std.mem.Allocator,
    kv_layer: usize = 20, // the kv source whose compressed rows (ratio 1) layers 21-39 read
    anchor_layer: usize = 24, // the loop core's first layer: its pass-0 input is the anchor
    exit_layer: usize = 35, // the core's last layer: its posted output is s_p
    last_pass: usize = 0, // the loop's last pass (depth - 1; 0 without the loop: s0 alone)
    cap: usize, // positions at most (--max-len)
    hidden: usize,
    hc: usize,
    head_dim: usize,
    index_head_dim: usize,
    post: u64 = 0, // bf16 [post_rows, hc, D] on the device: an exit's posted streams (hcPost into its own buffer)
    post_rows: usize = 0,
    host: [n_fields][]u8 = @splat(&.{}),
    got: [n_fields]usize = @splat(0), // rows captured this prompt, by field

    pub fn init(gpa: std.mem.Allocator, cap: usize, hidden: usize, hc: usize, head_dim: usize, index_head_dim: usize, last_pass: usize) !Capture {
        var c: Capture = .{ .gpa = gpa, .cap = cap, .hidden = hidden, .hc = hc, .head_dim = head_dim, .index_head_dim = index_head_dim, .last_pass = last_pass };
        errdefer c.deinit();
        for (std.enums.values(Field)) |f| {
            if (!c.wants(f)) continue;
            c.host[@backingInt(f)] = try gpa.alloc(u8, cap * c.rowBytes(f));
        }
        return c;
    }

    pub fn deinit(c: *Capture) void {
        for (&c.host) |*h| if (h.len > 0) {
            c.gpa.free(h.*);
            h.* = &.{};
        };
    }

    /// The loop's pass fields only with the loop.
    pub fn wants(c: *const Capture, f: Field) bool {
        return switch (f) {
            .r_h, .r_pre => c.last_pass > 0,
            else => true,
        };
    }

    pub fn rowBytes(c: *const Capture, f: Field) usize {
        return switch (f) {
            .anchor_h, .s0_h, .r_h => c.hc * c.hidden * 2,
            .anchor_pre, .s0_pre, .r_pre => c.hc * 4,
            .kv => c.head_dim * 2,
            .ik => c.index_head_dim * 2,
        };
    }

    /// A new prompt: nothing captured yet.
    pub fn reset(c: *Capture) void {
        c.got = @splat(0);
    }

    /// Field f's rows [0, s) of the prompt, once every chunk ran (each field captured exactly s rows).
    pub fn rows(c: *const Capture, f: Field, s: usize) ![]const u8 {
        if (c.got[@backingInt(f)] != s) return error.DumpIncomplete;
        return c.host[@backingInt(f)][0 .. s * c.rowBytes(f)];
    }

    /// Whether every wanted field holds s rows.
    pub fn complete(c: *const Capture, s: usize) bool {
        for (std.enums.values(Field)) |f| if (c.wants(f) and c.got[@backingInt(f)] != s) return false;
        return true;
    }

    /// n rows of field f for positions [start, start + n) from the device (src, rows packed) to the host: after the
    /// stream's earlier work, waited on (dump mode only).
    pub fn grab(c: *Capture, e: *const prompt.Engine, f: Field, src: u64, start: usize, n: usize) !void {
        if (!c.wants(f)) return;
        const rb = c.rowBytes(f);
        if (start + n > c.cap) return error.DumpTooLong;
        const dst = c.host[@backingInt(f)][start * rb ..][0 .. n * rb];
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, e.s.handle), "cuMemcpyDtoHAsync");
        try e.s.synchronize();
        c.got[@backingInt(f)] += n;
    }
};

// -- L20's FP4 caches (dsv41_torch.quantize_blocks; the served fp4_store: "fp4" E4M3 scales a block of 16 for the
// latents, "fp4_e8m0" E8M0 scales a block of 32 for the index keys) ----------------------------------------------------

pub const Fp4 = enum {
    e4m3_b16, // the compressed latents (fp4_store BLOCK 16, E4M3)
    e8m0_b32, // the index keys (fp4_store BLOCK 32, E8M0)

    pub fn block(k: Fp4) usize {
        return switch (k) {
            .e4m3_b16 => 16,
            .e8m0_b32 => 32,
        };
    }
};

const e2m1_bounds = [7]f32{ 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 };
const e2m1_values = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

fn pow2(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

fn roundEven(v: f32) f32 {
    const r = @floor(v);
    const d = v - r;
    if (d > 0.5) return r + 1;
    if (d < 0.5) return r;
    return if (@mod(r, 2) == 0) r else r + 1;
}

/// dsv41_torch.round_e4m3 (x > 0 here: a block's scale).
fn roundE4m3(x: f32) f32 {
    const a = @min(@abs(x), 448.0);
    const bits: u32 = @bitCast(a);
    const e = @max(@as(i32, @intCast((bits >> 23) & 255)) - 127 - 3, -9);
    const s: f32 = if (x > 0) 1 else if (x < 0) -1 else 0;
    return s * roundEven(a * pow2(-e)) * pow2(e);
}

/// dsv41_torch.ceil_log2_exact of v > 0.
fn ceilLog2(v: f32) i32 {
    const bits: u32 = @bitCast(v);
    return @as(i32, @intCast((bits >> 23) & 255)) - 127 + @intFromBool(bits & 0x7FFFFF != 0);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast((u >> 16) | 0x40);
    const round = 0x7FFF + ((u >> 16) & 1);
    return @intCast((u +% round) >> 16);
}

/// A block's scale as the store makes it from its largest magnitude.
fn blockScale(k: Fp4, amax: f32) f32 {
    return switch (k) {
        .e4m3_b16 => roundE4m3(@max(amax, 6.0 * pow2(-9)) / 6.0),
        .e8m0_b32 => pow2(ceilLog2(@max(amax, 6.0 * pow2(-126)) / 6.0)),
    };
}

/// fake_quant(x, kind) of bf16 values (a whole number of blocks): the values the FP4 cache returns, bf16 in place.
pub fn fakeQuant(k: Fp4, xs: []u16) void {
    const bl = k.block();
    var i: usize = 0;
    while (i + bl <= xs.len) : (i += bl) {
        const blk = xs[i..][0..bl];
        var amax: f32 = 0;
        for (blk) |b| amax = @max(amax, @abs(bf16ToF32(b)));
        const scale = blockScale(k, amax);
        for (blk) |*b| {
            const z = std.math.clamp(bf16ToF32(b.*) / scale, -6.0, 6.0);
            const a = @abs(z);
            var idx: usize = 0;
            for (e2m1_bounds, 0..) |bd, j| {
                if (a > bd or (a == bd and j % 2 == 1)) idx += 1;
            }
            const s: f32 = if (z > 0) 1 else if (z < 0) -1 else 0;
            b.* = f32ToBf16(s * e2m1_values[idx] * scale);
        }
    }
}

/// One element of a cache row as the attention reads it: E2M1 code (two a byte, the even element in the low nibble),
/// times its block's scale (E4M3 or E8M0 byte).
fn decodeScale(k: Fp4, b: u8) f32 {
    return switch (k) {
        .e8m0_b32 => if (b == 0) pow2(-127 + 1) * 0.5 else pow2(@as(i32, b) - 127),
        .e4m3_b16 => blk: {
            const s: f32 = if (b & 0x80 != 0) -1 else 1;
            const e: i32 = (b >> 3) & 15;
            const m: f32 = @floatFromInt(b & 7);
            break :blk s * (if (e == 0) m * pow2(-9) else (1 + m / 8) * pow2(e - 7));
        },
    };
}

/// The cache's rows (codes [rows, d / 2], scales [rows, d / block]) as bf16 [rows, d] (the cache check's decode).
pub fn decodeRows(k: Fp4, codes: []const u8, scales: []const u8, d: usize, out: []u16) void {
    const bl = k.block();
    for (out, 0..) |*o, i| {
        const r = i / d;
        const col = i % d;
        const byte = codes[r * (d / 2) + col / 2];
        const nib: u8 = if (col % 2 == 0) byte & 15 else byte >> 4;
        const v = e2m1_values[nib & 7] * decodeScale(k, scales[r * (d / bl) + col / bl]);
        o.* = f32ToBf16(if (nib & 8 != 0) -v else v);
    }
}

// -- the row file -----------------------------------------------------------------------------------------------------

pub const Tensor = struct {
    name: []const u8,
    dtype: []const u8, // "BF16", "F32", "I32"
    shape: []const usize,
    bytes: []const u8,
};

fn jsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        0...0x1f => try w.print("\\u{x:0>4}", .{ch}),
        else => try w.writeByte(ch),
    };
    try w.writeByte('"');
}

/// The safetensors header (JSON, space-padded so the data starts 8-byte aligned) of `ts` in order, metadata pairs too.
pub fn header(gpa: std.mem.Allocator, ts: []const Tensor, meta: []const [2][]const u8) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeByte('{');
    if (meta.len > 0) {
        try w.writeAll("\"__metadata__\":{");
        for (meta, 0..) |kv, i| {
            if (i > 0) try w.writeByte(',');
            try jsonString(w, kv[0]);
            try w.writeByte(':');
            try jsonString(w, kv[1]);
        }
        try w.writeByte('}');
    }
    var off: usize = 0;
    for (ts, 0..) |t, i| {
        var n: usize = switch (t.dtype[0]) {
            'B' => 2,
            else => 4,
        };
        for (t.shape) |d| n *= d;
        if (n != t.bytes.len) return error.DumpTensorSize;
        if (i > 0 or meta.len > 0) try w.writeByte(',');
        try jsonString(w, t.name);
        try w.print(":{{\"dtype\":\"{s}\",\"shape\":[", .{t.dtype});
        for (t.shape, 0..) |d, j| try w.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ off, off + n });
        off += n;
    }
    try w.writeByte('}');
    while ((8 + aw.writer.end) % 8 != 0) try w.writeByte(' ');
    return try aw.toOwnedSlice();
}

/// `ts` as a safetensors file at `path` in `dir`: written to path.tmp, then renamed (a row file is whole or absent).
pub fn writeFile(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, ts: []const Tensor, meta: []const [2][]const u8) !void {
    const h = try header(gpa, ts, meta);
    defer gpa.free(h);
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
    defer gpa.free(tmp);
    {
        var f = try dir.createFile(io, tmp, .{});
        defer f.close(io);
        var buf: [1 << 20]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, h.len, .little);
        try w.writeAll(&len);
        try w.writeAll(h);
        for (ts) |t| try w.writeAll(t.bytes);
        try w.flush();
    }
    try dir.rename(tmp, dir, path, io);
}

/// The row file's name for row `i` of the rows file (train_loop_v2.py load_rows globs row-*.safetensors, sorted).
pub fn rowName(buf: []u8, i: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "row-{d:0>6}.safetensors", .{i});
}

/// One training row's tensors in the trainer's order from a complete capture (kv and ik already as the cache holds
/// them). ids: the row's S + 1 ids. `out` holds at least 11.
pub fn rowTensors(c: *const Capture, ids: []const i32, loss_start: *const [1]i32, ce: *const [1]i32, kv: []const u16, ik: []const u16, shapes: *[11][3]usize, out: []Tensor) ![]Tensor {
    const s = ids.len - 1;
    shapes.* = .{
        .{ s + 1, 0, 0 },            .{ 1, 0, 0 },           .{ 1, 0, 0 },
        .{ s, c.hc, c.hidden },      .{ s, c.hc, 0 },        .{ s, c.head_dim, 0 },
        .{ s, c.index_head_dim, 0 }, .{ s, c.hc, c.hidden }, .{ s, c.hc, 0 },
        .{ s, c.hc, c.hidden },      .{ s, c.hc, 0 },
    };
    if (kv.len != s * c.head_dim or ik.len != s * c.index_head_dim) return error.DumpTensorSize;
    const base = [_]Tensor{
        .{ .name = "input_ids", .dtype = "I32", .shape = shapes[0][0..1], .bytes = std.mem.sliceAsBytes(ids) },
        .{ .name = "loss_start", .dtype = "I32", .shape = shapes[1][0..1], .bytes = std.mem.sliceAsBytes(loss_start) },
        .{ .name = "ce", .dtype = "I32", .shape = shapes[2][0..1], .bytes = std.mem.sliceAsBytes(ce) },
        .{ .name = "anchor_h", .dtype = "BF16", .shape = shapes[3][0..3], .bytes = try c.rows(.anchor_h, s) },
        .{ .name = "anchor_pre", .dtype = "F32", .shape = shapes[4][0..2], .bytes = try c.rows(.anchor_pre, s) },
        .{ .name = "shared_kv", .dtype = "BF16", .shape = shapes[5][0..2], .bytes = std.mem.sliceAsBytes(kv) },
        .{ .name = "index_keys", .dtype = "BF16", .shape = shapes[6][0..2], .bytes = std.mem.sliceAsBytes(ik) },
        .{ .name = "s0_h", .dtype = "BF16", .shape = shapes[7][0..3], .bytes = try c.rows(.s0_h, s) },
        .{ .name = "s0_pre", .dtype = "F32", .shape = shapes[8][0..2], .bytes = try c.rows(.s0_pre, s) },
    };
    var n: usize = base.len;
    @memcpy(out[0..n], &base);
    if (c.last_pass > 0) {
        out[n] = .{ .name = "r5a_h", .dtype = "BF16", .shape = shapes[9][0..3], .bytes = try c.rows(.r_h, s) };
        out[n + 1] = .{ .name = "r5a_pre", .dtype = "F32", .shape = shapes[10][0..2], .bytes = try c.rows(.r_pre, s) };
        n += 2;
    }
    return out[0..n];
}

// -- tests ------------------------------------------------------------------------------------------------------------

const fixture = @embedFile("fixtures/dump_fp4.json");

fn hexBf16(a: std.mem.Allocator, hex: []const u8) ![]u16 {
    const out = try a.alloc(u16, hex.len / 4);
    for (out, 0..) |*o, i| o.* = try std.fmt.parseInt(u16, hex[i * 4 ..][0..4], 16);
    return out;
}

test "dump: fakeQuant matches dsv41_torch.fake_quant bit for bit (fp4 E4M3 b16, fp4_e8m0 b32)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture, .{});
    for ([_][]const u8{ "kv", "ik" }, [_]Fp4{ .e4m3_b16, .e8m0_b32 }) |key, k| {
        const o = v.object.get(key).?.object;
        const x = try hexBf16(a, o.get("x").?.string);
        const y = try hexBf16(a, o.get("y").?.string);
        try std.testing.expectEqual(@as(usize, @intCast(o.get("block").?.integer)), k.block());
        fakeQuant(k, x);
        try std.testing.expectEqualSlices(u16, y, x);
    }
}

test "dump: an FP4 cache row decodes to its fake-quant values (codes low nibble first)" {
    // a block of 16 at E4M3 scale 0.5 (0x30) and a block of 32 at E8M0 scale 2 (128)
    var codes16: [8]u8 = undefined;
    for (&codes16, 0..) |*b, i| b.* = @intCast((i & 7) | (((i + 1) & 15) << 4));
    var out16: [16]u16 = undefined;
    decodeRows(.e4m3_b16, &codes16, &.{0x30}, 16, &out16);
    try std.testing.expectEqual(@as(f32, 0), bf16ToF32(out16[0]));
    try std.testing.expectEqual(@as(f32, 0.25), bf16ToF32(out16[1])); // code 1 (0.5) x 0.5
    try std.testing.expectEqual(@as(f32, -0.0), bf16ToF32(out16[15])); // code 8: -0
    try std.testing.expectEqual(@as(f32, 3), bf16ToF32(out16[14])); // code 7 (6) x 0.5
    var codes32: [16]u8 = @splat(0x9F); // low 15 (-6), high 9 (-0.5)
    var out32: [32]u16 = undefined;
    decodeRows(.e8m0_b32, &codes32, &.{128}, 32, &out32);
    try std.testing.expectEqual(@as(f32, -12), bf16ToF32(out32[0]));
    try std.testing.expectEqual(@as(f32, -1), bf16ToF32(out32[1]));
    try std.testing.expectEqual(@as(f32, 0.5), decodeScale(.e4m3_b16, 0x30));
    try std.testing.expectEqual(@as(f32, 448), decodeScale(.e4m3_b16, 0x7E));
    try std.testing.expectEqual(@as(f32, 1), decodeScale(.e8m0_b32, 127));
}

/// A small row's capture (hidden d) filled with a pattern, as fillChunk's hooks would leave it.
fn testRow(gpa: std.mem.Allocator, s: usize, d: usize, last_pass: usize) !Capture {
    var c = try Capture.init(gpa, s, d, 4, 512, 128, last_pass);
    for (std.enums.values(Field)) |f| if (c.wants(f)) {
        const h = c.host[@backingInt(f)];
        for (h, 0..) |*b, i| b.* = @truncate(i *% 31 +% @backingInt(f));
        c.got[@backingInt(f)] = s;
    };
    return c;
}

fn writeTestRow(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, c: *const Capture, s: usize) !void {
    const ids = try gpa.alloc(i32, s + 1);
    defer gpa.free(ids);
    for (ids, 0..) |*x, i| x.* = @intCast(1000 + i);
    const kv = try gpa.alloc(u16, s * c.head_dim);
    defer gpa.free(kv);
    const ik = try gpa.alloc(u16, s * c.index_head_dim);
    defer gpa.free(ik);
    for (kv, 0..) |*x, i| x.* = f32ToBf16(@floatFromInt(@as(i32, @intCast(i % 13)) - 6));
    for (ik, 0..) |*x, i| x.* = f32ToBf16(@as(f32, @floatFromInt(i % 7)) * 0.5);
    var shapes: [11][3]usize = undefined;
    var ts: [11]Tensor = undefined;
    const t = try rowTensors(c, ids, &.{2}, &.{1}, kv, ik, &shapes, &ts);
    try writeFile(gpa, io, dir, name, t, &.{ .{ "format", "tf-dsv41-dump-v1" }, .{ "id", "q\"1" } });
}

test "dump: a row file is valid safetensors with the trainer's keys, dtypes and shapes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_]usize{ 0, 1 }) |lp| {
        const s = 5;
        var c = try testRow(gpa, s, 64, lp);
        defer c.deinit();
        try writeTestRow(gpa, io, tmp.dir, "row-000000.safetensors", &c, s);
        const bytes = try tmp.dir.readFileAlloc(io, "row-000000.safetensors", gpa, .limited(1 << 24));
        defer gpa.free(bytes);
        const hl: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
        try std.testing.expect((8 + hl) % 8 == 0);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const core = @import("core");
        const h = try core.safetensors.parseHeader(arena.allocator(), bytes[8..][0..hl], bytes.len - 8 - hl);
        const want = [_]struct { []const u8, core.safetensors.DType, []const usize }{
            .{ "input_ids", .i32, &.{s + 1} },      .{ "loss_start", .i32, &.{1} },      .{ "ce", .i32, &.{1} },
            .{ "anchor_h", .bf16, &.{ s, 4, 64 } }, .{ "anchor_pre", .f32, &.{ s, 4 } }, .{ "shared_kv", .bf16, &.{ s, 512 } },
            .{ "index_keys", .bf16, &.{ s, 128 } }, .{ "s0_h", .bf16, &.{ s, 4, 64 } },  .{ "s0_pre", .f32, &.{ s, 4 } },
            .{ "r5a_h", .bf16, &.{ s, 4, 64 } },    .{ "r5a_pre", .f32, &.{ s, 4 } },
        };
        try std.testing.expectEqual(@as(usize, if (lp > 0) 11 else 9), h.count());
        var end: usize = 0;
        for (want[0 .. 9 + 2 * lp]) |x| {
            const e = h.get(x[0]) orelse return error.TestMissingTensor;
            try std.testing.expectEqual(x[1], e.dtype);
            try std.testing.expectEqualSlices(usize, x[2], e.shape[0..e.rank]);
            try std.testing.expectEqual(end, e.begin); // packed in the trainer's order
            end = e.end;
        }
        try std.testing.expectEqual(bytes.len - 8 - hl, end);
        // the states' bytes as captured
        const ah = h.get("anchor_h").?;
        try std.testing.expectEqualSlices(u8, c.host[@backingInt(Field.anchor_h)], bytes[8 + hl + ah.begin .. 8 + hl + ah.end]);
        const li = h.get("loss_start").?;
        try std.testing.expectEqual(@as(i32, 2), std.mem.readInt(i32, bytes[8 + hl + li.begin ..][0..4], .little));
        // the rename left no .tmp
        try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "row-000000.safetensors.tmp", .{}));
    }
    // TF_DSV41_DUMP_TEST_OUT=DIR: the same rows at the real width (hidden 5120) there too, for the Python check
    if (std.c.getenv("TF_DSV41_DUMP_TEST_OUT")) |p| {
        var dir = try std.Io.Dir.cwd().openDir(io, std.mem.span(p), .{});
        defer dir.close(io);
        for ([_]usize{ 0, 1 }, [_][]const u8{ "row-000000.safetensors", "row-000001.safetensors" }) |lp, name| {
            var c = try testRow(gpa, 7, 5120, lp);
            defer c.deinit();
            try writeTestRow(gpa, io, dir, name, &c, 7);
        }
    }
}

test "dump: a capture missing a chunk's rows refuses to make its row" {
    var c = try testRow(std.testing.allocator, 4, 8, 1);
    defer c.deinit();
    c.got[@backingInt(Field.r_pre)] = 3;
    try std.testing.expect(!c.complete(4));
    try std.testing.expectError(error.DumpIncomplete, c.rows(.r_pre, 4));
    c.reset();
    try std.testing.expect(!c.complete(4));
    var name: [32]u8 = undefined;
    try std.testing.expectEqualStrings("row-000042.safetensors", try rowName(&name, 42));
}
