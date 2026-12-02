//! Rank 0 capture and safetensors writer for `tf-dsv41-tap-dump` (DSpark drafter fine-tuning rows).
//! Each chunk runs clean L0..39 target prefill with `replay = 0`, writing:
//!   input_ids  I32  [S]
//!   loss_start I32  [1]
//!   taps       BF16 [S, 3, 5120]  (L37, L38, L39 mean streams transposed from ch.taps)
//!   final_xc   BF16 [S, 5120]     (L39 post-MoE collapsed pre-norm hidden state via tri_basic.collapse)
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const prompt = @import("prompt.zig");
const tri_basic = @import("tri_basic.zig");

/// One prompt's captured states on rank 0, accumulated chunk by chunk for positions [0, S).
pub const Capture = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cap: usize,
    chunk_cap: usize,
    hidden: usize,
    n_taps: usize,
    xc_dev: cuda.DeviceBuffer, // bf16 [chunk_cap, hidden] scratch for tri_basic.collapse
    tap_tmp: []u8, // bf16 [n_taps, chunk_cap, hidden] staging before transpose
    taps: []u8, // bf16 [cap, n_taps, hidden] contiguous per token
    final_xc: []u8, // bf16 [cap, hidden]
    got: usize = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, cap: usize, chunk_cap: usize, hidden: usize, n_taps: usize) !Capture {
        if (cap == 0 or chunk_cap == 0 or hidden == 0 or n_taps == 0) return error.BadArgument;
        const row_bytes = hidden * 2;
        var xc_dev = try cuda.DeviceBuffer.alloc(d, chunk_cap * row_bytes);
        errdefer xc_dev.free();
        const tap_tmp = try gpa.alloc(u8, n_taps * chunk_cap * row_bytes);
        errdefer gpa.free(tap_tmp);
        const taps = try gpa.alloc(u8, cap * n_taps * row_bytes);
        errdefer gpa.free(taps);
        const final_xc = try gpa.alloc(u8, cap * row_bytes);
        errdefer gpa.free(final_xc);
        return .{
            .gpa = gpa,
            .d = d,
            .cap = cap,
            .chunk_cap = chunk_cap,
            .hidden = hidden,
            .n_taps = n_taps,
            .xc_dev = xc_dev,
            .tap_tmp = tap_tmp,
            .taps = taps,
            .final_xc = final_xc,
        };
    }

    pub fn deinit(self: *Capture) void {
        self.xc_dev.free();
        self.gpa.free(self.tap_tmp);
        self.gpa.free(self.taps);
        self.gpa.free(self.final_xc);
        self.* = undefined;
    }

    /// Starts a new prompt capture.
    pub fn reset(self: *Capture) void {
        self.got = 0;
    }

    /// Whether every token [0, s) was captured cleanly.
    pub fn complete(self: *const Capture, s: usize) bool {
        return self.got == s;
    }

    pub fn tapsBytes(self: *const Capture, s: usize) ![]const u8 {
        if (!self.complete(s)) return error.DumpIncomplete;
        return self.taps[0 .. s * self.n_taps * self.hidden * 2];
    }

    pub fn finalXcBytes(self: *const Capture, s: usize) ![]const u8 {
        if (!self.complete(s)) return error.DumpIncomplete;
        return self.final_xc[0 .. s * self.hidden * 2];
    }

    /// Collapses L39 posted streams (after `prompt.head`) into `final_xc` and transposes `ch.taps` slices into `[n, n_taps, hidden]`.
    pub fn captureChunk(self: *Capture, e: *const prompt.Engine, ch: *const prompt.Chunk) !void {
        const n = ch.n;
        if (n == 0) return;
        if (ch.pending) return error.DumpPendingPost;
        if (e.c.hidden != self.hidden or e.c.dspark_taps.slice().len != self.n_taps) return error.DumpShapeMismatch;
        if (n > self.chunk_cap or ch.start != self.got) return error.DumpChunkMismatch;
        if (ch.start + n > self.cap) return error.DumpTooLong;

        const row_bytes = self.hidden * 2;
        try tri_basic.collapse(e.t, ch.h, ch.pre, self.xc_dev.ptr, n, self.hidden);
        const xc_dst = self.final_xc[ch.start * row_bytes ..][0 .. n * row_bytes];
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(xc_dst.ptr, self.xc_dev.ptr, xc_dst.len, e.s.handle), "cuMemcpyDtoHAsync");

        const tap_chunk = n * row_bytes;
        for (0..self.n_taps) |j| {
            try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(self.tap_tmp[j * tap_chunk ..].ptr, prompt.tapRows(e, ch, j), tap_chunk, e.s.handle), "cuMemcpyDtoHAsync");
        }
        try e.s.synchronize();

        const tap_dst = self.taps[ch.start * self.n_taps * row_bytes ..][0 .. n * self.n_taps * row_bytes];
        transposeTaps(self.tap_tmp[0 .. self.n_taps * tap_chunk], tap_dst, self.n_taps, n, row_bytes);
        self.got += n;
    }
};

/// Transposes packed `[n_taps, rows, hidden]` BF16 slices into token-major `[rows, n_taps, hidden]`.
pub fn transposeTaps(src: []const u8, dst: []u8, n_taps: usize, rows: usize, row_bytes: usize) void {
    std.debug.assert(src.len == n_taps * rows * row_bytes);
    std.debug.assert(dst.len == src.len);
    for (0..rows) |r| {
        for (0..n_taps) |j| {
            const from = (j * rows + r) * row_bytes;
            const to = (r * n_taps + j) * row_bytes;
            @memcpy(dst[to..][0..row_bytes], src[from..][0..row_bytes]);
        }
    }
}

pub const Tensor = struct {
    name: []const u8,
    dtype: []const u8, // "BF16", "I32", "F32", ...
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

/// Builds the 8-byte aligned safetensors JSON header for `ts` and optional `meta` pairs.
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
        const dt = core.safetensors.DType.parse(t.dtype) orelse return error.UnsupportedDType;
        var n: usize = dt.size();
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

/// Atomically writes `ts` as a safetensors file at `path` inside `dir` via `{path}.tmp` -> rename.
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

pub fn rowName(buf: []u8, i: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "row-{d:0>6}.safetensors", .{i});
}

/// Packs the four tap-dump tensors in canonical order from a completed capture (`ids` has length S).
pub fn rowTensors(c: *const Capture, ids: []const i32, loss_start: *const [1]i32, shapes: *[4][3]usize, out: *[4]Tensor) ![]const Tensor {
    const s = ids.len;
    if (s == 0) return error.DumpTensorSize;
    shapes.* = .{
        .{ s, 0, 0 },
        .{ 1, 0, 0 },
        .{ s, c.n_taps, c.hidden },
        .{ s, c.hidden, 0 },
    };
    out.* = .{
        .{ .name = "input_ids", .dtype = "I32", .shape = shapes[0][0..1], .bytes = std.mem.sliceAsBytes(ids) },
        .{ .name = "loss_start", .dtype = "I32", .shape = shapes[1][0..1], .bytes = std.mem.sliceAsBytes(loss_start) },
        .{ .name = "taps", .dtype = "BF16", .shape = shapes[2][0..3], .bytes = try c.tapsBytes(s) },
        .{ .name = "final_xc", .dtype = "BF16", .shape = shapes[3][0..2], .bytes = try c.finalXcBytes(s) },
    };
    return out[0..];
}

test "tap_dump: transposeTaps converts [n_taps, rows, D] into [rows, n_taps, D]" {
    // 3 taps, 2 tokens, hidden=2 (4 bytes/row) -> 24 bytes total
    const src = [_]u16{
        // tap 0: tok 0=(1,2), tok 1=(3,4)
        1, 2, 3, 4,
        // tap 1: tok 0=(5,6), tok 1=(7,8)
        5, 6, 7, 8,
        // tap 2: tok 0=(9,10), tok 1=(11,12)
        9, 10, 11, 12,
    };
    var dst: [src.len]u16 = undefined;
    transposeTaps(std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst), 3, 2, 4);
    const want = [_]u16{
        // tok 0: tap 0, 1, 2
        1, 2, 5, 6, 9,  10,
        // tok 1: tap 0, 1, 2
        3, 4, 7, 8, 11, 12,
    };
    try std.testing.expectEqualSlices(u16, &want, &dst);
}

test "tap_dump: row file writes valid safetensors with exact schemas, atomic rename, and completion checks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const s: usize = 5;
    const n_taps: usize = 3;
    const hidden: usize = 8;
    const row_bytes = hidden * 2;
    const tap_tmp = try gpa.alloc(u8, n_taps * 4 * row_bytes);
    const taps = try gpa.alloc(u8, s * n_taps * row_bytes);
    const final_xc = try gpa.alloc(u8, s * row_bytes);
    var c: Capture = .{
        .gpa = gpa,
        .d = undefined,
        .cap = s,
        .chunk_cap = 4,
        .hidden = hidden,
        .n_taps = n_taps,
        .xc_dev = .{ .d = undefined, .ptr = 0, .len = 0, .borrowed = true },
        .tap_tmp = tap_tmp,
        .taps = taps,
        .final_xc = final_xc,
        .got = 0,
    };
    defer c.deinit();

    // Incomplete capture must be refused.
    try std.testing.expect(!c.complete(s));
    try std.testing.expectError(error.DumpIncomplete, c.tapsBytes(s));
    try std.testing.expectError(error.DumpIncomplete, c.finalXcBytes(s));

    for (taps, 0..) |*b, i| b.* = @truncate(i +% 17);
    for (final_xc, 0..) |*b, i| b.* = @truncate(i *% 5 +% 3);
    c.got = s;
    try std.testing.expect(c.complete(s));

    const ids = [_]i32{ 10, 20, 30, 40, 50 };
    const loss_start = [1]i32{1};
    var shapes: [4][3]usize = undefined;
    var ts: [4]Tensor = undefined;
    const tensors = try rowTensors(&c, &ids, &loss_start, &shapes, &ts);
    var name_buf: [32]u8 = undefined;
    const name = try rowName(&name_buf, 7);
    try std.testing.expectEqualStrings("row-000007.safetensors", name);
    try writeFile(gpa, io, tmp.dir, name, tensors, &.{ .{ "format", "tf-dsv41-tap-dump-v1" }, .{ "id", "\"q\\1\"" } });

    const raw = try tmp.dir.readFileAlloc(io, name, gpa, .limited(1 << 20));
    defer gpa.free(raw);
    const hl: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
    try std.testing.expect((8 + hl) % 8 == 0);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const h = try core.safetensors.parseHeader(arena.allocator(), raw[8..][0..hl], raw.len - 8 - hl);
    try std.testing.expectEqual(@as(usize, 4), h.count());
    const want = [_]struct { []const u8, core.safetensors.DType, []const usize }{
        .{ "input_ids", .i32, &.{s} },
        .{ "loss_start", .i32, &.{1} },
        .{ "taps", .bf16, &.{ s, n_taps, hidden } },
        .{ "final_xc", .bf16, &.{ s, hidden } },
    };
    var end: usize = 0;
    for (want) |w| {
        const e = h.get(w[0]).?;
        try std.testing.expectEqual(w[1], e.dtype);
        try std.testing.expectEqualSlices(usize, w[2], e.shape[0..e.rank]);
        try std.testing.expectEqual(end, e.begin);
        end = e.end;
    }
    try std.testing.expectEqual(raw.len - 8 - hl, end);
    const te = h.get("taps").?;
    try std.testing.expectEqualSlices(u8, taps, raw[8 + hl + te.begin .. 8 + hl + te.end]);
    const xe = h.get("final_xc").?;
    try std.testing.expectEqualSlices(u8, final_xc, raw[8 + hl + xe.begin .. 8 + hl + xe.end]);
    const le = h.get("loss_start").?;
    try std.testing.expectEqual(@as(i32, 1), std.mem.readInt(i32, raw[8 + hl + le.begin ..][0..4], .little));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "row-000007.safetensors.tmp", .{}));

    c.reset();
    try std.testing.expect(!c.complete(s));
}
