//! TF_DS_DRAFT_HEAD_Q4=1: the DSpark drafter's head as a symmetric 4-bit copy of this rank's EXL3 head (q4_head.cu).
//! The drafter's local logits only choose drafts; the target scores every draft with the exact head, so its tokens do
//! not change. Off (unset or anything else): no module, no bytes, the drafter's head through the EXL3 linear.
//!
//! The copy works on rot_many's rotated rows xh = fp16((x * suh) H_K) and folds the rest of the layer into its weights
//! once at load: W_eff[n, k] = svh[n] (W_q H_N)[k, n], 4 bits a weight in groups of 128 along k with an fp16 scale.
//! At the TP2 head's 64,640 x 5,120: 165.48 MB of words and 5.17 MB of scales (the EXL3 head: 248.24 MB at 6 bits).
//! The load converts 8 column blocks at a time through a 20.97 MB fp32 workspace it frees before it returns.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");

/// k values a scale.
pub const group = 128;
/// The most rows a call takes (four row tiles of 8); a wider pass keeps the EXL3 head.
pub const max_rows = 32;
/// 128-column blocks a load chunk converts (the fp32 workspace: chunk_blocks * 128 * K * 4 bytes).
pub const chunk_blocks: usize = 8;
/// q4_head.cu's gemv: 16-row tiles a block (8 warps of 2), threads a block.
const tiles_block = 16;
const threads = 256;
/// The EXL3 widths unpack_had is built for (K2: twice the bits a value).
const widths = [_]u32{ 8, 10, 12, 16 };

/// TF_DS_DRAFT_HEAD_Q4=1 (every rank reads it; the ranks need not agree: each drafts from its own columns).
pub fn draftOn() bool {
    const v = std.c.getenv("TF_DS_DRAFT_HEAD_Q4") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// Bytes of the packed words: N K / 2.
pub fn wordBytes(n: usize, k: usize) usize {
    return n * k / 2;
}

/// Bytes of the scales: N (K / 128) fp16.
pub fn scaleBytes(n: usize, k: usize) usize {
    return n * (k / group) * 2;
}

/// Bytes of the load's fp32 workspace at K inputs.
pub fn workspaceBytes(k: usize) usize {
    return chunk_blocks * 128 * k * 4;
}

/// Column blocks in the load chunk at block nb0 of nb: chunk_blocks, the last chunk the rest.
pub fn chunkBlocks(nb: usize, nb0: usize) usize {
    const nbc: usize = @min(chunk_blocks, nb - nb0); // typed: @min with comptime bound narrows (u4: nbc * 8 wraps to 0)
    return nbc;
}

/// The gemv's row tiles for R rows (1 to 4), null past max_rows.
pub fn rowTiles(r: usize) ?usize {
    if (r == 0 or r > max_rows) return null;
    return (r + 7) / 8;
}

/// The gemv's grid: one block for 16 tiles of 16 columns.
pub fn gemvBlocks(n: usize) usize {
    return (n / 16 + tiles_block - 1) / tiles_block;
}

/// A head the kernels take: K a multiple of 256 (two groups a staged chunk), N of 128 (whole Hadamard blocks), a
/// width unpack_had is built for.
pub fn supported(l: weights.Linear) bool {
    if (l.k % 256 != 0 or l.n % 128 != 0 or l.k == 0 or l.n == 0) return false;
    return std.mem.indexOfScalar(u32, &widths, l.k2) != null;
}

pub const Kernels = struct {
    unpack: [widths.len]cuda.Function,
    quantize: cuda.Function,
    gemv: [4]cuda.Function,

    pub fn load(m: cuda.Module) cuda.Error!Kernels {
        var k: Kernels = undefined;
        inline for (widths, 0..) |w, i| k.unpack[i] = try m.function(std.fmt.comptimePrint("dsv41_q4_unpack_had_k{d}", .{w}));
        k.quantize = try m.function("dsv41_q4_quantize_rows");
        inline for (0..4) |i| k.gemv[i] = try m.function(std.fmt.comptimePrint("dsv41_q4_head_gemv_r{d}", .{i + 1}));
        return k;
    }

    fn unpackOf(k: Kernels, k2: u32) !cuda.Function {
        const i = std.mem.indexOfScalar(u32, &widths, k2) orelse return error.UnsupportedHeadWidth;
        return k.unpack[i];
    }
};

/// One rank's Q4 head: words [N / 16, K / 64, 32] uint4 and scales [N / 16, K / 128, 8] uint32 (q4_head.cu).
pub const Head = struct {
    k: Kernels,
    words: u64,
    scales: u64,
    n: u32,
    kdim: u32,

    /// Converts the EXL3 head `l` into `words` (wordBytes) and `scales` (scaleBytes), device memory the caller owns:
    /// chunk_blocks column blocks at a time through a workspace freed before return (the stream synchronized).
    pub fn build(d: *const cuda.Driver, stream: cuda.Stream, k: Kernels, l: weights.Linear, words: u64, scales: u64) !Head {
        if (!supported(l)) return error.UnsupportedHead;
        const unpack = try k.unpackOf(l.k2);
        var ws = try cuda.DeviceBuffer.alloc(d, workspaceBytes(l.k));
        defer ws.free();
        errdefer stream.synchronize() catch {}; // a failed launch: queued work done before the free (runs first)
        const nb: usize = l.n / 128;
        var nb0: usize = 0;
        while (nb0 < nb) : (nb0 += chunk_blocks) {
            const nbc: usize = chunkBlocks(nb, nb0);
            var a: cuda.Args = .{};
            a.add(l.words);
            a.add(l.svh);
            a.add(ws.ptr);
            a.add(@as(c_int, @intCast(l.k)));
            a.add(@as(c_int, @intCast(nb0)));
            try cuda.launch.launch(unpack, .{ .grid = .{ .x = l.k / 16, .y = @intCast(nbc) }, .block = .{ .x = 32 } }, stream, &a);
            var b: cuda.Args = .{};
            b.add(ws.ptr);
            b.add(@as(c_int, @intCast(l.k)));
            b.add(@as(c_int, @intCast(nb0 * 8)));
            b.add(words);
            b.add(scales);
            try cuda.launch.launch(k.quantize, .{ .grid = .{ .x = l.k / group, .y = @intCast(nbc * 8) }, .block = .{ .x = threads } }, stream, &b);
        }
        try stream.synchronize(); // (the workspace is freed next)
        return .{ .k = k, .words = words, .scales = scales, .n = l.n, .kdim = l.k };
    }

    /// y fp32 [R, N] (row stride ldy) = xh fp16 [R, K] (row stride ldx, rows 16-byte aligned) through the Q4 head;
    /// R at most max_rows. One launch, a grid from N alone (graph safe).
    pub fn forward(h: *const Head, stream: cuda.Stream, xh: u64, ldx: usize, R: usize, y: u64, ldy: usize) !void {
        const rt = rowTiles(R) orelse return error.TooManyRows;
        if (xh % 16 != 0 or (ldx * 2) % 16 != 0) return error.Unaligned;
        var a: cuda.Args = .{};
        a.add(xh);
        a.add(@as(c_int, @intCast(ldx)));
        a.add(@as(c_int, @intCast(R)));
        a.add(h.words);
        a.add(h.scales);
        a.add(y);
        a.add(@as(c_int, @intCast(ldy)));
        a.add(@as(c_int, @intCast(h.n)));
        a.add(@as(c_int, @intCast(h.kdim)));
        try cuda.launch.launch(h.k.gemv[rt - 1], .{ .grid = .{ .x = @intCast(gemvBlocks(h.n)) }, .block = .{ .x = threads } }, stream, &a);
    }
};

test "Q4 head bytes at the TP2 head's shape" {
    // 64,640 x 5,120 a rank: 165.48 MB of words, 5.17 MB of scales, a 20.97 MB workspace
    try std.testing.expectEqual(@as(usize, 165_478_400), wordBytes(64640, 5120));
    try std.testing.expectEqual(@as(usize, 5_171_200), scaleBytes(64640, 5120));
    try std.testing.expectEqual(@as(usize, 20_971_520), workspaceBytes(5120));
    try std.testing.expect(workspaceBytes(5120) <= 32 << 20);
    // one arena piece: the scales right after the words, 256-byte aligned
    try std.testing.expectEqual(@as(usize, 0), wordBytes(64640, 5120) % 256);
    // the EXL3 head it stands for: 6 bits a value, [K / 16, N / 16, 48] words
    try std.testing.expectEqual(@as(usize, 248_217_600), 5120 / 16 * (64640 / 16) * 48 * 4);
}

test "Q4 head rows, grid and shapes" {
    try std.testing.expectEqual(@as(?usize, null), rowTiles(0));
    try std.testing.expectEqual(@as(?usize, 1), rowTiles(5));
    try std.testing.expectEqual(@as(?usize, 1), rowTiles(8));
    try std.testing.expectEqual(@as(?usize, 3), rowTiles(20));
    try std.testing.expectEqual(@as(?usize, 3), rowTiles(24));
    try std.testing.expectEqual(@as(?usize, 4), rowTiles(32));
    try std.testing.expectEqual(@as(?usize, null), rowTiles(33));
    try std.testing.expectEqual(@as(usize, 253), gemvBlocks(64640)); // 4,040 tiles, the last block half full
    const head: weights.Linear = .{ .words = 0, .suh = 0, .svh = 0, .k = 5120, .n = 64640, .k2 = 12 };
    try std.testing.expect(supported(head));
    var odd = head;
    odd.k2 = 7;
    try std.testing.expect(!supported(odd));
    var narrow = head;
    narrow.k = 5120 - 128;
    try std.testing.expect(!supported(narrow));
}

test "Q4 head load chunks at the TP2 head's 505 blocks" {
    // 64,640 / 128 = 505 blocks: 63 chunks of 8 and one of 1; the quantize grid's y (nbc * 8 rows of 16) never 0
    const nb: usize = 64640 / 128;
    var nb0: usize = 0;
    var chunks: usize = 0;
    var covered: usize = 0;
    while (nb0 < nb) : (nb0 += chunk_blocks) {
        const nbc = chunkBlocks(nb, nb0);
        const y: u32 = @intCast(nbc * 8);
        try std.testing.expect(y == 64 or y == 8);
        try std.testing.expectEqual(@as(u32, if (nb0 == 504) 8 else 64), y);
        const row0: c_int = @intCast(nb0 * 8); // the quantize kernel's first row tile, exact
        try std.testing.expectEqual(nb0 * 8, @as(usize, @intCast(row0)));
        covered += nbc;
        chunks += 1;
    }
    try std.testing.expectEqual(@as(usize, 64), chunks);
    try std.testing.expectEqual(nb, covered);
    try std.testing.expectEqual(@as(usize, 4032), (nb0 - chunk_blocks) * 8);
}

test "TF_DS_DRAFT_HEAD_Q4 is off unless 1" {
    if (std.c.getenv("TF_DS_DRAFT_HEAD_Q4")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) return error.SkipZigTest;
    try std.testing.expect(!draftOn());
}
