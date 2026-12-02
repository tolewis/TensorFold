//! WP-4A2 (`TF_DFLASH2_FAST=1`): the launches of the `dflash2_fast` image (kernels/xpu/inkling2/dflash2_fast.cl).
//! The drafter uses them in place of dflash2 attention, merge, block_qk and context_kv, dspark residual_norm, and the
//! output conv followed by residual_norm. With the switch unset the drafter does not load the image. Pointers are
//! device addresses.
const std = @import("std");
const xpu = @import("xpu");

pub const hidden: u32 = 2304;
pub const block_rows: u32 = 8;
pub const kv_heads: u32 = 8;
pub const q_heads: u32 = 32;
pub const chunk: u32 = 128;
pub const window: u32 = 2048;
pub const max_chunks: u32 = (window - 1 + block_rows + chunk - 1) / chunk;

pub const Ref = ?*anyopaque;

/// `TF_DFLASH2_FAST`: only the exact string "1" turns the fast kernels on.
pub fn enabled(value: ?[]const u8) bool {
    return if (value) |v| std.mem.eql(u8, v, "1") else false;
}

pub fn fromEnv() bool {
    return enabled(if (std.c.getenv("TF_DFLASH2_FAST")) |v| std.mem.span(v) else null);
}

pub const Kind = enum {
    attn_fast,
    merge_fast,
    conv_residual_norm,
    residual_norm_fast,
    block_qk_fast,
    context_kv_fast,

    pub fn symbol(k: Kind) [:0]const u8 {
        return switch (k) {
            inline else => |v| "tf_ink2_dflash2_" ++ @tagName(v),
        };
    }
    /// Work-items a work-group: the kernel's reqd_work_group_size.
    pub fn threads(k: Kind) u32 {
        return switch (k) {
            .conv_residual_norm, .residual_norm_fast => 256,
            .attn_fast, .merge_fast, .block_qk_fast, .context_kv_fast => 128,
        };
    }
    /// Arguments the kernel takes, as its OpenCL C parameter list counts them.
    pub fn args(k: Kind) u32 {
        return switch (k) {
            .attn_fast => 10,
            .merge_fast => 5,
            .conv_residual_norm => 7,
            .residual_norm_fast => 6,
            .block_qk_fast => 7,
            .context_kv_fast => 7,
        };
    }
};

pub const Kernels = struct {
    attn_fast: xpu.Kernel,
    merge_fast: xpu.Kernel,
    conv_residual_norm: xpu.Kernel,
    residual_norm_fast: xpu.Kernel,
    block_qk_fast: xpu.Kernel,
    context_kv_fast: xpu.Kernel,

    pub fn load(module: xpu.Module) !Kernels {
        var out: Kernels = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Kernels).@"struct".field_names, 0..) |name, i| {
            if (made > i) @field(out, name).deinit();
        };
        inline for (@typeInfo(Kernels).@"struct".field_names, 0..) |name, i| {
            const kind: Kind = @field(Kind, name);
            @field(out, name) = try module.kernel(kind.symbol(), .{ kind.threads(), 1, 1 });
            made = i + 1;
        }
        return out;
    }

    pub fn deinit(k: *Kernels) void {
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| @field(k, name).deinit();
        k.* = undefined;
    }
};

/// Chunks of 128 keys of the shared key stream: row 0's context rows and the eight block rows.
pub fn chunksFor(committed: u32, from: u32) u32 {
    const first = @max(from, committed -| (window - 1));
    const keys = (committed - first) + block_rows;
    return (keys + chunk - 1) / chunk;
}

/// The block's attention: one partial per (row, key/value head, chunk), all eight rows in one work-group, then the merge
/// of every chunk to BF16 [8][4096].
pub fn attend(k: *const Kernels, s: xpu.Stream, q: Ref, block_k: Ref, block_v: Ref, context_k: Ref, context_v: Ref, part: Ref, out: Ref, committed: u32, ring: u32, from: u32) !void {
    const chunks = chunksFor(committed, from);
    std.debug.assert(ring >= window and chunks <= max_chunks and from <= committed);
    try xpu.launch.dispatch(k.attn_fast, s, .{ chunks, kv_heads, 1 }, .{ q, block_k, block_v, context_k, context_v, part, committed, ring, from, chunks });
    try xpu.launch.dispatch(k.merge_fast, s, .{ block_rows, q_heads, 1 }, .{ part, out, committed, from, chunks });
}

/// The output conv of `x` with taps `base` and `dyn`, plus `residual`, then the RMS norm with `weight`: one launch.
pub fn convResidualNorm(k: *const Kernels, s: xpu.Stream, x: Ref, dyn: Ref, base: Ref, residual: Ref, weight: Ref, new_residual: Ref, normalized: Ref, rows: u32) !void {
    std.debug.assert(rows > 0 and (rows <= block_rows or rows % block_rows == 0));
    try xpu.launch.dispatch(k.conv_residual_norm, s, .{ rows, 1, 1 }, .{ x, dyn, base, residual, weight, new_residual, normalized });
}

/// dspark residualNorm with a parallel sum of squares.
pub fn residualNorm(k: *const Kernels, s: xpu.Stream, x: Ref, residual: Ref, weight: Ref, new_residual: Ref, normalized: Ref, rows: u32, init: bool) !void {
    std.debug.assert(rows > 0);
    try xpu.launch.dispatch(k.residual_norm_fast, s, .{ rows, 1, 1 }, .{ x, residual, weight, new_residual, normalized, @as(u32, @intFromBool(init)) });
}

/// Per-head norm and RoPE of the block's queries and keys at positions base .. base + 7.
pub fn blockQk(k: *const Kernels, s: xpu.Stream, q_raw: Ref, k_raw: Ref, q_weight: Ref, k_weight: Ref, q: Ref, kk: Ref, base_position: u32) !void {
    try xpu.launch.dispatch(k.block_qk_fast, s, .{ block_rows * 40, 1, 1 }, .{ q_raw, k_raw, q_weight, k_weight, q, kk, base_position });
}

/// `rows` committed rows' keys (norm, RoPE) and values into the ring at absolute position modulo ring.
pub fn commitContext(k: *const Kernels, s: xpu.Stream, k_raw: Ref, v_raw: Ref, k_weight: Ref, keys: Ref, values: Ref, base_position: u32, rows: u32, ring: u32) !void {
    std.debug.assert(rows > 0 and ring > 0);
    try xpu.launch.dispatch(k.context_kv_fast, s, .{ rows * kv_heads, 1, 1 }, .{ k_raw, v_raw, k_weight, keys, values, base_position, ring });
}

/// The kernel's `df_inv_freq` table: 10000^(-p / 64) as the nearest FP32 value.
pub const inv_freq = [64]f32{
    0x1p+0,        0x1.bb5faep-1,  0x1.7ff222p-1,  0x1.4c7bcp-1,   0x1.1feb34p-1,  0x1.f2a79ep-2,  0x1.afd136p-2,  0x1.75f034p-2,
    0x1.43d136p-2, 0x1.186a08p-2,  0x1.e5a848p-3,  0x1.a48fdap-3,  0x1.6c310ep-3,  0x1.3b608p-3,   0x1.111aeep-3,  0x1.d8ffaap-4,
    0x1.99999ap-4, 0x1.62b2fp-4,   0x1.33281cp-4,  0x1.09fc9ap-4,  0x1.ccab86p-5,  0x1.8eec7ep-5,  0x1.59742ap-5,  0x1.2b269p-5,
    0x1.030dc4p-5, 0x1.c0a9a4p-6,  0x1.8486ap-6,   0x1.507316p-6,  0x1.235a72p-6,  0x1.f89a66p-7,  0x1.b4f7e2p-7,  0x1.7a6622p-7,
    0x1.47ae14p-7, 0x1.1bc25ap-7,  0x1.eb736p-8,   0x1.a99428p-8,  0x1.708938p-8,  0x1.3f2398p-8,  0x1.145ceep-8,  0x1.dea41ap-9,
    0x1.9e7c6ep-9, 0x1.66ee1ep-9,  0x1.36d21ap-9,  0x1.0d28dep-9,  0x1.d22a5p-10,  0x1.93aeb8p-10, 0x1.5d931cp-10, 0x1.2eb81cp-10,
    0x1.0624dep-10, 0x1.c603c4p-11, 0x1.892918p-11, 0x1.547686p-11, 0x1.26d42cp-11, 0x1.fe9f5ap-12, 0x1.ba2e4cp-12, 0x1.7ee9aep-12,
    0x1.4b96bep-12, 0x1.1f24e4p-12, 0x1.f15028p-13, 0x1.aea7cap-13, 0x1.74eea6p-13, 0x1.42f22ep-13, 0x1.17a8e4p-13, 0x1.e459c6p-14,
};

test "TF_DFLASH2_FAST turns on only for the exact string 1" {
    try std.testing.expect(enabled("1"));
    for ([_]?[]const u8{ null, "", "0", "11", "true", "yes", " 1", "1 ", "2" }) |v| try std.testing.expect(!enabled(v));
}

test "df_inv_freq is the nearest FP32 value of 10000^(-p/64) for every pair" {
    for (inv_freq, 0..) |got, p| {
        const exact = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(p)) / 64.0);
        const want: f32 = @floatCast(exact);
        try std.testing.expectEqual(want, got);
        // nearest: no neighbour is closer to the exact value
        const up = std.math.nextAfter(f32, got, std.math.inf(f32));
        const down = std.math.nextAfter(f32, got, 0);
        const e = @abs(@as(f64, got) - exact);
        try std.testing.expect(e <= @abs(@as(f64, up) - exact) and e <= @abs(@as(f64, down) - exact));
        // within 1e-6 relative of the expression it replaces
        try std.testing.expect(e / exact < 1e-7);
    }
}

test "the kernel source holds the same 64 frequencies in order" {
    const src: []const u8 = @embedFile("inkling2_dflash2_fast_cl");
    const open = std.mem.indexOf(u8, src, "df_inv_freq[64] = {").? + "df_inv_freq[64] = {".len;
    const close = std.mem.indexOfScalarPos(u8, src, open, '}').?;
    var it = std.mem.tokenizeAny(u8, src[open..close], ", \n");
    var i: usize = 0;
    while (it.next()) |tok| : (i += 1) {
        try std.testing.expect(tok[tok.len - 1] == 'f');
        const v = try std.fmt.parseFloat(f32, tok[0 .. tok.len - 1]);
        try std.testing.expectEqual(inv_freq[i], v);
    }
    try std.testing.expectEqual(@as(usize, 64), i);
}

test "every fast kernel symbol is distinct and is in the source with its argument count" {
    const src: []const u8 = @embedFile("inkling2_dflash2_fast_cl");
    for (std.enums.values(Kind)) |a| {
        for (std.enums.values(Kind)) |b| if (a != b) try std.testing.expect(!std.mem.eql(u8, a.symbol(), b.symbol()));
        const at = std.mem.indexOf(u8, src, a.symbol()).?;
        const open = std.mem.indexOfScalarPos(u8, src, at, '(').?;
        const close = std.mem.indexOfScalarPos(u8, src, open, ')').?;
        try std.testing.expectEqual(a.args(), @as(u32, @intCast(std.mem.count(u8, src[open..close], ",") + 1)));
    }
}

test "the shared key stream covers every row's keys, and its chunk count is row 0's" {
    const cases = [_][2]u32{ .{ 0, 0 }, .{ 1, 0 }, .{ 129, 0 }, .{ 2048, 0 }, .{ 5000, 0 }, .{ 20001, 0 }, .{ 5000, 4990 }, .{ 129, 119 }, .{ 2048, 2038 }, .{ 20001, 19991 } };
    // dflash2_kernels.chunksFor at the same cases (the dflash2 host test pins its values too)
    const want = [_]u32{ 1, 1, 2, 17, 17, 17, 1, 1, 1, 1 };
    for (cases, want) |c, w| {
        try std.testing.expectEqual(w, chunksFor(c[0], c[1]));
        const committed = c[0];
        const from = c[1];
        const first0 = @max(from, committed -| (window - 1));
        const count0 = committed - first0 + block_rows;
        try std.testing.expect(chunksFor(committed, from) * chunk >= count0);
        for (0..block_rows) |row| {
            const low = if (committed + row > 2047) committed + @as(u32, @intCast(row)) - 2047 else 0;
            const first = @max(from, low);
            // the row's live keys are a suffix of the shared stream
            try std.testing.expect(first >= first0 and first - first0 <= 7 and first <= committed);
        }
    }
}
