//! FP8 shadow `lm_head` for DFlash2 draft proposals only; target verify keeps exact BF16 `head_q`.
const std = @import("std");
const cuda = @import("cuda");
const Store = @import("cuda_prompt_wt.zig").Store;

pub const Shadow = struct {
    buf: cuda.DeviceBuffer,
    native: cuda.qmmf.Weight,

    pub fn deinit(self: *Shadow) void {
        self.buf.free();
        self.* = undefined;
    }
};

/// `TF_DFLASH2_HEAD_FP8`: default on for the 35B shape; `0` keeps BF16 for the drafter `lm_head`.
pub fn enabled() bool {
    const shape = @import("cuda_shape.zig");
    const default_on = shape.is_35b;
    return @import("sys").environment.read(bool, "TF_DFLASH2_HEAD_FP8", default_on) catch default_on;
}

/// Exact float32 → float8_e4m3fn RNE (PyTorch `float8_e4m3fn`).
fn e4m3Rne(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 31) << 7);
    const ab: u32 = bits & 0x7fff_ffff;
    if (ab > 0x43e8_0000) return sign | 0x7f;
    if (ab < 0x3a80_0000) return sign;
    if (ab < 0x3c80_0000) {
        const exp = ab >> 23;
        const sig: u32 = 0x80_0000 | (ab & 0x7f_ffff);
        const shift: u5 = @intCast(141 - exp);
        var q: u32 = sig >> shift;
        const rem: u32 = sig & ((@as(u32, 1) << shift) - 1);
        const half: u32 = @as(u32, 1) << (shift - 1);
        if (rem > half or (rem == half and (q & 1) == 1)) q += 1;
        return sign | @as(u8, @intCast(q));
    }
    const exp = ab >> 23;
    const mant = ab & 0x7f_ffff;
    var q: u32 = ((exp - 120) << 3) | (mant >> 20);
    const rem = mant & 0x0f_ffff;
    if (rem > 0x08_0000 or (rem == 0x08_0000 and (q & 1) == 1)) q += 1;
    return sign | @as(u8, @intCast(q));
}

fn bf16Bits(u: u16) f32 {
    return @as(f32, @bitCast(@as(u32, u) << 16));
}

/// Pack checkpoint BF16 `lm_head` as a per-tensor-scaled FP8 lane weight for draft logits only.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, model_dir: []const u8, n: usize, k: usize) !Shadow {
    var st = try Store.open(gpa, io, model_dir);
    defer st.deinit();
    const t = try st.tensor("language_model.lm_head.weight");
    if (t.dtype != .bf16 or !t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
    const row_bytes = k * 2;
    const chunk_rows: usize = 512;
    var amax: f64 = 0;
    var row0: usize = 0;
    while (row0 < n) {
        const rows = @min(chunk_rows, n - row0);
        const sub = t.bytes[row0 * row_bytes ..][0 .. rows * row_bytes];
        for (0..rows) |r| {
            const base = r * row_bytes;
            for (0..k) |c| {
                const v = bf16Bits(std.mem.readInt(u16, sub[base + c * 2 ..][0..2], .little));
                const a = @abs(@as(f64, v));
                if (a > amax) amax = a;
            }
        }
        row0 += rows;
    }
    const scale: f32 = if (amax > 0) @floatCast(amax / 448.0) else 1.0;
    const inv: f32 = if (scale > 0) 1.0 / scale else 1.0;
    const npad = cuda.modelopt.padded(n);
    std.debug.assert(npad == cuda.nvfp4.padded(n)); // same row pad as cuda_projection dense / modelopt packers
    const codes_row = try gpa.alloc(u8, k);
    defer gpa.free(codes_row);
    const row_major = try gpa.alloc(u8, npad * k);
    defer gpa.free(row_major);
    row0 = 0;
    while (row0 < n) {
        const rows = @min(chunk_rows, n - row0);
        const sub = t.bytes[row0 * row_bytes ..][0 .. rows * row_bytes];
        for (0..rows) |r| {
            const base = r * row_bytes;
            for (0..k) |c| {
                const v = bf16Bits(std.mem.readInt(u16, sub[base + c * 2 ..][0..2], .little));
                codes_row[c] = e4m3Rne(v * inv);
            }
            const out_row = (row0 + r) * k;
            @memcpy(row_major[out_row..][0..k], codes_row);
        }
        row0 += rows;
    }
    if (npad > n) @memset(row_major[n * k ..], 0);
    const tiled = try gpa.alloc(u8, npad * k);
    defer gpa.free(tiled);
    cuda.fp8.packCodes(tiled, row_major[0 .. n * k], n, k);
    var buf = try cuda.DeviceBuffer.fromHost(d, tiled);
    errdefer buf.free();
    return .{
        .buf = buf,
        .native = cuda.modelopt.fp8Weight(buf.ptr, scale, n, k),
    };
}

test "shadow head: disabled off the 35B shape unless TF_DFLASH2_HEAD_FP8=1" {
    const env = @import("sys").env;
    const name = "TF_DFLASH2_HEAD_FP8";
    _ = env.unsetenv(name);
    defer _ = env.unsetenv(name);
    const shape = @import("cuda_shape.zig");
    try std.testing.expectEqual(shape.is_35b, enabled());
}

test "shadow head FP8 layout matches modelopt lane view (codes tile + per-tensor scale)" {
    const t = std.testing;
    const n: usize = 128;
    const k: usize = 2048;
    const npad = cuda.modelopt.padded(n);
    try t.expectEqual(cuda.nvfp4.padded(n), npad);
    const codes = try t.alloc(u8, n * k);
    defer t.free(codes);
    for (codes, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    const tiled = try t.alloc(u8, npad * k);
    defer t.free(tiled);
    cuda.fp8.packCodes(tiled, codes, n, k);
    const w = cuda.modelopt.fp8Weight(1, 0.25, n, k);
    try t.expect(w.mode == .fp8);
    try t.expectEqual(@as(u32, @intCast(npad)), w.npad);
    try t.expectEqual(@as(u32, @intCast(n)), w.n);
    try t.expectEqual(@as(u32, @intCast(k)), w.k);
    try t.expectEqual(@as(f32, 0.25), w.scale);
}