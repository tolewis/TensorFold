//! A block-32 symmetric signed 4-bit proxy of Inkling 2 Mini's unembedding head on XPU: one unsigned 4-bit code (the
//! value plus 8) and one fp16 scale for every 32 values of a row, encoded from the checkpoint's BF16 at load. Pure host
//! code (no device), shared by the loader, the device test and the float64 reference. It is the read-only pass of
//! `head_lazy.cl`: 0.5625 bytes a value against the Q8 head's 1.0625 and the BF16 head's 2.
//!
//! A matrix [n][k] with k a multiple of 256 is one buffer: the code plane (n * k / 2 bytes, two values a byte), then the
//! scale plane (n * k / 32 fp16 values, row major). Within a row the codes are laid out in 128-byte planes of eight
//! blocks, the order the candidate kernel's sub-group reads them: plane p holds blocks 8p to 8p + 7, and in it lane l
//! (0 to 15) owns bytes 8l to 8l + 7, byte q of which holds the values 2l and 2l + 1 of block 8p + q as its low and high
//! nibble. So one 8-byte load a lane covers a plane in 128 contiguous bytes, and a lane's two values of a block sit side
//! by side.
//!
//! Encoding of a block: amax = max |v|, scale d = fp16(amax / 7) rounded to nearest even, code = clamp(round_to_nearest_even(v / d),
//! -7, 7) stored as the unsigned nibble code + 8 in 1 to 15; a block of zeros (or one whose scale underflows fp16) has
//! d = 0 and every code 8, which decodes to 0. A value decodes as (code - 8) * d, with no sign extension.
const std = @import("std");

pub const block: usize = 32;
/// Blocks in a plane, bytes in a plane, and the lanes of the sub-group that reads it.
pub const plane_blocks: usize = 8;
pub const plane_bytes: usize = 128;
pub const lanes: usize = 16;
/// Values a plane holds (the plane is a multiple of the hidden width only for the head's k).
pub const plane_values: usize = plane_blocks * block;

/// The code plane's bytes for a [n][k] matrix: two values a byte.
pub fn codeBytes(n: usize, k: usize) usize {
    return n * (k / 2);
}
/// Offset of the scale plane: right after the codes.
pub fn scaleOffset(n: usize, k: usize) usize {
    return codeBytes(n, k);
}
/// The bytes of a [n][k] matrix: codes then scales.
pub fn bytes(n: usize, k: usize) usize {
    return codeBytes(n, k) + n * (k / block) * 2;
}

/// DPAS tile width for the batched XMX draft head: 16 vocab rows per tile (one sub-group, one row per lane).
pub const dpas_tile: usize = 16;

pub fn dpasTiles(n: usize) usize {
    return (n + dpas_tile - 1) / dpas_tile;
}

/// Code bytes of the DPAS-tiled 4-bit draft head: tiles * 16 * (k / 2).
pub fn dpasCodeBytes(n: usize, k: usize) usize {
    return dpasTiles(n) * dpas_tile * (k / 2);
}

pub fn dpasScaleOffset(n: usize, k: usize) usize {
    return dpasCodeBytes(n, k);
}

/// Total device bytes of the DPAS-tiled 4-bit draft head: codes then scales.
pub fn dpasBytes(n: usize, k: usize) usize {
    return dpasCodeBytes(n, k) + dpasTiles(n) * dpas_tile * (k / block) * 2;
}

/// Encodes `rows` rows of `k` bf16 values into DPAS tile-16 layout (same symmetric block-32 quantization as `encodeRows`):
/// For tile `t`, block `b` (0..k/32-1), lane `l` (vocab row t*16 + l):
///   - codes[(t * nb + b) * 256 + l * 16 + p] holds cols (2*p, 2*p+1) of block b as low/high nibble (0..15).
///   - scales[(t * nb + b) * 16 + l] holds the fp16 scale of block b for vocab row t*16 + l.
/// Tail lanes past `rows` are zeroed (scale 0, codes 0x88 -> signed 0).
pub fn encodeDpasTiles(src: []const u16, rows: usize, k: usize, codes: []u8, scales: []u16) void {
    const tiles = dpasTiles(rows);
    const nb = k / block;
    std.debug.assert(admits(k) and src.len == rows * k and codes.len == tiles * dpas_tile * (k / 2) and scales.len == tiles * dpas_tile * nb);
    for (0..tiles) |t| {
        for (0..nb) |b| {
            const c_tb = (t * nb + b) * 256;
            const s_tb = (t * nb + b) * 16;
            for (0..dpas_tile) |l| {
                const j = t * dpas_tile + l;
                if (j >= rows) {
                    scales[s_tb + l] = 0;
                    @memset(codes[c_tb + l * 16 ..][0..16], 0x88);
                    continue;
                }
                const v = src[j * k + b * block ..][0..block];
                var amax: f32 = 0;
                for (v) |h| amax = @max(amax, @abs(bf16(h)));
                const sbits = scaleBits(amax);
                scales[s_tb + l] = sbits;
                const d: f32 = @floatCast(@as(f16, @bitCast(sbits)));
                for (0..16) |p| {
                    var byte: u8 = 0;
                    for (0..2) |s| {
                        const e = 2 * p + s;
                        var u: u8 = 8;
                        if (d != 0) {
                            const x = std.math.clamp(bf16(v[e]) / d, -7.5, 7.5);
                            const even = (x + 0x1.8p23) - 0x1.8p23;
                            const q: i32 = @intFromFloat(std.math.clamp(even, -7, 7));
                            u = @intCast(q + 8);
                        }
                        byte |= if (s == 0) (u & 0xF) else (u & 0xF) << 4;
                    }
                    codes[c_tb + l * 16 + p] = byte;
                }
            }
        }
    }
}

/// k is a whole number of planes.
pub fn admits(k: usize) bool {
    return k != 0 and k % plane_values == 0;
}

fn bf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// The byte offset in a row's code plane of element `e` (0 to 31) of block `b`: the lane's byte for the block.
pub fn codeOffset(b: usize, e: usize) usize {
    const p = b / plane_blocks;
    const q = b % plane_blocks;
    return p * plane_bytes + (e / 2) * 8 + q;
}

/// The fp16 scale of a block whose largest magnitude is `amax`, as bits; 0 when it underflows.
pub fn scaleBits(amax: f32) u16 {
    const d: f16 = @floatCast(amax / 7.0);
    return @bitCast(d);
}

/// Encodes `rows` rows of `k` bf16 values (`src` row major) into `codes` (rows * k / 2 bytes, the plane layout) and
/// `scales` (rows * k / 32 fp16 values).
pub fn encodeRows(src: []const u16, rows: usize, k: usize, codes: []u8, scales: []u16) void {
    std.debug.assert(admits(k) and src.len == rows * k and codes.len == rows * (k / 2) and scales.len == rows * (k / block));
    const nb = k / block;
    const half = k / 2;
    for (0..rows) |j| {
        const row = src[j * k ..][0..k];
        const out = codes[j * half ..][0..half];
        for (0..nb) |b| {
            const v = row[b * block ..][0..block];
            var amax: f32 = 0;
            for (v) |h| amax = @max(amax, @abs(bf16(h)));
            const sbits = scaleBits(amax);
            scales[j * nb + b] = sbits;
            const d: f32 = @floatCast(@as(f16, @bitCast(sbits)));
            for (0..lanes) |l| {
                var byte: u8 = 0;
                for (0..2) |s| {
                    const e = 2 * l + s;
                    var u: u8 = 8;
                    if (d != 0) {
                        // nearest even by the 1.5 * 2^23 trick (|x| is at most 7.5 here)
                        const x = std.math.clamp(bf16(v[e]) / d, -7.5, 7.5);
                        const even = (x + 0x1.8p23) - 0x1.8p23;
                        const q: i32 = @intFromFloat(std.math.clamp(even, -7, 7));
                        u = @intCast(q + 8);
                    }
                    byte |= if (s == 0) (u & 0xF) else (u & 0xF) << 4;
                }
                out[codeOffset(b, 2 * l)] = byte;
            }
        }
    }
}

/// The decoded value of element `e` of block `b` of row `j` (float64), for references.
pub fn decode(codes: []const u8, scales: []const u16, k: usize, j: usize, b: usize, e: usize) f64 {
    const nb = k / block;
    const byte = codes[j * (k / 2) + codeOffset(b, e)];
    const u: u8 = if (e % 2 == 0) byte & 0xF else byte >> 4;
    const d: f64 = @floatCast(@as(f16, @bitCast(scales[j * nb + b])));
    return @as(f64, @floatFromInt(@as(i32, u) - 8)) * d;
}

test "layout: a lane's bytes in a plane are its two values of each of eight blocks" {
    try std.testing.expectEqual(@as(usize, 0), codeOffset(0, 0));
    try std.testing.expectEqual(@as(usize, 0), codeOffset(0, 1));
    try std.testing.expectEqual(@as(usize, 1), codeOffset(1, 0));
    try std.testing.expectEqual(@as(usize, 8), codeOffset(0, 2));
    try std.testing.expectEqual(@as(usize, 127), codeOffset(7, 31));
    try std.testing.expectEqual(@as(usize, 128), codeOffset(8, 0));
    // every byte of two planes is one lane's byte for one block, its two nibbles the block's two values
    var seen: [256][2]bool = @splat(.{ false, false });
    for (0..16) |b| for (0..32) |e| {
        const o = codeOffset(b, e);
        const n = e % 2;
        try std.testing.expect(!seen[o][n]);
        seen[o][n] = true;
    };
}

test "bytes: the head's proxy is 259.28 MB, and the planes tile a row" {
    try std.testing.expectEqual(@as(usize, 1152), codeBytes(1, 2304));
    try std.testing.expectEqual(@as(usize, 1152), scaleOffset(1, 2304));
    try std.testing.expectEqual(@as(usize, 1296), bytes(1, 2304));
    try std.testing.expectEqual(@as(usize, 259_275_168), bytes(200058, 2304));
    try std.testing.expect(admits(2304) and !admits(2303) and !admits(0));
    // the ninth plane's last byte is the row's last code byte
    try std.testing.expectEqual(@as(usize, 1151), codeOffset(71, 31));
}

test "encode: values come back within half a step, zeros stay zero, the largest is 7" {
    var src: [256]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(11);
    for (&src, 0..) |*h, i| {
        const v: f32 = if (i < 32) 0 else (prng.random().float(f32) - 0.5) * (if (i < 64) @as(f32, 1e-3) else 4);
        h.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
    var codes: [128]u8 = undefined;
    var scales: [8]u16 = undefined;
    encodeRows(&src, 1, 256, &codes, &scales);
    try std.testing.expectEqual(@as(u16, 0), scales[0]);
    for (0..8) |b| for (0..32) |e| {
        const want: f64 = bf16(src[b * 32 + e]);
        const got = decode(&codes, &scales, 256, 0, b, e);
        const d: f64 = @floatCast(@as(f16, @bitCast(scales[b])));
        try std.testing.expect(@abs(got - want) <= d * 0.5 + 1e-12);
    };
    var top: i32 = 0;
    for (0..32) |e| {
        const byte = codes[codeOffset(3, e)];
        const u: u8 = if (e % 2 == 0) byte & 0xF else byte >> 4;
        top = @max(top, @as(i32, u) - 8);
    }
    try std.testing.expect(top >= 6 and top <= 7);
    // every nibble of a zero block is 8 (signed 0)
    for (0..32) |e| {
        const byte = codes[codeOffset(0, e)];
        const u: u8 = if (e % 2 == 0) byte & 0xF else byte >> 4;
        try std.testing.expectEqual(@as(u8, 8), u);
    }
}

test "dpas tiles: identical values to plane layout with zeroed tail lanes" {
    var src: [17 * 256]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(99);
    for (&src) |*h| {
        const v: f32 = (prng.random().float(f32) - 0.5) * 3.0;
        h.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
    var p_codes: [17 * 128]u8 = undefined;
    var p_scales: [17 * 8]u16 = undefined;
    encodeRows(&src, 17, 256, &p_codes, &p_scales);
    var d_codes: [32 * 128]u8 = undefined;
    var d_scales: [32 * 8]u16 = undefined;
    encodeDpasTiles(&src, 17, 256, &d_codes, &d_scales);
    for (0..17) |j| {
        const t = j / 16;
        const l = j % 16;
        for (0..8) |b| {
            try std.testing.expectEqual(p_scales[j * 8 + b], d_scales[(t * 8 + b) * 16 + l]);
            for (0..32) |e| {
                const want = decode(&p_codes, &p_scales, 256, j, b, e);
                const byte = d_codes[(t * 8 + b) * 256 + l * 16 + e / 2];
                const u: u8 = if (e % 2 == 0) byte & 0xF else byte >> 4;
                const sc: f64 = @floatCast(@as(f16, @bitCast(d_scales[(t * 8 + b) * 16 + l])));
                const got = @as(f64, @floatFromInt(@as(i32, u) - 8)) * sc;
                try std.testing.expectEqual(want, got);
            }
        }
    }
    // tail lane 17..31 zeroed
    try std.testing.expectEqual(@as(u16, 0), d_scales[(1 * 8 + 0) * 16 + 1]);
    try std.testing.expectEqual(@as(u8, 0x88), d_codes[(1 * 8 + 0) * 256 + 1 * 16]);
}

test "encode: two rows do not share a byte, and a negative largest value keeps its sign" {
    var src: [512]u16 = undefined;
    for (0..256) |i| {
        const v: f32 = if (i == 5) -6.0 else 0.5;
        src[i] = @truncate(@as(u32, @bitCast(v)) >> 16);
        src[256 + i] = @truncate(@as(u32, @bitCast(-v)) >> 16);
    }
    var codes: [256]u8 = undefined;
    var scales: [16]u16 = undefined;
    encodeRows(&src, 2, 256, &codes, &scales);
    // both rows' first block has the largest magnitude 6, so the same scale (row 1's block 0 is scales[8])
    try std.testing.expectEqual(scales[0], scales[8]);
    try std.testing.expect(scales[8] != 0);
    const a = decode(&codes, &scales, 256, 0, 0, 5);
    const b = decode(&codes, &scales, 256, 1, 0, 5);
    try std.testing.expect(a < 0 and b > 0);
    try std.testing.expect(@abs(a + b) < 1e-6);
}
