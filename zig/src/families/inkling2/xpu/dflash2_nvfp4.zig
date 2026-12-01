//! WP-4A (`TF_DFLASH2_Q4=1`): DFlash 2's dense projections as per-row NVFP4, encoded on the host at load, and the pure
//! launch math of the nGEN kernel `tf_ink2_dense_nvfp4_ngen` (zig/tools/xpu/ink2_dense_nvfp4_ngen.hpp). No device here.
//!
//! The format is the one `Nvfp4Decode` and `Nvfp4DecodeMR` read: E2M1 codes, two a byte, the even column in the low
//! nibble, bit 3 the sign; one FP8 E4M3 scale a block of 16 columns; and here one FP32 outer scale a row:
//!
//!   w[n][k] = e2m1(code[n][k]) * e4m3(scale[n][k / 16]) * outer[n],   outer[n] = amax(row n) / (448 * 6)
//!
//! so the largest block of every row has scale 448 and the whole E4M3 range is in use.
//!
//! One device buffer a matrix [n][k] (n % 16 == 0, k % 256 == 0), every part at a 64-byte multiple:
//!  - codes, n k / 2 bytes, in 16-row tiles of 128-column chunks (`codeOffset`): chunk c of tile t is 1024 bytes at
//!    (t * k / 128 + c) * 1024, and dword j (columns 8 j .. 8 j + 7 of the chunk) of the tile's row l is at
//!    j * 64 + 4 l. A 256-byte block load is then 4 registers, register j holding dword j of all 16 rows.
//!  - scales at n k / 2 (`scaleOffset`), n k / 16 bytes: chunk c of tile t is 128 bytes at (t * k / 128 + c) * 128, and
//!    dword h (the scales of blocks 4 h .. 4 h + 3 of the chunk) of row l is at h * 64 + 4 l.
//!  - outer at n k * 9 / 16 (`outerOffset`): n FP32 values.
//!
//! The kernel's weights are FP16 `e2m1 * 2^-14` (the exponent bias trick, no multiply) and its activations FP16
//! `x * 2^-4`, so it multiplies each row's sum by `outer * 2^18` (`kernel_unscale`), an exact power of two. The buffer's
//! outer is the plain `amax / 2688`.
const std = @import("std");

pub const block = 16;
/// Columns a kernel chunk: 8 blocks.
pub const chunk = 128;
/// Output rows a work-group (the lanes of a sub-group).
pub const tile_rows = 16;
/// Sub-groups a work-group: they split k (`DenseNvfp4::KSG`).
pub const ksg = 4;
/// Batch rows a work-group (`DenseNvfp4::MAXR`): rows past 8 take more work-groups along y.
pub const group_rows = 8;
/// The work-group of the kernel.
pub const threads: [3]u32 = .{ 16 * ksg, 1, 1 };
/// The segments one launch writes.
pub const max_segments = 3;
/// The kernel multiplies each row's sum by outer * 2^18: 2^14 from the FP16 weights, 2^4 from the FP16 activations.
pub const kernel_unscale: f32 = 262144.0;
pub const outer_divisor: f64 = 448.0 * 6.0;
pub const e4m3_max_code: u8 = 0x7E; // 448; 0x7F is NaN in E4M3, never written

const e2m1_magnitudes = [8]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

/// `TF_DFLASH2_Q4`: "1" turns the NVFP4 dense weights on; anything else (or unset) leaves the drafter as on main.
pub fn enabled(value: ?[]const u8) bool {
    const v = value orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// The process switch, read once a call.
pub fn enabledEnv() bool {
    const v = std.c.getenv("TF_DFLASH2_Q4") orelse return false;
    return enabled(std.mem.span(v));
}

/// A matrix [n][k] the kernel takes: whole tiles and chunk pairs, and every 32-bit offset of the kernel in range
/// (n < 2^16 for its 32 x 16 multiplies, n k < 2^32 bytes of codes and offsets). Other shapes keep Q8 or BF16.
pub fn admits(n: usize, k: usize) bool {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 256 != 0) return false;
    if (n >= 1 << 16) return false;
    return @as(u64, n) * k < 1 << 32;
}

pub fn codeBytes(n: usize, k: usize) usize {
    return n * k / 2;
}
pub fn scaleOffset(n: usize, k: usize) usize {
    return n * k / 2;
}
pub fn outerOffset(n: usize, k: usize) usize {
    return n * k / 2 + n * k / 16;
}
/// The device bytes of one matrix, rounded up to 64.
pub fn bytes(n: usize, k: usize) usize {
    return std.mem.alignForward(usize, outerOffset(n, k) + n * 4, 64);
}

/// The byte of column `col`'s code in row `row` (the low nibble when `col` is even).
pub fn codeOffset(k: usize, row: usize, col: usize) usize {
    const t = row / tile_rows;
    const l = row % tile_rows;
    const c = col / chunk;
    const j = (col % chunk) / 8;
    return (t * (k / chunk) + c) * 1024 + j * 64 + l * 4 + (col % 8) / 2;
}

/// The byte of block `blk`'s scale in row `row`, from the scale base.
pub fn scaleByte(k: usize, row: usize, blk: usize) usize {
    const t = row / tile_rows;
    const l = row % tile_rows;
    const c = blk / 8;
    const h = (blk % 8) / 4;
    return (t * (k / chunk) + c) * 128 + h * 64 + l * 4 + blk % 4;
}

pub fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// E4M3 (bias 7, no infinity, 0x7F NaN) magnitude of the low 7 bits.
pub fn e4m3ToF32(code: u8) f32 {
    const c: u32 = code & 0x7f;
    const e = c >> 3;
    const m: f32 = @floatFromInt(c & 7);
    if (e == 0) return m / 8.0 * 0x1p-6;
    // 1.m with exponent e - 7: the FP32 bits of 2^(e - 7) are (e + 120) << 23
    return (1.0 + m / 8.0) * @as(f32, @bitCast((e + 120) << 23));
}

fn e4m3Table() [127]f64 {
    var t: [127]f64 = undefined;
    for (&t, 0..) |*v, c| v.* = @floatCast(e4m3ToF32(@intCast(c)));
    return t;
}
const e4m3_values = e4m3Table();

/// The E4M3 code nearest x (0 <= x), ties to the even code, at most 448.
pub fn e4m3Round(x: f64) u8 {
    if (!(x > 0)) return 0;
    if (x >= 448.0) return e4m3_max_code;
    // the largest code at or under x
    var lo: usize = 0;
    var hi: usize = e4m3_values.len - 1;
    while (lo < hi) {
        const mid = (lo + hi + 1) / 2;
        if (e4m3_values[mid] <= x) lo = mid else hi = mid - 1;
    }
    const below = e4m3_values[lo];
    const above = e4m3_values[lo + 1];
    const d0 = x - below;
    const d1 = above - x;
    if (d0 < d1) return @intCast(lo);
    if (d1 < d0) return @intCast(lo + 1);
    return @intCast(if (lo % 2 == 0) lo else lo + 1);
}

/// The E2M1 magnitude code (0..7) nearest x (0 <= x), ties to the even code, at most 6.
pub fn e2m1Round(x: f64) u8 {
    if (!(x > 0)) return 0;
    if (x >= 6.0) return 7;
    var c: usize = 0;
    while (c + 1 < 8 and e2m1_magnitudes[c + 1] <= x) c += 1;
    const d0 = x - e2m1_magnitudes[c];
    const d1 = e2m1_magnitudes[c + 1] - x;
    if (d0 < d1) return @intCast(c);
    if (d1 < d0) return @intCast(c + 1);
    return @intCast(if (c % 2 == 0) c else c + 1);
}

pub fn e2m1Value(nibble: u8) f64 {
    const v = e2m1_magnitudes[nibble & 7];
    return if (nibble & 8 != 0) -v else v;
}

/// One row of `k` BF16 values: its codes (k / 2 bytes, column order, even column in the low nibble) and scales
/// (k / 16 bytes). Returns the row's outer scale; an all-zero row gives outer 0, codes 0 and scales 0.
pub fn encodeRow(src: []const u16, codes: []u8, scales: []u8) f32 {
    const k = src.len;
    std.debug.assert(k % block == 0 and codes.len == k / 2 and scales.len == k / block);
    var amax: f32 = 0;
    for (src) |v| amax = @max(amax, @abs(bf16ToF32(v)));
    const outer: f32 = @floatCast(@as(f64, amax) / outer_divisor);
    if (!(outer > 0) or !std.math.isFinite(outer)) {
        @memset(codes, 0);
        @memset(scales, 0);
        return 0;
    }
    const o: f64 = outer;
    for (0..k / block) |b| {
        const vals = src[b * block ..][0..block];
        var bmax: f64 = 0;
        for (vals) |v| bmax = @max(bmax, @abs(@as(f64, bf16ToF32(v))));
        const s = e4m3Round(bmax / (6.0 * o));
        scales[b] = s;
        const eff = @as(f64, e4m3ToF32(s)) * o;
        for (0..block / 2) |p| {
            var byte: u8 = 0;
            for (0..2) |h| {
                const v: f64 = bf16ToF32(vals[2 * p + h]);
                var nib: u8 = 0;
                if (eff > 0) {
                    const q = e2m1Round(@abs(v) / eff);
                    nib = if (q != 0 and v < 0) q | 8 else q;
                }
                byte |= nib << @intCast(4 * h);
            }
            codes[b * (block / 2) + p] = byte;
        }
    }
    return outer;
}

/// A BF16 matrix [n][k] to the device image of `bytes(n, k)` bytes (codes tiled, scales tiled, outer). `row_codes`
/// and `row_scales` are scratch of k / 2 and k / 16 bytes.
pub fn encodeMatrix(src: []const u16, n: usize, k: usize, out: []u8, row_codes: []u8, row_scales: []u8) void {
    std.debug.assert(admits(n, k) and src.len == n * k and out.len >= bytes(n, k));
    @memset(out[outerOffset(n, k) + n * 4 .. bytes(n, k)], 0);
    const sbase = scaleOffset(n, k);
    const obase = outerOffset(n, k);
    for (0..n) |row| {
        const outer = encodeRow(src[row * k ..][0..k], row_codes, row_scales);
        std.mem.writeInt(u32, out[obase + 4 * row ..][0..4], @bitCast(outer), .little);
        // one dword (8 columns) at a time: its 4 bytes are contiguous in the tile
        for (0..k / 8) |d| @memcpy(out[codeOffset(k, row, 8 * d)..][0..4], row_codes[4 * d ..][0..4]);
        for (0..k / 64) |q| @memcpy(out[sbase + scaleByte(k, row, 4 * q) ..][0..4], row_scales[4 * q ..][0..4]);
    }
}

/// The weight the device reads at (row, col) of an encoded image, as f64 (the float64 reference).
pub fn dequant(img: []const u8, n: usize, k: usize, row: usize, col: usize) f64 {
    const byte = img[codeOffset(k, row, col)];
    const nib: u8 = if (col % 2 == 0) byte & 15 else byte >> 4;
    const sc = img[scaleOffset(n, k) + scaleByte(k, row, col / block)];
    const outer: f32 = @bitCast(std.mem.readInt(u32, img[outerOffset(n, k) + 4 * row ..][0..4], .little));
    return e2m1Value(nib) * @as(f64, e4m3ToF32(sc)) * @as(f64, outer);
}

/// Which segment output row `tile * 16` falls in, and its row within the segment (the kernel's entry select).
pub const Segment = struct { seg: u32, local: u32 };
pub fn segmentOf(tile: u32, n: [max_segments]u32) Segment {
    var local = tile * tile_rows;
    if (local < n[0]) return .{ .seg = 0, .local = local };
    local -= n[0];
    if (local < n[1]) return .{ .seg = 1, .local = local };
    return .{ .seg = 2, .local = local - n[1] };
}

/// A launch's shape: every segment's n admitted with this k (or 0 past the first), and rows that keep the kernel's
/// 32-bit offsets (rows k and rows n under 2^31, rows under 2^16).
pub fn launchFits(n: [max_segments]u32, k: u32, rows: u32) bool {
    if (rows == 0 or rows >= 1 << 16 or n[0] == 0) return false;
    if (@as(u64, rows) * k >= 1 << 31) return false;
    for (n, 0..) |v, i| {
        if (v == 0) {
            if (i == 0) return false;
            continue;
        }
        if (!admits(v, k) or @as(u64, rows) * v >= 1 << 31) return false;
    }
    if (n[1] == 0 and n[2] != 0) return false;
    return true;
}

/// The grid: one work-group a 16-row tile of the concatenated segments, and one along y a group of 8 batch rows.
pub fn grid(n: [max_segments]u32, rows: u32) [3]u32 {
    return .{ (n[0] + n[1] + n[2]) / tile_rows, (rows + group_rows - 1) / group_rows, 1 };
}

// ---------------------------------------------------------------------------------------------------------------- tests

/// An independent float64 model of the spec's encoder: brute-force nearest codes, ties to the even code.
fn refNearest(values: []const f64, x: f64) usize {
    var best: usize = 0;
    var bd: f64 = std.math.inf(f64);
    for (values, 0..) |v, i| {
        const d = @abs(v - x);
        if (d < bd or (d == bd and i % 2 == 0)) {
            best = i;
            bd = d;
        }
    }
    return best;
}

fn refEncode(src: []const u16, codes: []u8, scales: []u8) f32 {
    const k = src.len;
    var amax: f64 = 0;
    for (src) |v| amax = @max(amax, @abs(@as(f64, bf16ToF32(v))));
    const outer: f32 = @floatCast(amax / 2688.0);
    if (outer == 0) {
        @memset(codes, 0);
        @memset(scales, 0);
        return 0;
    }
    var vals: [127]f64 = undefined;
    for (&vals, 0..) |*v, c| {
        const e: i32 = @intCast(c >> 3);
        const m: f64 = @floatFromInt(c & 7);
        v.* = if (e == 0) m / 8.0 * std.math.pow(f64, 2.0, -6.0) else (1.0 + m / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(e - 7)));
    }
    for (0..k / 16) |b| {
        var bmax: f64 = 0;
        for (src[b * 16 ..][0..16]) |v| bmax = @max(bmax, @abs(@as(f64, bf16ToF32(v))));
        const s: u8 = @intCast(refNearest(&vals, @min(448.0, bmax / (6.0 * @as(f64, outer)))));
        scales[b] = s;
        const eff = vals[s] * @as(f64, outer);
        for (0..16) |i| {
            const v: f64 = bf16ToF32(src[b * 16 + i]);
            var nib: u8 = 0;
            if (eff > 0) {
                const q: u8 = @intCast(refNearest(&e2m1_magnitudes, @min(6.0, @abs(v) / eff)));
                nib = if (q != 0 and v < 0) q | 8 else q;
            }
            const at = (b * 16 + i) / 2;
            if (i % 2 == 0) codes[at] = nib else codes[at] |= nib << 4;
        }
    }
    return outer;
}

fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

test "nvfp4 e4m3 and e2m1 codes round to nearest, ties to even, and decode exactly" {
    try std.testing.expectEqual(@as(f32, 448.0), e4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(f32, 0x1p-9), e4m3ToF32(0x01));
    try std.testing.expectEqual(@as(f32, 1.0), e4m3ToF32(0x38));
    for (0..127) |c| {
        const v: f64 = e4m3ToF32(@intCast(c));
        try std.testing.expectEqual(@as(u8, @intCast(c)), e4m3Round(v));
        // the device decode: (code & 0x7f) << 20 as FP32 bits, times 2^120
        const dev: f32 = @as(f32, @bitCast(@as(u32, @intCast(c)) << 20)) * 0x1p120;
        try std.testing.expectEqual(e4m3ToF32(@intCast(c)), dev);
    }
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3Round(1e9));
    try std.testing.expectEqual(@as(u8, 0), e4m3Round(0x1p-11)); // half of the smallest subnormal: tie to code 0
    try std.testing.expectEqual(@as(u8, 2), e4m3Round(3 * 0x1p-10)); // 1.5 subnormal steps: tie to even code 2
    try std.testing.expectEqual(@as(u8, 0), e2m1Round(0.25));
    try std.testing.expectEqual(@as(u8, 2), e2m1Round(1.25));
    try std.testing.expectEqual(@as(u8, 4), e2m1Round(1.75));
    try std.testing.expectEqual(@as(u8, 4), e2m1Round(2.5));
    try std.testing.expectEqual(@as(u8, 6), e2m1Round(3.5));
    try std.testing.expectEqual(@as(u8, 6), e2m1Round(5.0));
    try std.testing.expectEqual(@as(u8, 7), e2m1Round(7.0));
}

test "nvfp4 row encoder matches the float64 model, zero rows and blocks, and max-magnitude blocks" {
    var prng = std.Random.DefaultPrng.init(0x4a);
    const rng = prng.random();
    const k = 512;
    var src: [k]u16 = undefined;
    var c1: [k / 2]u8 = undefined;
    var s1: [k / 16]u8 = undefined;
    var c2: [k / 2]u8 = undefined;
    var s2: [k / 16]u8 = undefined;
    for (0..200) |trial| {
        for (&src, 0..) |*v, i| {
            var x = rng.floatNorm(f32) * 0.02;
            if (trial % 5 == 1 and i / 16 == 3) x = 0; // a zero block
            if (trial % 5 == 2 and i / 16 == 7) x *= 4000; // a max-magnitude block
            if (trial % 5 == 3 and i % 97 == 0) x = 65000.0 * (if (i % 2 == 0) @as(f32, 1) else -1);
            if (trial % 5 == 4) x *= std.math.pow(f32, 2.0, @floatFromInt(rng.intRangeAtMost(i32, -40, 40)));
            v.* = bf16(x);
        }
        const o1 = encodeRow(&src, &c1, &s1);
        const o2 = refEncode(&src, &c2, &s2);
        try std.testing.expectEqual(o2, o1);
        try std.testing.expectEqualSlices(u8, &s2, &s1);
        try std.testing.expectEqualSlices(u8, &c2, &c1);
        // the row's largest block uses (about) the top of the E4M3 range
        var top: u8 = 0;
        for (s1) |s| top = @max(top, s);
        try std.testing.expect(top >= 0x7D);
    }
    @memset(&src, 0);
    try std.testing.expectEqual(@as(f32, 0), encodeRow(&src, &c1, &s1));
    for (c1) |v| try std.testing.expectEqual(@as(u8, 0), v);
    for (s1) |v| try std.testing.expectEqual(@as(u8, 0), v);
}

test "nvfp4 device image: offsets, tiling and the dequantized values" {
    const n = 48;
    const k = 512;
    try std.testing.expect(admits(n, k));
    try std.testing.expect(!admits(40, k) and !admits(n, 384) and !admits(65536, 256));
    try std.testing.expectEqual(@as(usize, 12288), scaleOffset(n, k));
    try std.testing.expectEqual(@as(usize, 12288 + 1536), outerOffset(n, k));
    try std.testing.expectEqual(@as(usize, 13824 + 192), bytes(n, k));
    try std.testing.expectEqual(@as(usize, 0), outerOffset(n, k) % 64);
    // DFlash 2's projections: all admitted, every part 64-byte aligned
    for ([_][2]usize{ .{ 2304, 9216 }, .{ 256, 2304 }, .{ 4096, 2304 }, .{ 1024, 2304 }, .{ 2304, 4096 }, .{ 6912, 2304 }, .{ 2304, 6912 }, .{ 576, 2304 } }) |d| {
        try std.testing.expect(admits(d[0], d[1]));
        try std.testing.expectEqual(@as(usize, 0), scaleOffset(d[0], d[1]) % 64);
        try std.testing.expectEqual(@as(usize, 0), outerOffset(d[0], d[1]) % 64);
    }
    // tile 1 (rows 16-31), row 17 is lane 1; column 130 is chunk 1, dword 0, byte 1; 4 chunks a tile row
    try std.testing.expectEqual(@as(usize, (1 * 4 + 1) * 1024 + 0 * 64 + 1 * 4 + 1), codeOffset(k, 17, 130));
    try std.testing.expectEqual(@as(usize, 3 * 64 + 15 * 4 + 3), codeOffset(k, 15, 31));
    // block 13 is chunk 1, dword 1, byte 1
    try std.testing.expectEqual(@as(usize, (1 * 4 + 1) * 128 + 64 + 4 + 1), scaleByte(k, 17, 13));
    // every code byte and scale byte is written exactly once
    var seen_c: [n * k / 2]u8 = @splat(0);
    var seen_s: [n * k / 16]u8 = @splat(0);
    for (0..n) |row| {
        for (0..k / 2) |p| seen_c[codeOffset(k, row, 2 * p)] += 1;
        for (0..k / 16) |b| seen_s[scaleByte(k, row, b)] += 1;
    }
    for (seen_c) |v| try std.testing.expectEqual(@as(u8, 1), v);
    for (seen_s) |v| try std.testing.expectEqual(@as(u8, 1), v);

    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var src: [n * k]u16 = undefined;
    for (&src) |*v| v.* = bf16(rng.floatNorm(f32) * 0.03);
    for (src[5 * k ..][0..k]) |*v| v.* = 0; // a zero row
    var img: [bytes(n, k)]u8 = undefined;
    var rc: [k / 2]u8 = undefined;
    var rs: [k / 16]u8 = undefined;
    encodeMatrix(&src, n, k, &img, &rc, &rs);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..n) |row| {
        var c2: [k / 2]u8 = undefined;
        var s2: [k / 16]u8 = undefined;
        const o2 = refEncode(src[row * k ..][0..k], &c2, &s2);
        for (0..k) |col| {
            const want = e2m1Value(if (col % 2 == 0) c2[col / 2] & 15 else c2[col / 2] >> 4) * @as(f64, e4m3ToF32(s2[col / 16])) * @as(f64, o2);
            const got = dequant(&img, n, k, row, col);
            try std.testing.expectEqual(want, got);
            const w: f64 = bf16ToF32(src[row * k + col]);
            dot += w * got;
            na += w * w;
            nb += got * got;
        }
    }
    // the 4-bit weights against the BF16 ones (Gaussian rows): NVFP4 keeps cos above 0.99
    try std.testing.expect(dot / @sqrt(na * nb) > 0.99);
    for (0..k) |col| try std.testing.expectEqual(@as(f64, 0), dequant(&img, n, k, 5, col));
}

test "nvfp4 segment dispatch, grid and launch limits" {
    const n = [_]u32{ 4096, 1024, 1024 };
    try std.testing.expectEqual(Segment{ .seg = 0, .local = 0 }, segmentOf(0, n));
    try std.testing.expectEqual(Segment{ .seg = 0, .local = 4080 }, segmentOf(255, n));
    try std.testing.expectEqual(Segment{ .seg = 1, .local = 0 }, segmentOf(256, n));
    try std.testing.expectEqual(Segment{ .seg = 1, .local = 1008 }, segmentOf(319, n));
    try std.testing.expectEqual(Segment{ .seg = 2, .local = 0 }, segmentOf(320, n));
    try std.testing.expectEqual(Segment{ .seg = 2, .local = 1008 }, segmentOf(383, n));
    try std.testing.expectEqual([3]u32{ 384, 1, 1 }, grid(n, 8));
    try std.testing.expectEqual([3]u32{ 864, 1, 1 }, grid(.{ 6912, 6912, 0 }, 7));
    try std.testing.expectEqual([3]u32{ 144, 8, 1 }, grid(.{ 2304, 0, 0 }, 64));
    try std.testing.expectEqual([3]u32{ 36, 2, 1 }, grid(.{ 576, 0, 0 }, 13));
    try std.testing.expect(launchFits(n, 2304, 8));
    try std.testing.expect(launchFits(.{ 2304, 0, 0 }, 9216, 64));
    try std.testing.expect(!launchFits(.{ 2304, 0, 0 }, 9216, 0));
    try std.testing.expect(!launchFits(.{ 0, 16, 0 }, 256, 1));
    try std.testing.expect(!launchFits(.{ 16, 0, 16 }, 256, 1));
    try std.testing.expect(!launchFits(.{ 24, 0, 0 }, 256, 1));
    try std.testing.expect(!launchFits(.{ 16, 0, 0 }, 384, 1));
    try std.testing.expectEqual(@as(usize, 64), threads[0]);
}

test "TF_DFLASH2_Q4 is on only at exactly 1" {
    try std.testing.expect(enabled("1"));
    try std.testing.expect(!enabled(null));
    try std.testing.expect(!enabled(""));
    try std.testing.expect(!enabled("0"));
    try std.testing.expect(!enabled("true"));
    try std.testing.expect(!enabled("11"));
}

test "nvfp4 kernel unscale: the zero-multiply FP16 decode is e2m1 * 2^-14, the activations x * 2^-4" {
    try std.testing.expectEqual(@as(f32, 0x1p14 * 0x1p4), kernel_unscale);
    // the kernel's word path: the nibble shifted to bits 15..12, asr 3, and 0x8E00 (sign, 2 exponent bits, 1 mantissa)
    for (0..16) |nib| {
        const w: u16 = @intCast(nib << 12);
        const a: u16 = @bitCast(@as(i16, @bitCast(w)) >> 3);
        const h: f16 = @bitCast(a & 0x8E00);
        try std.testing.expectEqual(e2m1Value(@intCast(nib)) * 0x1p-14, @as(f64, h));
    }
    // x * 2^-4 as FP16 keeps a BF16 activation exact from 2^-10 up to 2^20 (FP16 normal range times 16)
    for ([_]f32{ 0x1p-10, 1.0, -3.5, 0x1.86p16, 0x1.fep19 }) |x| {
        const h: f16 = @floatCast(x * 0.0625);
        try std.testing.expectEqual(x, @as(f32, h) * 16.0);
    }
}
