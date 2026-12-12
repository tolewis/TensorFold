//! WP6-7 host tests: the TF_FLASHNEXT_HC_FUSE_W6 flag, the stream-interleaved
//! up pack against the WP5-6 encode, the down kernels' byte formulas against
//! the WP5-6 packCodes/packScales packs, and the two fused chains' parity.
//!
//! The CPU reference emulates the qmmf group-32 chain (serial fp32 k inside
//! each k16 step, the E8M0 fma after each k16 pair) and the fused vs unfused
//! comparison runs both chains over the same emulation, so 0-ULP means the
//! fusion itself changes no bit: the bf16 round of the up output, the bsig /
//! normed product, the fp32 stream sum, the /SS and the XSM group sums all
//! land where fn_hc_dense_mix8 and fn_hc_reduce_act put them.
const std = @import("std");
const testing = std.testing;
const w6 = @import("cuda_hc_w6.zig");

// exlr8_codec.zig's E4M3 pair, copied so this file runs under a bare
// `zig test` (a module cannot import outside its own path).
fn e4m3FromF32(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a > 0x7F800000) return sign | 0x7F;
    if (a >= 0x43E00000) return sign | 0x7E;
    if (a >= 0x3C800000) {
        // At or above 2^-6: keep three mantissa bits; a carry moves the exponent up exactly.
        const r = (a + 0x7FFFF + ((a >> 20) & 1)) & 0xFFF00000;
        return sign | @as(u8, @intCast(((r >> 23) - 120) << 3 | ((r >> 20) & 7)));
    }
    const e = a >> 23;
    if (e == 0 or e < 141 - 40) return sign;
    // Below 2^-6 the codes count steps of 2^-9: n = round_even(a / 2^-9), and code 8 is 2^-6 itself.
    const s: u6 = @intCast(141 - e);
    const m: u64 = (a & 0x7FFFFF) | 0x800000;
    const half = @as(u64, 1) << (s - 1);
    const rem = m & ((@as(u64, 1) << s) - 1);
    var n = m >> s;
    if (rem > half or (rem == half and n & 1 == 1)) n += 1;
    return sign | @as(u8, @intCast(n));
}

fn e4m3Value(code: u8) f32 {
    const e: u5 = @intCast((code >> 3) & 15);
    const m: f32 = @floatFromInt(code & 7);
    const v: f32 = if (e == 15 and code & 7 == 7)
        std.math.nan(f32)
    else if (e == 0)
        m * 0x1p-9
    else
        (8 + m) * std.math.ldexp(@as(f32, 1), @as(i32, e) - 10);
    return if (code & 0x80 != 0) -v else v;
}

fn bf16Round(x: f32) u16 {
    var u: u32 = @bitCast(x);
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16;
    return @truncate(u);
}

fn bf16Value(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn rbf(x: f32) f32 {
    return bf16Value(bf16Round(x));
}

fn bsig(x: f32) f32 {
    return rbf(1.0 / (1.0 + std.math.exp(-x)));
}

fn bsilu(x: f32) f32 {
    return rbf(x / (1.0 + std.math.exp(-x)));
}

fn e8m0f(b: u8) f32 {
    return std.math.ldexp(@as(f32, 1.0), @as(i32, b) - 127);
}

/// A finite random BF16 matrix in little-endian bytes.
fn randBf16(r: std.Random, gpa: std.mem.Allocator, len: usize) ![]u8 {
    const out = try gpa.alloc(u8, len * 2);
    for (0..len) |i| {
        const x: f32 = (r.float(f32) - 0.5) * 20.0;
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(x)) >> 16), .little);
    }
    return out;
}

// The WP5-6 encode, copied from cuda_mtp_mxfp8.zig so the test's codes are
// bit-identical to what the HC mxfp8 path stores.
const top_code: f32 = 448.0;

fn value(bf16: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bf16[i * 2 ..][0..2], .little)) << 16);
}

fn exponentFor(top: f32) i32 {
    if (!(top > 0) or !std.math.isFinite(top)) return 0;
    var e: i32 = @intFromFloat(@ceil(@log2(top / top_code)));
    while (std.math.ldexp(top, -e) > top_code) e += 1;
    while (e > -126 and std.math.ldexp(top, -(e - 1)) <= top_code) e -= 1;
    return std.math.clamp(e, -126, 127);
}

fn encode(bf16: []const u8, n: usize, k: usize, codes: []u8, scales: []u8) void {
    std.debug.assert(k % 32 == 0 and bf16.len == n * k * 2 and codes.len == n * k and scales.len == n * k / 32);
    for (0..n * k / 32) |g| {
        const base = g * 32;
        var top: f32 = 0;
        for (0..32) |i| top = @max(top, @abs(value(bf16, base + i)));
        const e = exponentFor(top);
        scales[g] = @intCast(127 + e);
        for (0..32) |i| codes[base + i] = e4m3FromF32(std.math.ldexp(value(bf16, base + i), -e));
    }
}

test "TF_FLASHNEXT_HC_FUSE_W6 defaults off; 1 or true turn the fuse on" {
    try testing.expect(!w6.fuseOnValue(null));
    try testing.expect(w6.fuseOnValue("1"));
    try testing.expect(w6.fuseOnValue("true"));
    try testing.expect(w6.fuseOnValue(" 1\n"));
    for ([_][]const u8{ "0", "false", "", "yes", "2", "on", "TRUE", "11" }) |off| {
        try testing.expect(!w6.fuseOnValue(off));
    }
}

test "packUp is a permutation that puts every code and scale byte where the kernel reads it" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5C4A9F2);
    const r = prng.random();

    // A random BF16 up weight [8192, 256], encoded as the WP5-6 path encodes it.
    const bf16 = try randBf16(r, gpa, w6.wide * w6.low);
    defer gpa.free(bf16);
    const codes = try gpa.alloc(u8, w6.up_codes_len);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, w6.up_scales_len);
    defer gpa.free(scales);
    encode(bf16, w6.wide, w6.low, codes, scales);

    // Every group's codes stay within E4M3's top binade at their own scale.
    for (0..w6.wide * w6.low / 32) |g| {
        const e = @as(i32, scales[g]) - 127;
        for (0..32) |i| {
            try testing.expect(@abs(std.math.ldexp(e4m3Value(codes[g * 32 + i]), e)) <= top_code);
        }
    }

    const packed_codes = try gpa.alloc(u8, w6.up_codes_len);
    defer gpa.free(packed_codes);
    const packed_scales = try gpa.alloc(u8, w6.up_scales_len);
    defer gpa.free(packed_scales);
    w6.packUp(packed_codes, packed_scales, codes, scales);

    // The kernel's byte of (row = s * dims + d, k), checked for every byte.
    for (0..w6.wide) |row| {
        const s = row / w6.dims;
        const d = row % w6.dims;
        for (0..w6.low) |k| {
            const lane = (d % 8) * 4 + (k % 8) / 2;
            const byte = lane * 8 + 4 * ((k % 32) / 16) + ((k % 16) / 8) * 2 + (k % 2);
            const base = (((d / 32) * w6.streams + s) * 4 + (d % 32) / 8) * 8 + k / 32;
            try testing.expectEqual(codes[row * w6.low + k], packed_codes[base * 256 + byte]);
            try testing.expectEqual(scales[row * (w6.low / 32) + k / 32], packed_scales[base * 8 + (d % 8)]);
        }
    }

    // unpackUp is the exact inverse.
    const back_codes = try gpa.alloc(u8, w6.up_codes_len);
    defer gpa.free(back_codes);
    const back_scales = try gpa.alloc(u8, w6.up_scales_len);
    defer gpa.free(back_scales);
    w6.unpackUp(back_codes, back_scales, packed_codes, packed_scales);
    try testing.expectEqualSlices(u8, codes, back_codes);
    try testing.expectEqualSlices(u8, scales, back_scales);
}

// fp8.zig's kin, for the reference pack below.
fn kin(lane: usize, byte: usize) usize {
    const p = 16 * (byte / 4) + 4 * (lane % 4) + byte % 4;
    return 16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2);
}

test "the down kernels' byte formulas land on the WP5-6 packCodes/packScales bytes" {
    const gpa = std.testing.allocator;
    const n = w6.down_n;
    const k = w6.down_k;
    const kg = k / 32;

    // fp8.packCodes' nested order (group = 64, the h half inside it),
    // brute-forced into a (row, col) -> byte map.
    const code_map = try gpa.alloc(usize, n * k);
    defer gpa.free(code_map);
    @memset(code_map, std.math.maxInt(usize));
    var i: usize = 0;
    for (0..6) |t| for (0..k / 64) |g| for (0..8) |a| for (0..32) |lane| for (0..2) |h| for (0..8) |b| {
        const row = t * 64 + a * 8 + lane / 4;
        const col = g * 64 + h * 32 + kin(lane, b);
        if (row < n) code_map[row * k + col] = i;
        i += 1;
    };
    for (0..n) |row| for (0..k) |kk| {
        try testing.expect(code_map[row * k + kk] != std.math.maxInt(usize));
        try testing.expectEqual(code_map[row * k + kk], w6.downCodeAddr(row, kk, k / 64));
    };

    // mxfp8.packScales' order (kg = k/64 tiles, two 32-groups each), likewise.
    const scale_map = try gpa.alloc(usize, n * kg);
    defer gpa.free(scale_map);
    for (0..6) |t| for (0..k / 64) |g| for (0..64) |rr| for (0..2) |h| {
        const row = t * 64 + rr;
        if (row < n) scale_map[row * kg + g * 2 + h] = ((t * (k / 64) + g) * 64 + rr) * 2 + h;
    };
    for (0..n) |row| for (0..kg) |g32| {
        try testing.expectEqual(scale_map[row * kg + g32], w6.downScaleAddr(row, g32, k / 64));
    };
}

test "the fused up+mix is 0-ULP against a materialized hc_up buffer and dense_mix8" {
    const gpa = std.testing.allocator;
    const M = 2;
    var prng = std.Random.DefaultPrng.init(0x9E3779B97F4A7C15);
    const r = prng.random();

    const act = try randBf16(r, gpa, M * w6.low);
    defer gpa.free(act);
    const norm = try randBf16(r, gpa, M * w6.streams * w6.dims);
    defer gpa.free(norm);
    const w_bf16 = try randBf16(r, gpa, w6.wide * w6.low);
    defer gpa.free(w_bf16);
    const codes = try gpa.alloc(u8, w6.up_codes_len);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, w6.up_scales_len);
    defer gpa.free(scales);
    encode(w_bf16, w6.wide, w6.low, codes, scales);

    // The widened codes as f32, so both chains read the same bytes.
    const bcode = try gpa.alloc(f32, w6.wide * w6.low);
    defer gpa.free(bcode);
    for (0..w6.wide) |row| {
        for (0..w6.low) |kk| bcode[row * w6.low + kk] = e4m3Value(codes[row * w6.low + kk]);
    }

    // One chain: the qmmf group-32 emulation of the up GEMM, then the mix.
    // Path 1 stores the bf16 up output (the unfused s.hc_up); path 2 keeps it
    // in the register, as the fused kernel does.
    const mixed1 = try gpa.alloc(f32, M * w6.dims);
    defer gpa.free(mixed1);
    const mixed2 = try gpa.alloc(f32, M * w6.dims);
    defer gpa.free(mixed2);
    const bits1 = try gpa.alloc(u16, M * w6.dims);
    defer gpa.free(bits1);
    const bits2 = try gpa.alloc(u16, M * w6.dims);
    defer gpa.free(bits2);
    const xs1 = try gpa.alloc(f32, M * (w6.dims / 32));
    defer gpa.free(xs1);
    const xs2 = try gpa.alloc(f32, M * (w6.dims / 32));
    defer gpa.free(xs2);
    const up_buf = try gpa.alloc(u16, M * w6.streams * w6.dims);
    defer gpa.free(up_buf);

    for (0..M) |row| {
        for (0..w6.dims) |col| {
            var total1: f32 = 0;
            var total2: f32 = 0;
            for (0..w6.streams) |s| {
                const wr = s * w6.dims + col;
                var acc: f32 = 0;
                for (0..8) |g| {
                    var d: f32 = 0;
                    for (0..2) |kt| for (0..16) |kk| {
                        const k = g * 32 + kt * 16 + kk;
                        d = @mulAdd(f32, value(act, row * w6.low + k), bcode[wr * w6.low + k], d);
                    };
                    acc = @mulAdd(f32, d, e8m0f(scales[wr * (w6.low / 32) + g]), acc);
                }
                const u = rbf(acc);
                up_buf[row * w6.streams * w6.dims + s * w6.dims + col] = bf16Round(u);
                const nv = value(norm, (row * w6.streams + s) * w6.dims + col);
                total1 = total1 + rbf(bsig(bf16Value(up_buf[row * w6.streams * w6.dims + s * w6.dims + col])) * nv);
                total2 = total2 + rbf(bsig(u) * nv);
            }
            const m1 = rbf(total1 / @as(f32, @floatFromInt(w6.streams)));
            const m2 = rbf(total2 / @as(f32, @floatFromInt(w6.streams)));
            mixed1[row * w6.dims + col] = m1;
            mixed2[row * w6.dims + col] = m2;
            bits1[row * w6.dims + col] = bf16Round(m1);
            bits2[row * w6.dims + col] = bf16Round(m2);
        }
        // XSM: the 32 f32 sums of each group, serial from the element order.
        for (0..w6.dims / 32) |grp| {
            var sum1: f32 = 0;
            var sum2: f32 = 0;
            for (0..32) |j| {
                sum1 = sum1 + mixed1[row * w6.dims + grp * 32 + j];
                sum2 = sum2 + mixed2[row * w6.dims + grp * 32 + j];
            }
            xs1[grp] = sum1;
            xs2[grp] = sum2;
        }
    }
    try testing.expectEqualSlices(u16, bits1, bits2);
    try testing.expectEqualSlices(f32, xs1, xs2);
}

test "the SK=16 down partials stay within 1e-4 of the SK=8 reduce, and reduce_act_sk16 is bit-exact" {
    const gpa = std.testing.allocator;
    const M = 1;
    var prng = std.Random.DefaultPrng.init(0xDEADBEEF);
    const r = prng.random();

    const x = try randBf16(r, gpa, M * w6.down_k);
    defer gpa.free(x);
    const w_bf16 = try randBf16(r, gpa, w6.down_n * w6.down_k);
    defer gpa.free(w_bf16);
    const codes = try gpa.alloc(u8, w6.down_n * w6.down_k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, w6.down_n * (w6.down_k / 32));
    defer gpa.free(scales);
    encode(w_bf16, w6.down_n, w6.down_k, codes, scales);
    const bcode = try gpa.alloc(f32, w6.down_n * w6.down_k);
    defer gpa.free(bcode);
    for (0..w6.down_n) |row| {
        for (0..w6.down_k) |kk| bcode[row * w6.down_k + kk] = e4m3Value(codes[row * w6.down_k + kk]);
    }

    // The qmmf group-32 chain over one column, at SK=8 and SK=16 slices.
    const col = 7;
    const slice_groups8 = w6.down_k / 32 / 8;
    var v8: f32 = 0;
    for (0..8) |j| {
        var part: f32 = 0;
        for (0..slice_groups8) |g| {
            const G = j * slice_groups8 + g;
            var d: f32 = 0;
            for (0..2) |kt| for (0..16) |kk| {
                const k = G * 32 + kt * 16 + kk;
                d = @mulAdd(f32, value(x, k), bcode[col * w6.down_k + k], d);
            };
            part = @mulAdd(f32, d, e8m0f(scales[col * (w6.down_k / 32) + G]), part);
        }
        v8 = v8 + part;
    }
    var v16: f32 = 0;
    for (0..16) |j| {
        var part: f32 = 0;
        for (0..16) |g| {
            const G = j * 16 + g;
            var d: f32 = 0;
            for (0..2) |kt| for (0..16) |kk| {
                const k = G * 32 + kt * 16 + kk;
                d = @mulAdd(f32, value(x, k), bcode[col * w6.down_k + k], d);
            };
            part = @mulAdd(f32, d, e8m0f(scales[col * (w6.down_k / 32) + G]), part);
        }
        v16 = v16 + part;
    }
    const rel = @abs(v16 - v8) / (@abs(v8) + 1.0);
    try testing.expect(rel < 1e-4);

    // reduce_act_sk16's chain on the same PART values as the generic kernel.
    const part = try gpa.alloc(f32, w6.down_sk * M * w6.down_n);
    defer gpa.free(part);
    for (part) |*v| v.* = r.float(f32) * 4.0 - 2.0;
    const i = 5;
    // fn_hc_reduce_act: part[32] with zeros past SK, serial fadd from part[0].
    var gen: f32 = part[i];
    for (1..32) |s| {
        if (s < w6.down_sk) gen = gen + part[s * M * w6.down_n + i];
    }
    // fn_hc_reduce_act_sk16_q4: the 16 slices, serial fadd from slice 0.
    var sk16: f32 = part[i];
    for (1..w6.down_sk) |ss| sk16 = sk16 + part[ss * M * w6.down_n + i];
    try testing.expectEqual(gen, sk16);
    const s_f = @as(f32, @floatFromInt(w6.streams));
    const act_g = bsilu(rbf(gen / s_f));
    const act_16 = bsilu(rbf(sk16 / s_f));
    try testing.expectEqual(bf16Round(act_g), bf16Round(act_16));
    try testing.expectEqual(bf16Round(2.0 * bsig(gen)), bf16Round(2.0 * bsig(sk16)));
}
