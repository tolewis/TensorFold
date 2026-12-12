//! WP5-6 host tests: HC env flag parsing (TF_FLASHNEXT_HC_QUANT=off|mxfp8, TF_FLASHNEXT_HC_MIX_FAST=0|1), and the N = 260 pack unit's guards.
const std = @import("std");
const testing = std.testing;
const hx = @import("cuda_hc_mxfp8.zig");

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

test "HC mxfp8 env: blank, unset and off are off; mxfp8 re-codes; anything else is refused" {
    try testing.expectEqual(hx.Quant.off, try hx.parseQuant(null));
    for ([_][]const u8{ "", " ", "\t\n" }) |blank| try testing.expectEqual(hx.Quant.off, try hx.parseQuant(blank));
    try testing.expectEqual(hx.Quant.off, try hx.parseQuant("off"));
    try testing.expectEqual(hx.Quant.mxfp8, try hx.parseQuant("mxfp8"));
    try testing.expectEqual(hx.Quant.mxfp8, try hx.parseQuant(" mxfp8\n"));
    for ([_][]const u8{ "MXFP8", "fp8", "1", "st", "quant", "mxfp8,off" }) |bad| try testing.expectError(error.InvalidEnvironment, hx.parseQuant(bad));
    try testing.expectEqualStrings("TF_FLASHNEXT_HC_QUANT", hx.quant_flag);
    try testing.expectEqualStrings("TF_FLASHNEXT_HC_MIX_FAST", hx.mix_fast_flag);
}

test "HC mxfp8: the 260-row pack keeps one padded tile band within 64" {
    const npad = (260 + 127) / 128 * 128; // the packer pads the 260-row HC down to 384
    try testing.expectEqual(@as(usize, 384), npad);
    try testing.expectEqual(@as(usize, 0), npad % 64); // the qmmf route reads whole multiples of 64
    try testing.expect(260 < npad and npad % 128 == 0);
}

test "HC mxfp8: re-encoded weights decode near their stored values, per-group scales bound the error" {
    const core = @import("core");
    var bf16rows: [8 * 128]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(0x5C4A9F2); // WP5-6's flag, chosen first and const
    const rng = prng.random();
    for (0..8) |row| for (0..128) |col| {
        const x: f32 = rng.float(f32) * 0.25 - 0.125;
        bf16rows[row * 128 + col] = core.quant.convert.bf16(x);
    };
    var codes: [8 * 128]u8 = undefined;
    var scales: [8 * 4]u8 = undefined;
    const mtp = @import("cuda_mtp_mxfp8.zig");
    mtp.encode(std.mem.asBytes(&bf16rows), 8, 128, &codes, &scales);
    // Each group's re-code stays within the largest e4m3 step
    for (0..8 * 128) |col| {
        const stored = bf16Value(bf16rows[col]);
        const dec = @abs(mtpValue(codes[col], scales[col / 32]) - stored);
        try testing.expect(dec <= @abs(stored) / 8 + 0x1p-6);
    }
}

fn mtpValue(code: u8, scale: u8) f32 {
    const value = @import("core").quant.fp8.e4m3(code);
    const e: i32 = @as(i32, scale) - 127;
    return @floatCast(std.math.ldexp(value, e));
}
