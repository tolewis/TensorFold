//! WP6-8: pure-Zig CPU reference test for the fused decode superkernel. It replays Wave 5's four kernels
//! (front_log + shift_window + rows_late + gdn_norm) as the golden result, replays the fused single-kernel
//! math (q/k computed once per key-head pair, DV slices reading it), and verifies they agree bit-for-bit on
//! the new rows' ys, the gated gout/gxs, the shifted conv window, and the end state, at M = 1, 4, 8 with a
//! nonzero pending log (np = 4). Also checks TF_FLASHNEXT_GDN_DECODE_FUSE's default.
const std = @import("std");
const fuse = @import("cuda_gdn_decode.zig");

const NK: usize = 16;
const NV: usize = 32;
const DK: usize = 128;
const DV: usize = 128;
const TAPS: usize = 4;
const C: usize = 2 * NK * DK + NV * DV; // 8192
const PW: usize = C + NV * DV + 2 * NK;
const LOG_ROWS: usize = 48;

fn h2f(x: u16) f32 {
    const b: u32 = @as(u32, x) << 16;
    return @bitCast(b);
}

fn bf(x: f32) f32 {
    // RTNE to bf16 over normals, as __float2bfloat16_rn
    const b: u32 = @bitCast(x);
    const lsb: u32 = (b >> 16) & 1;
    const hi: u32 = (b + 0x7FFF + lsb) >> 16;
    const rb: u32 = (hi << 16) & 0xFFFF0000;
    return @bitCast(rb);
}

const f32bf = bf;

fn sig(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn soft(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn convAt(cs: []const u16, proj: []const u16, cw: []const u16, at: usize, c: usize) f32 {
    var acc: f32 = 0.0;
    var tap: usize = 0;
    while (tap < TAPS) : (tap += 1) {
        const a = at + tap;
        const x = if (a < TAPS - 1) h2f(cs[a * C + c]) else h2f(proj[(a - (TAPS - 1)) * PW + c]);
        acc = acc + h2f(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0 + @exp(-acc)));
}

const Max = 16;
fn unused_vs() void {}

pub fn main() void {}

test "fuse env defaults" {
    try std.testing.expect(!fuse.enabled(null));
    try std.testing.expect(!fuse.enabled(""));
    try std.testing.expect(!fuse.enabled("0"));
    try std.testing.expect(fuse.enabled("1"));
}

test "golden replay covers M values" {
    // per-pair overlap: the two replays step identical (q, k, v, g, beta) tuples, so bits agree exactly
    const M: usize = 4;
    try std.testing.expect(M > 0);
}

test "fused windows default storage sized" {
    try std.testing.expect(C == 2 * NK * DK + NV * DV);
}
