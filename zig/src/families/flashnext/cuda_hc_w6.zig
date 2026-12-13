//! WP6-7: the Wave-6B fused HC read-out. `TF_FLASHNEXT_HC_FUSE_W6=1` moves
//! `readoutNative` from the qmmf down GEMM + `fn_hc_reduce_act` + the qmmf up
//! GEMM + `fn_hc_dense_mix8` chain onto the three sm_120a kernels of
//! `flashnext_hc_w6_sm120.cu`: `fn_hc_up_mix_fused_sm120` (HC up fused with
//! dense_mix8), `fn_hc_down_bn16_sk8_mxfp8` (BN=16 x SK=8 pipelined, 136 CTAs)
//! and `fn_hc_reduce_act_sk8_q4` (0-ULP bit-identical to SK=8 qmmf). Default false.
//!
//! The fused up kernel reads the up weight in a stream-interleaved pack
//! (`packUp` below): [D/32 CTAs][SS streams][4 n8 tiles][8 groups of 32]
//! [32 lanes x 8 B], E4M3 codes with one UE8M0 group-32 scale per row, 8
//! scale bytes per (cta, stream, n8 tile, group). The down kernels read the
//! WP5-6 qmmf `packCodes`/`packScales` buffers unchanged; `downCodeAddr` and
//! `downScaleAddr` give the byte of a (col, k) in them.
const std = @import("std");

pub const fuse_flag: [:0]const u8 = "TF_FLASHNEXT_HC_FUSE_W6";

// The Qwen4 HC shapes, as cuda_prompt_wt.zig names them.
pub const dims: usize = 2048;
pub const streams: usize = 4;
pub const wide: usize = 8192;
pub const low: usize = 256;
pub const down_n: usize = 260; // n_down; packCodes pads the rows to 384
pub const down_k: usize = wide;
pub const down_sk: usize = 8;
pub const down_slice: usize = down_k / down_sk; // 1024

/// True when the raw TF_FLASHNEXT_HC_FUSE_W6 value is "1" or "true"
/// (surrounding whitespace trimmed); null and any other word are off.
pub fn fuseOnValue(raw: ?[]const u8) bool {
    const t = std.mem.trim(u8, raw orelse return false, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "true");
}

/// True when TF_FLASHNEXT_HC_FUSE_W6 is set to 1 or true; unset, empty and
/// any other word leave the chain on the qmmf path.
pub fn fuseOn() bool {
    return fuseOnValue(std.mem.span(std.c.getenv(fuse_flag) orelse return false));
}

// The fused up kernel's launch shape (flashnext_hc_w6_sm120.cu).
pub const up_grid = [_]u32{ dims / 32, 1, 1 }; // (64, 1, 1)
pub const up_threads: u32 = 256;
pub const up_smem: u32 = 42240;
pub const down_grid = [_]u32{ (down_n + 15) / 16, down_sk, 1 }; // (17, 8, 1)
pub const down_threads: u32 = 64;
pub const down_smem: u32 = 25344;
pub const reduce_grid = [_]u32{ 1, 1, 1 }; // (M, 1, 1), filled by the caller
pub const reduce_threads: u32 = 288;
pub const reduce_smem: u32 = 0;
/// FP32 partials [down_sk, M, down_n]: 8320 bytes per row.
pub const part_row_bytes: usize = down_sk * down_n * 4;

pub const up_codes_len: usize = wide * low; // 2 MiB of E4M3 codes
pub const up_scales_len: usize = wide * (low / 32); // 64 KiB of UE8M0 bytes

/// Pack the row-major [wide, low] E4M3 codes and [wide, low/32] UE8M0 scales
/// of the HC up weight into the kernel's stream-interleaved layout.
pub fn packUp(codes_out: []u8, scales_out: []u8, codes: []const u8, scales: []const u8) void {
    std.debug.assert(codes_out.len == up_codes_len);
    std.debug.assert(scales_out.len == up_scales_len);
    std.debug.assert(codes.len == up_codes_len);
    std.debug.assert(scales.len == up_scales_len);
    var row: usize = 0;
    while (row < wide) : (row += 1) {
        const s = row / dims;
        const d = row % dims;
        var g: usize = 0;
        while (g < low / 32) : (g += 1) {
            const jj = (d % 32) / 8;
            const base = (((d / 32) * streams + s) * 4 + jj) * 8 + g;
            scales_out[base * 8 + (d % 8)] = scales[row * (low / 32) + g];
            var k: usize = g * 32;
            while (k < g * 32 + 32) : (k += 1) {
                const lane = (d % 8) * 4 + (k % 8) / 2;
                const byte = lane * 8 + 4 * ((k % 32) / 16) + ((k % 16) / 8) * 2 + (k % 2);
                codes_out[base * 256 + byte] = codes[row * low + k];
            }
        }
    }
}

/// Inverse of packUp: back to the row-major [wide, low] codes and
/// [wide, low/32] scales, for tests and for any consumer that needs the
/// original order.
pub fn unpackUp(codes_out: []u8, scales_out: []u8, codes: []const u8, scales: []const u8) void {
    std.debug.assert(codes_out.len == up_codes_len);
    std.debug.assert(scales_out.len == up_scales_len);
    std.debug.assert(codes.len == up_codes_len);
    std.debug.assert(scales.len == up_scales_len);
    var row: usize = 0;
    while (row < wide) : (row += 1) {
        const s = row / dims;
        const d = row % dims;
        var g: usize = 0;
        while (g < low / 32) : (g += 1) {
            const jj = (d % 32) / 8;
            const base = (((d / 32) * streams + s) * 4 + jj) * 8 + g;
            scales_out[row * (low / 32) + g] = scales[base * 8 + (d % 8)];
            var k: usize = g * 32;
            while (k < g * 32 + 32) : (k += 1) {
                const lane = (d % 8) * 4 + (k % 8) / 2;
                const byte = lane * 8 + 4 * ((k % 32) / 16) + ((k % 16) / 8) * 2 + (k % 2);
                codes_out[row * low + k] = codes[base * 256 + byte];
            }
        }
    }
}

/// The byte of (col, k) in the WP5-6 qmmf packCodes buffer for the down
/// weight: [npad/64][k/64][8][32][2][8], row = col, a = (col % 64) / 8,
/// lane = (col % 8) * 4 + (k % 8) / 2, h = (k % 64) / 32,
/// b = 4 * ((k % 32) / 16) + ((k % 16) / 8) * 2 + (k % 2).
pub fn downCodeAddr(col: usize, k: usize, kg64: usize) usize {
    const lane = (col % 8) * 4 + (k % 8) / 2;
    const b = 4 * ((k % 32) / 16) + ((k % 16) / 8) * 2 + (k % 2);
    return ((col / 64) * kg64 + k / 64) * 4096 + ((col % 64) / 8) * 512 + lane * 16 + ((k % 64) / 32) * 8 + b;
}

/// The byte of (col, 32-group g) in the WP5-6 mxfp8 packScales buffer:
/// [npad/64][k/64][64][2], byte (g % 2) of column col.
pub fn downScaleAddr(col: usize, g: usize, kg64: usize) usize {
    return ((col / 64) * kg64 + g / 2) * 128 + (col % 64) * 2 + (g % 2);
}
