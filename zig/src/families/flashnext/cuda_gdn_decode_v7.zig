//! WP7-4 host module: the fused decode GDN (TF_FLASHNEXT_GDN_DECODE_FUSE=1), Qwen4-35B-A3B.
//! fn_gdn_front_shift_v7 folds fn_gdn_front + fn_shift_window into one launch (grid 1x48, block 256);
//! fn_gdn_rows_norm_v7 and fn_gdn_rows_late_norm_v7 fold fn_gdn_rows + fn_gdn_norm into one cluster
//! launch (grid 32x4, cluster 1x4, block 256) with the exact fn_gdn_norm XOR 16/8/4/2/1 sum order.
//! 0 ULP against the stock kernels; the kernels live in the flashnext_gdn_vsplit module.
const std = @import("std");

pub const nk: usize = 16;
pub const nv: usize = 32;
pub const dk: usize = 128;
pub const dv: usize = 128;
pub const taps: usize = 4;
pub const threads: u32 = 256;
pub const conv_dim: usize = 8192;
pub const proj_width: usize = 12352;
pub const cluster: [3]u32 = .{ 1, 4, 1 };
pub const front_shift_symbol: [:0]const u8 = "fn_gdn_front_shift_v7";
pub const front_log_shift_symbol: [:0]const u8 = "fn_gdn_front_log_shift_v7";
pub const rows_norm_symbol: [:0]const u8 = "fn_gdn_rows_norm_v7";
pub const rows_late_norm_symbol: [:0]const u8 = "fn_gdn_rows_late_norm_v7";
pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_GDN_DECODE_FUSE";

/// True when `raw` turns the fused decode GDN on: exactly "1". Default off for a clean A/B.
pub fn enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, s, " \t\r\n"), "1");
}

/// Read TF_FLASHNEXT_GDN_DECODE_FUSE from the process environment.
pub fn enabledEnv() bool {
    const raw = std.c.getenv(env_flag) orelse return false;
    return enabled(std.mem.span(raw));
}

test "gdn_decode_v7 module constants and env parsing" {
    try std.testing.expectEqual(@as(usize, 16), nk);
    try std.testing.expectEqual(@as(usize, 32), nv);
    try std.testing.expectEqual(@as(usize, 8192), conv_dim);
    try std.testing.expectEqual(@as(usize, 12352), proj_width);
    try std.testing.expect(enabled("1"));
    try std.testing.expect(enabled(" 1 "));
    try std.testing.expect(!enabled("0"));
    try std.testing.expect(!enabled(null));
    try std.testing.expect(!enabled("true"));
    try std.testing.expect(!enabled(""));
}
