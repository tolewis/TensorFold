//! WP6-8 host module: the standalone SM120 DSMEM-cluster GDN decode superkernel (`fn_gdn_decode_cluster_sm120`).
//! One launch replaces a decode round's fn_gdn_front_log + fn_shift_window + fn_gdn_rows_late + fn_gdn_norm.
//! Grid (SUP = 8, V_SPLITS = 4, 1) = 32 CTAs on 128 threads, cluster (1, 4, 1): one key-head pair's 4 DV
//! slices; the fresh rows' normalized q/k are shared DSMEM-wise, so there is no CS read/update race and no
//! grid-wide barrier. Bit-exact with Wave 5's decode math (verifies in cuda_gdn_decode_test.zig).
const std = @import("std");

pub const symbol: [:0]const u8 = "fn_gdn_decode_cluster_sm120";
pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_GDN_DECODE_FUSE";

/// True with `raw` enabling the decode fuse; default false (clean A/B like TF_FLASHNEXT_GDN_VSPLIT).
pub fn enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, s, " \t\r\n"), "1");
}

/// Read TF_FLASHNEXT_GDN_DECODE_FUSE from the process environment.
pub fn enabledEnv() bool {
    const raw = std.c.getenv(env_flag) orelse return false;
    return enabled(std.mem.span(raw));
}

/// Launch grid for fn_gdn_decode_cluster_sm120: (8 pair slots, 4 DV slices, 1).
pub fn grid() [3]u32 {
    return .{ 8, 4, 1 };
}
