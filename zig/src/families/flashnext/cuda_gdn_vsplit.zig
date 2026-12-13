//! WP-3D + Wave 6d host module: GQA-2x high-occupancy bit-exact GDN prefill chain (`fn_gdn_chain_v8`, `TF_FLASHNEXT_GDN_VSPLIT=1`).
//! Grid (NK=16, V_SPLITS=10, 1) = 160 blocks (1 CTA/SM on 170-SM RTX 5090); 416 threads (13 warps) per block,
//! 36,864 B double-buffered cp.async SMEM, exact tree<16> (XOR 16,8,4,2,1) order and cut0/cut1 state cuts (0 ULP).
const std = @import("std");

pub const nk: usize = 16;
pub const nv: usize = 32;
pub const dk: usize = 128;
pub const dv: usize = 128;
pub const v_splits: usize = 10;
pub const max_rows: usize = 13;
pub const heads_per_blk: usize = nv / nk;
pub const steps: usize = 16;
pub const tpr: usize = 16;
pub const threads: u32 = @intCast(heads_per_blk * max_rows * tpr);
pub const row_bytes: usize = 1152;
pub const stage_bytes: usize = steps * row_bytes;
pub const smem_bytes: u32 = @intCast(2 * stage_bytes);
pub const symbol: [:0]const u8 = "fn_gdn_chain_v8";
pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_GDN_VSPLIT";

/// True when `raw` enables the vsplit GDN chain ("1"); default false for clean A/B.
pub fn enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, s, " \t\r\n"), "1");
}

/// Read `TF_FLASHNEXT_GDN_VSPLIT` from the process environment.
pub fn enabledEnv() bool {
    const raw = std.c.getenv(env_flag) orelse return false;
    return enabled(std.mem.span(raw));
}

/// Launch grid for `fn_gdn_chain_v8`: (NK=16, V_SPLITS=10, 1) = 160 blocks.
pub fn grid() [3]u32 {
    return .{ @intCast(nk), @intCast(v_splits), 1 };
}
