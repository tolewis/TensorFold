//! WP-3D + Wave 6e host module: 1-wave 32x4 bit-exact GDN prefill chain (`fn_gdn_chain_v8`, `TF_FLASHNEXT_GDN_VSPLIT=1`).
//! Grid (NV=32, V_SPLITS=4, 1) = 128 blocks (1 CTA/SM on 170-SM RTX 5090); 128 threads (4 warps) per block,
//! 78,848 B double-buffered 32-row cp.async.cg SMEM + o_smem float4 streaming flush, exact tree<4> (XOR 16,8,4,2,1) order (0 ULP).
const std = @import("std");

pub const nk: usize = 16;
pub const nv: usize = 32;
pub const dk: usize = 128;
pub const dv: usize = 128;
pub const v_splits: usize = 4;
pub const rows_per_blk: usize = dv / v_splits;
pub const steps: usize = 32;
pub const tpr: usize = 4;
pub const threads: u32 = @intCast(rows_per_blk * tpr);
pub const row_bytes: usize = 1168;
pub const stage_bytes: usize = steps * row_bytes;
pub const o_bytes: usize = steps * rows_per_blk * 4;
pub const smem_bytes: u32 = @intCast(2 * stage_bytes + o_bytes);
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

/// Launch grid for `fn_gdn_chain_v8`: (NV=32, V_SPLITS=4, 1) = 128 blocks.
pub fn grid() [3]u32 {
    return .{ @intCast(nv), @intCast(v_splits), 1 };
}
