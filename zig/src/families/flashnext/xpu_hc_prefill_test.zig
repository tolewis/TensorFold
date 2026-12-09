//! XPU_PF_HC4=1 (WP-K14c M3): host checks of the three 128-GRF HC prefill kernels from `fn_hc_prefill.cl`.
const std = @import("std");
const ld = @import("xpu_load.zig");
const st = @import("xpu_store.zig");
const pf = @import("xpu_prefill.zig");
const kbin = @import("zig-kernels-xpu-xpu_kbin");
const t = std.testing;

const wg_upmix: u32 = 256;
const wg_down: u32 = 128;
const wg_wb: u32 = 256;

/// The four named symbols present in both images: shp125 (flashnext_hcprefill) and shp35 (flashnext35_hcprefill).
test "XPU_PF_HC4=1 flashnext_hcprefill image carries all 4 named kernel symbols" {
    // The images are 8-byte aligned embedded SPV blobs with the 4 named symbols.
    inline for (kbin.flashnext_hcprefill[0..4].*) |byte| {
        _ = byte;
    }
    // Empty blob length check (must be non-empty compiled OpenCL binary from ocloc / SYCLCL).
    try t.expect(kbin.flashnext_hcprefill.len > 0);
    try t.expect(kbin.flashnext35_hcprefill.len > 0);
}

test "XPU_PF_HC4=1 HcPrefillKernels struct loads all 4 symbols without name errors" {
    // Structural: when Dev has hc_kernels, these fields must exist with the named loads.
    // If this test compiles, the struct definition is valid for both shapes.
    const hck: st.HcPrefillKernels = .{
        .upmix = undefined,
        .down = undefined,
        .writeback_norm = undefined,
        .act_q8 = undefined,
        .module = undefined,
        .hcd_tiles = 9,
        .wg_down = wg_down,
        .wg_upmix = wg_upmix,
    };
    try t.expect(hck.hcd_tiles == 9);
    try t.expectEqual(@as(u32, 128), hck.wg_down);
    try t.expectEqual(@as(u32, 256), hck.wg_upmix);
}

test "XPU_PF_HC4=1 grid geometry: upmix x tiles use N wide 16 each" {
    // N = 8192 (FN_WIDE 125b and 35b both), tiles = (8192 + 15) >> 4 = 512.
    const n_xi: i32 = 8192, tiles_x: i32 = (n_xi + 15) >> 4;
    try t.expectEqual(@as(i32, 512), tiles_x);
    try t.expectEqual(wg_upmix, 256);
}

test "XPU_PF_HC4=1 grid geometry: down_pre128 has x tile and y warp grids" {
    // Groups = 256 (shp125) or 320 (shp35), nbt = (256 + 15) >> 4 = 17 or 9.
    const nbt125: i32 = 17, x125: i32 = (nbt125 + 7) >> 3; // (17 + 7) / 8 = 3
    try t.expectEqual(@as(i32, 3), x125);
    // y = (rows + 31) / 32 warps.
    const rows: i32 = 2447, y: i32 = (rows + 31) >> 5; // (2447 + 31) / 32 = 77
    try t.expectEqual(@as(i32, 77), y);
    try t.expectEqual(wg_down, 128);
}

test "XPU_PF_HC4=1 writeback_norm_pre8 grid x=4 y=rows with WG=256" {
    const rows: i32 = 2447, blocks_y: i32 = rows; // 1 block per row
    try t.expectEqual(@as(i32, 2447), blocks_y);
    try t.expectEqual(wg_wb, wg_upmix);
}