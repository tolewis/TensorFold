//! Launch geometry of the fast Q4-G32 prefill kernels (`XPU_FAST_PREFILL=1`, zig/kernels/xpu/flashnext/fn_prefill_fast.cl)
//! for rows > 16. The constants mirror the kernel's work-group macros (PF_ROWS, QMM_T ... SH_CT). Each sub-group owns
//! 32 rows x 16 columns of one packed weight tile. Every projection keeps the K partition of its fn_q4_fast.cl
//! 1..16-row kernel (`partition`), so a row gets the same bits in a prompt chunk as in a verify window.
//! xpu_prefill_test.zig checks the geometry and mirrors the kernel math on the CPU.
const std = @import("std");
const q4f = @import("xpu_q4fast.zig");

/// Rows of one work-group tile (PF_ROWS: 4 DPAS blocks of 8).
pub const tile_rows: usize = 32;
/// K groups staged in SLM per chunk (PF_KC).
pub const chunk_groups: usize = 2;

/// Column tiles (sub-groups) per work-group, per kernel.
pub const qmm_tiles: usize = 8; // QMM_T
pub const hc_upmix_tiles: usize = 2; // HCU_CT, x 4 streams
pub const moe_up_tiles: usize = 4; // MU_CT, x {gate, up}
pub const moe_down_tiles: usize = 8; // MD_T
pub const sh_up_tiles: usize = 4; // SH_CT, x {gate, up}

/// Work-group sizes (work-items), equal to each kernel's reqd_work_group_size.
pub const wg_qmm: u32 = 16 * qmm_tiles;
pub const wg_hc_upmix: u32 = 16 * 4 * hc_upmix_tiles;
pub const wg_moe_up: u32 = 16 * 2 * moe_up_tiles;
pub const wg_moe_down: u32 = 16 * moe_down_tiles;
pub const wg_sh_up: u32 = 16 * 2 * sh_up_tiles;

/// hc_down column tiles per work-group (HCD_T): 3 work-groups cover N = low + 4 (6 tiles on 35B, 7 on 125B).
pub fn hcDownTilesPerWg(low: usize) usize {
    return (low / 16 + 1 + 2) / 3;
}

pub fn wgHcDown(low: usize) u32 {
    return @intCast(16 * hcDownTilesPerWg(low));
}

/// Work-groups along y for the row-tiled kernels (all but the expert-grouped MoE).
pub fn rowTiles(rows: usize) u32 {
    return @intCast((rows + tile_rows - 1) / tile_rows);
}

pub fn qmmX(n: usize) u32 {
    return @intCast(((n + 15) / 16 + qmm_tiles - 1) / qmm_tiles);
}

/// `per_wg`: hcDownTilesPerWg(low) of the image (PrefillFastKernels.hcd_tiles).
pub fn hcDownX(n_down: usize, per_wg: usize) u32 {
    return @intCast(((n_down + 15) / 16 + per_wg - 1) / per_wg);
}

/// hc.up.n is 4 * D: one work-group per hc_upmix_tiles 16-column tiles of D.
pub fn hcUpmixX(up_n: usize) u32 {
    return @intCast(up_n / 64 / hc_upmix_tiles);
}

pub fn moeUpX(moe_w: usize) u32 {
    return @intCast(moe_w / 16 / moe_up_tiles);
}

pub fn moeDownX(dims: usize) u32 {
    return @intCast(dims / 16 / moe_down_tiles);
}

pub fn shUpX(sh_w: usize) u32 {
    return @intCast((sh_w / 16 + sh_up_tiles - 1) / sh_up_tiles);
}

/// Expert-grouped MoE work-groups along y: the stock bound on fn_moe_compact's 32-pair EXP_GRP entries.
pub fn moeGroups(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(@min(rows * topk, local_e + (rows * topk) / 32));
}

pub const Kernel = enum { qmm, hc_down, hc_upmix, moe_up, moe_down, sh_up };

/// Groups per K partition (the partial restarts and folds left after each), equal to fn_q4_fast.cl's split:
/// hc_down 32 parts, hc_upmix 2 per stream, shared gate/up 16, routed gate/up 8, routed down 4, qmm `qmvPlan(k, n).ks`.
pub fn partition(kernel: Kernel, k: usize, n: usize) usize {
    const groups = k / 32;
    const parts: usize = switch (kernel) {
        .qmm => q4f.qmvPlan(k, n).ks,
        .hc_down => q4f.hc_down_ks,
        .hc_upmix => q4f.hc_upmix_ks,
        .sh_up => q4f.sh_up_ks,
        .moe_up => q4f.moe_up_ks,
        .moe_down => q4f.moe_down_ks,
    };
    return groups / parts;
}

/// Sub-groups of one work-group (each owns one 32 x 16 tile).
pub fn subGroups(kernel: Kernel, low: usize) usize {
    return switch (kernel) {
        .qmm => qmm_tiles,
        .hc_down => hcDownTilesPerWg(low),
        .hc_upmix => 4 * hc_upmix_tiles,
        .moe_up => 2 * moe_up_tiles,
        .moe_down => moe_down_tiles,
        .sh_up => 2 * sh_up_tiles,
    };
}

/// SLM bytes of one work-group (ocloc slm_size): two BF16 A chunks, two f32 row-sum chunks, the 32 x 16 f32 folded
/// sums of every sub-group, and for the routed gate/up its 32 gathered row ids.
pub fn slmBytes(kernel: Kernel, low: usize) usize {
    const a_chunks = 2 * chunk_groups * 32 * tile_rows * 2;
    const xs_chunks = 2 * chunk_groups * tile_rows * 4;
    const sums = subGroups(kernel, low) * tile_rows * 16 * 4;
    const ids: usize = if (kernel == .moe_up) tile_rows * 4 else 0;
    return a_chunks + xs_chunks + sums + ids;
}
