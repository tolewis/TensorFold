//! Launch geometry of the fast Q4-G32 prefill kernels (`XPU_FAST_PREFILL=1`, zig/kernels/xpu/flashnext/fn_prefill_fast.cl)
//! for rows > 16. The constants mirror the kernel's work-group macros (RB_WIDE, RB_MOE, PF_KC, QMM_T ... SH_CT).
//! Each sub-group owns 64 rows (32 for the routed MoE) x 16 columns of one packed weight tile and keeps its sums in
//! registers over the whole K loop, so a row gets the same bits in a prompt chunk of any size.
//! xpu_prefill_test.zig checks the geometry and mirrors the kernel math on the CPU.

/// Rows of one work-group tile of the row-tiled kernels (RB_WIDE = 8 DPAS blocks of 8).
pub const tile_rows: usize = 64;
/// Rows of one routed MoE tile (RB_MOE = 4 DPAS blocks of 8): one EXP_GRP entry holds at most 32 pairs.
pub const moe_rows: usize = 32;
/// K groups staged in SLM per chunk (PF_KC). Every chunk has this many groups (zero rows past the last group).
pub const chunk_groups: usize = 2;
/// qmm L2 swizzle: row tiles per band (QMM_SWZ).
pub const qmm_swizzle: usize = 8;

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

/// The (column work-group, row tile) that qmm work-group (gx, gy) of an (nx, ny) grid computes (qmm_tile):
/// work-groups launch in x-major order and bands of qmm_swizzle row tiles walk the column work-groups, so the
/// work-groups in flight share weight tiles in L2. A bijection of the grid.
pub const QmmTile = struct { col: usize, row: usize };

pub fn qmmTile(nx: usize, ny: usize, gx: usize, gy: usize) QmmTile {
    const id = gy * nx + gx;
    const band = id / (qmm_swizzle * nx);
    const rows = @min(qmm_swizzle, ny - band * qmm_swizzle);
    const in = id - band * qmm_swizzle * nx;
    return .{ .col = in / rows, .row = band * qmm_swizzle + in % rows };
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

/// Rows of one tile (sub-group sums: tileRows / 8 DPAS blocks).
pub fn tileRows(kernel: Kernel) usize {
    return switch (kernel) {
        .moe_up, .moe_down => moe_rows,
        else => tile_rows,
    };
}

/// Sub-groups of one work-group (each owns one tileRows x 16 tile).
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

/// SLM bytes of one work-group (ocloc slm_size): two BF16 A chunks of tileRows rows, two f32 row-sum chunks of 64
/// rows, and for the routed gate/up its 32 gathered row ids. The epilogue exchanges reuse the A chunks.
pub fn slmBytes(kernel: Kernel) usize {
    const a_chunks = 2 * chunk_groups * 32 * tileRows(kernel) * 2;
    const xs_chunks = 2 * chunk_groups * tile_rows * 4;
    const ids: usize = if (kernel == .moe_up) moe_rows * 4 else 0;
    return a_chunks + xs_chunks + ids;
}

/// SLM bytes of an epilogue exchange, which must fit the A chunks it reuses: hc_upmix streams 1..3 hand BF16 terms
/// of every column tile to stream 0 (both chunks); the gate/up kernels hand BF16 up values of every column tile to
/// the gate sub-groups (the chunk the last K chunk did not use).
pub fn exchangeBytes(kernel: Kernel) usize {
    return switch (kernel) {
        .hc_upmix => hc_upmix_tiles * 3 * tile_rows * 16 * 2,
        .sh_up => sh_up_tiles * tile_rows * 16 * 2,
        .moe_up => moe_up_tiles * moe_rows * 16 * 2,
        else => 0,
    };
}

/// A chunks an exchange may use: both for hc_upmix (after a work-group barrier), else the free one.
pub fn exchangeRoom(kernel: Kernel) usize {
    const chunk = chunk_groups * 32 * tileRows(kernel) * 2;
    return if (kernel == .hc_upmix) 2 * chunk else chunk;
}
