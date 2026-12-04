//! Launch geometry of the fast Q4-G32 kernels (`XPU_FAST_Q4=1`, zig/kernels/xpu/flashnext/fn_q4_fast.cl) for 1..16 rows.
//! The split-K constants mirror the kernel's partition macros (HCD_KS ... MD_KS). xpu_q4fast_test.zig checks them
//! against both model shapes. Rows above `max_rows` stay on the stock wide kernels.
const std = @import("std");

/// The most rows one fast launch takes (the multi-row kernels hold rows 0-7 and 8-15 in two DPAS tiles).
pub const max_rows: usize = 16;

/// Sub-groups that split K for one 16-column output tile, per projection.
pub const hc_down_ks: usize = 32;
pub const hc_upmix_ks: usize = 2; // per stream; 4 streams in one work-group
pub const sh_up_ks: usize = 16; // per gate and per up
pub const router_ks: usize = 32;
pub const moe_up_ks: usize = 8; // per gate and per up
pub const moe_down_ks: usize = 4;

/// Work-group sizes (work-items), equal to each kernel's reqd_work_group_size.
pub const wg_hc_down: u32 = 16 * hc_down_ks;
pub const wg_hc_upmix: u32 = 16 * 4 * hc_upmix_ks;
pub const wg_sh_up: u32 = 16 * 2 * sh_up_ks;
pub const wg_router: u32 = 16 * router_ks;
pub const wg_qmv: u32 = 128;
pub const wg_moe_up: u32 = 16 * 2 * moe_up_ks;
pub const wg_moe_down: u32 = 16 * moe_down_ks;

/// Sub-groups that fill the B70 at 128 registers a thread (32 Xe-cores x 8 vector engines x 8 threads).
pub const target_subgroups: usize = 2048;

/// The kernel's load batch QB: groups a sub-group loads before its math (4 on 35B, 5 on 125B).
pub fn batch(dims: usize) usize {
    return dims / 32 / 16;
}

pub fn hcDownTiles(n_down: usize) u32 {
    return @intCast((n_down + 15) / 16);
}

/// One work-group per 16-column tile of D; hc.up.n is 4 * D.
pub fn hcUpmixTiles(up_n: usize) u32 {
    return @intCast(up_n / 64);
}

pub fn shUpTiles(sh_w: usize) u32 {
    return @intCast(sh_w / 16);
}

/// Router columns: experts plus the shared-expert gate.
pub fn routerTiles(experts_n: usize) u32 {
    return @intCast((experts_n + 1 + 15) / 16);
}

/// 1-row MoE work-groups along y: one per active (row, expert) pair.
pub fn moePairs(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(rows * @min(topk, local_e));
}

/// Multi-row MoE work-groups along y: one per active expert (each expert has at most `rows` <= 16 pairs).
pub fn moeExperts(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(@min(rows * topk, local_e));
}

pub const Qmv = struct {
    /// K split: 1, 2, 4 or 8 sub-groups per tile (8 / ks tiles per work-group).
    ks: u32,
    /// Work-groups along x.
    x: u32,
};

/// Split-K of the generic linear from (K, N) only, so the 1-row and multi-row calls of one projection share it:
/// the smallest power of two up to 8 that reaches `target_subgroups`, keeping at least 2 groups per sub-group.
pub fn qmvPlan(k: usize, n: usize) Qmv {
    const groups = k / 32;
    const tiles = (n + 15) / 16;
    var ks: usize = 1;
    while (ks < 8 and tiles * ks < target_subgroups and groups % (ks * 2) == 0 and groups / (ks * 2) >= 2) ks *= 2;
    const per_wg = 8 / ks;
    return .{ .ks = @intCast(ks), .x = @intCast((tiles + per_wg - 1) / per_wg) };
}

pub const Kernel = enum { hc_down, hc_upmix, sh_up, router, qmv, moe_up, moe_down };

/// Shared local memory of one work-group (bytes): f32 partials [sub-groups][rows][16], plus the multi-row
/// routed gate/up's 32 row ids. Equal to the `slm_size` that ocloc reports for each kernel.
pub fn slmBytes(k: Kernel, multi: bool) usize {
    const subgroups: usize = switch (k) {
        .hc_down => hc_down_ks,
        .hc_upmix => 4 * hc_upmix_ks,
        .sh_up => 2 * sh_up_ks,
        .router => router_ks,
        .qmv => wg_qmv / 16,
        .moe_up => 2 * moe_up_ks,
        .moe_down => moe_down_ks,
    };
    const rows: usize = if (multi) max_rows else 1;
    const ids: usize = if (multi and k == .moe_up) 32 * 4 else 0;
    return subgroups * rows * 16 * 4 + ids;
}
