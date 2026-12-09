//! Launch geometry of the fast Q4-G32 prefill kernels (`XPU_FAST_PREFILL=1|2`, zig/kernels/xpu/flashnext/fn_prefill_fast.cl,
//! 256 GRF) for rows > 16. The constants mirror the kernel's work-group macros (RB_WIDE, PF_KC, QMM_T ... SH_CT).
//! Mode 1 (BF16): each sub-group owns 64 rows x 16 columns of one packed weight tile and keeps its sums in registers
//! over the whole K loop, so a row gets the same bits in a prompt chunk of any size. Both modes group the routed MoE
//! in 64-pair expert tiles (fn_moe_compact64) over pair rows gathered once a layer, with BF16 routed down outputs.
//! Mode 2 (W4A8): every Q4 GEMM quantizes its activation per row and 32-K group to int8 (fn_act_q8_g32) and runs the
//! int8 DPAS on the centered weight nibbles (W8Layout places the quantized activations).
//! xpu_prefill_test.zig checks the geometry and mirrors the kernel math on the CPU.
const std = @import("std");

/// XPU_FAST_PREFILL: 0 stock kernels, 1 fast BF16 kernels, 2 per-group W4A8 int8 kernels (rows > 16).
pub const Mode = enum(u32) {
    off = 0,
    bf16 = 1,
    w4a8 = 2,

    pub fn fromInt(v: u32) Mode {
        return switch (v) {
            1 => .bf16,
            2 => .w4a8,
            else => .off,
        };
    }

    /// The startup banner name: "ref" (stock), "bf16" or "w4a8".
    pub fn name(m: Mode) []const u8 {
        return switch (m) {
            .off => "ref",
            .bf16 => "bf16",
            .w4a8 => "w4a8",
        };
    }
};

/// Rows of one work-group tile of the row-tiled kernels (RB_WIDE = 8 DPAS blocks of 8).
pub const tile_rows: usize = 64;
/// Pairs of one routed MoE tile: one EXP_GRP64 entry of fn_moe_compact64 holds at most 64 pairs (RB_WIDE blocks).
pub const moe_rows: usize = 64;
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

/// Expert-grouped MoE work-groups along y: a bound on the 64-pair EXP_GRP64 entries of fn_moe_compact64. P pairs over
/// the experts take sum ceil(c_e / 64) <= (experts with pairs) + P / 64 tiles, and at most P.
pub fn moeGroups(rows: usize, topk: usize, local_e: usize) u32 {
    const pairs = rows * @min(topk, local_e);
    return @intCast(@min(pairs, local_e + pairs / moe_rows));
}

/// Pair-row work-groups of fn_moe_gather_bf16 / fn_moe_gather_q8 (they skip pairs past N_ACT[1]).
pub fn moePairs(rows: usize, topk: usize, local_e: usize) u32 {
    return @intCast(rows * @min(topk, local_e));
}

/// fn_moe_compact64 EXP_GRP64 entry: expert le << 23 | pairs m (1..64) << 16 | first pair p0.
pub fn expGrp64(le: usize, m: usize, p0: usize) u32 {
    return @intCast((le << 23) | (m << 16) | p0);
}

/// fn_moe_combine_bf16: grid (dims / 256, rows), WG 64.
pub const wg_combine: u32 = 64;
pub const wg_compact: u32 = 256;
pub const wg_gather_bf16: u32 = 64;
pub const wg_gather_q8: u32 = 128;

// ---- XPU_FAST_PREFILL=2: W4A8 ----

/// fn_act_q8_g32: WG 16, grid (ceil(K / 512), ceil(rows / 8)).
pub const wg_act_q8: u32 = 16;
/// fn_qmm_*_w4a8: 2 x 4 sub-groups (128 rows x 128 columns) for rows > 64, 1 x 4 (64 x 128) for 17..64 rows.
pub const wg_qmm_w8: u32 = 128;
pub const wg_qmm_w8_64: u32 = 64;
/// fn_hc_upmix_w4a8, fn_moe_up_w4a8, fn_moe_down_w4a8, fn_moe_sh_up_w4a8: 8 sub-groups.
pub const wg_w8: u32 = 128;

pub fn actQ8X(k: usize) u32 {
    return @intCast((k / 32 + 15) / 16);
}

pub fn actQ8Y(rows: usize) u32 {
    return @intCast((rows + 7) / 8);
}

/// Rows of one qmm W4A8 work-group: 128 above 64 rows, else 64 (the _64 kernels).
pub fn qmmW8Rows(rows: usize) usize {
    return if (rows > 64) 128 else 64;
}

pub fn qmmW8X(n: usize) u32 {
    return @intCast((n + 127) / 128);
}

pub fn qmmW8Y(rows: usize) u32 {
    const t = qmmW8Rows(rows);
    return @intCast((rows + t - 1) / t);
}

/// fn_hc_upmix_w4a8: 64 columns of D a work-group (hc.up.n = 4 D).
pub fn hcUpmixW8X(up_n: usize) u32 {
    return @intCast(up_n / 4 / 64);
}

/// fn_moe_up_w4a8 / fn_moe_sh_up_w4a8: 128 columns (4 groups of 32) a work-group.
pub fn moeUpW8X(n: usize) u32 {
    return @intCast((n + 127) / 128);
}

/// fn_moe_down_w4a8: 256 columns a work-group.
pub fn moeDownW8X(dims: usize) u32 {
    return @intCast(dims / 256);
}

/// Bytes of one quantized activation of `ms` rows and `k` columns (fn_prefill_fast.cl): XQ [ms][k] int8, XS [k/32][ms]
/// f32, XB [ceil(k/512)][4][ms][16] bf16. Each part starts 64-byte aligned when ms is a multiple of 64.
pub const Q8 = struct {
    ms: usize,
    k: usize,

    pub fn sOff(q: Q8) usize {
        return q.ms * q.k;
    }

    pub fn bOff(q: Q8) usize {
        return q.sOff() + q.k / 32 * q.ms * 4;
    }

    pub fn bytes(q: Q8) usize {
        return q.bOff() + (q.k / 32 + 15) / 16 * 4 * q.ms * 16 * 2;
    }
};

fn roundUp(x: usize, m: usize) usize {
    return (x + m - 1) / m * m;
}

/// Where XPU_FAST_PREFILL=2 keeps its quantized activations, as byte offsets in one base buffer:
///   gq: the gathered pair rows of the routed MoE (ms_p rows, K = dims), read by fn_moe_up_w4a8;
///   aq: the quantized routed SwiGLU (ms_p rows, K = moe_w), written by fn_moe_up_w4a8, read by fn_moe_down_w4a8;
///   dq: the dense rows (ms_d rows, K up to k_max = wide) of every other W4A8 GEMM.
/// The base is the rank's moe_down buffer when everything fits next to the BF16 routed outputs (MOE_DOWN, the first
/// 2 P dims bytes, which only gq overlaps: gq is dead before fn_moe_down_w4a8 writes them), else its own buffer.
/// ms_p covers the 64 rows a pair tile reads from any first pair below P; ms_d the 64-row tiles of chunk_cap rows.
pub const W8Layout = struct {
    ms_p: usize,
    ms_d: usize,
    k_max: usize,
    gq: Q8,
    aq: Q8,
    dq: Q8,
    gq_off: usize,
    aq_off: usize,
    dq_off: usize,
    total: usize,
    /// true: the base is the moe_down buffer; false: a buffer of `total` bytes.
    shared: bool,

    pub fn init(dims: usize, moe_w: usize, wide: usize, topk: usize, chunk_cap: usize, moe_down_bytes: usize) W8Layout {
        return initDown(dims, moe_w, wide, topk, chunk_cap, moe_down_bytes, 2);
    }

    /// `down_elem` is the element size of the routed down output the image writes into the moe_down region: 2 for the
    /// BF16 MOE_DOWN of the stock image, 4 for the FP32 MOE_DOWN of the FN_MOE_ISHARD > 1 image. The region must hold
    /// the whole routed down output, so the quantized activations start after it.
    pub fn initDown(dims: usize, moe_w: usize, wide: usize, topk: usize, chunk_cap: usize, moe_down_bytes: usize, down_elem: usize) W8Layout {
        const pairs = chunk_cap * topk;
        const ms_p = roundUp(pairs, 64) + 64;
        const ms_d = roundUp(chunk_cap, 64);
        const gq: Q8 = .{ .ms = ms_p, .k = dims };
        const aq: Q8 = .{ .ms = ms_p, .k = moe_w };
        const dq: Q8 = .{ .ms = ms_d, .k = wide };
        const md = pairs * dims * down_elem; // MOE_DOWN: BF16 (2) or FP32 (4)
        const aq_sh = roundUp(@max(md, gq.bytes()), 64);
        const dq_sh = aq_sh + aq.bytes();
        const total_sh = dq_sh + dq.bytes();
        if (total_sh <= moe_down_bytes) {
            return .{ .ms_p = ms_p, .ms_d = ms_d, .k_max = wide, .gq = gq, .aq = aq, .dq = dq, .gq_off = 0, .aq_off = aq_sh, .dq_off = dq_sh, .total = total_sh, .shared = true };
        }
        const aq_own = gq.bytes();
        const dq_own = aq_own + aq.bytes();
        return .{ .ms_p = ms_p, .ms_d = ms_d, .k_max = wide, .gq = gq, .aq = aq, .dq = dq, .gq_off = 0, .aq_off = aq_own, .dq_off = dq_own, .total = dq_own + dq.bytes(), .shared = false };
    }

    /// Whether a W4A8 GEMM of `rows` x `k` fits the dense scratch (else the BF16 fast kernel runs).
    pub fn denseFits(l: W8Layout, rows: usize, k: usize) bool {
        return rows <= l.ms_d and k <= l.k_max and k >= 64 and k % 32 == 0;
    }
};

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

/// SLM bytes of one BF16 work-group (ocloc slm_size): two BF16 A chunks of tileRows rows and two f32 row-sum chunks
/// of 64 rows. The epilogue exchanges reuse the A chunks. The W4A8 GEMMs use no SLM.
pub fn slmBytes(kernel: Kernel) usize {
    const a_chunks = 2 * chunk_groups * 32 * tileRows(kernel) * 2;
    const xs_chunks = 2 * chunk_groups * tile_rows * 4;
    return a_chunks + xs_chunks;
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

// ---- XPU_PREFILL_V2=1 (with XPU_FAST_PREFILL=2): wider W4A8 tiles and quantizing epilogues ----
//
// Every v2 kernel runs the per-element math of its v1 kernel (W8_BIAS, then W8_KLOOP in ascending groups), so each
// output keeps its bits; the fused epilogues write the int8 activation of the next GEMM exactly like fn_act_q8_g32.

/// fn_qmm_*_w4a8_v2: 4 M x 8 N sub-groups of 64 rows x 32 columns, 256 x 256 a work-group.
pub const wg_qmm_v2: u32 = 512;
pub const qmm_v2_tile: usize = 256;
/// Column work-groups per L2 swizzle panel (QMM2_PANEL).
pub const qmm_v2_panel: usize = 8;

/// The v2 linear runs for at least one full 256 x 256 tile; smaller GEMMs stay on fn_qmm_*_w4a8.
pub fn qmmV2(rows: usize, n: usize) bool {
    return rows >= qmm_v2_tile and n >= qmm_v2_tile;
}

pub fn qmmV2X(n: usize) u32 {
    return @intCast((n + qmm_v2_tile - 1) / qmm_v2_tile);
}

pub fn qmmV2Y(rows: usize) u32 {
    return @intCast((rows + qmm_v2_tile - 1) / qmm_v2_tile);
}

/// The (column work-group, row tile) of qmm v2 work-group (gx, gy) of an (nx, ny) grid (qmm2_tile): panels of
/// qmm_v2_panel column work-groups walk the row tiles, so the weights of a panel stay in L2. A bijection of the grid.
pub fn qmmV2Tile(nx: usize, ny: usize, gx: usize, gy: usize) QmmTile {
    const lin = gy * nx + gx;
    const per = qmm_v2_panel * ny;
    const panel = lin / per;
    const rem = lin - panel * per;
    const first = panel * qmm_v2_panel;
    const pw = @min(qmm_v2_panel, nx - first);
    const y = rem / pw;
    return .{ .col = first + (rem - y * pw), .row = y };
}

// WP-K14d V3 QMM4 tile: each mode is (width, height) of one work-group tile, in columns / rows.

/// Mode 1 (256x128): 256 columns x 128 rows.
pub fn qmmV3Tile1X(n: usize) u32 { return @intCast((n + 255) / 256); }
pub fn qmmV3Tile1Y(rows: usize) u32 { return @intCast((rows + 127) / 128); }

/// Qmm4 mode gate: mode R requires the tile to fit. Mode 1 (256x128): rows >= 128, N >= 256.
// Mode 2 (128x256): rows >= 128 (fall back to mode 1 if rows < 128). Mode 3 (128x128): rows >= 128 and N >= 256.
pub fn qmmV3Fits(mode: u32, rows: usize, n: usize) bool {
    return switch (mode) {
        1 => rows >= 128 and n >= 256,
        2 => rows >= 128 and n >= 256,
        3 => rows >= 128 and n >= 256,
        else => false,
    };
}

/// Tile grid helpers for direct-build kernels: dimensions of one work-group per mode.
pub fn qmmV3TileX(mode: u32, n: usize) u32 {
    return switch (mode) {
        1 => @intCast((n + 255) / 256),
        2 => @intCast((n + 127) / 128),
        3 => @intCast((n + 127) / 128),
        else => 0,
    };
}
pub fn qmmV3TileY(mode: u32, rows: usize) u32 {
    return switch (mode) {
        1 => @intCast((rows + 127) / 128),
        2 => @intCast((rows + 127) / 128),
        3 => @intCast((rows + 127) / 128),
        else => 0,
    };
}

pub const Qmm4Mode = struct {
    pub fn fits(mode: u32, rows: usize, n: usize) bool { return qmmV3Fits(mode, rows, n); }
    pub fn fromMode(mode: u32) u32 { return mode; }
    pub fn tileX(mode: u32, n: usize) u32 { return qmmV3TileX(mode, n); }
    pub fn tileY(mode: u32, rows: usize) u32 { return qmmV3TileY(mode, rows); }
};

/// qmm_v2_panel column work-groups walk the row tiles, so the weights of a panel stay in L2. A bijection of the grid.

pub fn wgHcDownV2(low: usize) u32 {
    return @intCast(16 * hcDownV2Tiles(low));
}

/// fn_hc_upmix_w4a8_v2: the tiles of fn_hc_upmix_w4a8 (grid hcUpmixW8X x rowTiles) and an 8 KiB SLM row swap.
pub const wg_hc_upmix_v2: u32 = 128;

/// fn_moe_up_w4a8_v2 32-column groups a work-group (MU2_CG): every group of a 35B expert (16, or 8 with
/// XPU_MOE_ISHARD), half of a 125B one (10 of 20).
pub fn moeUpV2Groups(moe_w: usize) usize {
    const g = moe_w / 32;
    return if (g <= 16) g else g / 2;
}

pub fn wgMoeUpV2(moe_w: usize) u32 {
    return @intCast(32 * moeUpV2Groups(moe_w));
}

pub fn moeUpV2X(moe_w: usize) u32 {
    return @intCast(moe_w / 32 / moeUpV2Groups(moe_w));
}

/// fn_moe_down_w4a8_v2: two EXP_GRP64 entries (2 x 8 sub-groups) a work-group, 256 columns.
pub const wg_moe_down_v2: u32 = 256;

pub fn moeDownV2Y(groups: u32) u32 {
    return (groups + 1) / 2;
}

/// fn_moe_combine_inv_bf16: 8 columns a thread, grid (dims / 512, rows), WG 64.
pub const wg_combine_inv: u32 = 64;

pub fn combineInvX(dims: usize) u32 {
    return @intCast(dims / 512);
}

/// fn_hc_writeback_norm_pre4(_q8): 4 rows a work-group, grid (4 streams, ceil(rows / 4)), WG 256.
pub const hc_pre4_rows: usize = 4;
pub const wg_hc_pre4: u32 = 256;

pub fn hcPre4Y(rows: usize) u32 {
    return @intCast((rows + hc_pre4_rows - 1) / hc_pre4_rows);
}

/// Rows of one GDN prefill sub-range (gdnRank): front, chunk prep, chunk scan and norm run on 512 rows at a time, so
/// the W, U and QKc scratch of a sub-range (about 20 MiB on the 35B at TP 1) stays in L2 from prep to scan. A
/// multiple of the 64-row chunk, so the chunks of the sub-ranges are the chunks of the whole prompt chunk.
pub const gdn_sub_rows: usize = 512;

/// The sub-ranges of a `rows`-row GDN prefill: [start, start + len) for start = 0, sub, 2 sub, ...
pub fn gdnSubCount(rows: usize) usize {
    return (rows + gdn_sub_rows - 1) / gdn_sub_rows;
}

/// The chunk scratch rows of the v2 GDN prefill: one sub-range.
pub fn gdnScratchRows(chunk_cap: usize) usize {
    return @min(chunk_cap, gdn_sub_rows);
}

/// The v2 quantized activations, in one buffer of `total` bytes next to the W8Layout scratch:
///   aq: the quantized ACT of fn_hc_down_w4a8_v2 (ms_d rows, K = low), read by fn_hc_upmix_w4a8_v2;
///   mq: the quantized MIXED of fn_hc_upmix_w4a8_v2 (ms_d rows, K = dims), read by the next mixer projection or the
///       MoE; it also holds the quantized shared SwiGLU (K = sh_w) when the MoE input came from W8Layout.dq.
/// The XB parts start 64-byte aligned (ms_d is a multiple of 64).
pub const V2Layout = struct {
    ms_d: usize,
    aq: Q8,
    aq_off: usize,
    /// K of the quantized MIXED (dims).
    mq_k: usize,
    mq_off: usize,
    mq_bytes: usize,
    total: usize,

    pub fn init(dims: usize, low: usize, sh_w: usize, chunk_cap: usize) V2Layout {
        const ms_d = roundUp(chunk_cap, 64);
        const aq: Q8 = .{ .ms = ms_d, .k = low };
        const mq_off = roundUp(aq.bytes(), 64);
        const mq_bytes = @max((Q8{ .ms = ms_d, .k = dims }).bytes(), (Q8{ .ms = ms_d, .k = @max(sh_w, 32) }).bytes());
        return .{ .ms_d = ms_d, .aq = aq, .aq_off = 0, .mq_k = dims, .mq_off = mq_off, .mq_bytes = mq_bytes, .total = mq_off + mq_bytes };
    }

    /// The mq region as a quantized activation of `k` columns (dims for MIXED, sh_w for the shared SwiGLU).
    pub fn mq(l: V2Layout, k: usize) Q8 {
        return .{ .ms = l.ms_d, .k = k };
    }
};
