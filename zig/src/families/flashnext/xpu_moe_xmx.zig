//! DCBD Stage 4: Layer MoE Xe2 XMX `dpas` launch geometry & CPU parity reference (`XPU_MOE_XMX_DPAS=1`,
//! `zig/kernels/xpu/flashnext/fn_moe_xmx_dpas.cl`) for 1..48 rows (decode, verify, DDTree, and multi-slot).
//!
//! Mirrors the partition constants of `fn_q4_fast.cl` (`MU_KS = 8`, `SH_KS = 16`, `MD_KS = 4 / ishard`, `sh_ks =
//! q4f.qmvPlan(sh_k, D).ks`) so every output matches `XPU_FAST_Q4=1` / `XPU_FUSE_STEP=1` bit-for-bit across
//! R = 1..48 while sharing activation loads and `xs = dpas(X, ONES)` across gate and up with 0 B register spill.
const std = @import("std");
const q4f = @import("xpu_q4fast.zig");

/// Maximum rows handled by `fn_moe_xmx_dpas.cl` (covers decode R=1, verify/DDTree R=2..16, multi-slot R=2..48).
pub const max_rows: usize = 48;

/// Independent SIMD16 sub-groups (16-col output tiles) per work-group for `fn_moe_xmx_down_all`.
pub const tiles_per_wg: usize = 4;

/// Work-group sizes (work-items), matching each kernel's `reqd_work_group_size`.
pub const wg_up_1: u32 = 128; // MU_KS = 8 sub-groups (8-way split-K at R = 1, 2 KiB SLM)
pub const wg_up: u32 = 128; // MU_KS = 8 sub-groups (8-way split-K at R = 2..48, 8 KiB SLM = 100% B70 occupancy)
pub const wg_down: u32 = 64; // 4 sub-groups = 4 N-tiles, 0 B SLM, 0 barriers

/// True when `XPU_MOE_XMX_DPAS=1` takes the MoE gate+up+SwiGLU and down projections for `rows`.
pub fn active(rows: usize, enabled: bool) bool {
    return enabled and rows >= 1 and rows <= max_rows;
}

/// Grid X for `fn_moe_xmx_up_all_1` (R = 1): one work-group per 16-col tile of max(routed width, shared width).
pub fn up1GridX(local_moe_w: usize, sh_w: usize) u32 {
    return @intCast(@max(local_moe_w, sh_w) / 16);
}

/// Grid Y for `fn_moe_xmx_up_all_1` (R = 1): routed pairs plus 1 optional shared-expert slot.
pub fn up1GridY(rows: usize, topk: usize, local_e: usize, has_sh: bool) u32 {
    return q4f.moePairs(rows, topk, local_e) + @as(u32, @intFromBool(has_sh));
}

/// Grid X for `fn_moe_xmx_up_all` (R = 2..48): one 8-way split-K work-group per 16-col tile of max(routed, shared).
pub fn upGridX(local_moe_w: usize, sh_w: usize) u32 {
    return @intCast(@max(local_moe_w, sh_w) / 16);
}

/// Grid X for `fn_moe_xmx_down_all` (R = 1..48): ceil((dims / 16) / 4) work-groups of 4 N-tiles each.
pub fn downGridX(dims: usize) u32 {
    const tiles = dims / 16;
    return @intCast((tiles + tiles_per_wg - 1) / tiles_per_wg);
}

/// Upper bound on active `EXP_GRP` entries for `rows` rows.
/// For R <= 16, each active expert holds <= 16 pairs (1 group per active expert).
/// For R = 17..48, `fn_moe_compact` splits experts with > 32 pairs into chunks of <= 32 pairs.
pub fn maxGroups(rows: usize, topk: usize, local_e: usize) u32 {
    if (rows <= q4f.max_rows) return q4f.moeExperts(rows, topk, local_e);
    const pairs = rows * @min(topk, local_e);
    return @intCast(@min(pairs, local_e + pairs / 32));
}

/// Grid Y for `fn_moe_xmx_up_all` (R = 2..48) and `fn_moe_xmx_down_all` (R = 1..48): `maxGroups + has_sh`.
pub fn gridY(rows: usize, topk: usize, local_e: usize, has_sh: bool) u32 {
    return maxGroups(rows, topk, local_e) + @as(u32, @intFromBool(has_sh));
}

/// SLM bytes declared per work-group by each kernel (matches `.ze_info` `slm_size`).
pub const slm_up_1: usize = 2 * q4f.sh_up_ks * 16 * 4; // 2048 B
pub const slm_up: usize = 2 * q4f.moe_up_ks * 8 * 16 * 4; // 8192 B (16 WGs/Xe-core = 100% B70 occupancy)
pub const slm_down: usize = 0;

// ---- Bit-exact CPU mirrors for host verification (no GPU required) ----

pub fn toBf(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    return @truncate((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

pub fn bfVal(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn rbf(f: f32) f32 {
    return bfVal(toBf(f));
}

pub fn bsilu(x: f32) f32 {
    return rbf(x / (1.0 + @exp(-x)));
}

pub fn swiglu(g: f32, u: f32) u16 {
    return toBf(bsilu(rbf(g)) * rbf(u));
}

/// Packed Q4-G32 matrix in TensorFold's 16-column DPAS tile layout:
/// `w`: `[tiles, groups, 64]` u32 (`intel_sub_group_block_read4(W + tg * 64)` -> word `p` of lane `l` is `w[tg*64 + p*16 + l]`)
/// `s`, `b`: `[tiles, groups, 16]` bf16 (`s[tg*16 + l]`, `b[tg*16 + l]`).
pub const PackedQ4 = struct {
    w: []const u32,
    s: []const u16,
    b: []const u16,
    groups: usize,
};

fn q4Pair(w: u32, p: u5) u32 {
    const byte = w >> (8 * p);
    return ((byte & 0x0F) | ((byte & 0xF0) << 12)) | 0x43004300;
}

/// Exact mirror of one K-group inside `xmx_gu_chunk*` / `xmx_down_chunk*` and `q4_run1` / `Q4_RUN_MR`:
/// magic-bias BF16 unpack `(128 + q)`, two k=16 BF16 DPAS accumulations (`xs`, `d`), then
/// `q = fma(xs, fma(-128, sc, bi), fma(d, sc, q))`.
pub fn q4GroupStep(x_row: []const u16, mat: PackedQ4, tgb: usize, g: usize, lane: usize, q_in: f32) f32 {
    const tg = tgb + g;
    const sc = bfVal(mat.s[tg * 16 + lane]);
    const bi = bfVal(mat.b[tg * 16 + lane]);
    const ba = @mulAdd(f32, -128.0, sc, bi);
    const k0 = g * 32;
    var xs0: f32 = 0;
    var d0: f32 = 0;
    for (0..16) |k| {
        const a = bfVal(x_row[k0 + k]);
        const word = mat.w[tg * 64 + (k / 8) * 16 + lane];
        const pair = q4Pair(word, @intCast((k % 8) / 2));
        const half: u16 = @truncate(if (k % 2 == 0) pair else pair >> 16);
        xs0 += a;
        d0 += a * bfVal(half);
    }
    var xs = xs0;
    var d = d0;
    for (16..32) |k| {
        const a = bfVal(x_row[k0 + k]);
        const word = mat.w[tg * 64 + (k / 8) * 16 + lane];
        const pair = q4Pair(word, @intCast((k % 8) / 2));
        const half: u16 = @truncate(if (k % 2 == 0) pair else pair >> 16);
        xs += a;
        d += a * bfVal(half);
    }
    return @mulAdd(f32, xs, ba, @mulAdd(f32, d, sc, q_in));
}

/// Chunked left-fold Q4-G32 dot matching both `fn_q4_fast.cl` (`fold` over `ks` chunks) and `fn_moe_xmx_dpas.cl`.
pub fn cpuQ4ChunkedDot(x_row: []const u16, mat: PackedQ4, tgb: usize, ks: usize, lane: usize) f32 {
    std.debug.assert(mat.groups % ks == 0);
    const gps = mat.groups / ks;
    var tot: f32 = 0;
    for (0..ks) |c| {
        var q: f32 = 0;
        for (0..gps) |j| {
            q = q4GroupStep(x_row, mat, tgb, c * gps + j, lane, q);
        }
        tot = if (c == 0) q else tot + q;
    }
    return tot;
}

/// CPU mirror of `fn_moe_xmx_up_all_1` (R = 1) and `fn_moe_xmx_up_all` (R = 1..48):
/// computes routed `moe_act` (via `exp_grp` / `active`, `MU_KS = 8`) and optional shared `sh_act` (`SH_KS = 16`).
pub fn cpuXmxUpAllRef(
    x: []const u16,
    d_model: usize,
    active_buf: []const i32,
    exp_grp: []const i32,
    n_groups: usize,
    gate: PackedQ4,
    up: PackedQ4,
    moe_w: usize,
    moe_act: []u16,
    sh_gate: ?PackedQ4,
    sh_up: ?PackedQ4,
    sh_w: usize,
    sh_act: ?[]u16,
    rows: usize,
) void {
    const moe_tiles = moe_w / 16;
    const d_groups = d_model / 32;
    for (0..n_groups) |gi| {
        const grp: u32 = @bitCast(exp_grp[gi]);
        const le: usize = @intCast((grp >> 22) & 0x1FF);
        const m: usize = @intCast((grp >> 16) & 0x3F);
        const p0: usize = @intCast(grp & 0xFFFF);
        var j0: usize = 0;
        while (j0 < m) : (j0 += 8) {
            const mm = @min(8, m - j0);
            for (0..mm) |rr| {
                const pair = p0 + j0 + rr;
                const row_i: usize = @intCast((active_buf[pair] >> 14) & 0x3FFF);
                const x_row = x[row_i * d_model .. (row_i + 1) * d_model];
                for (0..moe_tiles) |nb| {
                    const tgb = (le * moe_tiles + nb) * d_groups;
                    for (0..16) |lane| {
                        const g_tot = cpuQ4ChunkedDot(x_row, gate, tgb, q4f.moe_up_ks, lane);
                        const u_tot = cpuQ4ChunkedDot(x_row, up, tgb, q4f.moe_up_ks, lane);
                        moe_act[pair * moe_w + nb * 16 + lane] = swiglu(g_tot, u_tot);
                    }
                }
            }
        }
    }
    if (sh_gate != null and sh_up != null and sh_act != null and sh_w > 0) {
        const sh_tiles = sh_w / 16;
        for (0..rows) |r| {
            const x_row = x[r * d_model .. (r + 1) * d_model];
            for (0..sh_tiles) |nb| {
                const tgb = nb * d_groups;
                for (0..16) |lane| {
                    const g_tot = cpuQ4ChunkedDot(x_row, sh_gate.?, tgb, q4f.sh_up_ks, lane);
                    const u_tot = cpuQ4ChunkedDot(x_row, sh_up.?, tgb, q4f.sh_up_ks, lane);
                    sh_act.?[r * sh_w + nb * 16 + lane] = swiglu(g_tot, u_tot);
                }
            }
        }
    }
}

/// CPU mirror of `fn_moe_xmx_down_all` (R = 1..48):
/// computes routed `moe_down` (`MD_KS = 4 / ishard`) and optional shared `sh_out` (`sh_ks = qmvPlan(sh_w, dims).ks`).
pub fn cpuXmxDownAllRef(
    moe_act: []const u16,
    moe_w: usize,
    exp_grp: []const i32,
    n_groups: usize,
    down: PackedQ4,
    dims: usize,
    moe_ishard: bool,
    moe_down: []f32,
    sh_act: ?[]const u16,
    sh_down: ?PackedQ4,
    sh_w: usize,
    sh_out: ?[]f32,
    rows: usize,
) void {
    const d_tiles = dims / 16;
    const moe_groups = moe_w / 32;
    const md_ks: usize = if (moe_ishard) q4f.moe_down_ks / 2 else q4f.moe_down_ks;
    for (0..n_groups) |gi| {
        const grp: u32 = @bitCast(exp_grp[gi]);
        const le: usize = @intCast((grp >> 22) & 0x1FF);
        const m: usize = @intCast((grp >> 16) & 0x3F);
        const p0: usize = @intCast(grp & 0xFFFF);
        var j0: usize = 0;
        while (j0 < m) : (j0 += 8) {
            const mm = @min(8, m - j0);
            for (0..mm) |rr| {
                const pair = p0 + j0 + rr;
                const x_row = moe_act[pair * moe_w .. (pair + 1) * moe_w];
                for (0..d_tiles) |nb| {
                    const tgb = (le * d_tiles + nb) * moe_groups;
                    for (0..16) |lane| {
                        moe_down[pair * dims + nb * 16 + lane] = cpuQ4ChunkedDot(x_row, down, tgb, md_ks, lane);
                    }
                }
            }
        }
    }
    if (sh_act != null and sh_down != null and sh_out != null and sh_w > 0) {
        const sh_ks: usize = q4f.qmvPlan(sh_w, dims).ks;
        const sh_groups = sh_w / 32;
        for (0..rows) |r| {
            const x_row = sh_act.?[r * sh_w .. (r + 1) * sh_w];
            for (0..d_tiles) |nb| {
                const tgb = nb * sh_groups;
                for (0..16) |lane| {
                    sh_out.?[r * dims + nb * 16 + lane] = cpuQ4ChunkedDot(x_row, sh_down.?, tgb, sh_ks, lane);
                }
            }
        }
    }
}
