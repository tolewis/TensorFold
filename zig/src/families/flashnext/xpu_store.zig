//! Qwen3.8 Flash Next (qwen4_exp, MLX affine 4-bit group-32) Level Zero device & TP={1,2,4} weight loader.
const std = @import("std");
const ze = @import("ze");
const core = @import("core");
const norms = @import("cuda_norms.zig");
const kbin = @import("xpu_flashnext_kernels");

pub const layers_n: usize = 48;
pub const linear_n: usize = 36;
pub const attn_n: usize = 12;
pub const dims: usize = 2560;
pub const streams: usize = 4;
pub const wide: usize = streams * dims; // 10240
pub const low: usize = 320;
pub const eps: f32 = 1e-6;
pub const vocab: usize = 248320;
pub const experts_n: usize = 512;
pub const topk: usize = 10;
pub const slots: usize = 11;
pub const moe_w: usize = 640;
pub const q_heads: usize = 24;
pub const kv_heads: usize = 2;

pub const Variant = enum { fn125b, qwen4_35b };

pub const ModelShape = struct {
    layers_n: usize,
    linear_n: usize,
    attn_n: usize,
    dims: usize,
    wide: usize,
    low: usize,
    experts_n: usize,
    topk: usize,
    slots: usize,
    moe_w: usize,
    q_heads: usize,
    kv_heads: usize,
    gdn_nk: usize,
    gdn_nv: usize,
    gdn_full_qkv: usize,
    gdn_full_z: usize,
    gdn_full_ba: usize,
    attn_full_q: usize,
    attn_full_o: usize,

    pub const fn125b: ModelShape = .{
        .layers_n = 48,
        .linear_n = 36,
        .attn_n = 12,
        .dims = 2560,
        .wide = 10240,
        .low = 320,
        .experts_n = 512,
        .topk = 10,
        .slots = 11,
        .moe_w = 640,
        .q_heads = 24,
        .kv_heads = 2,
        .gdn_nk = 16,
        .gdn_nv = 48,
        .gdn_full_qkv = 10240,
        .gdn_full_z = 6144,
        .gdn_full_ba = 48,
        .attn_full_q = 12288,
        .attn_full_o = 6144,
    };
    pub const qwen4_35b: ModelShape = .{
        .layers_n = 40,
        .linear_n = 30,
        .attn_n = 10,
        .dims = 2048,
        .wide = 8192,
        .low = 256,
        .experts_n = 256,
        .topk = 8,
        .slots = 9,
        .moe_w = 512,
        .q_heads = 16,
        .kv_heads = 2,
        .gdn_nk = 16,
        .gdn_nv = 32,
        .gdn_full_qkv = 8192,
        .gdn_full_z = 4096,
        .gdn_full_ba = 32,
        .attn_full_q = 8192,
        .attn_full_o = 4096,
    };

    pub fn name(self: ModelShape) []const u8 {
        if (self.layers_n == 40 and self.dims == 2048) return "Qwen4-35B-A3B";
        return "Qwen3.8-125B";
    }

    pub fn variant(self: ModelShape) Variant {
        if (self.layers_n == 40 and self.dims == 2048) return .qwen4_35b;
        return .fn125b;
    }

    pub fn fromConfigBytes(gpa: std.mem.Allocator, bytes: []const u8) !ModelShape {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.UnsupportedFlashNextShape;
        defer parsed.deinit();
        const root = parsed.value;
        if (root != .object) return error.UnsupportedFlashNextShape;
        const text = if (root.object.get("text_config")) |v| if (v == .object) v.object else root.object else root.object;
        const hidden = num(text.get("hidden_size")) orelse return error.UnsupportedFlashNextShape;
        const layers = num(text.get("num_hidden_layers")) orelse return error.UnsupportedFlashNextShape;
        const experts = num(text.get("num_experts")) orelse return error.UnsupportedFlashNextShape;
        const topk_n = num(text.get("num_experts_per_tok")) orelse return error.UnsupportedFlashNextShape;
        const moe_w_n = num(text.get("moe_intermediate_size")) orelse return error.UnsupportedFlashNextShape;
        const q_heads_n = num(text.get("num_attention_heads")) orelse return error.UnsupportedFlashNextShape;
        const gdn_nv_n = num(text.get("linear_num_value_heads")) orelse return error.UnsupportedFlashNextShape;
        if (hidden == 2048 and layers == 40 and experts == 256 and topk_n == 8 and moe_w_n == 512 and q_heads_n == 16 and gdn_nv_n == 32) return .qwen4_35b;
        if (hidden == 2560 and layers == 48 and experts == 512 and topk_n == 10 and moe_w_n == 640 and q_heads_n == 24 and gdn_nv_n == 48) return .fn125b;
        return error.UnsupportedFlashNextShape;
    }

    pub fn detect(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ModelShape {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        return fromConfigBytes(gpa, bytes);
    }
};

fn num(v: ?std.json.Value) ?usize {
    const x = v orelse return null;
    if (x == .integer) return @intCast(x.integer);
    if (x == .float) return @intFromFloat(x.float);
    return null;
}

pub const head_dim: usize = 256;
pub const index_heads: usize = 4;
pub const index_dim: usize = 128;
pub const half: usize = 32;
pub const index_ratio: usize = 4;
pub const index_top: usize = 512;
pub const index_idw: usize = index_top * index_ratio + index_ratio; // 2052
pub const max_attn_slices: usize = 65; // ceil(2051 / 32)
pub const ple_layer: usize = 1;
pub const ple_tail_n: usize = 9;
pub const gdn_taps: usize = 4;
pub const max_tp: usize = 4;
pub const max_verify_rows: usize = 16;
/// XPU_MULTISLOT=1: the rows of one shared verify pass (6 streams of 8 rows) and its streams at most. The per-stream
/// buffers keep max_verify_rows; the pass scratch read after the head (logits, argmax, readback) holds max_multi_rows.
pub const max_multi_rows: usize = 48;
pub const max_multi_slots: usize = 8;
pub const chunk_rows: usize = 64;
pub const default_solo_rows: usize = 2048;
/// Maximum prefill chunk width (`XPU_CHUNK` / `XPU_CHUNK_SOLO` up to 8192 rows via the shared `RankActs.phase_arena`).
pub const max_chunk_rows: usize = 8192;
pub const attn_tile_rows: usize = 64;
/// WP-K13d1 QSA v3: sparse prefill tile width under `XPU_ATTN_PREFILL=1` (`fn_qsa_topk512_select` + 64-tile `AttnUnion`).
pub const attn_tile_rows_prefill: usize = 512;

/// Number of QSA score/select scratch rows held in `PhaseArena` Phase C for a given `chunk_cap`.
pub fn qsaSelRows(chunk_cap: usize) usize {
    return @max(attn_tile_rows, @min(chunk_cap, attn_tile_rows_prefill));
}

pub const Tensor = core.safetensors.Tensor;

pub fn linearLayer(l: usize) bool {
    return l % 4 != 3;
}

pub fn linearIndex(l: usize) usize {
    return l - l / 4;
}

pub fn attnIndex(l: usize) usize {
    return l / 4;
}

pub fn promote(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub const TpShape = struct {
    ms: ModelShape,
    tp: usize,
    nk: usize,
    nv: usize,
    gdn_conv: usize,
    gdn_pw: usize,
    gdn_vdim: usize,
    nq: usize,
    nkv: usize,
    attn_pw: usize,
    attn_odim: usize,
    local_e: usize,
    local_moe_w: usize,
    moe_ishard: bool = false,
    sh_w: usize,
    vocab_per: usize,

    pub fn forTpShape(tp: usize, ms: ModelShape) !TpShape {
        if (tp != 1 and tp != 2 and tp != 4) return error.InvalidTpDegree;
        const nk = ms.gdn_nk / tp;
        const nv = ms.gdn_nv / tp;
        const gdn_conv = 2 * nk * 128 + nv * 128;
        const gdn_vdim = nv * 128;
        const gdn_pw = gdn_conv + gdn_vdim + 2 * nv;
        const nq = ms.q_heads / tp;
        const nkv: usize = if (tp == 1) ms.kv_heads else 1;
        const attn_pw = nq * 512 + 2 * nkv * 256 + 640;
        const attn_odim = nq * 256;
        return .{
            .ms = ms,
            .tp = tp,
            .nk = nk,
            .nv = nv,
            .gdn_conv = gdn_conv,
            .gdn_pw = gdn_pw,
            .gdn_vdim = gdn_vdim,
            .nq = nq,
            .nkv = nkv,
            .attn_pw = attn_pw,
            .attn_odim = attn_odim,
            .local_e = ms.experts_n / tp,
            .local_moe_w = ms.moe_w,
            .moe_ishard = false,
            .sh_w = ms.moe_w / tp,
            .vocab_per = vocab / tp,
        };
    }

    /// Opt-in TP=2 intermediate-sharded MoE (`XPU_MOE_ISHARD=1`): Qwen4-35B keeps all 256 experts on
    /// every rank at half intermediate width (`512 -> 256`), leaving TP=1/TP=4 and 125B unchanged.
    pub fn withMoeIshard(self: TpShape, enable: bool) TpShape {
        if (!enable or self.tp != 2 or self.ms.variant() != .qwen4_35b) return self;
        var s = self;
        s.moe_ishard = true;
        s.local_e = self.ms.experts_n;
        s.local_moe_w = self.ms.moe_w / self.tp;
        return s;
    }

    pub fn forTp(tp: usize) !TpShape {
        return forTpShape(tp, .fn125b);
    }

    pub fn draftSlice(self: TpShape, rk: usize, total: usize) struct { lo: usize, len: usize } {
        const per = (total + self.tp - 1) / self.tp;
        const lo = @min(total, rk * per);
        const hi = @min(total, lo + per);
        return .{ .lo = lo, .len = hi - lo };
    }
};

pub const Kernels = struct {
    embed_q4: ze.H,
    embed_bf16: ze.H,
    rmsnorm_rows: ze.H,
    add_streams: ze.H,
    hc_writeback_norm: ze.H,
    hc_writeback_only: ze.H,
    hc_down_1: ze.H,
    hc_down_wide: ze.H,
    hc_upmix_1: ze.H,
    hc_upmix_dpas: ze.H,
    qmv1_bf16: ze.H,
    qmv1_f32: ze.H,
    qmv16_bf16: ze.H,
    qmv16_f32: ze.H,
    qmm_bf16: ze.H,
    qmm_f32: ze.H,
    ple_gate: ze.H,
    ple_conv: ze.H,
    shift_window: ze.H,
    gdn_front: ze.H,
    gdn_rows: ze.H,
    gdn_norm: ze.H,
    attn_prep: ze.H,
    qsa_pool: ze.H,
    qsa_scores: ze.H,
    qsa_select: ze.H,
    attn_sparse: ze.H,
    attn_merge: ze.H,
    attn_gate: ze.H,
    router_1: ze.H,
    router_mm: ze.H,
    route_topk: ze.H,
    moe_compact: ze.H,
    moe_up_1: ze.H,
    moe_up_dpas: ze.H,
    moe_down_1: ze.H,
    moe_down_dpas: ze.H,
    moe_sh_up_1: ze.H,
    moe_sh_up_dpas: ze.H,
    moe_combine: ze.H,
    logits_part: ze.H,
    logits_best: ze.H,
    topk64_part: ze.H,
    bf16_to_f32: ze.H,
};

pub const Prof = struct {
    on: bool = false,
    events: [4096]ze.H = @splat(null),
    kernel: [4096]ze.H = @splat(null),
    used: usize = 0,
    names: [256]struct { k: ze.H = null, name: []const u8 = "" } = @splat(.{}),
    name_count: usize = 0,
    total: [256]f64 = @splat(0),
    calls: [256]u64 = @splat(0),
};

/// The int8 K/V attention of `fn_mixers_fast.cl` (`flashnext_fast.bin`), loaded only when `XPU_KV_INT8=1`.
pub const KvFastKernels = struct {
    attn_prep_int8: ze.H,
    qsa_pool_int8: ze.H,
    qsa_scores_int8: ze.H,
    attn_sparse_gqa8_int8: ze.H,
    attn_sparse_int8: ze.H,
    attn_merge_gate: ze.H,
};

/// The fast Q4-G32 image (`XPU_FAST_Q4=1`, fn_q4_fast.cl): 1-row and 2..16-row kernels of every Q4 projection.
pub const Q4FastKernels = struct {
    hc_down_1: ze.H,
    hc_down_mr: ze.H,
    hc_upmix_1: ze.H,
    hc_upmix_mr: ze.H,
    sh_up_1: ze.H,
    sh_up_mr: ze.H,
    router_1: ze.H,
    router_mr: ze.H,
    qmv1_bf16: ze.H,
    qmv1_f32: ze.H,
    qmv16_bf16: ze.H,
    qmv16_f32: ze.H,
    moe_up_1: ze.H,
    moe_up_mr: ze.H,
    moe_down_1: ze.H,
    moe_down_mr: ze.H,
};
/// XPU_FAST_CTRL=1 control kernels from `fn_ctrl_fast.cl` (image flashnext_ctrlfast / flashnext35_ctrlfast).
pub const CtrlFastKernels = struct {
    hc_writeback_norm: ze.H,
    route_topk: ze.H,
    moe_compact: ze.H,
    moe_combine: ze.H,
    gdn_step_1: ze.H,
    /// Value heads per key head that `gdn_step_1` was compiled for (FN_GDN_RATIO): 3 for 125B, 2 for 35B.
    gdn_ratio: usize,
    qsa_hist: ze.H,
    qsa_collect: ze.H,
    qsa_refine: ze.H,
    qsa_emit: ze.H,
    /// The image module (XPU_PREFILL_V2=1 loads fn_hc_writeback_norm_pre4(_q8) from it).
    module: ze.H = null,
};

/// XPU_L0_GRAPH=1: the device-position (`_dpos`) copies of the int8 K/V prep and QSA-select kernels (fn_graph_kv.cl,
/// images flashnext_graphkv and flashnext_graphctrl, both shapes). Each reads pos0 from a device int, so a recorded pass
/// replays at any position.
pub const GraphKvKernels = struct {
    attn_prep: ze.H,
    qsa_pool: ze.H,
    qsa_scores: ze.H,
    qsa_hist: ze.H,
    qsa_collect: ze.H,
    qsa_refine: ze.H,
    qsa_emit: ze.H,
};

/// XPU_DDTREE=1 16-node (`c = 1 + 1`) DDTree speculative verification kernels (`fn_ddtree.cl` + `fn_ddtree_gdn.cl`).
pub const DdTreeKernels = struct {
    df2_lattice: ze.H,
    ple_conv_tree: ze.H,
    attn_prep_tree: ze.H,
    qsa_tail_scores: ze.H,
    qsa_fix_nkr: ze.H,
    attn_sparse_gqa8_tree: ze.H,
    attn_sparse_tree: ze.H,
    compact_kv: ze.H,
    shift_ple: ze.H,
    compact_rows: ze.H,
    gdn_tree_front: ze.H,
    gdn_tree_rec: ze.H,
    gdn_replay_path: ze.H,
    gdn_replay_front: ze.H,
    gdn_replay_rec: ze.H,
    gdn_shift_conv: ze.H,
    ratio: usize,
};

/// XPU_MULTISLOT=1 pointer-table shared verify kernels (`fn_multislot.cl`, three images; xpu_multislot.zig).
pub const MultiSlotKernels = struct {
    gdn_step: ze.H, // flashnext{35}_multislot (exact image)
    ple_conv: ze.H,
    save_streams: ze.H,
    attn_prep: ze.H, // flashnext_multislot_kv
    qsa_pool: ze.H,
    qsa_scores: ze.H,
    attn_sparse_gqa8: ze.H,
    qsa_hist: ze.H, // flashnext_multislot_ctrl
    qsa_collect: ze.H,
    qsa_refine: ze.H,
    qsa_emit: ze.H,
    ratio: usize, // FN_GDN_RATIO of the exact image
};

/// XPU_FUSE_STEP=1 fused MoE step kernels from `fn_fuse_fast.cl` (image flashnext_fusefast / flashnext35_fusefast):
/// router top-k + compaction, routed + shared up, and routed down + shared down + combine, 1 row and 2..16 rows.
pub const FuseKernels = struct {
    topk_compact_1: ze.H,
    topk_compact_mr: ze.H,
    up_all_1: ze.H,
    up_all_mr: ze.H,
    down_combine_1: ze.H,
    down_combine_mr: ze.H,
};

/// Work-group sizes of the fused MoE kernels (their reqd_work_group_size): the 1-row down + combine runs
/// 4 sub-groups for each of the `k` routed pairs and 4 for the shared down; the 2..16-row one runs 8 sets of 4.
pub const fuse_wg_topk_compact_1: u32 = 16;
pub const fuse_wg_topk_compact_mr: u32 = 256;
pub const fuse_wg_up_all: u32 = 256;
pub const fuse_wg_down_combine_mr: u32 = 512;
pub fn fuseWgDownCombine1(k: usize) u32 {
    return @intCast(16 * 4 * (k + 1));
}

/// XPU_VERIFY_FUSE=1 verify critical-path kernels from `fn_verify_fuse.cl` (image flashnext_verifyfuse /
/// flashnext35_verifyfuse[_is2], 128 GRF, SIMD16, 0 B spill): the router + route in one launch (1..16 rows), the routed
/// down + shared down + combine in one launch and the HC up-mix on DPAS (2..16 rows).
pub const VerifyFuseKernels = struct {
    router_route: ze.H,
    down_combine: ze.H,
    hc_upmix: ze.H,
};

/// XPU_MOE_XMX_DPAS=1 (DCBD Stage 4) Layer MoE Xe2 XMX DPAS kernels from `fn_moe_xmx_dpas.cl` (image
/// flashnext_moexmx / flashnext35_moexmx[_is2], 128 GRF, SIMD16, 0 B spill): fused routed + shared gate+up+SwiGLU
/// (`up_all_1` for R=1, `up_all` for R=2..48) and fused routed + shared down (`down_all` for R=1..48).
pub const MoeXmxKernels = struct {
    up_all_1: ze.H,
    up_all: ze.H,
    down_all: ze.H,
};

/// Work-group sizes of the verify fusion kernels (their reqd_work_group_size).
pub const vf_wg_router_route: u32 = 512;
pub const vf_wg_down_combine: u32 = 256;
pub const vf_wg_hc_upmix: u32 = 64;

/// Router work-groups of fn_vf_router_route_mr: one a 16-column tile of the experts plus the shared-expert gate.
pub fn vfRouterTiles(n_experts: usize) u32 {
    return @intCast((n_experts + 1 + 15) / 16);
}

/// Work-groups of fn_vf_moe_down_combine_mr and fn_vf_hc_upmix_mr_dpas: one a 16-column tile of D.
pub fn vfDownTiles(d_model: usize) u32 {
    return @intCast(d_model / 16);
}

/// XPU_FUSE_STEP=1 fused Gated DeltaNet step from `fn_gdn_exact.cl` (image flashnext_gdnexact / flashnext35_gdnexact):
/// front + recurrence + norm (+ the conv window shift) in one launch, bit-exact with the stock kernels.
pub const GdnExactKernels = struct {
    step_1: ze.H,
    step_mr: ze.H,
    /// Value heads per key head the image was compiled for (FN_GDN_RATIO): 3 for 125B, 2 for 35B.
    ratio: usize,
};

/// XPU_FAST_PREFILL=1|2 rows > 16 Q4-G32 GEMMs from `fn_prefill_fast.cl` (image flashnext_prefillfast /
/// flashnext35_prefillfast, 256 GRF): the generic linear, hyper-connection down and up-mix, routed and shared MoE
/// projections, and the 64-pair MoE plumbing (compaction, pair-row gather, BF16 routed-output combine).
pub const PrefillFastKernels = struct {
    qmm_bf16: ze.H,
    qmm_f32: ze.H,
    hc_down: ze.H,
    hc_upmix: ze.H,
    moe_up: ze.H,
    moe_down: ze.H,
    sh_up: ze.H,
    moe_compact64: ze.H,
    moe_gather_bf16: ze.H,
    moe_combine_bf16: ze.H,
    /// FN_MOE_ISHARD > 1: the FP32 combine of the rank's half-width routed down partials (fn_moe_combine_f32).
    moe_combine_f32: ze.H,
    /// hc_down column tiles per work-group the image was compiled for (HCD_T): 6 for 35B, 7 for 125B.
    hcd_tiles: usize,
    /// XPU_FAST_PREFILL=2: the W4A8 kernels and their scratch (Runner.loadPrefillFast sets the scratch); null for 1.
    w8: ?PrefillW8 = null,
    /// The image module (XPU_PREFILL_V2=1 loads its v2 kernels from it).
    module: ze.H = null,
};

/// XPU_FAST_PREFILL=2 per-group-32 W4A8 kernels of `fn_prefill_fast.cl` and where their quantized activations live.
pub const PrefillW8 = struct {
    act_q8: ze.H,
    gather_q8: ze.H,
    qmm_bf16: ze.H,
    qmm_f32: ze.H,
    qmm_bf16_64: ze.H,
    qmm_f32_64: ze.H,
    hc_down: ze.H,
    hc_upmix: ze.H,
    moe_up: ze.H,
    moe_down: ze.H,
    sh_up: ze.H,
    /// The base buffer of `layout` (the rank's moe_down buffer when layout.shared, else `own`).
    base: ?*anyopaque = null,
    /// The buffer this rank allocated for the scratch when it does not fit in moe_down (layout.total bytes).
    own: ?*anyopaque = null,
    layout: @import("xpu_prefill.zig").W8Layout = undefined,
};

/// XPU_PF_MOE4=1|2 (WP-K14e) MoE prefill kernels: 128-GRF glue (`fn_moe_glue128.cl`) + 256-GRF v3 W4A8 GEMMs
/// (`fn_moe_v3.cl`). Mode 1 runs 128-pair compact/up_128x128/down_v3; mode 2 runs 64-pair compact64/up_64x256/stock down.
pub const MoeV3Kernels = struct {
    mode: u8,
    compact128: ze.H,
    gather_q8_v2: ze.H,
    combine_bf16_128: ze.H,
    combine_f32_128: ze.H,
    up_128x128: ze.H,
    up_64x256: ze.H,
    down_v3: ze.H,
    sh_up_q8_v2: ze.H,
};

pub fn moeGroups128(rows: usize, k_top: usize, local_e: usize) u32 {
    const pairs = rows * @min(k_top, local_e);
    return @intCast(@min(pairs, local_e + pairs / 128));
}

pub fn moeGatherV2X(rows: usize, k_top: usize, local_e: usize) u32 {
    const pairs = rows * @min(k_top, local_e);
    return @intCast((pairs + 7) / 8);
}

/// XPU_GDN_CHUNK=1 chunked-WY Gated DeltaNet prefill from `fn_gdn_chunk.cl` (image flashnext_gdnchunk /
/// flashnext35_gdnchunk): `prep` builds W, U, QKc and the decays of every (chunk, value head), `scan` walks the chunks.
pub const GdnChunkKernels = struct {
    prep: ze.H,
    scan: ze.H,
    /// WP-K14b GDN4 (XPU_PF_GDN4=1): fn_gdn_chunk_prep_v3, fn_gdn_chunk_scan_v2, fn_gdn_front_fast, fn_gdn_norm_fast.
    prep_v3: ze.H,
    scan_v2: ze.H,
    front_fast: ze.H,
    norm_fast: ze.H,
    /// The image module (XPU_PREFILL_V2=1 loads fn_gdn_chunk_prep_v2 from it).
    module: ze.H = null,
};

/// XPU_PREFILL_V2=1 kernels (xpu_prefill.zig v2 section). Each part needs the image of its v1 kernels:
///   w8: the wider W4A8 GEMMs and quantizing epilogues of `fn_prefill_fast.cl` (XPU_FAST_PREFILL=2) and their scratch;
///   hc_pre4 / hc_pre4_q8: the 4-row HC writeback + norm of `fn_ctrl_fast.cl` (XPU_FAST_CTRL=1);
///   gdn: the 512-row sub-range GDN prefill (XPU_GDN_CHUNK=1): fn_gdn_chunk_prep_v2 and `fn_gdn_sub.cl`.
pub const PrefillV2Kernels = struct {
    w8: ?PrefillV2W8 = null,
    hc_pre4: ze.H = null,
    hc_pre4_q8: ze.H = null,
    gdn: ?GdnSubKernels = null,
    /// Rows of the quantized MIXED that fn_hc_upmix_w4a8_v2 left in w8 (V2Layout.mq) for the GEMMs that read
    /// `mixed_ptr` (the mixer projection, the MoE, the head); 0: none. Every hcReadout sets or clears it, and every
    /// other writer of the rank's mixed buffer clears it (xpu_ops.mixedDirty).
    mixed_rows: usize = 0,
    mixed_ptr: ?*anyopaque = null,
};

pub const PrefillV2W8 = struct {
    qmm_bf16: ze.H,
    qmm_f32: ze.H,
    hc_down: ze.H,
    hc_upmix: ze.H,
    moe_up: ze.H,
    moe_down: ze.H,
    sh_up_q8: ze.H,
    combine_inv: ze.H,
    combine_inv_f32: ze.H,
    /// The buffer of `layout` (layout.total bytes), this rank's.
    base: ?*anyopaque = null,
    layout: @import("xpu_prefill.zig").V2Layout = undefined,
};

/// WP-K14d V3 direct-build W4A8 QMM kernels of `zig/kernels/xpu/flashnext/fn_qmm_v3.cl` (flashnext_qmmv3 / flashnext35_qmmv3, 256 GRF).
pub const Qmmv3Kernels = struct {
    mode: u8,
    bf16_256x128: ze.H,
    f32_256x128: ze.H,
    bf16_128x256: ze.H,
    f32_128x256: ze.H,
    bf16_128x128: ze.H,
    f32_128x128: ze.H,
    router_v2: ze.H,
};

pub const GdnSubKernels = struct {
    prep: ze.H,
    front_r0: ze.H,
    norm_q8: ze.H,
};

/// Rows of one chunk of the chunked-WY prefill (CK in fn_gdn_chunk.cl); fewer rows stay on fn_gdn_rows.
pub const gdn_chunk_rows: usize = 64;
/// Work-group sizes of fn_gdn_chunk_prep and fn_gdn_chunk_scan (8 sub-groups each).
pub const gdn_chunk_wg_prep: u32 = 128;
pub const gdn_chunk_wg_scan: u32 = 128;
/// fn_gdn_chunk_scan V columns per work-group (SCAN_VC: two halves of 16 that share the A operands).
pub const gdn_chunk_vcols: u32 = 32;
/// fn_gdn_chunk_scan work-groups per value head.
pub const gdn_chunk_vtiles: u32 = 128 / gdn_chunk_vcols;

/// The chunk count of a `rows`-row prefill (the grid x of fn_gdn_chunk_prep).
pub fn gdnChunkCount(rows: usize) usize {
    return (rows + gdn_chunk_rows - 1) / gdn_chunk_rows;
}

/// XPU_ATTN_PREFILL=1 prefill attention over the int8 K/V cache from `fn_attn_prefill.cl` (image
/// flashnext_attnprefill, shape-free, 256 GRF): replaces fn_qsa_scores_int8 and fn_attn_sparse_gqa8_int8 +
/// fn_attn_merge_gate on rows > 16.
/// XPU_PF_HC4=1: the 128-GRF HC prefill kernels from `fn_hc_prefill.cl` (image flashnext_hcprefill / flashnext35_hcprefill).
pub const HcPrefillKernels = struct {
    upmix: ze.H, // fn_hc_upmix_pre128: the W4A16 up-mix on raw BF16 ACT (32 KiB SLM, 16 SGs).
    down: ze.H, // fn_hc_down_pre128: the W4A8 hyper-connection down on quantized NORM (CT=1 NB=4, 8 SGs).
    writeback_norm: ze.H, // fn_hc_writeback_norm_pre8: 8-row writeback + norm (1 barrier / 1 BR read).
    act_q8: ze.H, // fn_act_q8_g32_v2: the 8-SG W4A8 G32 quantizer (16 GRF per row).
    // XPU_TP_SP_HC=1|2 (WP-K15c): the TP=2 ReduceScatter-fused HC writeback + norm + q8 and final writeback.
    rs_wbn_q8_f32: ze.H = null, // fn_hc_rs_wbn_q8_f32
    rs_wbn_q8_bf16: ze.H = null, // fn_hc_rs_wbn_q8_bf16
    rs_wb_only_f32: ze.H = null, // fn_hc_rs_writeback_only_f32
    rs_wb_only_bf16: ze.H = null, // fn_hc_rs_writeback_only_bf16
    stream_mean: ze.H = null, // fn_hc_stream_mean (DFlash2 stream-mean tap on rank 1's SP slice)
    module: ze.H, // the image module supplying all of them.
    hcd_tiles: usize, // FN_HCD_SGS the image was compiled for (9 for 35B, 11 for 125B).
    wg_down: u32, // 128.
    wg_upmix: u32, // 256.
    wg_wbn_q8: u32, // FN_D_GROUPS (64 for 35B, 80 for 125B).
};

pub const AttnPrefillKernels = struct {
    gqa8: ze.H, // fn_attn_prefill_gqa8_int8: one row a work-group (tiles of fewer than 8 rows)
    scores: ze.H, // fn_qsa_scores_xmx_int8: the indexer scores on bf16 DPAS
    scores_v2: ze.H, // fn_qsa_scores_xmx_v2_int8: coarse-parallel DPAS scoring (WP-K14a)
    topk512: ze.H, // fn_qsa_topk512_select: single-launch 100% SLM top-512 block selector (WP-K13d1 QSA v3)
    union8: ze.H, // fn_qsa_tile8_union: the selected blocks of 8 rows as one ordered list with row masks
    tile8: ze.H, // fn_attn_prefill_tile8_int8: 8 rows x 8 query heads a work-group
    tile8_v4: ze.H, // fn_attn_prefill_tile8_v4_int8: 1-barrier double-buffered (WP-K14a)
    tile8_v4s: ze.H, // fn_attn_prefill_tile8_v4s_int8: 1-barrier double-buffered + pv_split (WP-K14a)
    prep_pf: ze.H, // fn_attn_prep_int8_pf: no-barrier prep (WP-K14a)
};

/// Work-group size of every fn_attn_prefill.cl kernel: 16 sub-groups.
pub const attn_prefill_wg: u32 = 256;
/// XPU_PF_QSA4=0: off; 1: tile8_v4 + scores_v2 + prep_pf; 2: tile8_v4s + scores_v2 + prep_pf.
pub const PF_QSA4_OFF: u8 = 0;
pub const PF_QSA4_TILE8_V4: u8 = 1;
pub const PF_QSA4_TILE8_V4S: u8 = 2;
// QSA v4 SLM sizes per buffer slot (matching #define in fn_attn_prefill.cl)
pub const QSA4_KT: u32 = 2048;
pub const QSA4_VT: u32 = 2048;
pub const QSA4_XT: u32 = 2048;
/// Rows of one fn_attn_prefill_tile8_int8 / fn_qsa_tile8_union work-group (the M = 8 of its DPAS).
pub const attn_tile8_rows: usize = 8;
/// Block slots of one 8-row union (UW in fn_attn_prefill.cl): 8 rows x (512 selected blocks and the open block).
pub const attn_union_slots: usize = 8 * (index_top + 1); // 4104
/// Rows and blocks of one fn_qsa_scores_xmx_int8 work-group.
pub const qsa_xmx_rows: usize = 16;
pub const qsa_xmx_blocks: usize = 256;
/// The most keys a dense row can have: 512 complete blocks of 4 keys and a 3-key tail (fn_qsa_select). A chunk whose
/// last row has at most this many keys runs as one dense launch, without the select.
pub const attn_dense_keys: usize = index_top * index_ratio + index_ratio - 1; // 2051

/// XPU_GPU_SAMPLE=1 keyed Gumbel race sampler from `fn_sample.cl` (image flashnext_sample, shape-free), rank 0 only.
pub const SampleKernels = struct {
    race_part: ze.H,
    race_final: ze.H,
};

/// XPU_PLE_VRAM=1 sharded VRAM PLE gather + dequant kernels from `fn_ple_vram.cl` (image flashnext_plevram, shape-free).
pub const PleVramKernels = struct {
    gather: ze.H,
    gather_ids: ze.H,
    f32_to_bf16: ze.H,
};

/// Parts of a logits row in the GPU race (SMP_W in fn_sample.cl; the 256 parts of fn_logits_part).
pub const race_parts: usize = 256;

/// The DFlash2 drafter (`--drafter`, `fn_dflash2.cl`, image flashnext_dflash2): shape-free over both targets.
pub const DFlash2Kernels = struct {
    tap_hc_mean: ze.H,
    tap_copy: ze.H,
    embed_bf16: ze.H,
    embed_q4: ze.H,
    rmsnorm: ze.H,
    add_rmsnorm: ze.H,
    conv: ze.H,
    ctx_kv: ze.H,
    block_qkv: ze.H,
    attend: ze.H,
    attend_merge: ze.H,
    block_attn_xmx: ze.H,
    silu_mul: ze.H,
    topk_1: ze.H,
    topk_2: ze.H,
    topk_1_off: ze.H,
    topk_merge: ze.H,
    walk: ze.H,
};

/// WP-K11c fused DFlash2 trunk + register-Q attention (`XPU_DF2_FAST=1`, `fn_df2_fast.cl`, image flashnext_df2fast).
pub const DFlash2FastKernels = struct {
    embed_norm_bf16: ze.H,
    embed_norm_q4: ze.H,
    conv_res_norm: ze.H,
    cproj_conv0: ze.H,
    attend_fast: ze.H,
};

/// WP-K15 DCBD Stage 3 packed multi-stream DFlash2 (`XPU_DF2_PACKED=1`, `fn_df2_packed.cl`, image flashnext_df2packed).
pub const DFlash2PackedKernels = @import("xpu_df2_packed.zig").PackedKernels;

/// DCBD Stage 4 certified lossless XMX Q2 sketch + sparse Q4 rescore (`XPU_LAZY_HEAD=1`, `fn_lazy_head.cl`).
pub const LazyHeadKernels = @import("xpu_lazy_head.zig").Kernels(ze.H);

/// DCBD Stage 5 prefix-safe MoE expert cutoff (`XPU_MOE_CUTOFF=1..512`, `fn_moe_cutoff.cl`).
pub const MoeCutoffKernels = @import("xpu_moe_cutoff.zig").MoeCutoffKernels;
/// QSA fast-select partitions of a score row (QSA_P in fn_ctrl_fast.cl) and its coarse histogram bins (QSA_NB).
pub const qsa_parts: usize = 16;
pub const qsa_bins: usize = 2048;

pub const Dev = struct {
    g: ze.Gpu,
    /// Where launches and copies append: the immediate list, or a regular list while XPU_L0_GRAPH=1 records a pass.
    list: ze.H,
    /// The rank's immediate list (`initFromGpu`).
    imm_list: ze.H = null,
    /// Work appended to `imm_list` since its last host wait: a graph replay runs on another queue, so it drains first.
    imm_dirty: bool = false,
    /// While recording: the device int the `_dpos` kernels read pos0 from, and the pass's KV bucket (xpu_graph.zig).
    graph_dpos: ?*anyopaque = null,
    graph_bucket: u8 = 0,
    kf_graph: ?GraphKvKernels = null, // set by loadGraphKv (XPU_L0_GRAPH=1)
    kf_ddtree: ?DdTreeKernels = null, // set by loadDdTree (XPU_DDTREE=1)
    kf_ms: ?MultiSlotKernels = null, // set by loadMultiSlot (XPU_MULTISLOT=1)
    reg_queue: ze.H = null, // the in-order regular queue a recorded pass replays on (XPU_L0_GRAPH=1)
    k: Kernels,
    kv_int8: bool = false,
    kf_kv: ?KvFastKernels = null, // set when `kv_int8`
    staging: []u8 = &.{},
    staging_used: usize = 0,
    /// Pinned 32 MiB host staging for host-cache snapshot DMA (lazy); freed by `deinit`.
    snap_staging: []u8 = &.{},
    snap_staging_used: usize = 0,
    /// XPU_HOST_CACHE_FAST=1: the second staging buffer (freed by `deinit`) and one event per buffer (the Gpu's).
    snap_staging_b: []u8 = &.{},
    snap_evs: [2]ze.H = .{ null, null },
    allocated: usize = 0,
    kf_q4: ?Q4FastKernels = null, // set by loadQ4Fast: the ops then run 1..16-row Q4 projections on the fast image
    kf_ctrl: ?CtrlFastKernels = null, // set by loadCtrl: the ops then run ctrl kernels from fn_ctrl_fast.cl
    kf_sample: ?SampleKernels = null, // set by loadSample (rank 0): sampled draws race on the device
    ple_vram: ?PleVramKernels = null, // set by loadPleVram (XPU_PLE_VRAM=1): sharded VRAM PLE gather + dequant
    kf_df2: ?DFlash2Kernels = null, // set by loadDFlash2 (`--drafter`)
    kf_df2_fast: ?DFlash2FastKernels = null, // set by loadDFlash2Fast (`XPU_DF2_FAST=1`)
    kf_df2_packed: ?DFlash2PackedKernels = null, // set by loadDFlash2Packed (`XPU_DF2_PACKED=1`)
    kf_lazy_head: ?LazyHeadKernels = null, // set by loadLazyHead (`XPU_LAZY_HEAD=1`)
    kf_moe_cutoff: ?MoeCutoffKernels = null, // set by loadMoeCutoff (`XPU_MOE_CUTOFF=1..512`)
    kf_fuse: ?FuseKernels = null, // set by loadFuse (XPU_FUSE_STEP=1): fused MoE step on 1..16 rows
    kf_vf: ?VerifyFuseKernels = null, // set by loadVerifyFuse (XPU_VERIFY_FUSE=1): fused verify router + route, down + combine, HC up-mix
    kf_moe_xmx: ?MoeXmxKernels = null, // set by loadMoeXmx (XPU_MOE_XMX_DPAS=1): 1..48-row Layer MoE Xe2 XMX DPAS kernels
    kf_gdnx: ?GdnExactKernels = null, // set by loadFuse (XPU_FUSE_STEP=1): one-launch Gated DeltaNet step on 1..16 rows
    kf_prefill: ?PrefillFastKernels = null, // set by loadPrefillFast (XPU_FAST_PREFILL=1|2): Q4 projections on rows > 16
    kf_qmmv3: ?Qmmv3Kernels = null, // set by loadQmmv3 (XPU_PF_QMM4=1|2|3): direct-build W4A8 tile kernels (256 GRF)
    kf_moev3: ?MoeV3Kernels = null, // set by loadMoeV3 (XPU_PF_MOE4=1|2): 128-GRF glue + 256-GRF MoE v3 GEMMs
    kf_gdnchunk: ?GdnChunkKernels = null, // set by loadGdnChunk (XPU_GDN_CHUNK=1): chunked-WY GDN prefill on >= 64 rows
    kf_v2: ?PrefillV2Kernels = null, // set by loadPrefillV2 (XPU_PREFILL_V2=1): wider prefill tiles and fused epilogues
    kf_attnprefill: ?AttnPrefillKernels = null, // set by loadAttnPrefill (XPU_ATTN_PREFILL=1): int8 GQA-8 prefill attention + XMX scores
    hc_wbn_q8: ze.H = null, // set by loadPfHcQ8 (XPU_PF_HC_Q8=1): fn_hc_writeback_norm_pre8_q8 of the XPU_PF_HC4=1 image
    hc_kernels: ?HcPrefillKernels = null, // set by loadHcPrefill (XPU_PF_HC4=1): 128-GRF hc prefill (fn_hc_upmix_pre128 + fn_hc_down_pre128 + fn_hc_writeback_norm_pre8)
    prof: Prof = .{},

    pub fn initFromGpu(g: ze.Gpu, variant: Variant, kv_int8: bool, moe_ishard: bool) !Dev {
        var d: Dev = .{ .g = g, .list = null, .k = undefined, .kv_int8 = kv_int8 };
        d.list = try d.g.immediate(0, 0);
        d.imm_list = d.list;
        if (try @import("sys").environment.read(bool, "XPU_PROFILE", false)) {
            d.prof.events = try d.g.events(4096);
            d.prof.on = true;
        }
        const m = try d.g.module(if (variant == .qwen4_35b)
            (if (moe_ishard) &kbin.flashnext35_is2 else &kbin.flashnext35)
        else
            &kbin.flashnext);
        d.k = .{
            .embed_q4 = try d.loadK(m, "fn_embed_q4", 256),
            .embed_bf16 = try d.loadK(m, "fn_embed_bf16", 256),
            .rmsnorm_rows = try d.loadK(m, "fn_rmsnorm_rows", 256),
            .add_streams = try d.loadK(m, "fn_add_streams", 256),
            .hc_writeback_norm = try d.loadK(m, "fn_hc_writeback_norm", 256),
            .hc_writeback_only = try d.loadK(m, "fn_hc_writeback_only", 256),
            .hc_down_1 = try d.loadK(m, "fn_hc_down_1", 64),
            .hc_down_wide = try d.loadK(m, "fn_hc_down_wide", 128),
            .hc_upmix_1 = try d.loadK(m, "fn_hc_upmix_1", 64),
            .hc_upmix_dpas = try d.loadK(m, "fn_hc_upmix_dpas", 128),
            .qmv1_bf16 = try d.loadK(m, "fn_qmv1_dpas_bf16", 64),
            .qmv1_f32 = try d.loadK(m, "fn_qmv1_dpas_f32", 64),
            .qmv16_bf16 = try d.loadK(m, "fn_qmv16_dpas_bf16", 64),
            .qmv16_f32 = try d.loadK(m, "fn_qmv16_dpas_f32", 64),
            .qmm_bf16 = try d.loadK(m, "fn_qmm_tile_dpas_bf16", 128),
            .qmm_f32 = try d.loadK(m, "fn_qmm_tile_dpas_f32", 128),
            .ple_gate = try d.loadK(m, "fn_ple_gate", 512),
            .ple_conv = try d.loadK(m, "fn_ple_conv", 512),
            .shift_window = try d.loadK(m, "fn_shift_window", 256),
            .gdn_front = try d.loadK(m, "fn_gdn_front", 256),
            .gdn_rows = try d.loadK(m, "fn_gdn_rows", 16),
            .gdn_norm = try d.loadK(m, "fn_gdn_norm", 128),
            .attn_prep = try d.loadK(m, "fn_attn_prep", 256),
            .qsa_pool = try d.loadK(m, "fn_qsa_pool", 128),
            .qsa_scores = try d.loadK(m, "fn_qsa_scores", 256),
            .qsa_select = try d.loadK(m, "fn_qsa_select", 256),
            .attn_sparse = try d.loadK(m, "fn_attn_sparse", 16),
            .attn_merge = try d.loadK(m, "fn_attn_merge", 16),
            .attn_gate = try d.loadK(m, "fn_attn_gate", 256),
            .router_1 = try d.loadK(m, "fn_router_dpas_1", 64),
            .router_mm = try d.loadK(m, "fn_router_dpas_mm", 128),
            .route_topk = try d.loadK(m, "fn_route_topk", 128),
            .moe_compact = try d.loadK(m, "fn_moe_compact", 256),
            .moe_up_1 = try d.loadK(m, "fn_moe_up_1", 64),
            .moe_up_dpas = try d.loadK(m, "fn_moe_up_dpas", 256),
            .moe_down_1 = try d.loadK(m, "fn_moe_down_1", 64),
            .moe_down_dpas = try d.loadK(m, "fn_moe_down_dpas", 128),
            .moe_sh_up_1 = try d.loadK(m, "fn_moe_sh_up_1", 64),
            .moe_sh_up_dpas = try d.loadK(m, "fn_moe_sh_up_dpas", 128),
            .moe_combine = try d.loadK(m, "fn_moe_combine", 256),
            .logits_part = try d.loadK(m, "fn_logits_part", 256),
            .logits_best = try d.loadK(m, "fn_logits_best", 256),
            .topk64_part = try d.loadK(m, "fn_topk64_part", 64),
            .bf16_to_f32 = try d.loadK(m, "fn_bf16_to_f32", 256),
        };
        if (kv_int8) {
            const mf = try d.g.module(&kbin.flashnext_fast);
            d.kf_kv = .{
                .attn_prep_int8 = try d.loadK(mf, "fn_attn_prep_int8", 256),
                .qsa_pool_int8 = try d.loadK(mf, "fn_qsa_pool_int8", 128),
                .qsa_scores_int8 = try d.loadK(mf, "fn_qsa_scores_int8", 256),
                .attn_sparse_gqa8_int8 = try d.loadK(mf, "fn_attn_sparse_gqa8_int8", 128),
                .attn_sparse_int8 = try d.loadK(mf, "fn_attn_sparse_int8", 16),
                .attn_merge_gate = try d.loadK(mf, "fn_attn_merge_gate", 16),
            };
        }
        return d;
    }

    /// Loads the fast Q4-G32 image for this variant (35B or 125B shape); the ops use it while `kf_q4` is set.
    pub fn loadQ4Fast(d: *Dev, variant: Variant, moe_ishard: bool) !void {
        const q4f = @import("xpu_q4fast.zig");
        const is2 = variant == .qwen4_35b and moe_ishard;
        const m = try d.g.module(if (variant == .qwen4_35b)
            (if (is2) &kbin.flashnext35_q4fast_is2 else &kbin.flashnext35_q4fast)
        else
            &kbin.flashnext_q4fast);
        const wg_md: u32 = if (is2) q4f.wg_moe_down / 2 else q4f.wg_moe_down;
        d.kf_q4 = .{
            .hc_down_1 = try d.loadK(m, "fn_hc_down_1_fast", q4f.wg_hc_down),
            .hc_down_mr = try d.loadK(m, "fn_hc_down_mr", q4f.wg_hc_down),
            .hc_upmix_1 = try d.loadK(m, "fn_hc_upmix_1_fast", q4f.wg_hc_upmix),
            .hc_upmix_mr = try d.loadK(m, "fn_hc_upmix_mr", q4f.wg_hc_upmix),
            .sh_up_1 = try d.loadK(m, "fn_moe_sh_up_1_fast", q4f.wg_sh_up),
            .sh_up_mr = try d.loadK(m, "fn_moe_sh_up_mr", q4f.wg_sh_up),
            .router_1 = try d.loadK(m, "fn_router_1_fast", q4f.wg_router),
            .router_mr = try d.loadK(m, "fn_router_mr", q4f.wg_router),
            .qmv1_bf16 = try d.loadK(m, "fn_qmv1_bf16_fast", q4f.wg_qmv),
            .qmv1_f32 = try d.loadK(m, "fn_qmv1_f32_fast", q4f.wg_qmv),
            .qmv16_bf16 = try d.loadK(m, "fn_qmv16_bf16_fast", q4f.wg_qmv),
            .qmv16_f32 = try d.loadK(m, "fn_qmv16_f32_fast", q4f.wg_qmv),
            .moe_up_1 = try d.loadK(m, "fn_moe_up_1_fast", q4f.wg_moe_up),
            .moe_up_mr = try d.loadK(m, "fn_moe_up_mr", q4f.wg_moe_up),
            .moe_down_1 = try d.loadK(m, "fn_moe_down_1_fast", wg_md),
            .moe_down_mr = try d.loadK(m, "fn_moe_down_mr", wg_md),
        };
    }

    /// Load the XPU_FAST_CTRL=1 kernel image for `variant` into `d.kf_ctrl`.
    pub fn loadCtrl(d: *Dev, variant: Variant) !void {
        const m = try d.g.module(if (variant == .qwen4_35b) &kbin.flashnext35_ctrlfast else &kbin.flashnext_ctrlfast);
        const ratio: usize = if (variant == .qwen4_35b) 2 else 3;
        d.kf_ctrl = .{
            .hc_writeback_norm = try d.loadK(m, "fn_hc_writeback_norm_fast", 256),
            .route_topk = try d.loadK(m, "fn_route_topk_fast", 16),
            .moe_compact = try d.loadK(m, "fn_moe_compact_fast", 256),
            .moe_combine = try d.loadK(m, "fn_moe_combine_fast", 64),
            .gdn_step_1 = try d.loadK(m, "fn_gdn_step_fused_1", @intCast(256 * ratio)),
            .gdn_ratio = ratio,
            .qsa_hist = try d.loadK(m, "fn_qsa_fast_hist", 256),
            .qsa_collect = try d.loadK(m, "fn_qsa_fast_collect", 256),
            .qsa_refine = try d.loadK(m, "fn_qsa_fast_refine", 256),
            .qsa_emit = try d.loadK(m, "fn_qsa_fast_emit", 256),
            .module = m,
        };
    }

    /// Load the XPU_FUSE_STEP=1 images for `variant` into `d.kf_fuse` and `d.kf_gdnx`.
    pub fn loadFuse(d: *Dev, variant: Variant, moe_ishard: bool) !void {
        const is35 = variant == .qwen4_35b;
        const is2 = is35 and moe_ishard;
        const ms = if (is35) ModelShape.qwen4_35b else ModelShape.fn125b;
        const mf = try d.g.module(if (is35)
            (if (is2) &kbin.flashnext35_fusefast_is2 else &kbin.flashnext35_fusefast)
        else
            &kbin.flashnext_fusefast);
        const wg_dc1 = if (is2) fuseWgDownCombine1(ms.topk) / 2 else fuseWgDownCombine1(ms.topk);
        const wg_dcm = if (is2) fuse_wg_down_combine_mr / 2 else fuse_wg_down_combine_mr;
        d.kf_fuse = .{
            .topk_compact_1 = try d.loadK(mf, "fn_route_topk_compact_1_fast", fuse_wg_topk_compact_1),
            .topk_compact_mr = try d.loadK(mf, "fn_route_topk_compact_mr_fast", fuse_wg_topk_compact_mr),
            .up_all_1 = try d.loadK(mf, "fn_moe_up_all_1_fast", fuse_wg_up_all),
            .up_all_mr = try d.loadK(mf, "fn_moe_up_all_mr_fast", fuse_wg_up_all),
            .down_combine_1 = try d.loadK(mf, "fn_moe_down_combine_1_fast", wg_dc1),
            .down_combine_mr = try d.loadK(mf, "fn_moe_down_combine_mr_fast", wg_dcm),
        };
        const mg = try d.g.module(if (is35) &kbin.flashnext35_gdnexact else &kbin.flashnext_gdnexact);
        const ratio = ms.gdn_nv / ms.gdn_nk;
        d.kf_gdnx = .{
            .step_1 = try d.loadK(mg, "fn_gdn_step_1_exact", @intCast(256 * ratio)),
            .step_mr = try d.loadK(mg, "fn_gdn_step_mr_exact", @intCast(256 * ratio)),
            .ratio = ratio,
        };
    }

    /// Load the XPU_VERIFY_FUSE=1 image for `variant` into `d.kf_vf`.
    pub fn loadVerifyFuse(d: *Dev, variant: Variant, moe_ishard: bool) !void {
        const is35 = variant == .qwen4_35b;
        const is2 = is35 and moe_ishard;
        const m = try d.g.module(if (is35)
            (if (is2) &kbin.flashnext35_verifyfuse_is2 else &kbin.flashnext35_verifyfuse)
        else
            &kbin.flashnext_verifyfuse);
        d.kf_vf = .{
            .router_route = try d.loadK(m, "fn_vf_router_route_mr", vf_wg_router_route),
            .down_combine = try d.loadK(m, "fn_vf_moe_down_combine_mr", vf_wg_down_combine),
            .hc_upmix = try d.loadK(m, "fn_vf_hc_upmix_mr_dpas", vf_wg_hc_upmix),
        };
    }

    /// Load the XPU_MOE_XMX_DPAS=1 image for `variant` into `d.kf_moe_xmx`.
    pub fn loadMoeXmx(d: *Dev, variant: Variant, moe_ishard: bool) !void {
        const moe_xmx = @import("xpu_moe_xmx.zig");
        const is35 = variant == .qwen4_35b;
        const is2 = is35 and moe_ishard;
        const m = try d.g.module(if (is35)
            (if (is2) &kbin.flashnext35_moexmx_is2 else &kbin.flashnext35_moexmx)
        else
            &kbin.flashnext_moexmx);
        d.kf_moe_xmx = .{
            .up_all_1 = try d.loadK(m, "fn_moe_xmx_up_all_1", moe_xmx.wg_up_1),
            .up_all = try d.loadK(m, "fn_moe_xmx_up_all", moe_xmx.wg_up),
            .down_all = try d.loadK(m, "fn_moe_xmx_down_all", moe_xmx.wg_down),
        };
    }

    /// Load the XPU_FAST_PREFILL=1|2 image for `variant` into `d.kf_prefill` (mode 2 also its W4A8 kernels; the
    /// W4A8 scratch is Runner.loadPrefillFast's).
    pub fn loadPrefillFast(d: *Dev, variant: Variant, mode: @import("xpu_prefill.zig").Mode, moe_ishard: bool) !void {
        const pf = @import("xpu_prefill.zig");
        const is35 = variant == .qwen4_35b;
        const is2 = is35 and moe_ishard;
        const ms = if (is35) ModelShape.qwen4_35b else ModelShape.fn125b;
        const m = try d.g.module(if (is35)
            (if (is2) &kbin.flashnext35_prefillfast_is2 else &kbin.flashnext35_prefillfast)
        else
            &kbin.flashnext_prefillfast);
        d.kf_prefill = .{
            .qmm_bf16 = try d.loadK(m, "fn_qmm_bf16_fast", pf.wg_qmm),
            .qmm_f32 = try d.loadK(m, "fn_qmm_f32_fast", pf.wg_qmm),
            .hc_down = try d.loadK(m, "fn_hc_down_wide_fast", pf.wgHcDown(ms.low)),
            .hc_upmix = try d.loadK(m, "fn_hc_upmix_dpas_fast", pf.wg_hc_upmix),
            .moe_up = try d.loadK(m, "fn_moe_up_dpas_fast", pf.wg_moe_up),
            .moe_down = try d.loadK(m, "fn_moe_down_dpas_fast", pf.wg_moe_down),
            .sh_up = try d.loadK(m, "fn_moe_sh_up_dpas_fast", pf.wg_sh_up),
            .moe_compact64 = try d.loadK(m, "fn_moe_compact64", pf.wg_compact),
            .moe_gather_bf16 = try d.loadK(m, "fn_moe_gather_bf16", pf.wg_gather_bf16),
            .moe_combine_bf16 = try d.loadK(m, "fn_moe_combine_bf16", pf.wg_combine),
            .moe_combine_f32 = try d.loadK(m, "fn_moe_combine_f32", pf.wg_combine),
            .hcd_tiles = pf.hcDownTilesPerWg(ms.low),
            .module = m,
        };
        if (mode != .w4a8) return;
        d.kf_prefill.?.w8 = .{
            .act_q8 = try d.loadK(m, "fn_act_q8_g32", pf.wg_act_q8),
            .gather_q8 = try d.loadK(m, "fn_moe_gather_q8", pf.wg_gather_q8),
            .qmm_bf16 = try d.loadK(m, "fn_qmm_bf16_w4a8", pf.wg_qmm_w8),
            .qmm_f32 = try d.loadK(m, "fn_qmm_f32_w4a8", pf.wg_qmm_w8),
            .qmm_bf16_64 = try d.loadK(m, "fn_qmm_bf16_w4a8_64", pf.wg_qmm_w8_64),
            .qmm_f32_64 = try d.loadK(m, "fn_qmm_f32_w4a8_64", pf.wg_qmm_w8_64),
            .hc_down = try d.loadK(m, "fn_hc_down_w4a8", pf.wgHcDown(ms.low)),
            .hc_upmix = try d.loadK(m, "fn_hc_upmix_w4a8", pf.wg_w8),
            .moe_up = try d.loadK(m, "fn_moe_up_w4a8", pf.wg_w8),
            .moe_down = try d.loadK(m, "fn_moe_down_w4a8", pf.wg_w8),
            .sh_up = try d.loadK(m, "fn_moe_sh_up_w4a8", pf.wg_w8),
        };
    }

    /// Load the WP-K14d V3 direct-build W4A8 QMM kernels (XPU_PF_QMM4=1|2|3) from fn_qmm_v3.cl (256 GRF) into `d.kf_qmmv3`.
    pub fn loadQmmv3(d: *Dev, variant: Variant, mode: u8) !void {
        const m = try d.g.module(if (variant == .qwen4_35b) &kbin.flashnext35_qmmv3 else &kbin.flashnext_qmmv3);
        d.kf_qmmv3 = .{
            .mode = mode,
            .bf16_256x128 = try d.loadK(m, "fn_qmm_bf16_w4a8_v3_256x128", 256),
            .f32_256x128 = try d.loadK(m, "fn_qmm_f32_w4a8_v3_256x128", 256),
            .bf16_128x256 = try d.loadK(m, "fn_qmm_bf16_w4a8_v3_128x256", 256),
            .f32_128x256 = try d.loadK(m, "fn_qmm_f32_w4a8_v3_128x256", 256),
            .bf16_128x128 = try d.loadK(m, "fn_qmm_bf16_w4a8_v3_128x128", 128),
            .f32_128x128 = try d.loadK(m, "fn_qmm_f32_w4a8_v3_128x128", 128),
            .router_v2 = try d.loadK(m, "fn_router_dpas_v2", 256),
        };
    }

    /// Load the XPU_GDN_CHUNK=1 image for `variant` (`fn_gdn_chunk.cl`) and fast front/norm twins (`fn_gdn_sub.cl`) into `d.kf_gdnchunk`.
    pub fn loadGdnChunk(d: *Dev, variant: Variant) !void {
        const m = try d.g.module(if (variant == .qwen4_35b) &kbin.flashnext35_gdnchunk else &kbin.flashnext_gdnchunk);
        const mg = try d.g.module(&kbin.flashnext_gdnsub);
        d.kf_gdnchunk = .{
            .prep = try d.loadK(m, "fn_gdn_chunk_prep", gdn_chunk_wg_prep),
            .scan = try d.loadK(m, "fn_gdn_chunk_scan", gdn_chunk_wg_scan),
            .prep_v3 = try d.loadK(m, "fn_gdn_chunk_prep_v3", gdn_chunk_wg_prep),
            .scan_v2 = try d.loadK(m, "fn_gdn_chunk_scan_v2", gdn_chunk_wg_scan),
            .front_fast = try d.loadK(mg, "fn_gdn_front_fast", 128),
            .norm_fast = try d.loadK(mg, "fn_gdn_norm_fast", 128),
            .module = m,
        };
    }

    /// Load the XPU_PREFILL_V2=1 kernels into `d.kf_v2` from the images already loaded: the W4A8 part needs the
    /// XPU_FAST_PREFILL=2 image, the HC norm part the XPU_FAST_CTRL=1 image, the GDN part the XPU_GDN_CHUNK=1 image
    /// (plus the shape-free flashnext_gdnsub image). A part whose image is missing stays null (its v1 path runs).
    /// The W4A8 scratch is Runner.loadPrefillV2's.
    pub fn loadPrefillV2(d: *Dev, variant: Variant, moe_ishard: bool) !void {
        const pf = @import("xpu_prefill.zig");
        const is35 = variant == .qwen4_35b;
        const ms = if (is35) ModelShape.qwen4_35b else ModelShape.fn125b;
        const local_moe_w = if (is35 and moe_ishard) ms.moe_w / 2 else ms.moe_w;
        var v: PrefillV2Kernels = .{};
        if (d.kf_prefill) |kp| if (kp.w8 != null) {
            const m = kp.module;
            v.w8 = .{
                .qmm_bf16 = try d.loadK(m, "fn_qmm_bf16_w4a8_v2", pf.wg_qmm_v2),
                .qmm_f32 = try d.loadK(m, "fn_qmm_f32_w4a8_v2", pf.wg_qmm_v2),
                .hc_down = try d.loadK(m, "fn_hc_down_w4a8_v2", pf.wgHcDownV2(ms.low)),
                .hc_upmix = try d.loadK(m, "fn_hc_upmix_w4a8_v2", pf.wg_hc_upmix_v2),
                .moe_up = try d.loadK(m, "fn_moe_up_w4a8_v2", pf.wgMoeUpV2(local_moe_w)),
                .moe_down = try d.loadK(m, "fn_moe_down_w4a8_v2", pf.wg_moe_down_v2),
                .sh_up_q8 = try d.loadK(m, "fn_moe_sh_up_w4a8_q8", pf.wg_w8),
                .combine_inv = try d.loadK(m, "fn_moe_combine_inv_bf16", pf.wg_combine_inv),
                .combine_inv_f32 = try d.loadK(m, "fn_moe_combine_inv_f32", pf.wg_combine_inv),
            };
        };
        if (d.kf_ctrl) |kc| {
            v.hc_pre4 = try d.loadK(kc.module, "fn_hc_writeback_norm_pre4", pf.wg_hc_pre4);
            v.hc_pre4_q8 = try d.loadK(kc.module, "fn_hc_writeback_norm_pre4_q8", pf.wg_hc_pre4);
        }
        if (d.kf_gdnchunk) |kc| {
            const mg = try d.g.module(&kbin.flashnext_gdnsub);
            v.gdn = .{
                .prep = try d.loadK(kc.module, "fn_gdn_chunk_prep_v2", gdn_chunk_wg_prep),
                .front_r0 = try d.loadK(mg, "fn_gdn_front_r0", 256),
                .norm_q8 = try d.loadK(mg, "fn_gdn_norm_q8", 128),
            };
        }
        d.kf_v2 = v;
    }

    /// Load the XPU_PF_MOE4=1|2 images (`fn_moe_glue128.cl` at 128 GRF + `fn_moe_v3.cl` at 256 GRF) into `d.kf_moev3`.
    pub fn loadMoeV3(d: *Dev, variant: Variant, moe_ishard: bool, mode: u8) !void {
        const is35 = variant == .qwen4_35b;
        const is2 = is35 and moe_ishard;
        const mg = try d.g.module(if (is35) &kbin.flashnext_moe_glue128_35 else &kbin.flashnext_moe_glue128);
        const mv = try d.g.module(if (is35)
            (if (is2) &kbin.flashnext_moev3_35_is2 else &kbin.flashnext_moev3_35)
        else
            &kbin.flashnext_moev3);
        d.kf_moev3 = .{
            .mode = mode,
            .compact128 = try d.loadK(mg, "fn_moe_compact128", 256),
            .gather_q8_v2 = try d.loadK(mg, "fn_moe_gather_q8_v2", 256),
            .combine_bf16_128 = try d.loadK(mg, "fn_moe_combine_bf16_128", 128),
            .combine_f32_128 = try d.loadK(mg, "fn_moe_combine_f32_128", 128),
            .up_128x128 = try d.loadK(mv, "fn_moe_up_w4a8_v3_128x128", 256),
            .up_64x256 = try d.loadK(mv, "fn_moe_up_w4a8_v3_64x256", 256),
            .down_v3 = try d.loadK(mv, "fn_moe_down_w4a8_v3", 256),
            .sh_up_q8_v2 = try d.loadK(mv, "fn_moe_sh_up_w4a8_q8_v2", 256),
        };
    }

    /// Load the XPU_ATTN_PREFILL=1 image (`fn_attn_prefill.cl`, both shapes, 5 kernels) into `d.kf_attnprefill`.
    pub fn loadAttnPrefill(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_attnprefill);
        d.kf_attnprefill = .{
            .gqa8 = try d.loadK(m, "fn_attn_prefill_gqa8_int8", attn_prefill_wg),
            .scores = try d.loadK(m, "fn_qsa_scores_xmx_int8", attn_prefill_wg),
            .scores_v2 = try d.loadK(m, "fn_qsa_scores_xmx_v2_int8", 128),
            .topk512 = try d.loadK(m, "fn_qsa_topk512_select", attn_prefill_wg),
            .union8 = try d.loadK(m, "fn_qsa_tile8_union", attn_prefill_wg),
            .tile8 = try d.loadK(m, "fn_attn_prefill_tile8_int8", attn_prefill_wg),
            .tile8_v4 = try d.loadK(m, "fn_attn_prefill_tile8_v4_int8", attn_prefill_wg),
            .tile8_v4s = try d.loadK(m, "fn_attn_prefill_tile8_v4s_int8", attn_prefill_wg),
            .prep_pf = try d.loadK(m, "fn_attn_prep_int8_pf", 128),
        };
    }

    /// XPU_PF_HC4=1: the 128-GRF HC prefill kernels from fn_hc_prefill.cl (images flashnext_hcprefill / flashnext35_hcprefill).
    pub fn loadHcPrefill(d: *Dev, variant: Variant) !void {
        const is35 = variant == .qwen4_35b;
        const wg_wbn_q8: u32 = if (is35) 64 else 80;
        const m = try d.g.module(if (is35) &kbin.flashnext35_hcprefill else &kbin.flashnext_hcprefill);
        d.hc_kernels = .{
            .upmix = try d.loadK(m, "fn_hc_upmix_pre128", 256),
            .down = try d.loadK(m, "fn_hc_down_pre128", 128),
            .writeback_norm = try d.loadK(m, "fn_hc_writeback_norm_pre8", 256),
            .act_q8 = try d.loadK(m, "fn_act_q8_g32_v2", 128),
            .rs_wbn_q8_f32 = try d.loadK(m, "fn_hc_rs_wbn_q8_f32", wg_wbn_q8),
            .rs_wbn_q8_bf16 = try d.loadK(m, "fn_hc_rs_wbn_q8_bf16", wg_wbn_q8),
            .rs_wb_only_f32 = try d.loadK(m, "fn_hc_rs_writeback_only_f32", 256),
            .rs_wb_only_bf16 = try d.loadK(m, "fn_hc_rs_writeback_only_bf16", 256),
            .stream_mean = try d.loadK(m, "fn_hc_stream_mean", 256),
            .module = m,
            .hcd_tiles = if (is35) 9 else 11,
            .wg_down = 128,
            .wg_upmix = 256,
            .wg_wbn_q8 = wg_wbn_q8,
        };
    }

    /// XPU_PF_HC_Q8=1: zero-spill 8-row-per-WG fn_hc_writeback_norm_pre8_q8 from the XPU_PF_HC4=1 image
    /// (hc_kernels.module); false when that image is not loaded.
    pub fn loadPfHcQ8(d: *Dev) !bool {
        const hck = d.hc_kernels orelse return false;
        d.hc_wbn_q8 = try d.loadK(hck.module, "fn_hc_writeback_norm_pre8_q8", hck.wg_wbn_q8);
        return true;
    }

    /// Load the XPU_L0_GRAPH=1 images (`fn_graph_kv.cl`, both shapes) into `d.kf_graph` and make the rank's regular
    /// queue. Kernel group sizes match the stock kernels.
    pub fn loadGraphKv(d: *Dev) !void {
        const kv = try d.g.module(&kbin.flashnext_graphkv);
        const ctrl = try d.g.module(&kbin.flashnext_graphctrl);
        d.kf_graph = .{
            .attn_prep = try d.loadK(kv, "fn_attn_prep_int8_dpos", 256),
            .qsa_pool = try d.loadK(kv, "fn_qsa_pool_int8_dpos", 128),
            .qsa_scores = try d.loadK(kv, "fn_qsa_scores_int8_dpos", 256),
            .qsa_hist = try d.loadK(ctrl, "fn_qsa_fast_hist_dpos", 256),
            .qsa_collect = try d.loadK(ctrl, "fn_qsa_fast_collect_dpos", 256),
            .qsa_refine = try d.loadK(ctrl, "fn_qsa_fast_refine_dpos", 256),
            .qsa_emit = try d.loadK(ctrl, "fn_qsa_fast_emit_dpos", 256),
        };
        d.reg_queue = try d.g.regularQueue(0, 0);
    }

    /// Load the XPU_DDTREE=1 images (`fn_ddtree.cl` + `fn_ddtree_gdn.cl`) into `d.kf_ddtree`.
    pub fn loadDdTree(d: *Dev, shape_35: bool) !void {
        const tree_bin: []const u8 = if (shape_35) &kbin.flashnext35_ddtree else &kbin.flashnext_ddtree;
        const gdn_bin: []const u8 = if (shape_35) &kbin.flashnext35_ddtree_gdn else &kbin.flashnext_ddtree_gdn;
        const tm = try d.g.module(tree_bin);
        const gm = try d.g.module(gdn_bin);
        const ratio: usize = if (shape_35) 2 else 3;
        const gdn_wg: u32 = @intCast(256 * ratio);
        d.kf_ddtree = .{
            .df2_lattice = try d.loadK(tm, "fn_df2_lattice", 256),
            .ple_conv_tree = try d.loadK(gm, "fn_ple_conv_tree", 512),
            .attn_prep_tree = try d.loadK(tm, "fn_attn_prep_int8_tree_dpos", 256),
            .qsa_tail_scores = try d.loadK(tm, "fn_tree_qsa_tail_scores", 128),
            .qsa_fix_nkr = try d.loadK(tm, "fn_tree_qsa_fix_nkr", 16),
            .attn_sparse_gqa8_tree = try d.loadK(tm, "fn_attn_sparse_gqa8_int8_tree_dpos", 128),
            .attn_sparse_tree = try d.loadK(tm, "fn_attn_sparse_int8_tree_dpos", 16),
            .compact_kv = try d.loadK(tm, "fn_tree_compact_kv_int8", 256),
            .shift_ple = try d.loadK(tm, "fn_tree_shift_ple", 256),
            .compact_rows = try d.loadK(tm, "fn_tree_compact_rows", 256),
            .gdn_tree_front = try d.loadK(gm, "fn_gdn_tree_front", gdn_wg),
            .gdn_tree_rec = try d.loadK(gm, "fn_gdn_tree_rec_1read", 128),
            .gdn_replay_path = try d.loadK(gm, "fn_gdn_replay_path_exact", gdn_wg),
            .gdn_replay_front = try d.loadK(gm, "fn_gdn_replay_front", 128),
            .gdn_replay_rec = try d.loadK(gm, "fn_gdn_replay_rec", 128),
            .gdn_shift_conv = try d.loadK(gm, "fn_tree_shift_gdn_conv", 256),
            .ratio = ratio,
        };
    }

    /// Load the XPU_MULTISLOT=1 images (`fn_multislot.cl`: exact, kv and ctrl parts) into `d.kf_ms`.
    pub fn loadMultiSlot(d: *Dev, shape_35: bool) !void {
        const em = try d.g.module(if (shape_35) &kbin.flashnext35_multislot else &kbin.flashnext_multislot);
        const km = try d.g.module(&kbin.flashnext_multislot_kv);
        const cm = try d.g.module(&kbin.flashnext_multislot_ctrl);
        const ratio: usize = if (shape_35) 2 else 3;
        d.kf_ms = .{
            .gdn_step = try d.loadK(em, "fn_ms_gdn_step", @intCast(256 * ratio)),
            .ple_conv = try d.loadK(em, "fn_ms_ple_conv", 512),
            .save_streams = try d.loadK(em, "fn_ms_save_streams", 256),
            .attn_prep = try d.loadK(km, "fn_ms_attn_prep_int8", 256),
            .qsa_pool = try d.loadK(km, "fn_ms_qsa_pool_int8", 128),
            .qsa_scores = try d.loadK(km, "fn_ms_qsa_scores_int8", 256),
            .attn_sparse_gqa8 = try d.loadK(km, "fn_ms_attn_sparse_gqa8_int8", 128),
            .qsa_hist = try d.loadK(cm, "fn_ms_qsa_fast_hist", 256),
            .qsa_collect = try d.loadK(cm, "fn_ms_qsa_fast_collect", 256),
            .qsa_refine = try d.loadK(cm, "fn_ms_qsa_fast_refine", 256),
            .qsa_emit = try d.loadK(cm, "fn_ms_qsa_fast_emit", 256),
            .ratio = ratio,
        };
    }

    /// Notes an append: work on the immediate list makes it dirty until the next host wait.
    pub fn appended(d: *Dev) void {
        if (d.list == d.imm_list) d.imm_dirty = true;
    }

    /// True while `d.list` is a regular list that a pass records into (no host wait is possible then).
    pub fn recording(d: *const Dev) bool {
        return d.list != d.imm_list;
    }

    /// Load the XPU_GPU_SAMPLE=1 race sampler image (`fn_sample.cl`, both shapes) into `d.kf_sample`.
    pub fn loadSample(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_sample);
        d.kf_sample = .{
            .race_part = try d.loadK(m, "fn_sample_race_part", race_parts),
            .race_final = try d.loadK(m, "fn_sample_race_final", race_parts),
        };
    }

    /// Load the XPU_PLE_VRAM=1 sharded VRAM PLE gather image (`fn_ple_vram.cl`, shape-free) into `d.ple_vram`.
    pub fn loadPleVram(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_plevram);
        d.ple_vram = .{
            .gather = try d.loadK(m, "fn_ple_gather_vram", 128),
            .gather_ids = try d.loadK(m, "fn_ple_gather_ids_vram", 128),
            .f32_to_bf16 = try d.loadK(m, "fn_ple_f32_to_bf16", 256),
        };
    }

    /// Load the DFlash2 drafter image (`--drafter`) into `d.kf_df2`.
    pub fn loadDFlash2(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_dflash2);
        d.kf_df2 = .{
            .tap_hc_mean = try d.loadK(m, "fn_df2_tap_hc_mean", 256),
            .tap_copy = try d.loadK(m, "fn_df2_tap_copy", 256),
            .embed_bf16 = try d.loadK(m, "fn_df2_embed_bf16", 256),
            .embed_q4 = try d.loadK(m, "fn_df2_embed_q4", 256),
            .rmsnorm = try d.loadK(m, "fn_df2_rmsnorm", 256),
            .add_rmsnorm = try d.loadK(m, "fn_df2_add_rmsnorm", 256),
            .conv = try d.loadK(m, "fn_df2_conv", 256),
            .ctx_kv = try d.loadK(m, "fn_df2_ctx_kv", 16),
            .block_qkv = try d.loadK(m, "fn_df2_block_qkv", 16),
            .attend = try d.loadK(m, "fn_df2_attend", 128),
            .attend_merge = try d.loadK(m, "fn_df2_attend_merge", 16),
            .block_attn_xmx = try d.loadK(m, "fn_df2_block_attn_xmx", 256),
            .silu_mul = try d.loadK(m, "fn_df2_silu_mul", 256),
            .topk_1 = try d.loadK(m, "fn_df2_topk16_stage1", 256),
            .topk_2 = try d.loadK(m, "fn_df2_topk16_stage2", 256),
            .topk_1_off = try d.loadK(m, "fn_df2_topk16_stage1_off", 256),
            .topk_merge = try d.loadK(m, "fn_df2_topk16_merge", 256),
            .walk = try d.loadK(m, "fn_df2_walk", 256),
        };
    }

    /// Load the WP-K11c fused DFlash2 trunk + register-Q attention image (`XPU_DF2_FAST=1`) into `d.kf_df2_fast`.
    pub fn loadDFlash2Fast(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_df2fast);
        d.kf_df2_fast = .{
            .embed_norm_bf16 = try d.loadK(m, "fn_df2_embed_norm_bf16", 256),
            .embed_norm_q4 = try d.loadK(m, "fn_df2_embed_norm_q4", 256),
            .conv_res_norm = try d.loadK(m, "fn_df2_conv_res_norm", 256),
            .cproj_conv0 = try d.loadK(m, "fn_df2_cproj_conv0", 256),
            .attend_fast = try d.loadK(m, "fn_df2_attend_fast", 128),
        };
    }

    /// Load the DCBD Stage 3 packed multi-stream DFlash2 image (`XPU_DF2_PACKED=1`) into `d.kf_df2_packed`.
    pub fn loadDFlash2Packed(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_df2packed);
        d.kf_df2_packed = .{
            .embed_norm_bf16 = try d.loadK(m, "fn_df2_embed_norm_packed_bf16", 256),
            .embed_norm_q4 = try d.loadK(m, "fn_df2_embed_norm_packed_q4", 256),
            .conv0 = try d.loadK(m, "fn_df2_conv0_packed", 256),
            .conv_res_norm = try d.loadK(m, "fn_df2_conv_res_norm_packed", 256),
            .block_qkv = try d.loadK(m, "fn_df2_block_qkv_packed", 16),
            .attend_fast = try d.loadK(m, "fn_df2_attend_fast_packed", 128),
            .gather_drafts = try d.loadK(m, "fn_df2_gather_drafts", 256),
            .walk = try d.loadK(m, "fn_df2_walk_packed", 256),
        };
    }

    /// Load the DCBD Stage 4 certified lossless lazy LM-head image (`XPU_LAZY_HEAD=1`) into `d.kf_lazy_head`.
    pub fn loadLazyHead(d: *Dev) !void {
        const m = try d.g.module(&kbin.flashnext_lazyhead);
        d.kf_lazy_head = .{
            .prep = try d.loadK(m, "fn_lazy_head_prep", 256),
            .q2_scan = try d.loadK(m, "fn_lazy_head_q2_scan", 64),
            .filter = try d.loadK(m, "fn_lazy_head_filter", 256),
            .q4_rescore = try d.loadK(m, "fn_lazy_head_q4_rescore", 128),
            .best = try d.loadK(m, "fn_lazy_head_best", 256),
        };
    }

    /// Load the DCBD Stage 5 prefix-safe MoE expert cutoff image (`XPU_MOE_CUTOFF=1..512`) into `d.kf_moe_cutoff`.
    pub fn loadMoeCutoff(d: *Dev, shape_35: bool) !void {
        const m = try d.g.module(if (shape_35) &kbin.flashnext35_moecutoff else &kbin.flashnext_moecutoff);
        d.kf_moe_cutoff = .{
            .init = try d.loadK(m, "fn_moe_cutoff_init", 16),
            .cutoff_mr = try d.loadK(m, "fn_moe_cutoff_mr", 256),
            .cutoff_multi_picks = try d.loadK(m, "fn_moe_cutoff_multi_picks", 16),
        };
    }

    fn loadK(d: *Dev, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
        const k = try d.g.kernel(m, name);
        try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
        try d.g.indirect(k);
        if (d.prof.name_count < d.prof.names.len) {
            d.prof.names[d.prof.name_count] = .{ .k = k, .name = std.mem.span(name) };
            d.prof.name_count += 1;
        }
        return k;
    }

    pub fn sync(d: *Dev) !void {
        // a regular list has no host wait: a recorded pass may not sync mid-pass
        if (d.recording()) return error.SyncWhileRecording;
        try ze.check(d.g.api.zeCommandListHostSynchronize(d.list, std.math.maxInt(u64)));
        d.imm_dirty = false;
        if (d.prof.on) {
            for (d.prof.events[0..d.prof.used], d.prof.kernel[0..d.prof.used]) |ev, k| {
                const t = try d.g.seconds(ev);
                try ze.check(d.g.api.zeEventHostReset(ev));
                for (0..d.prof.name_count) |i| {
                    if (d.prof.names[i].k == k) {
                        d.prof.total[i] += t;
                        d.prof.calls[i] += 1;
                        break;
                    }
                }
            }
            d.prof.used = 0;
        }
    }

    pub fn profReset(d: *Dev) void {
        d.prof.total = @splat(0);
        d.prof.calls = @splat(0);
    }

    pub fn profReport(d: *Dev, label: []const u8, wall_ms: f64, steps: usize) void {
        if (!d.prof.on) return;
        var idx: [d.prof.names.len]usize = undefined;
        var n_active: usize = 0;
        var gpu_ms: f64 = 0;
        for (0..d.prof.name_count) |i| {
            if (d.prof.calls[i] > 0) {
                idx[n_active] = i;
                n_active += 1;
                gpu_ms += d.prof.total[i] * 1e3;
            }
        }
        // sort descending by total
        for (0..n_active) |a| {
            for (a + 1..n_active) |b| {
                if (d.prof.total[idx[b]] > d.prof.total[idx[a]]) {
                    const t = idx[a];
                    idx[a] = idx[b];
                    idx[b] = t;
                }
            }
        }
        const bubble_ms = wall_ms - gpu_ms;
        const steps_f: f64 = @floatFromInt(@max(steps, 1));
        std.debug.print("[{s}] gpu_ms={d:.1} wall_ms={d:.1} bubble_ms={d:.1} gpu_ms/step={d:.2}\n", .{ label, gpu_ms, wall_ms, bubble_ms, gpu_ms / steps_f });
        for (0..n_active) |i| {
            const j = idx[i];
            const t_ms = d.prof.total[j] * 1e3;
            const avg_us = if (d.prof.calls[j] > 0) t_ms * 1e3 / @as(f64, @floatFromInt(d.prof.calls[j])) else 0;
            const pct = if (gpu_ms > 0) t_ms / gpu_ms * 100.0 else 0;
            std.debug.print("  {s:<28} calls={d:<8} total_ms={d:8.2} avg_us={d:8.1} ms/step={d:7.2} {d:5.1}%\n", .{ d.prof.names[j].name, d.prof.calls[j], t_ms, avg_us, t_ms / steps_f, pct });
        }
        d.profReset();
    }

    pub fn allocBuf(d: *Dev, bytes: usize) !*anyopaque {
        const sz = @max(bytes, 64);
        d.allocated += sz;
        return d.g.deviceAlloc(sz);
    }

    /// A buffer a peer GPU reads or writes over P2P (TP > 1): uncompressed (ze.Gpu.deviceAllocUncompressed).
    pub fn allocBufPeer(d: *Dev, bytes: usize) !*anyopaque {
        const sz = @max(bytes, 64);
        d.allocated += sz;
        return d.g.deviceAllocUncompressed(sz);
    }

    pub fn allocZeroPeer(d: *Dev, bytes: usize) !*anyopaque {
        const p = try d.allocBufPeer(bytes);
        try d.zeroBuf(p, bytes);
        return p;
    }

    pub fn freeBuf(d: *Dev, p: *anyopaque, bytes: usize) void {
        const sz = @max(bytes, 64);
        d.allocated -|= sz;
        d.g.free(p);
    }

    pub fn dropStaging(d: *Dev) void {
        if (d.staging.len > 0) {
            d.sync() catch {};
            d.g.free(d.staging.ptr);
            d.staging = &.{};
            d.staging_used = 0;
        }
    }

    /// Release the pinned host staging buffers (and their `owned.mems` entries) after a final sync.
    pub fn deinit(d: *Dev) void {
        if (d.snap_staging_b.len > 0) {
            d.sync() catch {};
            d.g.free(d.snap_staging_b.ptr);
            d.snap_staging_b = &.{};
        }
        if (d.snap_staging.len > 0) {
            d.sync() catch {};
            d.g.free(d.snap_staging.ptr);
            d.snap_staging = &.{};
            d.snap_staging_used = 0;
        }
    }

    pub fn copyIn(d: *Dev, dst: *anyopaque, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        if (d.staging.len == 0) {
            const cap: usize = 256 << 20;
            d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
            d.staging_used = 0;
        }
        var done: usize = 0;
        while (done < bytes.len) {
            if (d.staging_used + 64 >= d.staging.len) {
                try d.sync();
                d.staging_used = 0;
            }
            const avail = d.staging.len - d.staging_used;
            const n = @min(avail, bytes.len - done);
            @memcpy(d.staging[d.staging_used..][0..n], bytes[done .. done + n]);
            const p: *anyopaque = @ptrFromInt(@intFromPtr(dst) + done);
            const s_ptr: *const anyopaque = @ptrCast(d.staging.ptr + d.staging_used);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, p, s_ptr, n, null, 0, null));
            d.appended();
            d.staging_used = std.mem.alignForward(usize, d.staging_used + n, 64);
            done += n;
        }
    }

    pub fn upload(d: *Dev, bytes: []const u8) !*anyopaque {
        const p = try d.allocBuf(bytes.len);
        try d.copyIn(p, bytes);
        return p;
    }

    pub fn zeroBuf(d: *Dev, dst: *anyopaque, bytes: usize) !void {
        if (bytes == 0) return;
        if (d.staging.len == 0) {
            const cap: usize = 256 << 20;
            d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
            d.staging_used = 0;
        }
        if (d.staging_used > 0) {
            try d.sync();
            d.staging_used = 0;
        }
        const z = @min(d.staging.len, bytes);
        @memset(d.staging[0..z], 0);
        var done: usize = 0;
        while (done < bytes) {
            const n = @min(z, bytes - done);
            const p: *anyopaque = @ptrFromInt(@intFromPtr(dst) + done);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, p, d.staging.ptr, n, null, 0, null));
            d.appended();
            done += n;
        }
        try d.sync();
    }

    pub fn allocZero(d: *Dev, bytes: usize) !*anyopaque {
        const p = try d.allocBuf(bytes);
        try d.zeroBuf(p, bytes);
        return p;
    }

    pub fn copy(d: *Dev, dst: *anyopaque, src: *const anyopaque, bytes: usize) !void {
        if (bytes == 0) return;
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, src, bytes, null, 0, null));
        d.appended();
    }

    pub fn launch(d: *Dev, k: ze.H, groups: ze.GroupCount, args: anytype) !void {
        inline for (args, 0..) |v, i| try d.g.arg(k, @intCast(i), v);
        var ev: ze.H = null;
        if (d.prof.on) {
            if (d.prof.used == d.prof.events.len) try d.sync();
            ev = d.prof.events[d.prof.used];
            d.prof.kernel[d.prof.used] = k;
            d.prof.used += 1;
        }
        try ze.check(d.g.api.zeCommandListAppendLaunchKernel(d.list, k, &groups, ev, 0, null));
        d.appended();
    }
};

pub fn off(p: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// The pinned staging buffer for host-cache snapshot DMA: a lazily allocated 32 MiB hostAlloc.
/// Callers must set `r.gpus[rk] = d.g` after the first allocation so `owned.mems` stays tracked.
pub fn snapStaging(d: *Dev) ![]u8 {
    if (d.snap_staging.len == 0) {
        const cap: usize = 32 << 20;
        d.snap_staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
        d.snap_staging_used = 0;
    }
    return d.snap_staging;
}

/// XPU_HOST_CACHE_FAST=1: both staging buffers and their events, made once. Main thread only (it changes `d.g`);
/// the caller sets `r.gpus[rk] = d.g`.
pub fn snapPipeline(d: *Dev) !void {
    const first = try snapStaging(d);
    if (d.snap_staging_b.len == 0) d.snap_staging_b = @as([*]u8, @ptrCast(try d.g.hostAlloc(first.len)))[0..first.len];
    if (d.snap_evs[0] == null) d.snap_evs = try d.g.eventsHost(2);
}

/// Queue a host -> device copy of `src_host_bytes` (the full tensor) into `dst_dev`.
/// Small tensors pack into the 64-byte-aligned pinned staging buffer; sync+reset only when full.
/// Tensors larger than the staging buffer loop in staging-sized chunks.
pub fn copyFromHost(d: *Dev, dst_dev: *anyopaque, src_host_bytes: []const u8) !void {
    if (src_host_bytes.len == 0) return;
    const staging = try snapStaging(d);
    var done: usize = 0;
    while (done < src_host_bytes.len) {
        const n = @min(staging.len - d.snap_staging_used, src_host_bytes.len - done);
        @memcpy(staging[d.snap_staging_used..][0..n], src_host_bytes[done .. done + n]);
        const dst = off(dst_dev, done);
        const s_ptr: *const anyopaque = @ptrCast(staging.ptr + d.snap_staging_used);
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, s_ptr, n, null, 0, null));
        d.appended();
        d.snap_staging_used = std.mem.alignForward(usize, d.snap_staging_used + n, 64);
        done += n;
        if (d.snap_staging_used + 64 >= staging.len) {
            try d.sync();
            d.snap_staging_used = 0;
        }
    }
}

/// One staged device -> host copy pending in a `SaveBatch`.
pub const SavePending = struct { dst: []u8, off: usize, len: usize };

/// One staged-save chunk: `len` bytes at `off` of the source.
pub const SaveChunk = struct { off: usize, len: usize };

/// Pure chunk math for a staged save: fills `out` with the `(offset, len)` chunks that move `n` bytes
/// through a `staging_len` buffer. Returns the chunk count. Each chunk is at most `staging_len`.
pub fn saveChunks(n: usize, staging_len: usize, out: []SaveChunk) usize {
    std.debug.assert(staging_len > 0);
    var count: usize = 0;
    var done: usize = 0;
    while (done < n) {
        const len = @min(staging_len, n - done);
        out[count] = .{ .off = done, .len = len };
        count += 1;
        done += len;
    }
    return count;
}

/// Batched device -> host transfer through the pinned staging buffer. Pending slices are memcpy'd
/// out of staging at `flush()` (or when the staging buffer or the pending array is full).
pub const SaveBatch = struct {
    d: *Dev,
    staging: []u8,
    used: usize = 0,
    pending: [256]SavePending = undefined,
    pending_n: usize = 0,

    pub fn init(d: *Dev, staging: []u8) SaveBatch {
        return .{ .d = d, .staging = staging };
    }

    pub fn add(self: *SaveBatch, dst: []u8, src_dev: *anyopaque, n: usize) !void {
        if (n == 0) return;
        if (n > self.staging.len) {
            // Oversized tensor: flush pending first, then stream through staging in chunks.
            try self.flush();
            var done: usize = 0;
            while (done < n) {
                const chunk_n = @min(self.staging.len, n - done);
                const src = off(src_dev, done);
                try ze.check(self.d.g.api.zeCommandListAppendMemoryCopy(self.d.list, self.staging.ptr, src, chunk_n, null, 0, null));
                self.d.appended();
                try self.d.sync();
                @memcpy(dst[done .. done + chunk_n], self.staging[0..chunk_n]);
                done += chunk_n;
            }
            return;
        }
        if (self.pending_n >= self.pending.len or self.used + n > self.staging.len) try self.flush();
        const off_at = self.used;
        try ze.check(self.d.g.api.zeCommandListAppendMemoryCopy(self.d.list, self.staging.ptr + off_at, src_dev, n, null, 0, null));
        self.d.appended();
        self.pending[self.pending_n] = .{ .dst = dst, .off = off_at, .len = n };
        self.pending_n += 1;
        self.used = std.mem.alignForward(usize, self.used + n, 64);
    }

    /// Sync, then memcpy every pending slice out of staging into its host destination.
    pub fn flush(self: *SaveBatch) !void {
        if (self.pending_n == 0) return;
        try self.d.sync();
        for (self.pending[0..self.pending_n]) |p| {
            @memcpy(p.dst, self.staging[p.off..][0..p.len]);
        }
        self.pending_n = 0;
        self.used = 0;
    }
};

/// Discover the first Xe2 GPU's PCI device ID on the system (defaulting to 0xe211 B70 if XPU_DEVICE_ID is unset).
pub fn detectDeviceId() !u32 {
    if (try @import("sys").environment.read(?u32, "XPU_DEVICE_ID", null)) |id| return id;
    var lib = std.DynLib.open("libze_loader.so.1") catch return error.LoaderUnavailable;
    defer lib.close();
    const api = try ze.resolve(ze.Api, &lib);
    try ze.check(api.zeInit(1));
    var nd: u32 = 0;
    try ze.check(api.zeDriverGet(&nd, null));
    var drivers: [8]ze.H = @splat(null);
    nd = @min(nd, drivers.len);
    try ze.check(api.zeDriverGet(&nd, &drivers));
    for (drivers[0..nd]) |drv| {
        if (drv == null) continue;
        var nv: u32 = 0;
        try ze.check(api.zeDeviceGet(drv, &nv, null));
        var devs: [16]ze.H = @splat(null);
        nv = @min(nv, devs.len);
        try ze.check(api.zeDeviceGet(drv, &nv, &devs));
        for (devs[0..nv]) |dev| {
            if (dev == null) continue;
            var p: ze.DeviceProperties = .{};
            try ze.check(api.zeDeviceGetProperties(dev, &p));
            if (p.deviceId != 0) return p.deviceId;
        }
    }
    return error.NoDevice;
}

// Safetensors Store (drops non-PLE shard pages during load to preserve host RAM)

fn runtimePages(names: []const []const u8) bool {
    for (names) |name| if (std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null) return true;
    return false;
}

const Shard = struct {
    f: core.safetensors.File,
    io: std.Io,

    fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Shard {
        return .{ .f = try core.safetensors.File.open(gpa, io, path), .io = io };
    }

    fn close(self: *Shard) void {
        if (!runtimePages(self.f.names.keys())) self.f.release(std.heap.page_allocator);
        self.f.close(self.io);
    }

    fn get(self: *const Shard, name: []const u8) ?Tensor {
        return self.f.get(name);
    }
};

const Held = struct { rel: []u8, file: Shard };

pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    parsed: std.json.Parsed(std.json.Value),
    rel: []u8 = &.{},
    file: ?Shard = null,
    held: std.ArrayList(Held) = .empty,
    released: std.ArrayList(Held) = .empty,
    norm_offset: f32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Store {
        const index = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
        defer gpa.free(index);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index, gpa, .limited(1 << 26));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        errdefer parsed.deinit();
        _ = try core.safetensors.index.weightMap(parsed.value);
        return .{ .gpa = gpa, .io = io, .dir = dir, .parsed = parsed };
    }

    pub fn deinit(self: *Store) void {
        self.release();
        self.held.deinit(self.gpa);
        for (self.released.items) |*h| {
            h.file.close();
            self.gpa.free(h.rel);
        }
        self.released.deinit(self.gpa);
        if (self.file) |*f| f.close();
        self.file = null;
        if (self.rel.len != 0) self.gpa.free(self.rel);
        self.rel = &.{};
        self.parsed.deinit();
    }

    pub fn detectNorms(self: *Store, shp: TpShape) !void {
        var means: [layers_n]f64 = undefined;
        var buf: [160]u8 = undefined;
        for (0..shp.ms.layers_n) |i| {
            const name = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{i});
            const values = try asF32(self.gpa, try self.tensor(name));
            defer self.gpa.free(values);
            if (values.len != shp.ms.wide) return error.UnexpectedTensor;
            var sum: f64 = 0;
            for (values) |v| {
                if (!std.math.isFinite(v)) return error.InvalidNormConvention;
                sum += v;
            }
            means[i] = sum / @as(f64, @floatFromInt(values.len));
        }
        self.norm_offset = if (shp.ms.layers_n == 48)
            try norms.offset(48, means)
        else if (shp.ms.layers_n == 40)
            try norms.offset(40, means[0..40].*)
        else
            return error.UnsupportedFlashNextShape;
    }

    pub fn normScale(self: *const Store, gpa: std.mem.Allocator, t: Tensor) ![]f32 {
        const values = try asF32(gpa, t);
        errdefer gpa.free(values);
        for (values) |*v| {
            if (!std.math.isFinite(v.*)) return error.InvalidNormConvention;
            v.* += self.norm_offset;
        }
        return values;
    }

    pub fn release(self: *Store) void {
        for (self.held.items) |h| {
            self.released.append(self.gpa, h) catch {
                var kept = h.file;
                kept.close();
                self.gpa.free(h.rel);
            };
        }
        self.held.clearRetainingCapacity();
    }

    pub fn resolveKey(self: *const Store, requested: []const u8, buf: []u8) ![]const u8 {
        const wm = self.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
        if (wm.object.contains(requested)) return requested;
        const aliases = .{
            .{ "language_model.model.", "model.language_model." },
            .{ "language_model.lm_head.", "lm_head." },
            .{ "language_model.mtp.", "mtp." },
        };
        inline for (aliases) |pair| {
            if (std.mem.startsWith(u8, requested, pair[0])) {
                const name = try std.fmt.bufPrint(buf, "{s}{s}", .{ pair[1], requested[pair[0].len..] });
                if (wm.object.contains(name)) return name;
            }
        }
        return error.MissingTensor;
    }

    pub fn has(self: *const Store, requested: []const u8) bool {
        var mapped: [512]u8 = undefined;
        _ = self.resolveKey(requested, &mapped) catch return false;
        return true;
    }

    fn shardName(self: *const Store, key: []const u8) ![]const u8 {
        const wm = self.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
        const v = wm.object.get(key) orelse return error.MissingTensor;
        return v.string;
    }

    fn openShard(self: *Store, file: []const u8) !Held {
        const rel = try self.gpa.dupe(u8, file);
        errdefer self.gpa.free(rel);
        const path = try std.fs.path.join(self.gpa, &.{ self.dir, file });
        defer self.gpa.free(path);
        return .{ .rel = rel, .file = try Shard.load(self.gpa, self.io, path) };
    }

    pub fn hold(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        const file = try self.shardName(key);
        for (self.held.items) |*h| {
            if (std.mem.eql(u8, h.rel, file)) return h.file.get(key) orelse return error.MissingTensor;
        }
        try self.held.ensureUnusedCapacity(self.gpa, 1);
        for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) {
                self.held.appendAssumeCapacity(cached);
                _ = self.released.swapRemove(i);
                return self.held.items[self.held.items.len - 1].file.get(key) orelse return error.MissingTensor;
            }
        }
        self.held.appendAssumeCapacity(try self.openShard(file));
        return self.held.items[self.held.items.len - 1].file.get(key) orelse return error.MissingTensor;
    }

    fn use(self: *Store, key: []const u8) !void {
        const file = try self.shardName(key);
        if (self.file != null and std.mem.eql(u8, file, self.rel)) return;
        try self.released.ensureUnusedCapacity(self.gpa, 1);
        const next: Held = for (self.released.items, 0..) |cached, i| {
            if (std.mem.eql(u8, cached.rel, file)) break self.released.swapRemove(i);
        } else try self.openShard(file);
        if (self.file) |*f| {
            self.released.appendAssumeCapacity(.{ .rel = self.rel, .file = f.* });
        }
        self.rel = next.rel;
        self.file = next.file;
    }

    pub fn tensor(self: *Store, requested: []const u8) !Tensor {
        var mapped: [512]u8 = undefined;
        const key = try self.resolveKey(requested, &mapped);
        try self.use(key);
        return self.file.?.get(key) orelse return error.MissingTensor;
    }
};

pub fn asF32(gpa: std.mem.Allocator, t: Tensor) ![]f32 {
    if (t.rank != 1) return error.UnexpectedTensor;
    const out = try gpa.alloc(f32, t.dim(0));
    errdefer gpa.free(out);
    if (t.dtype == .f32 and t.bytes.len == out.len * 4) {
        for (out, 0..) |*o, i| o.* = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
    } else if (t.dtype == .bf16 and t.bytes.len == out.len * 2) {
        for (out, 0..) |*o, i| o.* = promote(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
    } else return error.UnexpectedTensor;
    return out;
}

test "Prof name registration, reset and sorting logic" {
    var p: Prof = .{};
    p.name_count = 3;
    p.names[0] = .{ .k = @as(ze.H, @ptrFromInt(1)), .name = "a" };
    p.names[1] = .{ .k = @as(ze.H, @ptrFromInt(2)), .name = "b" };
    p.names[2] = .{ .k = @as(ze.H, @ptrFromInt(3)), .name = "c" };
    p.total[0] = 1.0;
    p.total[1] = 3.0;
    p.total[2] = 2.0;
    p.calls[0] = 1;
    p.calls[1] = 2;
    p.calls[2] = 3;
    // simulate sorting logic
    var idx: [64]usize = undefined;
    var n_active: usize = 0;
    for (0..p.name_count) |i| {
        if (p.calls[i] > 0) {
            idx[n_active] = i;
            n_active += 1;
        }
    }
    for (0..n_active) |a| {
        for (a + 1..n_active) |b| {
            if (p.total[idx[b]] > p.total[idx[a]]) {
                const t = idx[a];
                idx[a] = idx[b];
                idx[b] = t;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 1), idx[0]);
    try std.testing.expectEqual(@as(usize, 2), idx[1]);
    try std.testing.expectEqual(@as(usize, 0), idx[2]);
    p.total = @splat(0);
    p.calls = @splat(0);
    try std.testing.expectEqual(@as(f64, 0), p.total[0]);
    try std.testing.expectEqual(@as(u64, 0), p.calls[0]);
}
