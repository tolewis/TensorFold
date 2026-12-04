//! Qwen3.8 Flash Next per-rank sequence state, snapshots, and scratch allocation on Intel Xe2.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const fwd = @import("xpu_forward.zig");
const dflash2 = @import("xpu_dflash2.zig");
const Runner = fwd.Runner;
const linear_n = ld.linear_n;
const attn_n = ld.attn_n;
const dims = ld.dims;
const streams = ld.streams;
const wide = ld.wide;
const low = ld.low;
const vocab = ld.vocab;
const slots = ld.slots;
const moe_w = ld.moe_w;
const head_dim = ld.head_dim;
const index_heads = ld.index_heads;
const index_dim = ld.index_dim;
const index_ratio = ld.index_ratio;
const index_idw = ld.index_idw;
const max_attn_slices = ld.max_attn_slices;
const ple_tail_n = ld.ple_tail_n;
const gdn_taps = ld.gdn_taps;
const max_tp = ld.max_tp;
const max_verify_rows = ld.max_verify_rows;
const attn_tile_rows = ld.attn_tile_rows;
const Dev = ld.Dev;
const TpShape = ld.TpShape;
const off = ld.off;

pub const RankSeq = struct {
    conv: [linear_n]*anyopaque = undefined, // [3, gdn_conv] bf16
    state: [linear_n]*anyopaque = undefined, // [nv, 128, 128] f32
    saved_proj: [linear_n]*anyopaque = undefined, // [max_verify_rows, gdn_pw] bf16 (per-stream rollback)
    tmp_state: [linear_n]*anyopaque = undefined, // [nv, 128, 128] f32 (per-stream rollback)
    kc: [attn_n]*anyopaque = undefined, // [cap, nkv, 256] bf16
    vc: [attn_n]*anyopaque = undefined, // [cap, nkv, 256] bf16
    ikc: [attn_n]*anyopaque = undefined, // [cap, 128] bf16
    pooled: [attn_n]*anyopaque = undefined, // [(cap + 3) / 4, 128] bf16
    // XPU_KV_INT8=1: kc, vc hold [cap, nkv, 256] int8, ikc the [ikc_ring, 128] bf16 ring, pooled [(cap + 3) / 4, 128] int8
    kc_s: [attn_n]?*anyopaque = @splat(null), // [cap, nkv] f32 (int8 only)
    vc_s: [attn_n]?*anyopaque = @splat(null), // [cap, nkv] f32 (int8 only)
    pooled_s: [attn_n]?*anyopaque = @splat(null), // [(cap + 3) / 4] f32 (int8 only)
    ple_tail: *anyopaque = undefined, // [9, 10240] bf16
    saved_ple_nrow: *anyopaque = undefined, // [max_verify_rows, 10240] bf16 (per-stream rollback)
    // MTP caches & saved hidden stream buffers
    mtp_kc: ?*anyopaque = null,
    mtp_vc: ?*anyopaque = null,
    mtp_ikc: ?*anyopaque = null,
    mtp_pooled: ?*anyopaque = null,
    mtp_kc_s: ?*anyopaque = null, // int8 only
    mtp_vc_s: ?*anyopaque = null, // int8 only
    mtp_pooled_s: ?*anyopaque = null, // int8 only
    last_streams: *anyopaque = undefined, // [10240] bf16 (prompt's final row)
    verify_streams: *anyopaque = undefined, // [max_verify_rows, 10240] bf16 (kept rows for MTP)
    mtp_out: *anyopaque = undefined, // [10240] bf16 (MTP chain step output)

    /// The caches of attention layer `ai`.
    pub fn layerKv(rs: *const RankSeq, ai: usize) KvRefs {
        return .{ .kc = rs.kc[ai], .vc = rs.vc[ai], .ikc = rs.ikc[ai], .pooled = rs.pooled[ai], .kc_s = rs.kc_s[ai], .vc_s = rs.vc_s[ai], .pooled_s = rs.pooled_s[ai] };
    }

    /// The caches of the MTP attention layer (only with an MTP head).
    pub fn mtpKv(rs: *const RankSeq) KvRefs {
        return .{ .kc = rs.mtp_kc.?, .vc = rs.mtp_vc.?, .ikc = rs.mtp_ikc.?, .pooled = rs.mtp_pooled.?, .kc_s = rs.mtp_kc_s, .vc_s = rs.mtp_vc_s, .pooled_s = rs.mtp_pooled_s };
    }

    fn setLayer(rs: *RankSeq, ai: usize, kv: KvRefs) void {
        rs.kc[ai] = kv.kc;
        rs.vc[ai] = kv.vc;
        rs.ikc[ai] = kv.ikc;
        rs.pooled[ai] = kv.pooled;
        rs.kc_s[ai] = kv.kc_s;
        rs.vc_s[ai] = kv.vc_s;
        rs.pooled_s[ai] = kv.pooled_s;
    }

    fn setMtp(rs: *RankSeq, kv: KvRefs) void {
        rs.mtp_kc = kv.kc;
        rs.mtp_vc = kv.vc;
        rs.mtp_ikc = kv.ikc;
        rs.mtp_pooled = kv.pooled;
        rs.mtp_kc_s = kv.kc_s;
        rs.mtp_vc_s = kv.vc_s;
        rs.mtp_pooled_s = kv.pooled_s;
    }
};

/// One attention layer's caches as the kernels take them; the scale buffers are null for bf16.
pub const KvRefs = struct {
    kc: *anyopaque,
    vc: *anyopaque,
    ikc: *anyopaque,
    pooled: *anyopaque,
    kc_s: ?*anyopaque = null,
    vc_s: ?*anyopaque = null,
    pooled_s: ?*anyopaque = null,
};

/// Rows of the int8 cache's indexer-key ring (row `pos & (ikc_ring - 1)`). One chunk writes at most `max_chunk_rows`
/// (2048) rows and the pool reads back at most 3 more (the open block), so a live row is never overwritten.
pub const ikc_ring: usize = 4096;

comptime {
    std.debug.assert(ld.max_chunk_rows + index_ratio - 1 < ikc_ring);
    std.debug.assert(ikc_ring % index_ratio == 0 and std.math.isPowerOfTwo(ikc_ring));
}

/// The ring row of the first row of the block open at position `at`: an int8 snapshot keeps rows [row, row + 4).
pub fn ringBlockRow(at: usize) usize {
    return (at & ~@as(usize, index_ratio - 1)) & (ikc_ring - 1);
}

/// Byte sizes of one attention layer's caches for one stream on one rank.
pub const AttnBytes = struct {
    kv: usize, // K or V: [n, nkv, 256] bf16, or int8 (256-byte rows)
    kv_s: usize, // K or V scales: [n, nkv] f32 (int8 only)
    ik: usize, // indexer keys: [n, 128] bf16, or the int8 cache's [ikc_ring, 128] bf16 ring
    pl: usize, // pooled indexer keys: [(n + 3) / 4, 128] bf16, or int8 (128-byte blocks)
    pl_s: usize, // pooled scales: [(n + 3) / 4] f32 (int8 only)

    /// A stream's caches at capacity `cap`.
    pub fn seq(nkv: usize, cap: usize, int8: bool) AttnBytes {
        const nb = (cap + index_ratio - 1) / index_ratio;
        const el: usize = if (int8) 1 else 2;
        return .{
            .kv = cap * nkv * head_dim * el,
            .kv_s = if (int8) cap * nkv * 4 else 0,
            .ik = (if (int8) ikc_ring else cap) * index_dim * 2,
            .pl = nb * index_dim * el,
            .pl_s = if (int8) nb * 4 else 0,
        };
    }

    /// What a snapshot at position `at` copies: `at` K/V rows, `(at + 3) / 4` pooled blocks, and the indexer keys of
    /// the open block (all `at` rows for bf16, the 4 ring rows from `ringBlockRow(at)` for int8).
    pub fn snap(nkv: usize, at: usize, int8: bool) AttnBytes {
        const nb = (at + index_ratio - 1) / index_ratio;
        const el: usize = if (int8) 1 else 2;
        return .{
            .kv = at * nkv * head_dim * el,
            .kv_s = if (int8) at * nkv * 4 else 0,
            .ik = (if (int8) index_ratio else at) * index_dim * 2,
            .pl = nb * index_dim * el,
            .pl_s = if (int8) nb * 4 else 0,
        };
    }

    pub fn total(b: AttnBytes) usize {
        return 2 * b.kv + 2 * b.kv_s + b.ik + b.pl + b.pl_s;
    }
};

fn allocOne(d: *Dev, bytes: usize, zero: bool) !*anyopaque {
    return if (zero) d.allocZero(bytes) else d.allocBuf(bytes);
}

fn allocKv(d: *Dev, b: AttnBytes, zero: bool) !KvRefs {
    return .{
        .kc = try allocOne(d, b.kv, zero),
        .vc = try allocOne(d, b.kv, zero),
        .ikc = try allocOne(d, b.ik, zero),
        .pooled = try allocOne(d, b.pl, zero),
        .kc_s = if (b.kv_s > 0) try allocOne(d, b.kv_s, zero) else null,
        .vc_s = if (b.kv_s > 0) try allocOne(d, b.kv_s, zero) else null,
        .pooled_s = if (b.pl_s > 0) try allocOne(d, b.pl_s, zero) else null,
    };
}

fn freeKv(d: *Dev, kv: KvRefs, b: AttnBytes) void {
    d.freeBuf(kv.kc, b.kv);
    d.freeBuf(kv.vc, b.kv);
    d.freeBuf(kv.ikc, b.ik);
    d.freeBuf(kv.pooled, b.pl);
    if (kv.kc_s) |p| d.freeBuf(p, b.kv_s);
    if (kv.vc_s) |p| d.freeBuf(p, b.kv_s);
    if (kv.pooled_s) |p| d.freeBuf(p, b.pl_s);
}

fn copyPart(d: *Dev, live: *anyopaque, kept: *anyopaque, bytes: usize, save: bool) !void {
    if (bytes == 0) return;
    if (save) try d.copy(kept, live, bytes) else try d.copy(live, kept, bytes);
}

/// Copy one layer's snapshot window between a stream's caches (`live`) and a snapshot's (`kept`), `b` from
/// `AttnBytes.snap`: `save` copies live into kept, else kept into live. `ik_at` is the live byte offset of the window.
fn copyKv(d: *Dev, live: KvRefs, kept: KvRefs, b: AttnBytes, ik_at: usize, save: bool) !void {
    try copyPart(d, live.kc, kept.kc, b.kv, save);
    try copyPart(d, live.vc, kept.vc, b.kv, save);
    try copyPart(d, off(live.ikc, ik_at), kept.ikc, b.ik, save);
    try copyPart(d, live.pooled, kept.pooled, b.pl, save);
    if (b.kv_s > 0) {
        try copyPart(d, live.kc_s.?, kept.kc_s.?, b.kv_s, save);
        try copyPart(d, live.vc_s.?, kept.vc_s.?, b.kv_s, save);
    }
    if (b.pl_s > 0) try copyPart(d, live.pooled_s.?, kept.pooled_s.?, b.pl_s, save);
}

pub const Seq = struct {
    slot: u32 = 0,
    cap: usize,
    pos: u32 = 0,
    history: [2]i64,
    ranks: [max_tp]RankSeq = undefined,
    // Pending verify-window rollback bookkeeping
    win_open: bool = false,
    win_pos0: u32 = 0,
    win_rows: u32 = 0,
    win_history: [2]i64 = .{ 0, 0 },
    win_ids: [max_verify_rows]u32 = @splat(0),
    // --drafter: the DFlash2 context ring, the open window's taps and the ring's cursors
    df: dflash2.SeqState = .{},
};

/// Prompt-cache snapshot at prompt position `at`.
pub const Snap = struct {
    at: u32,
    history: [2]i64,
    conv: [max_tp][linear_n]*anyopaque = undefined,
    state: [max_tp][linear_n]*anyopaque = undefined,
    kc: [max_tp][attn_n]*anyopaque = undefined,
    vc: [max_tp][attn_n]*anyopaque = undefined,
    ikc: [max_tp][attn_n]*anyopaque = undefined,
    pooled: [max_tp][attn_n]*anyopaque = undefined,
    ple_tail: [max_tp]*anyopaque = undefined,
    mtp_kc: [max_tp]?*anyopaque = @splat(null),
    mtp_vc: [max_tp]?*anyopaque = @splat(null),
    mtp_ikc: [max_tp]?*anyopaque = @splat(null),
    mtp_pooled: [max_tp]?*anyopaque = @splat(null),
    kc_s: [max_tp][attn_n]?*anyopaque = @splat(@splat(null)), // int8 only
    vc_s: [max_tp][attn_n]?*anyopaque = @splat(@splat(null)), // int8 only
    pooled_s: [max_tp][attn_n]?*anyopaque = @splat(@splat(null)), // int8 only
    mtp_kc_s: [max_tp]?*anyopaque = @splat(null), // int8 only
    mtp_vc_s: [max_tp]?*anyopaque = @splat(null), // int8 only
    mtp_pooled_s: [max_tp]?*anyopaque = @splat(null), // int8 only
    last_streams: [max_tp]*anyopaque = undefined,
    df_ring: ?*anyopaque = null, // --drafter: the stream's DFlash2 ring (rank 0)
    df_cur: dflash2.Cursor = .{},

    fn layerKv(sn: *const Snap, rk: usize, ai: usize) KvRefs {
        return .{ .kc = sn.kc[rk][ai], .vc = sn.vc[rk][ai], .ikc = sn.ikc[rk][ai], .pooled = sn.pooled[rk][ai], .kc_s = sn.kc_s[rk][ai], .vc_s = sn.vc_s[rk][ai], .pooled_s = sn.pooled_s[rk][ai] };
    }

    fn mtpKv(sn: *const Snap, rk: usize) KvRefs {
        return .{ .kc = sn.mtp_kc[rk].?, .vc = sn.mtp_vc[rk].?, .ikc = sn.mtp_ikc[rk].?, .pooled = sn.mtp_pooled[rk].?, .kc_s = sn.mtp_kc_s[rk], .vc_s = sn.mtp_vc_s[rk], .pooled_s = sn.mtp_pooled_s[rk] };
    }

    fn setLayer(sn: *Snap, rk: usize, ai: usize, kv: KvRefs) void {
        sn.kc[rk][ai] = kv.kc;
        sn.vc[rk][ai] = kv.vc;
        sn.ikc[rk][ai] = kv.ikc;
        sn.pooled[rk][ai] = kv.pooled;
        sn.kc_s[rk][ai] = kv.kc_s;
        sn.vc_s[rk][ai] = kv.vc_s;
        sn.pooled_s[rk][ai] = kv.pooled_s;
    }

    fn setMtp(sn: *Snap, rk: usize, kv: KvRefs) void {
        sn.mtp_kc[rk] = kv.kc;
        sn.mtp_vc[rk] = kv.vc;
        sn.mtp_ikc[rk] = kv.ikc;
        sn.mtp_pooled[rk] = kv.pooled;
        sn.mtp_kc_s[rk] = kv.kc_s;
        sn.mtp_vc_s[rk] = kv.vc_s;
        sn.mtp_pooled_s[rk] = kv.pooled_s;
    }
};

/// Per-rank activation scratch sized for up to `chunk_rows` (64) rows.
pub const RankActs = struct {
    ids: *anyopaque, // [chunk_rows] i32
    dummy: *anyopaque, // 4096 zero bytes
    h: *anyopaque, // [chunk_rows, 10240] bf16
    prompt_streams: *anyopaque, // [chunk_rows, 10240] bf16 (saved post-L47 streams for MTP prefill absorb)
    norm: *anyopaque, // [chunk_rows, 10240] bf16
    act: *anyopaque, // [chunk_rows, 320] bf16
    inj: *anyopaque, // [chunk_rows, 4] bf16
    mixed: *anyopaque, // [chunk_rows, 2560] bf16
    branch: *anyopaque, // [chunk_rows, 2560] f32
    mtp_branch: *anyopaque, // [chunk_rows, 2560] bf16
    proj: *anyopaque, // [chunk_rows, max(gdn_pw, attn_pw)] bf16
    // PLE scratch
    ple_emb: *anyopaque, // [chunk_rows, 2560] bf16
    ple_keys: *anyopaque, // [chunk_rows, 10240] bf16
    ple_vals: *anyopaque, // [chunk_rows, 2560] bf16
    ple_gated: *anyopaque, // [chunk_rows, 10240] bf16
    ple_pss: *anyopaque, // [chunk_rows, 4] f32
    ple_nrow: *anyopaque, // [chunk_rows, 10240] bf16
    // GDN scratch + verify window saved projections & temp end-states
    gq: *anyopaque, // [chunk_rows, nk, 128] f32
    gk: *anyopaque, // [chunk_rows, nk, 128] f32
    gv: *anyopaque, // [chunk_rows, nv, 128] f32
    ggb: *anyopaque, // [chunk_rows, nv, 2] f32
    ys: *anyopaque, // [chunk_rows, nv, 128] f32
    gout: *anyopaque, // [chunk_rows, nv * 128] bf16
    // QSA Attention scratch
    q: *anyopaque, // [chunk_rows, nq, 256] bf16
    iq: *anyopaque, // [chunk_rows, 4, 128] bf16
    qsa_sc: *anyopaque, // [chunk_rows, nb_max] f32
    qsa_ids: *anyopaque, // [chunk_rows, 2052] i32
    qsa_nkr: *anyopaque, // [chunk_rows] i32
    qsa_spr: *anyopaque, // [chunk_rows] i32
    pm: *anyopaque, // [chunk_rows, nq, 65] f32
    pl: *anyopaque, // [chunk_rows, nq, 65] f32
    po: *anyopaque, // [chunk_rows, nq, 65, 256] f32
    ao: *anyopaque, // [chunk_rows, nq, 256] bf16
    agated: *anyopaque, // [chunk_rows, nq * 256] bf16
    // MoE scratch
    router_l: *anyopaque, // [chunk_rows, 513] f32
    picks: *anyopaque, // [chunk_rows, 11] i32
    wts: *anyopaque, // [chunk_rows, 11] f32
    active: *anyopaque, // [chunk_rows * 10] i32
    exp_grp: *anyopaque, // [chunk_rows * 10] i32
    n_act: *anyopaque, // [4] i32
    row_list: *anyopaque, // [chunk_cap * 11] i32
    moe_act: *anyopaque, // [chunk_cap * 10, 640] bf16
    moe_down: *anyopaque, // [chunk_cap * 10, 2560] f32
    sh_act: *anyopaque, // [chunk_cap, sh_w] bf16
    sh_out: *anyopaque, // [chunk_cap, 2560] f32
    // Logits & Draft Head scratch
    shard_logits: *anyopaque, // [max_verify_rows, vocab_per] bf16
    shard_dlogits: ?*anyopaque = null, // [1, draft_len] bf16
    // Rank 0 full-vocab / draft-vocab buffers
    logits_bf16: ?*anyopaque = null, // [max_verify_rows, vocab] bf16
    dlogits_bf16: ?*anyopaque = null, // [1, draft_ids.len] bf16
    part_v: ?*anyopaque = null, // [max_verify_rows, 256] f32
    part_i: ?*anyopaque = null, // [max_verify_rows, 256] i32
    part_s: ?*anyopaque = null, // [max_verify_rows, 256] f32
    out_tok: ?*anyopaque = null, // [max_verify_rows] i32
    out_best: ?*anyopaque = null, // [max_verify_rows, 4] f32
    top64_v: ?*anyopaque = null, // [256 * 64] f32
    top64_i: ?*anyopaque = null, // [256 * 64] i32
    row_f32: ?*anyopaque = null, // [vocab] f32
    // XPU_FAST_CTRL=1 QSA select scratch (rows of one 64-row attention tile; see allocFastCtrl)
    qsa_fast: ?QsaFast = null,
    // XPU_GPU_SAMPLE=1 race sampler scratch (rank 0; see allocSample)
    race: ?Race = null,
};

/// Scratch of the GPU race sampler (fn_sample_race_part / fn_sample_race_final in fn_sample.cl), `max_verify_rows` rows.
pub const Race = struct {
    pos: *anyopaque, // [16] u64 keyed position of each row
    s: *anyopaque, // [16, 256] f32 best score of each part
    k: *anyopaque, // [16, 256] u32 its order key
    i: *anyopaque, // [16, 256] u32 its token id
    tok: *anyopaque, // [16] u32 the drawn token (0xFFFFFFFF: a nonfinite logit)
};

/// Allocate the XPU_GPU_SAMPLE=1 race scratch of rank 0 (48 KiB of parts, the positions and the tokens).
pub fn allocSample(d: *Dev, a: *RankActs) !void {
    const parts = max_verify_rows * ld.race_parts;
    a.race = .{
        .pos = try d.allocZero(max_verify_rows * 8),
        .s = try d.allocZero(parts * 4),
        .k = try d.allocZero(parts * 4),
        .i = try d.allocZero(parts * 4),
        .tok = try d.allocZero(max_verify_rows * 4),
    };
}

/// Scratch of the 4-launch QSA fast select (fn_qsa_fast_* in fn_ctrl_fast.cl) for `attn_tile_rows` rows.
pub const QsaFast = struct {
    hist: *anyopaque, // [64, 2048] i32 coarse histogram; fn_qsa_fast_refine clears each row it used
    cand: *anyopaque, // [64, 16, ceil(nb_max / 16)] u32 keys in the boundary bin, one region per partition
    cnt: *anyopaque, // [64, 16, 2] i32 (keys above the boundary bin, boundary-bin keys) per partition
    win: *anyopaque, // [64, 2] i32 (boundary bin, keys above it)
    meta: *anyopaque, // [64, 4] u32 (cut key, high, rem_need, 0)
    offs: *anyopaque, // [64, 16, 2] i32 output offsets (above the cut, at the cut) per partition
};

/// Allocate the XPU_FAST_CTRL=1 scratch of one rank: the QSA fast-select buffers sized for `nb_max` blocks a row.
pub fn allocFastCtrl(d: *Dev, a: *RankActs, nb_max: usize) !void {
    const parts = ld.qsa_parts;
    const cs = (nb_max + parts - 1) / parts;
    a.qsa_fast = .{
        .hist = try d.allocZero(attn_tile_rows * ld.qsa_bins * 4),
        .cand = try d.allocZero(attn_tile_rows * parts * cs * 4),
        .cnt = try d.allocZero(attn_tile_rows * parts * 2 * 4),
        .win = try d.allocZero(attn_tile_rows * 2 * 4),
        .meta = try d.allocZero(attn_tile_rows * 4 * 4),
        .offs = try d.allocZero(attn_tile_rows * parts * 2 * 4),
    };
}

pub fn allocHostSlice(comptime T: type, d0: *Dev, gpus: []ze.Gpu, count: usize) ![]T {
    const bytes = @max(count * @sizeOf(T), 64);
    const ptr = try d0.g.hostAlloc(bytes);
    for (gpus) |*g| try g.makeResident(ptr, bytes);
    const slice = @as([*]T, @ptrCast(@alignCast(ptr)))[0..count];
    @memset(slice, 0);
    return slice;
}

pub fn allocRankActs(d: *Dev, shp: TpShape, rk: usize, chunk_cap: usize, nb_max: usize, draft_total: usize, has_mtp: bool) !RankActs {
    const max_pw = @max(shp.gdn_pw, shp.attn_pw);
    const mtp_fc_rows = streams * chunk_cap;
    var a: RankActs = .{
        .ids = try d.allocZero(chunk_cap * 4),
        .dummy = try d.allocZero(4096),
        .h = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .prompt_streams = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .norm = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .act = try d.allocZero(chunk_cap * shp.ms.low * 2),
        .inj = try d.allocZero(chunk_cap * streams * 2),
        .mixed = try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .branch = try d.allocZero(chunk_cap * shp.ms.dims * 4),
        .mtp_branch = try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .proj = try d.allocZero(chunk_cap * max_pw * 2),
        .ple_emb = try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .ple_keys = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .ple_vals = try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .ple_gated = try d.allocZero(mtp_fc_rows * shp.ms.dims * 2),
        .ple_pss = try d.allocZero(chunk_cap * streams * 4),
        .ple_nrow = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .gq = try d.allocZero(chunk_cap * shp.nk * 128 * 4),
        .gk = try d.allocZero(chunk_cap * shp.nk * 128 * 4),
        .gv = try d.allocZero(chunk_cap * shp.nv * 128 * 4),
        .ggb = try d.allocZero(chunk_cap * shp.nv * 2 * 4),
        .ys = try d.allocZero(chunk_cap * shp.nv * 128 * 4),
        .gout = try d.allocZero(chunk_cap * shp.gdn_vdim * 2),
        .q = try d.allocZero(chunk_cap * shp.nq * head_dim * 2),
        .iq = try d.allocZero(chunk_cap * index_heads * index_dim * 2),
        .qsa_sc = try d.allocZero(attn_tile_rows * nb_max * 4),
        .qsa_ids = try d.allocZero(attn_tile_rows * index_idw * 4),
        .qsa_nkr = try d.allocZero(attn_tile_rows * 4),
        .qsa_spr = try d.allocZero(attn_tile_rows * 4),
        .pm = try d.allocZero(attn_tile_rows * shp.nq * max_attn_slices * 4),
        .pl = try d.allocZero(attn_tile_rows * shp.nq * max_attn_slices * 4),
        .po = try d.allocZero(attn_tile_rows * shp.nq * max_attn_slices * head_dim * 4),
        .ao = try d.allocZero(chunk_cap * shp.nq * head_dim * 2),
        .agated = try d.allocZero(chunk_cap * shp.attn_odim * 2),
        .router_l = try d.allocZero(chunk_cap * (shp.ms.experts_n + 1) * 4),
        .picks = try d.allocZero(chunk_cap * shp.ms.slots * 4),
        .wts = try d.allocZero(chunk_cap * shp.ms.slots * 4),
        .active = try d.allocZero(chunk_cap * shp.ms.topk * 4),
        .exp_grp = try d.allocZero(chunk_cap * shp.ms.topk * 4),
        .n_act = try d.allocZero(16),
        .row_list = try d.allocZero(chunk_cap * shp.ms.slots * 4),
        .moe_act = try d.allocZero(chunk_cap * shp.ms.topk * shp.ms.moe_w * 2),
        .moe_down = try d.allocZero(chunk_cap * shp.ms.topk * shp.ms.dims * 4),
        .sh_act = try d.allocZero(chunk_cap * @max(shp.sh_w, 16) * 2),
        .sh_out = try d.allocZero(chunk_cap * shp.ms.dims * 4),
        .shard_logits = try d.allocZero(max_verify_rows * shp.vocab_per * 2),
    };
    if (has_mtp) {
        const sl = shp.draftSlice(rk, draft_total);
        a.shard_dlogits = try d.allocZero(@max(sl.len * 2, 64));
    }
    if (rk == 0) {
        a.logits_bf16 = if (shp.tp == 1) a.shard_logits else try d.allocZero(max_verify_rows * vocab * 2);
        if (has_mtp) {
            a.dlogits_bf16 = if (shp.tp == 1) a.shard_dlogits else try d.allocZero(draft_total * 2);
        }
        a.part_v = try d.allocZero(max_verify_rows * 256 * 4);
        a.part_i = try d.allocZero(max_verify_rows * 256 * 4);
        a.part_s = try d.allocZero(max_verify_rows * 256 * 4);
        a.out_tok = try d.allocZero(max_verify_rows * 4);
        a.out_best = try d.allocZero(max_verify_rows * 4 * 4);
        a.top64_v = try d.allocZero(256 * 64 * 4);
        a.top64_i = try d.allocZero(256 * 64 * 4);
        a.row_f32 = try d.allocZero(vocab * 4);
    }
    return a;
}

/// One stream's per-rank bytes at capacity `cap`: GDN state, rollback copies, the attention caches (MTP included) and
/// the PLE window and saved streams.
pub fn seqBytes(shp: TpShape, has_mtp: bool, kv_int8: bool, cap: usize) usize {
    const conv_b = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b = shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * shp.gdn_pw * 2;
    const attn_total = shp.ms.attn_n + @as(usize, @intFromBool(has_mtp));
    return shp.ms.linear_n * (conv_b + 2 * st_b + sproj_b) + attn_total * AttnBytes.seq(shp.nkv, cap, kv_int8).total() + (ple_tail_n + 2 * max_verify_rows + 2) * shp.ms.wide * 2;
}

pub fn seqBytesPerRank(r: *const Runner, cap: usize) usize {
    return seqBytes(r.shp, r.has_mtp, r.kv_int8, cap) + if (r.df) |df| df.seqBytes() else 0;
}

pub fn initSeqValue(r: *Runner, cap: usize) !Seq {
    var s: Seq = .{
        .cap = cap,
        .pos = 0,
        .history = .{ r.eos, r.eos },
    };
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * r.shp.gdn_pw * 2;
    const ab = AttnBytes.seq(r.shp.nkv, cap, r.kv_int8);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        var rs: RankSeq = .{};
        for (0..r.shp.ms.linear_n) |li| {
            rs.conv[li] = try d.allocZero(conv_b);
            rs.state[li] = try d.allocZero(st_b);
            rs.saved_proj[li] = try d.allocZero(sproj_b);
            rs.tmp_state[li] = try d.allocZero(st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| rs.setLayer(ai, try allocKv(d, ab, true));
        rs.ple_tail = try d.allocZero(ple_tail_n * r.shp.ms.wide * 2);
        rs.saved_ple_nrow = try d.allocZero(max_verify_rows * r.shp.ms.wide * 2);
        if (r.has_mtp) rs.setMtp(try allocKv(d, ab, true));
        rs.last_streams = try d.allocZero(r.shp.ms.wide * 2);
        rs.verify_streams = try d.allocZero(max_verify_rows * r.shp.ms.wide * 2);
        rs.mtp_out = try d.allocZero(r.shp.ms.wide * 2);
        s.ranks[rk] = rs;
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        try df.initSeq(&r.devs[0], &s.df);
        r.gpus[0] = r.devs[0].g;
    }
    return s;
}

pub fn newSeq(r: *Runner) !*Seq {
    const s = try r.gpa.create(Seq);
    errdefer r.gpa.destroy(s);
    s.* = try r.initSeqValue(r.max_len);
    return s;
}

pub fn freeSeq(r: *Runner, s: *Seq) void {
    if (s == &r.own) return;
    if (r.cur == s) r.cur = &r.own;
    r.syncAll() catch {};
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * r.shp.gdn_pw * 2;
    const ab = AttnBytes.seq(r.shp.nkv, s.cap, r.kv_int8);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.ms.linear_n) |li| {
            d.freeBuf(rs.conv[li], conv_b);
            d.freeBuf(rs.state[li], st_b);
            d.freeBuf(rs.saved_proj[li], sproj_b);
            d.freeBuf(rs.tmp_state[li], st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| freeKv(d, rs.layerKv(ai), ab);
        d.freeBuf(rs.ple_tail, ple_tail_n * r.shp.ms.wide * 2);
        d.freeBuf(rs.saved_ple_nrow, max_verify_rows * r.shp.ms.wide * 2);
        if (rs.mtp_kc != null) freeKv(d, rs.mtpKv(), ab);
        d.freeBuf(rs.last_streams, r.shp.ms.wide * 2);
        d.freeBuf(rs.verify_streams, max_verify_rows * r.shp.ms.wide * 2);
        d.freeBuf(rs.mtp_out, r.shp.ms.wide * 2);
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        df.freeSeq(&r.devs[0], &s.df);
        r.gpus[0] = r.devs[0].g;
    }
    r.gpa.destroy(s);
}

pub fn bind(r: *Runner, s: *Seq) void {
    r.cur = s;
}

pub fn resetSeq(r: *Runner, s: *Seq) !void {
    try r.syncAll();
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.ms.linear_n) |li| {
            try d.zeroBuf(rs.conv[li], conv_b);
            try d.zeroBuf(rs.state[li], st_b);
        }
        try d.zeroBuf(rs.ple_tail, ple_tail_n * r.shp.ms.wide * 2);
    }
    if (r.df) |df| try df.resetSeq(&r.devs[0], &s.df);
    s.pos = 0;
    s.history = .{ r.eos, r.eos };
    s.win_open = false;
    s.win_rows = 0;
}

// Prompt Cache Snapshots

pub fn snapBytesFor(shp: TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32) u64 {
    const conv_b: u64 = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: u64 = shp.nv * 128 * 128 * 4;
    const attn_total: u64 = @as(u64, shp.ms.attn_n) + @as(u64, @intFromBool(has_mtp));
    const attn_b: u64 = AttnBytes.snap(shp.nkv, at, kv_int8).total();
    const per_rank = @as(u64, shp.ms.linear_n) * (conv_b + st_b) + attn_total * attn_b + (ple_tail_n + 1) * @as(u64, shp.ms.wide) * 2;
    return per_rank * @as(u64, tp);
}

pub fn snapBytes(r: *const Runner, at: u32) u64 {
    return snapBytesFor(r.shp, r.tp, r.has_mtp, r.kv_int8, at) + if (r.df) |df| @as(u64, df.ringBytes()) else 0;
}

pub fn snapSave(r: *Runner, at: u32) !*Snap {
    const s = r.cur;
    if (s.pos != at or s.win_open) return error.SnapshotOutOfStep;
    try r.syncAll();
    const sn = try r.gpa.create(Snap);
    sn.* = .{ .at = at, .history = s.history };
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(r.shp.nkv, at, r.kv_int8);
    const ik_at: usize = if (r.kv_int8) ringBlockRow(at) * index_dim * 2 else 0;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.ms.linear_n) |li| {
            sn.conv[rk][li] = try d.allocBuf(conv_b);
            sn.state[rk][li] = try d.allocBuf(st_b);
            try d.copy(sn.conv[rk][li], rs.conv[li], conv_b);
            try d.copy(sn.state[rk][li], rs.state[li], st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| {
            sn.setLayer(rk, ai, try allocKv(d, ab, false));
            try copyKv(d, rs.layerKv(ai), sn.layerKv(rk, ai), ab, ik_at, true);
        }
        sn.ple_tail[rk] = try d.allocBuf(ple_tail_n * r.shp.ms.wide * 2);
        try d.copy(sn.ple_tail[rk], rs.ple_tail, ple_tail_n * r.shp.ms.wide * 2);
        sn.last_streams[rk] = try d.allocBuf(r.shp.ms.wide * 2);
        try d.copy(sn.last_streams[rk], rs.last_streams, r.shp.ms.wide * 2);
        if (r.has_mtp) {
            sn.setMtp(rk, try allocKv(d, ab, false));
            try copyKv(d, rs.mtpKv(), sn.mtpKv(rk), ab, ik_at, true);
        }
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        const d0 = &r.devs[0];
        sn.df_ring = try d0.allocBuf(df.ringBytes());
        try d0.copy(sn.df_ring.?, s.df.ring.?, df.ringBytes());
        sn.df_cur = s.df.cur;
        r.gpus[0] = d0.g;
    }
    try r.syncAll();
    return sn;
}

pub fn snapRestore(r: *Runner, sn: *const Snap) !void {
    const s = r.cur;
    try r.syncAll();
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(r.shp.nkv, sn.at, r.kv_int8);
    const ik_at: usize = if (r.kv_int8) ringBlockRow(sn.at) * index_dim * 2 else 0;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.ms.linear_n) |li| {
            try d.copy(rs.conv[li], sn.conv[rk][li], conv_b);
            try d.copy(rs.state[rk * 0 + li], sn.state[rk][li], st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| try copyKv(d, rs.layerKv(ai), sn.layerKv(rk, ai), ab, ik_at, false);
        try d.copy(rs.ple_tail, sn.ple_tail[rk], ple_tail_n * r.shp.ms.wide * 2);
        try d.copy(rs.last_streams, sn.last_streams[rk], r.shp.ms.wide * 2);
        if (r.has_mtp) try copyKv(d, rs.mtpKv(), sn.mtpKv(rk), ab, ik_at, false);
    }
    if (r.df) |df| {
        // the ring as saved: no key of the stream's earlier context survives the restore
        if (sn.df_ring) |ring| {
            try r.devs[0].copy(s.df.ring.?, ring, df.ringBytes());
            s.df.cur = sn.df_cur;
        } else try df.resetSeq(&r.devs[0], &s.df);
    }
    try r.syncAll();
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_rows = 0;
}

pub fn snapDrop(r: *Runner, sn: *Snap) void {
    r.syncAll() catch {};
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(r.shp.nkv, sn.at, r.kv_int8);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        for (0..r.shp.ms.linear_n) |li| {
            d.freeBuf(sn.conv[rk][li], conv_b);
            d.freeBuf(sn.state[rk][li], st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| freeKv(d, sn.layerKv(rk, ai), ab);
        d.freeBuf(sn.ple_tail[rk], ple_tail_n * r.shp.ms.wide * 2);
        d.freeBuf(sn.last_streams[rk], r.shp.ms.wide * 2);
        if (sn.mtp_kc[rk] != null) freeKv(d, sn.mtpKv(rk), ab);
        r.gpus[rk] = d.g;
    }
    if (sn.df_ring) |ring| {
        if (r.df) |df| r.devs[0].freeBuf(ring, df.ringBytes());
        r.gpus[0] = r.devs[0].g;
    }
    r.gpa.destroy(sn);
}
