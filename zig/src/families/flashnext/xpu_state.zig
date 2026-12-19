//! Qwen3.8 Flash Next per-rank sequence state, snapshots, and scratch allocation on Intel Xe2.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const store = @import("xpu_store.zig");
const fwd = @import("xpu_forward.zig");
const dflash2 = @import("xpu_dflash2.zig");
const ddtree = @import("xpu_ddtree.zig");
const host_cache_dma = @import("xpu_host_cache_dma.zig");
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
const max_multi_rows = ld.max_multi_rows;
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
/// (8192 with XPU_CHUNK=8192) rows and the pool reads back at most 3 more (the open block), so a live row is never
/// overwritten (16384 rows x 128 bf16 = 4 MiB per attention layer).
pub const ikc_ring: usize = 16384;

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

/// A pointer into a host slab at `offset` (unaligned on purpose: the slab is 4096-aligned, the parts are 64-aligned).
pub fn slabPtr(slab: []align(4096) u8, offset: usize) *anyopaque {
    const p: [*]u8 = slab.ptr;
    return @ptrCast(@alignCast(p + offset));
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

pub const MediaState = struct {
    vis_feats: [max_tp]?*anyopaque = @splat(null),
    src_idx: [max_tp]?*anyopaque = @splat(null),
    rope_pos: [max_tp]?*anyopaque = @splat(null),
    n_prompt: u32 = 0,
    rope_delta: i32 = 0,
    n_llm: u32 = 0,
};

pub const Seq = struct {
    slot: u32 = 0,
    cap: usize,
    pos: u32 = 0,
    history: [2]i64,
    ranks: [max_tp]RankSeq = undefined,
    media: ?MediaState = null,
    // Pending verify-window rollback bookkeeping
    win_open: bool = false,
    win_is_tree: bool = false,
    win_pos0: u32 = 0,
    win_rows: u32 = 0,
    win_tree_meta: ddtree.TreeMeta = .{},
    win_history: [2]i64 = .{ 0, 0 },
    win_ids: [max_verify_rows]u32 = @splat(0),
    // --drafter: the DFlash2 context ring, the open window's taps and the ring's cursors
    df: dflash2.SeqState = .{},

    pub fn clearMedia(s: *Seq, r: *Runner) void {
        const m = s.media orelse return;
        const vis_bytes: usize = @as(usize, m.n_llm) * 2048 * 2;
        const idx_bytes: usize = @as(usize, m.n_prompt) * 4;
        const rope_bytes: usize = @as(usize, m.n_prompt) * 3 * 4;
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            if (m.vis_feats[rk]) |p| d.freeBuf(p, vis_bytes);
            if (m.src_idx[rk]) |p| d.freeBuf(p, idx_bytes);
            if (m.rope_pos[rk]) |p| d.freeBuf(p, rope_bytes);
        }
        s.media = null;
    }
};

/// Prompt-cache snapshot at prompt position `at`.
pub const Snap = struct {
    at: u32,
    history: [2]i64,
    rope_delta: i32 = 0,
    media_n_prompt: u32 = 0,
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
    /// Host-cache snapshot: one contiguous page-allocated slab backing every tensor (null in VRAM mode).
    host_slab: ?[]align(4096) u8 = null,

    fn layerKv(sn: *const Snap, rk: usize, ai: usize) KvRefs {
        return .{ .kc = sn.kc[rk][ai], .vc = sn.vc[rk][ai], .ikc = sn.ikc[rk][ai], .pooled = sn.pooled[rk][ai], .kc_s = sn.kc_s[rk][ai], .vc_s = sn.vc_s[rk][ai], .pooled_s = sn.pooled_s[rk][ai] };
    }

    fn mtpKv(sn: *const Snap, rk: usize) KvRefs {
        return .{ .kc = sn.mtp_kc[rk].?, .vc = sn.mtp_vc[rk].?, .ikc = sn.mtp_ikc[rk].?, .pooled = sn.mtp_pooled[rk].?, .kc_s = sn.mtp_kc_s[rk], .vc_s = sn.mtp_vc_s[rk], .pooled_s = sn.mtp_pooled_s[rk] };
    }

    pub fn setLayer(sn: *Snap, rk: usize, ai: usize, kv: KvRefs) void {
        sn.kc[rk][ai] = kv.kc;
        sn.vc[rk][ai] = kv.vc;
        sn.ikc[rk][ai] = kv.ikc;
        sn.pooled[rk][ai] = kv.pooled;
        sn.kc_s[rk][ai] = kv.kc_s;
        sn.vc_s[rk][ai] = kv.vc_s;
        sn.pooled_s[rk][ai] = kv.pooled_s;
    }

    pub fn setMtp(sn: *Snap, rk: usize, kv: KvRefs) void {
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
    d_ple_hist: ?*anyopaque = null, // [max_n] i64 (XPU_PLE_VRAM=1)
    d_ple_ids: ?*anyopaque = null, // [chunk_rows, heads] i64 (XPU_PLE_VRAM=1 tree/batch)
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
    shard_logits: *anyopaque, // [max_multi_rows, vocab_per] bf16
    shard_dlogits: ?*anyopaque = null, // [1, draft_len] bf16
    // Rank 0 full-vocab / draft-vocab buffers
    logits_bf16: ?*anyopaque = null, // [max_multi_rows, vocab] bf16
    dlogits_bf16: ?*anyopaque = null, // [1, draft_ids.len] bf16
    part_v: ?*anyopaque = null, // [max_multi_rows, 256] f32
    part_i: ?*anyopaque = null, // [max_multi_rows, 256] i32
    part_s: ?*anyopaque = null, // [max_multi_rows, 256] f32
    out_tok: ?*anyopaque = null, // [max_multi_rows] i32
    out_best: ?*anyopaque = null, // [max_multi_rows, 4] f32
    top64_v: ?*anyopaque = null, // [256 * 64] f32
    top64_i: ?*anyopaque = null, // [256 * 64] i32
    row_f32: ?*anyopaque = null, // [vocab] f32
    // XPU_FAST_CTRL=1 QSA select scratch (rows of one 64-row attention tile; see allocFastCtrl)
    qsa_fast: ?QsaFast = null,
    // XPU_GPU_SAMPLE=1 race sampler scratch (rank 0; see allocSample)
    race: ?Race = null,
    // XPU_GDN_CHUNK=1 chunked-WY GDN prefill scratch (see allocGdnChunk); null and 0 bytes when off
    gdn_chunk: ?GdnChunkScratch = null,
    // XPU_L0_GRAPH=1: the stream position a recorded pass's `_dpos` kernels read (one i32 in 64 bytes; Runner.loadGraph)
    d_pos: ?*anyopaque = null,
    d_ms: ?*anyopaque = null, // XPU_MULTISLOT=1: the shared pass's MultiSlotMeta (xpu_multislot.zig), copied from host_ms
    // XPU_ATTN_PREFILL=1 block unions of one 64-row attention tile (see allocAttnPrefill); null when off
    attn_union: ?AttnUnion = null,
    // XPU_DDTREE=1 tree verify scratch (see allocDdTree); null and 0 bytes when off
    ddtree: ?DdTreeScratch = null,
    // WP-K13d1 shared phase arena: single 256-byte-aligned allocation overlapping strictly disjoint per-phase scratch
    // (PLE A, GDN B, QSA C, MoE non-down D). Persistent buffers and `moe_down` (shared with W8Layout.dq) stay separate.
    phase_arena: ?PhaseArena = null,
};

pub const PhaseArena = struct {
    ptr: *anyopaque,
    bytes: usize,
};

/// Aligned byte totals of the four strictly disjoint scratch phases inside `RankActs.phase_arena`.
/// Note: `moe_down` is intentionally excluded because `XPU_FAST_PREFILL=2` (`W8Layout.shared`) stores dense `dq`
/// scratch inside `moe_down`, which is live during PLE/GDN/QSA GEMMs.
pub const PhaseSizes = struct {
    ple_a: usize,
    gdn_b: usize,
    qsa_c: usize,
    moe_d: usize,

    pub const align_bytes: usize = 256;

    inline fn al(bytes: usize) usize {
        return std.mem.alignForward(usize, bytes, align_bytes);
    }

    pub fn field(shp: TpShape, chunk_cap: usize, nb_max: usize, mtp_fc_rows: usize, qsa_rows: usize) PhaseSizes {
        const d = shp.ms.dims;
        const w = shp.ms.wide;
        const k = shp.ms.topk;
        const sl = shp.ms.slots;
        const qsa_sel_rows = @max(qsa_rows, @min(chunk_cap, ld.attn_tile_rows_prefill));
        return .{
            .ple_a = al(chunk_cap * d * 2) + al(chunk_cap * w * 2) + al(chunk_cap * d * 2) +
                al(mtp_fc_rows * d * 2) + al(chunk_cap * streams * 4) + al(chunk_cap * w * 2),
            .gdn_b = al(chunk_cap * shp.nk * 128 * 4) + al(chunk_cap * shp.nk * 128 * 4) +
                al(chunk_cap * shp.nv * 128 * 4) + al(chunk_cap * shp.nv * 2 * 4) +
                al(chunk_cap * shp.nv * 128 * 4) + al(chunk_cap * shp.gdn_vdim * 2),
            .qsa_c = al(chunk_cap * shp.nq * head_dim * 2) + al(chunk_cap * index_heads * index_dim * 2) +
                al(qsa_sel_rows * nb_max * 4) + al(qsa_sel_rows * index_idw * 4) + al(qsa_sel_rows * 4) + al(qsa_sel_rows * 4) +
                al(qsa_rows * shp.nq * max_attn_slices * 4) + al(qsa_rows * shp.nq * max_attn_slices * 4) +
                al(qsa_rows * shp.nq * max_attn_slices * head_dim * 4) + al(chunk_cap * shp.nq * head_dim * 2) +
                al(chunk_cap * shp.attn_odim * 2),
            .moe_d = al(chunk_cap * (shp.ms.experts_n + 1) * 4) + al(chunk_cap * sl * 4) + al(chunk_cap * sl * 4) +
                al(chunk_cap * k * 4) + al(chunk_cap * k * 4) + al(chunk_cap * sl * 4) +
                al(chunk_cap * k * shp.local_moe_w * 2) + al(chunk_cap * @max(shp.sh_w, 16) * 2) +
                al(chunk_cap * d * 4),
        };
    }

    pub fn total(s: PhaseSizes) usize {
        return @max(s.ple_a, @max(s.gdn_b, @max(s.qsa_c, s.moe_d)));
    }

    pub fn sum(s: PhaseSizes) usize {
        return s.ple_a + s.gdn_b + s.qsa_c + s.moe_d;
    }
};

/// Scratch of XPU_DDTREE=1 (16-node `c = 1 + 1` best-first tree verify):
/// - `d_tree`: 256-byte device copy of `xpu_ddtree.TreeMeta`
/// - `tree_scores`: `[7, 16, 16]` f32 DFlash-2 pairwise selector lattice scores (rank 0)
/// (GDN branch save/restore slots live 100% in on-chip SLM inside `fn_gdn_tree_rec_1read`: zero global state buffer.)
pub const DdTreeScratch = struct {
    d_tree: *anyopaque,
    tree_scores: *anyopaque,
};

/// Allocate the XPU_DDTREE=1 scratch of one rank.
pub fn allocDdTree(d: *Dev, a: *RankActs) !void {
    const scores_bytes = ddtree.max_lattice_depth * ddtree.topk * ddtree.topk * @sizeOf(f32);
    a.ddtree = .{
        .d_tree = try d.allocZero(@sizeOf(ddtree.TreeMeta)),
        .tree_scores = try d.allocZero(scores_bytes),
    };
}

/// Free the XPU_DDTREE=1 scratch of one rank.
pub fn freeDdTree(d: *Dev, a: *RankActs) void {
    const dt = a.ddtree orelse return;
    d.freeBuf(dt.d_tree, @sizeOf(ddtree.TreeMeta));
    d.freeBuf(dt.tree_scores, ddtree.max_lattice_depth * ddtree.topk * ddtree.topk * @sizeOf(f32));
    a.ddtree = null;
}

/// Scratch of the XPU_ATTN_PREFILL=1 sparse tiles: fn_qsa_tile8_union writes it, fn_attn_prefill_tile8_int8 reads it.
/// One slot per 8-row tile of an `attn_tile_rows_prefill`-row attention tile (64 tiles = 1.3 MiB).
pub const AttnUnion = struct {
    ids: *anyopaque, // [64, 4104] i32 union block ids, ascending
    mask: *anyopaque, // [64, 4104] u8: bit q = row q of the tile keeps the block
    cnt: *anyopaque, // [64] i32 union sizes

    pub const tiles = ld.attn_tile_rows_prefill / ld.attn_tile8_rows;
};

/// Allocate the XPU_ATTN_PREFILL=1 union scratch of one rank (165 KiB).
pub fn allocAttnPrefill(d: *Dev, a: *RankActs) !void {
    const n = AttnUnion.tiles * ld.attn_union_slots;
    a.attn_union = .{
        .ids = try d.allocZero(n * 4),
        .mask = try d.allocZero(n),
        .cnt = try d.allocZero(AttnUnion.tiles * 4),
    };
}

/// Scratch of the XPU_GDN_CHUNK=1 prefill: fn_gdn_chunk_prep writes it, fn_gdn_chunk_scan reads it (fn_gdn_chunk.cl).
/// One slot per (chunk c, value head hv), slot ch = c * nv + hv, for up to `chunk_cap` rows.
pub const GdnChunkScratch = struct {
    wt: *anyopaque, // [ch][8 row tiles][8 k tiles][hi, lo][8][16] bf16: W = T diag(beta gamma) K as DPAS A tiles
    ut: *anyopaque, // [ch][64][128] f32: U = T diag(beta) V
    qkt: *anyopaque, // [ch][8 row tiles][4 j tiles][hi, lo][8][16] bf16: QKc = D . tril(Q K^T) as DPAS A tiles
    dv: *anyopaque, // [ch][gamma[64], D[63][0..63]] f32
    bytes: Bytes,

    pub const Bytes = struct {
        wt: usize,
        ut: usize,
        qkt: usize,
        dv: usize,

        pub fn total(b: Bytes) usize {
            return b.wt + b.ut + b.qkt + b.dv;
        }
    };

    /// Per-slot element counts (WT_CH, UT_CH, QKT_CH, DV_CH in fn_gdn_chunk.cl).
    pub const wt_slot: usize = 8 * 8 * 2 * 128;
    pub const ut_slot: usize = ld.gdn_chunk_rows * 128;
    pub const qkt_slot: usize = 8 * 4 * 2 * 128;
    pub const dv_slot: usize = 2 * ld.gdn_chunk_rows;

    /// The bytes for `nv` value heads and up to `chunk_cap` rows.
    pub fn bytesFor(nv: usize, chunk_cap: usize) Bytes {
        const n = ld.gdnChunkCount(chunk_cap) * nv;
        return .{ .wt = n * wt_slot * 2, .ut = n * ut_slot * 4, .qkt = n * qkt_slot * 2, .dv = n * dv_slot * 4 };
    }
};

/// Allocate the XPU_GDN_CHUNK=1 scratch of one rank for `nv` value heads and up to `chunk_cap` rows.
pub fn allocGdnChunk(d: *Dev, a: *RankActs, nv: usize, chunk_cap: usize) !void {
    const b = GdnChunkScratch.bytesFor(nv, chunk_cap);
    const wt = try d.allocBuf(b.wt);
    errdefer d.freeBuf(wt, b.wt);
    const ut = try d.allocBuf(b.ut);
    errdefer d.freeBuf(ut, b.ut);
    const qkt = try d.allocBuf(b.qkt);
    errdefer d.freeBuf(qkt, b.qkt);
    const dv = try d.allocBuf(b.dv);
    a.gdn_chunk = .{ .wt = wt, .ut = ut, .qkt = qkt, .dv = dv, .bytes = b };
}

/// Bytes of the moe_down buffer of one rank: f32 [chunk_cap * topk, dims] (stock routed outputs). XPU_FAST_PREFILL=1
/// keeps its gathered BF16 pair rows and BF16 routed outputs there, XPU_FAST_PREFILL=2 its W4A8 scratch when it fits.
pub fn moeDownBytes(ms: ld.ModelShape, chunk_cap: usize) usize {
    return chunk_cap * ms.topk * ms.dims * 4;
}

/// Free the XPU_FAST_PREFILL=2 scratch buffer of one rank (after a sync); a no-op when it shares moe_down or is off.
pub fn freePrefillW8(d: *Dev) void {
    if (d.kf_prefill) |*kp| if (kp.w8) |*w8| {
        if (w8.own) |p| d.freeBuf(p, w8.layout.total);
        w8.own = null;
        w8.base = null;
    };
}

/// Free the XPU_PREFILL_V2=1 scratch buffer of one rank (after a sync); a no-op when it is off.
pub fn freePrefillV2(d: *Dev) void {
    if (d.kf_v2) |*v| if (v.w8) |*w| {
        if (w.base) |p| d.freeBuf(p, w.layout.total);
        w.base = null;
    };
}

/// Free the XPU_GDN_CHUNK=1 scratch of one rank (after a sync); a no-op when it is off.
pub fn freeGdnChunk(d: *Dev, a: *RankActs) void {
    const sc = a.gdn_chunk orelse return;
    d.freeBuf(sc.wt, sc.bytes.wt);
    d.freeBuf(sc.ut, sc.bytes.ut);
    d.freeBuf(sc.qkt, sc.bytes.qkt);
    d.freeBuf(sc.dv, sc.bytes.dv);
    a.gdn_chunk = null;
}

/// Scratch of the GPU race sampler (fn_sample_race_part / fn_sample_race_final in fn_sample.cl), `max_verify_rows` rows.
pub const Race = struct {
    pos: *anyopaque, // [16] u64 keyed position of each row
    s: *anyopaque, // [16, 256] f32 best score of each part
    k: *anyopaque, // [16, 256] u32 its order key
    i: *anyopaque, // [16, 256] u32 its token id
    tok: *anyopaque, // [16] u32 the drawn token (0xFFFFFFFF: a nonfinite logit)
};

/// Allocate the XPU_GPU_SAMPLE=1 race scratch of rank 0 (sized for max_multi_rows=48 so shared verify batches all
/// streams behind one host wait).
pub fn allocSample(d: *Dev, a: *RankActs) !void {
    const cap = ld.max_multi_rows;
    const parts = cap * ld.race_parts;
    a.race = .{
        .pos = try d.allocZero(cap * 8),
        .s = try d.allocZero(parts * 4),
        .k = try d.allocZero(parts * 4),
        .i = try d.allocZero(parts * 4),
        .tok = try d.allocZero(cap * 4),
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
    @memset(std.mem.sliceAsBytes(slice), 0);
    return slice;
}

/// The matching free for `allocHostSlice`: release the pinned host allocation back to the driver.
pub fn freeHostSlice(comptime T: type, d0: *Dev, gpus: []ze.Gpu, slice: []T) void {
    _ = gpus;
    if (slice.len > 0) d0.g.free(@ptrCast(slice.ptr));
}

fn arenaOff(base: *anyopaque, offset: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(base) + offset);
}

fn takeArena(cur: *usize, bytes: usize) usize {
    const at = cur.*;
    cur.* = std.mem.alignForward(usize, at + bytes, PhaseSizes.align_bytes);
    return at;
}

pub fn allocRankActs(d: *Dev, shp: TpShape, rk: usize, chunk_cap: usize, nb_max: usize, draft_total: usize, has_mtp: bool) !RankActs {
    const max_pw = @max(shp.gdn_pw, shp.attn_pw);
    const mtp_fc_rows = streams * chunk_cap;
    const dummy = try d.allocZero(4096);
    const sizes = PhaseSizes.field(shp, chunk_cap, nb_max, mtp_fc_rows, attn_tile_rows);
    const arena_total = sizes.total();
    const arena = try d.allocZero(arena_total);

    // Phase A: PLE (Layer 1, plus MTP post-layers)
    var cur: usize = 0;
    const off_ple_emb = takeArena(&cur, chunk_cap * shp.ms.dims * 2);
    const off_ple_keys = takeArena(&cur, chunk_cap * shp.ms.wide * 2);
    const off_ple_vals = takeArena(&cur, chunk_cap * shp.ms.dims * 2);
    const off_ple_gated = takeArena(&cur, mtp_fc_rows * shp.ms.dims * 2);
    const off_ple_pss = takeArena(&cur, chunk_cap * streams * 4);
    const off_ple_nrow = takeArena(&cur, chunk_cap * shp.ms.wide * 2);
    std.debug.assert(cur == sizes.ple_a and cur <= arena_total);

    // Phase B: GDN layers
    cur = 0;
    const off_gq = takeArena(&cur, chunk_cap * shp.nk * 128 * 4);
    const off_gk = takeArena(&cur, chunk_cap * shp.nk * 128 * 4);
    const off_gv = takeArena(&cur, chunk_cap * shp.nv * 128 * 4);
    const off_ggb = takeArena(&cur, chunk_cap * shp.nv * 2 * 4);
    const off_ys = takeArena(&cur, chunk_cap * shp.nv * 128 * 4);
    const off_gout = takeArena(&cur, chunk_cap * shp.gdn_vdim * 2);
    std.debug.assert(cur == sizes.gdn_b and cur <= arena_total);

    // Phase C: QSA attention layers (qsa_sc/ids/nkr/spr sized for 512-row QSA v3 tiles; pm/pl/po stay 64 rows)
    const qsa_sel_rows = ld.qsaSelRows(chunk_cap);
    cur = 0;
    const off_q = takeArena(&cur, chunk_cap * shp.nq * head_dim * 2);
    const off_iq = takeArena(&cur, chunk_cap * index_heads * index_dim * 2);
    const off_sc = takeArena(&cur, qsa_sel_rows * nb_max * 4);
    const off_ids = takeArena(&cur, qsa_sel_rows * index_idw * 4);
    const off_nkr = takeArena(&cur, qsa_sel_rows * 4);
    const off_spr = takeArena(&cur, qsa_sel_rows * 4);
    const off_pm = takeArena(&cur, attn_tile_rows * shp.nq * max_attn_slices * 4);
    const off_pl = takeArena(&cur, attn_tile_rows * shp.nq * max_attn_slices * 4);
    const off_po = takeArena(&cur, attn_tile_rows * shp.nq * max_attn_slices * head_dim * 4);
    const off_ao = takeArena(&cur, chunk_cap * shp.nq * head_dim * 2);
    const off_agated = takeArena(&cur, chunk_cap * shp.attn_odim * 2);
    std.debug.assert(cur == sizes.qsa_c and cur <= arena_total);

    // Phase D: MoE layers (excluding moe_down which stays separate because W8Layout.shared puts dense dq in it)
    cur = 0;
    const off_router_l = takeArena(&cur, chunk_cap * (shp.ms.experts_n + 1) * 4);
    const off_picks = takeArena(&cur, chunk_cap * shp.ms.slots * 4);
    const off_wts = takeArena(&cur, chunk_cap * shp.ms.slots * 4);
    const off_active = takeArena(&cur, chunk_cap * shp.ms.topk * 4);
    const off_exp_grp = takeArena(&cur, @max(chunk_cap * shp.ms.topk * 4, (shp.ms.experts_n + (chunk_cap * shp.ms.topk + 127) / 128) * 8));
    const off_row_list = takeArena(&cur, chunk_cap * shp.ms.slots * 4);
    const off_moe_act = takeArena(&cur, chunk_cap * shp.ms.topk * shp.local_moe_w * 2);
    const off_sh_act = takeArena(&cur, chunk_cap * @max(shp.sh_w, 16) * 2);
    const off_sh_out = takeArena(&cur, chunk_cap * shp.ms.dims * 4);
    std.debug.assert(cur == sizes.moe_d and cur <= arena_total);

    var a: RankActs = .{
        .ids = try d.allocZero(chunk_cap * 4),
        .dummy = dummy,
        .h = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .prompt_streams = if (has_mtp) try d.allocZero(chunk_cap * shp.ms.wide * 2) else dummy,
        .norm = try d.allocZero(chunk_cap * shp.ms.wide * 2),
        .act = try d.allocZero(chunk_cap * shp.ms.low * 2),
        .inj = try d.allocZero(chunk_cap * streams * 2),
        // TP > 1: XPU_TP_SP_HC AllGathers write the peer's mixed over P2P (uncompressed; Runner.initTp makes it resident)
        .mixed = if (shp.tp > 1) try d.allocZeroPeer(chunk_cap * shp.ms.dims * 2) else try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .branch = try d.allocZero(chunk_cap * shp.ms.dims * 4),
        .mtp_branch = try d.allocZero(chunk_cap * shp.ms.dims * 2),
        .proj = try d.allocZero(chunk_cap * max_pw * 2),
        .ple_emb = arenaOff(arena, off_ple_emb),
        .ple_keys = arenaOff(arena, off_ple_keys),
        .ple_vals = arenaOff(arena, off_ple_vals),
        .ple_gated = arenaOff(arena, off_ple_gated),
        .ple_pss = arenaOff(arena, off_ple_pss),
        .ple_nrow = arenaOff(arena, off_ple_nrow),
        .gq = arenaOff(arena, off_gq),
        .gk = arenaOff(arena, off_gk),
        .gv = arenaOff(arena, off_gv),
        .ggb = arenaOff(arena, off_ggb),
        .ys = arenaOff(arena, off_ys),
        .gout = arenaOff(arena, off_gout),
        .q = arenaOff(arena, off_q),
        .iq = arenaOff(arena, off_iq),
        .qsa_sc = arenaOff(arena, off_sc),
        .qsa_ids = arenaOff(arena, off_ids),
        .qsa_nkr = arenaOff(arena, off_nkr),
        .qsa_spr = arenaOff(arena, off_spr),
        .pm = arenaOff(arena, off_pm),
        .pl = arenaOff(arena, off_pl),
        .po = arenaOff(arena, off_po),
        .ao = arenaOff(arena, off_ao),
        .agated = arenaOff(arena, off_agated),
        .router_l = arenaOff(arena, off_router_l),
        .picks = arenaOff(arena, off_picks),
        .wts = arenaOff(arena, off_wts),
        .active = arenaOff(arena, off_active),
        .exp_grp = arenaOff(arena, off_exp_grp),
        .n_act = try d.allocZero(16),
        .row_list = arenaOff(arena, off_row_list),
        .moe_act = arenaOff(arena, off_moe_act),
        .moe_down = try d.allocZero(moeDownBytes(shp.ms, chunk_cap)),
        .sh_act = arenaOff(arena, off_sh_act),
        .sh_out = arenaOff(arena, off_sh_out),
        // TP > 1: rank 0 reads every rank's shard over P2P, so the shards are uncompressed
        .shard_logits = if (shp.tp > 1) try d.allocZeroPeer(max_multi_rows * shp.vocab_per * 2) else try d.allocZero(max_multi_rows * shp.vocab_per * 2),
        .phase_arena = .{ .ptr = arena, .bytes = arena_total },
    };
    if (has_mtp) {
        const sl = shp.draftSlice(rk, draft_total);
        a.shard_dlogits = if (shp.tp > 1) try d.allocZeroPeer(@max(sl.len * 2, 64)) else try d.allocZero(@max(sl.len * 2, 64));
    }
    if (rk == 0) {
        a.logits_bf16 = if (shp.tp == 1) a.shard_logits else try d.allocZero(max_multi_rows * vocab * 2);
        if (has_mtp) {
            a.dlogits_bf16 = if (shp.tp == 1) a.shard_dlogits else try d.allocZero(draft_total * 2);
        }
        a.part_v = try d.allocZero(max_multi_rows * 256 * 4);
        a.part_i = try d.allocZero(max_multi_rows * 256 * 4);
        a.part_s = try d.allocZero(max_multi_rows * 256 * 4);
        a.out_tok = try d.allocZero(max_multi_rows * 4);
        a.out_best = try d.allocZero(max_multi_rows * 4 * 4);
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

pub fn newSeqCap(r: *Runner, cap: usize) !*Seq {
    const s = try r.gpa.create(Seq);
    errdefer r.gpa.destroy(s);
    s.* = try r.initSeqValue(cap);
    return s;
}

pub fn freeSeq(r: *Runner, s: *Seq) void {
    if (s == &r.own) return;
    if (r.cur == s) r.cur = &r.own;
    r.flushDeferred() catch {};
    s.clearMedia(r);
    // XPU_L0_GRAPH=1: the passes recorded on this stream point at the buffers freed below
    r.graphs.invalidateSeq(@intFromPtr(s), r.graphDropper());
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
    try r.flushDeferred();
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
    s.win_is_tree = false;
    s.win_rows = 0;
}

// Prompt Cache Snapshots

/// Byte offsets of one snapshot's tensors inside a single contiguous host slab.
pub const SlabCursor = struct {
    offset: usize = 0,

    /// Reserve `bytes` at the next 64-byte-aligned offset; returns the offset.
    pub fn take(c: *SlabCursor, bytes: usize) usize {
        const start = std.mem.alignForward(usize, c.offset, 64);
        c.offset = start + bytes;
        return start;
    }

    /// Total slab size, rounded up to the 4096-byte page boundary.
    pub fn total(c: *const SlabCursor) usize {
        return std.mem.alignForward(usize, c.offset, 4096);
    }
};

/// One tensor's slot in a host slab.
pub const SlabPart = struct { offset: usize, len: usize, tag: []const u8 };

/// Pure layout calculator: fills `out` with the 64-byte-aligned slots of every tensor a snapshot
/// holds across all `tp` ranks (linear conv + state, attention KV/scales/ikc/pooled, ple_tail,
/// last_streams, optional MTP KV, optional DFlash2 ring). Returns the part count.
pub fn hostSlabParts(shp: TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32, df_ring_bytes: usize, out: []SlabPart) usize {
    const conv_b: usize = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(shp.nkv, at, kv_int8);
    const ple_b: usize = ple_tail_n * shp.ms.wide * 2;
    const last_b: usize = shp.ms.wide * 2;
    var cur = SlabCursor{};
    var n: usize = 0;
    for (0..tp) |_| {
        for (0..shp.ms.linear_n) |_| {
            out[n] = .{ .offset = cur.take(conv_b), .len = conv_b, .tag = "conv" };
            n += 1;
            out[n] = .{ .offset = cur.take(st_b), .len = st_b, .tag = "state" };
            n += 1;
        }
        for (0..shp.ms.attn_n) |_| {
            out[n] = .{ .offset = cur.take(ab.kv), .len = ab.kv, .tag = "kc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.kv), .len = ab.kv, .tag = "vc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.ik), .len = ab.ik, .tag = "ikc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.pl), .len = ab.pl, .tag = "pooled" };
            n += 1;
            if (ab.kv_s > 0) {
                out[n] = .{ .offset = cur.take(ab.kv_s), .len = ab.kv_s, .tag = "kc_s" };
                n += 1;
                out[n] = .{ .offset = cur.take(ab.kv_s), .len = ab.kv_s, .tag = "vc_s" };
                n += 1;
                out[n] = .{ .offset = cur.take(ab.pl_s), .len = ab.pl_s, .tag = "pooled_s" };
                n += 1;
            }
        }
        out[n] = .{ .offset = cur.take(ple_b), .len = ple_b, .tag = "ple_tail" };
        n += 1;
        out[n] = .{ .offset = cur.take(last_b), .len = last_b, .tag = "last_streams" };
        n += 1;
        if (has_mtp) {
            out[n] = .{ .offset = cur.take(ab.kv), .len = ab.kv, .tag = "mtp_kc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.kv), .len = ab.kv, .tag = "mtp_vc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.ik), .len = ab.ik, .tag = "mtp_ikc" };
            n += 1;
            out[n] = .{ .offset = cur.take(ab.pl), .len = ab.pl, .tag = "mtp_pooled" };
            n += 1;
            if (ab.kv_s > 0) {
                out[n] = .{ .offset = cur.take(ab.kv_s), .len = ab.kv_s, .tag = "mtp_kc_s" };
                n += 1;
                out[n] = .{ .offset = cur.take(ab.kv_s), .len = ab.kv_s, .tag = "mtp_vc_s" };
                n += 1;
                out[n] = .{ .offset = cur.take(ab.pl_s), .len = ab.pl_s, .tag = "mtp_pooled_s" };
                n += 1;
            }
        }
    }
    if (df_ring_bytes > 0) {
        out[n] = .{ .offset = cur.take(df_ring_bytes), .len = df_ring_bytes, .tag = "df_ring" };
        n += 1;
    }
    return n;
}

/// The exact host-slab size (4096-aligned) for a snapshot at position `at`.
pub fn hostSlabLayout(shp: TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32, df_ring_bytes: usize) usize {
    var cur = SlabCursor{};
    const conv_b: usize = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(shp.nkv, at, kv_int8);
    const ple_b: usize = ple_tail_n * shp.ms.wide * 2;
    const last_b: usize = shp.ms.wide * 2;
    for (0..tp) |_| {
        for (0..shp.ms.linear_n) |_| {
            _ = cur.take(conv_b);
            _ = cur.take(st_b);
        }
        for (0..shp.ms.attn_n) |_| {
            _ = cur.take(ab.kv);
            _ = cur.take(ab.kv);
            _ = cur.take(ab.ik);
            _ = cur.take(ab.pl);
            if (ab.kv_s > 0) {
                _ = cur.take(ab.kv_s);
                _ = cur.take(ab.kv_s);
                _ = cur.take(ab.pl_s);
            }
        }
        _ = cur.take(ple_b);
        _ = cur.take(last_b);
        if (has_mtp) {
            _ = cur.take(ab.kv);
            _ = cur.take(ab.kv);
            _ = cur.take(ab.ik);
            _ = cur.take(ab.pl);
            if (ab.kv_s > 0) {
                _ = cur.take(ab.kv_s);
                _ = cur.take(ab.kv_s);
                _ = cur.take(ab.pl_s);
            }
        }
    }
    if (df_ring_bytes > 0) _ = cur.take(df_ring_bytes);
    return cur.total();
}

pub fn snapBytesFor(shp: TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32) u64 {
    const conv_b: u64 = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: u64 = shp.nv * 128 * 128 * 4;
    const attn_total: u64 = @as(u64, shp.ms.attn_n) + @as(u64, @intFromBool(has_mtp));
    const attn_b: u64 = AttnBytes.snap(shp.nkv, at, kv_int8).total();
    const per_rank = @as(u64, shp.ms.linear_n) * (conv_b + st_b) + attn_total * attn_b + (ple_tail_n + 1) * @as(u64, shp.ms.wide) * 2;
    return per_rank * @as(u64, tp);
}

pub fn snapBytes(r: *const Runner, at: u32) u64 {
    if (r.host_cache) {
        const df_ring_bytes: usize = if (r.df) |df| df.ringBytes() else 0;
        return hostSlabLayout(r.shp, r.tp, r.has_mtp, r.kv_int8, at, df_ring_bytes);
    }
    return snapBytesFor(r.shp, r.tp, r.has_mtp, r.kv_int8, at) + if (r.df) |df| @as(u64, df.ringBytes()) else 0;
}

pub fn snapSave(r: *Runner, at: u32) !*Snap {
    const s = r.cur;
    if (s.pos != at or s.win_open) return error.SnapshotOutOfStep;
    try r.flushDeferred();
    const sn = try r.gpa.create(Snap);
    errdefer r.gpa.destroy(sn);
    sn.* = .{ .at = at, .history = s.history };
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(r.shp.nkv, at, r.kv_int8);
    const ik_at: usize = if (r.kv_int8) ringBlockRow(at) * index_dim * 2 else 0;
    if (r.host_cache and r.host_cache_fast) return host_cache_dma.saveFast(r, sn, s);
    if (r.host_cache) return snapSaveHost(r, sn, s, at, conv_b, st_b, ab, ik_at);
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

fn snapSaveHost(r: *Runner, sn: *Snap, s: *Seq, at: u32, conv_b: usize, st_b: usize, ab: AttnBytes, ik_at: usize) !*Snap {
    _ = at;
    const df_ring_bytes: usize = if (r.df) |df| df.ringBytes() else 0;
    const total = hostSlabLayout(r.shp, r.tp, r.has_mtp, r.kv_int8, sn.at, df_ring_bytes);
    const slab = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(4096), total);
    errdefer std.heap.page_allocator.free(slab);
    sn.host_slab = slab;
    var cur = SlabCursor{};
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        const staging = try store.snapStaging(d);
        r.gpus[rk] = d.g; // keep the host-allocated staging buffer tracked in owned.mems
        var batch = store.SaveBatch.init(d, staging);
        for (0..r.shp.ms.linear_n) |li| {
            const conv_off = cur.take(conv_b);
            sn.conv[rk][li] = slabPtr(slab, conv_off);
            try batch.add(slab[conv_off..][0..conv_b], rs.conv[li], conv_b);
            const st_off = cur.take(st_b);
            sn.state[rk][li] = slabPtr(slab, st_off);
            try batch.add(slab[st_off..][0..st_b], rs.state[li], st_b);
        }
        for (0..r.shp.ms.attn_n) |ai| {
            const live = rs.layerKv(ai);
            var kept: KvRefs = undefined;
            const kc_off = cur.take(ab.kv);
            kept.kc = slabPtr(slab, kc_off);
            try batch.add(slab[kc_off..][0..ab.kv], live.kc, ab.kv);
            const vc_off = cur.take(ab.kv);
            kept.vc = slabPtr(slab, vc_off);
            try batch.add(slab[vc_off..][0..ab.kv], live.vc, ab.kv);
            const ik_off = cur.take(ab.ik);
            kept.ikc = slabPtr(slab, ik_off);
            try batch.add(slab[ik_off..][0..ab.ik], off(live.ikc, ik_at), ab.ik);
            const pl_off = cur.take(ab.pl);
            kept.pooled = slabPtr(slab, pl_off);
            try batch.add(slab[pl_off..][0..ab.pl], live.pooled, ab.pl);
            if (ab.kv_s > 0) {
                const kc_s_off = cur.take(ab.kv_s);
                kept.kc_s = slabPtr(slab, kc_s_off);
                try batch.add(slab[kc_s_off..][0..ab.kv_s], live.kc_s.?, ab.kv_s);
                const vc_s_off = cur.take(ab.kv_s);
                kept.vc_s = slabPtr(slab, vc_s_off);
                try batch.add(slab[vc_s_off..][0..ab.kv_s], live.vc_s.?, ab.kv_s);
                const pl_s_off = cur.take(ab.pl_s);
                kept.pooled_s = slabPtr(slab, pl_s_off);
                try batch.add(slab[pl_s_off..][0..ab.pl_s], live.pooled_s.?, ab.pl_s);
            } else {
                kept.kc_s = null;
                kept.vc_s = null;
                kept.pooled_s = null;
            }
            sn.setLayer(rk, ai, kept);
        }
        const ple_b = ple_tail_n * r.shp.ms.wide * 2;
        const ple_off = cur.take(ple_b);
        sn.ple_tail[rk] = slabPtr(slab, ple_off);
        try batch.add(slab[ple_off..][0..ple_b], rs.ple_tail, ple_b);
        const last_b = r.shp.ms.wide * 2;
        const last_off = cur.take(last_b);
        sn.last_streams[rk] = slabPtr(slab, last_off);
        try batch.add(slab[last_off..][0..last_b], rs.last_streams, last_b);
        if (r.has_mtp) {
            const live = rs.mtpKv();
            var kept: KvRefs = undefined;
            const mtp_kc_off = cur.take(ab.kv);
            kept.kc = slabPtr(slab, mtp_kc_off);
            try batch.add(slab[mtp_kc_off..][0..ab.kv], live.kc, ab.kv);
            const mtp_vc_off = cur.take(ab.kv);
            kept.vc = slabPtr(slab, mtp_vc_off);
            try batch.add(slab[mtp_vc_off..][0..ab.kv], live.vc, ab.kv);
            const mtp_ik_off = cur.take(ab.ik);
            kept.ikc = slabPtr(slab, mtp_ik_off);
            try batch.add(slab[mtp_ik_off..][0..ab.ik], off(live.ikc, ik_at), ab.ik);
            const mtp_pl_off = cur.take(ab.pl);
            kept.pooled = slabPtr(slab, mtp_pl_off);
            try batch.add(slab[mtp_pl_off..][0..ab.pl], live.pooled, ab.pl);
            if (ab.kv_s > 0) {
                const mtp_kc_s_off = cur.take(ab.kv_s);
                kept.kc_s = slabPtr(slab, mtp_kc_s_off);
                try batch.add(slab[mtp_kc_s_off..][0..ab.kv_s], live.kc_s.?, ab.kv_s);
                const mtp_vc_s_off = cur.take(ab.kv_s);
                kept.vc_s = slabPtr(slab, mtp_vc_s_off);
                try batch.add(slab[mtp_vc_s_off..][0..ab.kv_s], live.vc_s.?, ab.kv_s);
                const mtp_pl_s_off = cur.take(ab.pl_s);
                kept.pooled_s = slabPtr(slab, mtp_pl_s_off);
                try batch.add(slab[mtp_pl_s_off..][0..ab.pl_s], live.pooled_s.?, ab.pl_s);
            } else {
                kept.kc_s = null;
                kept.vc_s = null;
                kept.pooled_s = null;
            }
            sn.setMtp(rk, kept);
        }
        try batch.flush();
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        const d0 = &r.devs[0];
        const df_off = cur.take(df.ringBytes());
        sn.df_ring = slabPtr(slab, df_off);
        sn.df_cur = s.df.cur;
        const staging0 = try store.snapStaging(d0);
        r.gpus[0] = d0.g;
        var batch0 = store.SaveBatch.init(d0, staging0);
        try batch0.add(slab[df_off..][0..df.ringBytes()], s.df.ring.?, df.ringBytes());
        try batch0.flush();
        r.gpus[0] = d0.g;
    }
    try r.syncAll();
    return sn;
}

pub fn snapRestore(r: *Runner, sn: *const Snap) !void {
    const s = r.cur;
    try r.flushDeferred();
    if (r.host_cache and r.host_cache_fast) return host_cache_dma.restoreFast(r, sn, s);
    if (r.host_cache) return snapRestoreHost(r, sn, s);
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
    for (0..r.tp) |rk| r.devs[rk].snap_staging_used = 0;
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_is_tree = false;
    s.win_rows = 0;
}

fn snapRestoreHost(r: *Runner, sn: *const Snap, s: *Seq) !void {
    const slab = sn.host_slab.?;
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const ab = AttnBytes.snap(r.shp.nkv, sn.at, r.kv_int8);
    const ik_at: usize = if (r.kv_int8) ringBlockRow(sn.at) * index_dim * 2 else 0;
    var cur = SlabCursor{};
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        _ = try store.snapStaging(d);
        r.gpus[rk] = d.g;
        for (0..r.shp.ms.linear_n) |li| {
            const conv_off = cur.take(conv_b);
            try store.copyFromHost(d, rs.conv[li], slab[conv_off..][0..conv_b]);
            const st_off = cur.take(st_b);
            try store.copyFromHost(d, rs.state[li], slab[st_off..][0..st_b]);
        }
        for (0..r.shp.ms.attn_n) |ai| {
            const live = rs.layerKv(ai);
            const kc_off = cur.take(ab.kv);
            try store.copyFromHost(d, live.kc, slab[kc_off..][0..ab.kv]);
            const vc_off = cur.take(ab.kv);
            try store.copyFromHost(d, live.vc, slab[vc_off..][0..ab.kv]);
            const ik_off = cur.take(ab.ik);
            try store.copyFromHost(d, off(live.ikc, ik_at), slab[ik_off..][0..ab.ik]);
            const pl_off = cur.take(ab.pl);
            try store.copyFromHost(d, live.pooled, slab[pl_off..][0..ab.pl]);
            if (ab.kv_s > 0) {
                const kc_s_off = cur.take(ab.kv_s);
                try store.copyFromHost(d, live.kc_s.?, slab[kc_s_off..][0..ab.kv_s]);
                const vc_s_off = cur.take(ab.kv_s);
                try store.copyFromHost(d, live.vc_s.?, slab[vc_s_off..][0..ab.kv_s]);
                const pl_s_off = cur.take(ab.pl_s);
                try store.copyFromHost(d, live.pooled_s.?, slab[pl_s_off..][0..ab.pl_s]);
            }
        }
        const ple_b = ple_tail_n * r.shp.ms.wide * 2;
        const ple_off = cur.take(ple_b);
        try store.copyFromHost(d, rs.ple_tail, slab[ple_off..][0..ple_b]);
        const last_b = r.shp.ms.wide * 2;
        const last_off = cur.take(last_b);
        try store.copyFromHost(d, rs.last_streams, slab[last_off..][0..last_b]);
        if (r.has_mtp) {
            const live = rs.mtpKv();
            const mtp_kc_off = cur.take(ab.kv);
            try store.copyFromHost(d, live.kc, slab[mtp_kc_off..][0..ab.kv]);
            const mtp_vc_off = cur.take(ab.kv);
            try store.copyFromHost(d, live.vc, slab[mtp_vc_off..][0..ab.kv]);
            const mtp_ik_off = cur.take(ab.ik);
            try store.copyFromHost(d, off(live.ikc, ik_at), slab[mtp_ik_off..][0..ab.ik]);
            const mtp_pl_off = cur.take(ab.pl);
            try store.copyFromHost(d, live.pooled, slab[mtp_pl_off..][0..ab.pl]);
            if (ab.kv_s > 0) {
                const mtp_kc_s_off = cur.take(ab.kv_s);
                try store.copyFromHost(d, live.kc_s.?, slab[mtp_kc_s_off..][0..ab.kv_s]);
                const mtp_vc_s_off = cur.take(ab.kv_s);
                try store.copyFromHost(d, live.vc_s.?, slab[mtp_vc_s_off..][0..ab.kv_s]);
                const mtp_pl_s_off = cur.take(ab.pl_s);
                try store.copyFromHost(d, live.pooled_s.?, slab[mtp_pl_s_off..][0..ab.pl_s]);
            }
        }
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        const d0 = &r.devs[0];
        const df_off = cur.take(df.ringBytes());
        if (sn.df_ring != null) {
            try store.copyFromHost(d0, s.df.ring.?, slab[df_off..][0..df.ringBytes()]);
            s.df.cur = sn.df_cur;
        } else {
            try df.resetSeq(d0, &s.df);
        }
        r.gpus[0] = d0.g;
    }
    try r.syncAll();
    for (0..r.tp) |rk| r.devs[rk].snap_staging_used = 0;
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_is_tree = false;
    s.win_rows = 0;
}

pub fn snapDrop(r: *Runner, sn: *Snap) void {
    if (sn.host_slab) |slab| {
        r.syncAll() catch {};
        std.heap.page_allocator.free(slab);
        sn.host_slab = null;
        r.gpa.destroy(sn);
        return;
    }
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
