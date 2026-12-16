//! Qwen3.8 Flash Next TP={1,2,4} forward runner, rollback commit, and MTP drafting on Intel Xe2.
const std = @import("std");
const ze = @import("ze");
const tp_mod = @import("xpu_tp");
const kbin = @import("xpu_flashnext_kernels");
const ple = @import("xpu_ple.zig");
const ple_async = @import("xpu_ple_async.zig");
pub const ple_vram = @import("xpu_ple_vram.zig");
const ld = @import("xpu_load.zig");
pub const st = @import("xpu_state.zig");
pub const ops = @import("xpu_ops.zig");
pub const dflash2 = @import("xpu_dflash2.zig");
pub const df2_packed = @import("xpu_df2_packed.zig");
pub const lazy_head = @import("xpu_lazy_head.zig");
pub const moe_cutoff = @import("xpu_moe_cutoff.zig");
pub const graph = @import("xpu_graph.zig");
pub const multislot = @import("xpu_multislot.zig");
const ddtree = @import("xpu_ddtree.zig");
const pf = @import("xpu_prefill.zig");
pub const RankSeq = st.RankSeq;
pub const Seq = st.Seq;
pub const Snap = st.Snap;
pub const RankActs = st.RankActs;
pub const LogitsMode = enum { none, last, all };
pub const PassOpts = struct {
    greedy: bool = false,
    moe_cutoff: bool = false,
};

/// XPU_TP_SP_HC: the fewest rows a sequence-parallel HC pass takes (each rank's slice stays a prefill readout).
pub const sp_hc_min_rows: usize = 64;

/// XPU_TP_SP_HC: what decides whether a pass runs its HC sublayers sequence-parallel.
pub const SpHcConds = struct {
    mode: u8,
    tp: usize,
    rows: usize,
    graph_rec: bool,
    save_prompt_streams: bool,
    logits_mode: LogitsMode,
    /// No drafter, or a drafter that taps the mixed attention input (a stream-mean tap would read rank 0's stale H).
    taps_ok: bool,
    /// The fn_hc_prefill.cl kernels and the XPU_FAST_PREFILL=2 dense W4A8 scratch are loaded.
    kernels: bool,
    /// TpComm.spFits and the dense scratch take the rows.
    fits: bool,
};

/// XPU_TP_SP_HC: only full-chunk TP=2 prefill passes that need no row of H but the last one after the pass (no
/// recorded graph, no saved prompt streams, no logits of every row).
pub fn spHcEligibleArgs(c: SpHcConds) bool {
    return c.mode > 0 and c.tp == 2 and c.rows >= sp_hc_min_rows and !c.graph_rec and !c.save_prompt_streams and
        c.logits_mode != .all and c.taps_ok and c.kernels and c.fits;
}
/// The GPU race's token for a row with a nonfinite logit (SMP_NONE in fn_sample.cl).
pub const race_none: u32 = 0xFFFF_FFFF;

const layers_n = ld.layers_n;
const linear_n = ld.linear_n;
const dims = ld.dims;
const streams = ld.streams;
const wide = ld.wide;
const eps = ld.eps;
const vocab = ld.vocab;
const index_ratio = ld.index_ratio;
const ple_layer = ld.ple_layer;
const ple_tail_n = ld.ple_tail_n;
const max_tp = ld.max_tp;
const max_verify_rows = ld.max_verify_rows;
const Dev = ld.Dev;
const TpShape = ld.TpShape;
const off = ld.off;

pub const DfRankTopk = struct {
    pv: *anyopaque, // [max_block, 32, 16] f32
    pi: *anyopaque, // [max_block, 32, 16] i32
    tv: *anyopaque, // [max_block, 16] f32 (P2P-accessible from rank 0)
    ti: *anyopaque, // [max_block, 16] i32 (P2P-accessible from rank 0)
};

pub const Runner = struct {
    gpa: std.mem.Allocator,
    last_lse: f64 = 0,
    io: std.Io,
    tp: usize,
    shp: TpShape,
    max_len: usize,
    chunk_cap: usize,
    eos: i64,
    gpus: [max_tp]ze.Gpu = undefined,
    lists: [max_tp]ze.H = @splat(null),
    devs: [max_tp]Dev = undefined,
    comm: tp_mod.TpComm,
    weights: [max_tp]ld.RankWeights = undefined,
    acts: [max_tp]RankActs = undefined,
    ngram: ple.Ngram,
    draft_ids: []u32 = &.{},
    has_mtp: bool = false,
    kv_int8: bool = false, // XPU_KV_INT8=1: int8 K/V and pooled keys with f32 scales, a 4096-row indexer-key ring
    fast_ctrl: bool = false, // XPU_FAST_CTRL=1: the fn_ctrl_fast.cl control kernels (devs[rk].kf_ctrl) replace the stock ones where they apply
    gpu_sample: bool = false, // XPU_GPU_SAMPLE=1: sampled draws race on rank 0 (devs[0].kf_sample, acts[0].race); set by loadSample
    verify_fuse: bool = false, // XPU_VERIFY_FUSE=1: fn_verify_fuse.cl router + route, down + combine and HC up-mix on 2..16 rows (devs[rk].kf_vf); set by loadVerifyFuse
    moe_xmx: bool = false, // XPU_MOE_XMX_DPAS=1: fn_moe_xmx_dpas.cl 1..48-row Layer MoE Xe2 XMX DPAS kernels (devs[rk].kf_moe_xmx); set by loadMoeXmx
    fuse_step: bool = false, // XPU_FUSE_STEP=1: fused GDN step and MoE step kernels (devs[rk].kf_gdnx, kf_fuse) on 1..16 rows; set by loadFuse
    df: ?*dflash2.Drafter = null, // --drafter: the DFlash2 drafter on rank 0 (no MTP head); TP > 1 shards its LM head
    // --drafter on TP > 1: 2 ping-pong sets of device-scope events ([0] rank 0's draft rows ready, [rk] rank rk done)
    df_evs: [2][max_tp]ze.H = .{ @splat(null), @splat(null) },
    df_ev_slot: u1 = 0,
    // XPU_PLE_ASYNC=1: overlapped double-buffered host PLE staging (xpu_ple_async.zig). Slot 0 writes host_ple,
    // slot 1 writes ple_async_b. Chunk t's Layer 1 H2D copy kicks off chunk t+1 into the alternate slot so host
    // gather overlaps completely with Layers 1..39.
    ple_async: ?*ple_async.PleAsync = null,
    ple_async_b: []u16 = &.{},
    ple_next_tokens: ?[]const u32 = null,
    df2_async: bool = false, // XPU_DF2_ASYNC=1: zero-sync commit/absorb/propose pipelining + batched multi-stream submit
    // WP-K11b XPU_DF2_TP_TOPK=1: per-rank top-16 staging for peer ranks (1..tp)
    df_rk_topk: [max_tp]?DfRankTopk = @splat(null),
    host_cache: bool = false, // XPU_HOST_CACHE=1: prompt-cache snapshots live in host RAM, not VRAM
    host_cache_fast: bool = false, // XPU_HOST_CACHE_FAST=1: save and restore them through xpu_host_cache_dma.zig
    prefill_v2: bool = false, // XPU_PREFILL_V2=1: devs[rk].kf_v2 loaded; set by loadPrefillV2
    pf_qsa4: u8 = 0, // XPU_PF_QSA4: 0=off, 1=tile8_v4+prep_pf, 2=tile8_v4s+prep_pf, 3=prep_pf only
    hc_pf_hc4: bool = false, // XPU_PF_HC4=1: rows > 16 HC prefill via fn_hc_prefill.cl 128-GRF (devs[rk].hc_kernels); set by loadHcPrefill
    pf_moe4: u8 = 0, // XPU_PF_MOE4=1|2: 128-GRF MoE glue + 256-GRF v3 MoE W4A8 GEMMs; set by loadMoeV3
    gdn_chunk: bool = false, // XPU_GDN_CHUNK=1: >= 64-row GDN prefill on the chunked-WY kernels (devs[rk].kf_gdnchunk, acts[rk].gdn_chunk); set by loadGdnChunk
    gdn_fast: bool = false, // XPU_PF_GDN4=1: GDN4 full-chunk prefill (front_fast + prep_v3 + scan_v2 + norm_fast over the whole range, no 512-row sub-range split)
    pf_hc_q8: bool = false, // XPU_PF_HC_Q8=1: rows > 16 HC writeback + norm also quantizes NORM (devs[rk].hc_wbn_q8); set by loadPfHcQ8
    tp_sp_hc: u8 = 0, // XPU_TP_SP_HC: 0 off, 1 FP32 / 2 BF16 ReduceScatter, sequence-parallel HC sublayers on TP=2 prefill; set by loadTpSpHc
    tp_hc_fuse: bool = false, // XPU_TP_HC_FUSE=1: fused TP=2 spin AllReduce + HC writeback + RMSNorm (requires XPU_TP_SPIN=1 and tp == 2)
    // Shared USM host staging for zero-sync DMA uploads & fast small readbacks
    host_ids: []i32 = &.{},
    host_ple: []u16 = &.{},
    host_tok: []i32 = &.{},
    host_best: []f32 = &.{},
    host_topv: []f32 = &.{},
    host_topi: []i32 = &.{},
    host_race_pos: []u64 = &.{}, // [16] XPU_GPU_SAMPLE=1 row positions
    host_race_tok: []u32 = &.{}, // [16] XPU_GPU_SAMPLE=1 drawn tokens
    // XPU_L0_GRAPH=1: 1..16-row passes replay recorded regular command lists (xpu_graph.zig); set by loadGraph
    l0_graph: bool = false,
    graphs: graph.GraphCache = .{},
    host_pos: []i32 = &.{}, // [1] the pass's pos0, copied to acts[rk].d_pos first in a recorded pass
    // XPU_MULTISLOT=1: shared verify passes of up to 48 rows on the pointer-table kernels (xpu_multislot.zig)
    multislot: bool = false,
    host_ms: []multislot.Meta = &.{}, // [tp] pinned, rank rk's table, copied to acts[rk].d_ms first in a pass
    ms_graphs: multislot.GraphCache = .{},
    ms_graph_off: bool = false, // a recording failed: shared passes stay on the immediate lists
    // XPU_DDTREE=1: 7-node best-first tree speculative verification
    ddtree_on: bool = false,
    ddtree_nodes: u32 = ddtree.max_draft,
    ddtree_temp: f32 = 1.0,
    ddtree_cut: f32 = 0.05,
    host_tree: []ddtree.TreeMeta = &.{}, // [1] pinned TreeMeta, copied to acts[rk].ddtree.d_tree
    last_tree_meta: ddtree.TreeMeta = .{},
    // XPU_PLE_VRAM=1: sharded VRAM PLE table (zero host PLE gather/copy)
    ple_vram_on: bool = false,
    ple_vram_tables: [max_tp]ple_vram.RankTable = undefined,
    host_ple_hist: []i64 = &.{}, // [ple.max_n] pinned pre-pass history for linear gather
    host_ple_ids: []i64 = &.{}, // [chunk_cap * heads] pinned precomputed IDs for tree/batch gather
    // DCBD Stage 3 (XPU_DF2_PACKED=1), Stage 4 (XPU_MOE_CUTOFF=1..512), Stage 5 (XPU_LAZY_HEAD=1)
    df2_packed_on: bool = false,
    df2_packed_scratch: ?df2_packed.PackedScratch = null,
    lazy_head_on: bool = false,
    lazy_head_greedy: bool = false,
    lazy_head_bufs: ?lazy_head.DeviceBuffers = null,
    moe_cutoff: u32 = 0,
    moe_cutoff_active: bool = false,
    moe_cutoff_multislot: bool = false,
    moe_cutoff_tree: bool = false,
    host_moe_live_mask: []u64 = &.{},
    // Sequence binding
    own: Seq = undefined,
    cur: *Seq = undefined,
    last_rows: u32 = 0,

    pub fn initTp(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, max_len: usize, tp: usize, want_mtp: bool, chunk_cap_in: usize, kv_int8: bool, fast_ctrl: bool, host_cache: bool, ple_vram_req: bool, moe_ishard: bool) !*Runner {
        const chunk_cap = @min(@max(chunk_cap_in, ld.chunk_rows), ld.max_chunk_rows);
        const ms = try ld.ModelShape.detect(gpa, io, dir);
        const shp = (try TpShape.forTpShape(tp, ms)).withMoeIshard(moe_ishard);
        const r = try gpa.create(Runner);
        errdefer gpa.destroy(r);
        r.* = .{
            .gpa = gpa,
            .io = io,
            .tp = tp,
            .shp = shp,
            .max_len = max_len,
            .chunk_cap = chunk_cap,
            .eos = 0,
            .comm = undefined,
            .ngram = undefined,
            .kv_int8 = kv_int8,
            .fast_ctrl = fast_ctrl,
            .host_cache = host_cache,
        };

        const dev_id = try ld.detectDeviceId();
        try ze.Gpu.openPeers(dev_id, r.gpus[0..tp]);
        errdefer ze.Gpu.closePeers(r.gpus[0..tp]);

        for (0..tp) |rk| {
            r.devs[rk] = try Dev.initFromGpu(r.gpus[rk], shp.ms.variant(), kv_int8, shp.moe_ishard);
            if (fast_ctrl) try r.devs[rk].loadCtrl(shp.ms.variant());
            r.gpus[rk] = r.devs[rk].g; // keep module/kernel/list handles tracked in gpus[rk].owned
            r.lists[rk] = r.devs[rk].list;
        }

        r.comm = try tp_mod.TpComm.init(r.gpus[0..tp], &kbin.tp, chunk_cap * shp.ms.dims * 4);
        for (0..tp) |rk| r.devs[rk].g = r.gpus[rk];

        r.ngram = try ple.Ngram.init(gpa, io, dir);
        errdefer r.ngram.deinit();
        r.eos = r.ngram.hash.eos;

        if (want_mtp) {
            r.draft_ids = try ld.draftIds(gpa);
        }
        errdefer if (r.draft_ids.len > 0) gpa.free(r.draft_ids);

        try ld.loadAllRanks(gpa, io, r.ngram.pool, dir, r.devs[0..tp], shp, want_mtp, r.draft_ids, r.weights[0..tp]);
        for (0..tp) |rk| r.gpus[rk] = r.devs[rk].g;
        r.has_mtp = r.weights[0].mtp != null;

        // Allocate shared USM host buffers for async DMA uploads & small token readbacks
        r.host_ids = try st.allocHostSlice(i32, &r.devs[0], r.gpus[0..tp], chunk_cap);
        r.host_ple = try st.allocHostSlice(u16, &r.devs[0], r.gpus[0..tp], chunk_cap * shp.ms.dims);
        r.host_tok = try st.allocHostSlice(i32, &r.devs[0], r.gpus[0..tp], ld.max_multi_rows);
        r.host_best = try st.allocHostSlice(f32, &r.devs[0], r.gpus[0..tp], ld.max_multi_rows * 4);
        r.host_topv = try st.allocHostSlice(f32, &r.devs[0], r.gpus[0..tp], 256 * 64);
        r.host_topi = try st.allocHostSlice(i32, &r.devs[0], r.gpus[0..tp], 256 * 64);

        // Allocate per-rank scratch buffers
        const nb_max = @max((max_len + index_ratio - 1) / index_ratio, 64);
        for (0..tp) |rk| {
            r.acts[rk] = try st.allocRankActs(&r.devs[rk], shp, rk, chunk_cap, nb_max, r.draft_ids.len, r.has_mtp);
            if (fast_ctrl) try st.allocFastCtrl(&r.devs[rk], &r.acts[rk], nb_max);
        }
        // Make shard_logits and shard_dlogits P2P-resident on Rank 0 for cross-GPU DMA gather!
        if (tp > 1) {
            // XPU_TP_SP_HC: every rank's mixed takes the peer's posted AllGather writes (allocated uncompressed)
            for (0..tp) |rk| for (0..tp) |peer| if (peer != rk) {
                try r.devs[peer].g.makeResident(r.acts[rk].mixed, chunk_cap * shp.ms.dims * 2);
            };
            for (1..tp) |rk| {
                try r.devs[0].g.makeResident(r.acts[rk].shard_logits, ld.max_multi_rows * shp.vocab_per * 2);
                if (r.has_mtp) {
                    const sl = shp.draftSlice(rk, r.draft_ids.len);
                    if (sl.len > 0) try r.devs[0].g.makeResident(r.acts[rk].shard_dlogits.?, sl.len * 2);
                }
            }
        }
        for (0..tp) |rk| r.gpus[rk] = r.devs[rk].g;

        // Allocate built-in `own` sequence
        r.own = try r.initSeqValue(max_len);
        r.cur = &r.own;

        // Trigger background host-RAM warm-up of the PLE table after weights are uploaded (skipped when XPU_PLE_VRAM=1).
        if (!ple_vram_req) r.ngram.warm();
        return r;
    }

    /// XPU_PLE_ASYNC=1: starts the double-buffered async host PLE worker and allocates the second pinned slab.
    pub fn loadPleAsync(r: *Runner) !void {
        if (r.ple_vram_on or r.ple_async != null) return;
        const d = r.shp.ms.dims;
        const second = try st.allocHostSlice(u16, &r.devs[0], r.gpus[0..r.tp], r.chunk_cap * d);
        errdefer st.freeHostSlice(u16, &r.devs[0], r.gpus[0..r.tp], second);
        const pa = try r.gpa.create(ple_async.PleAsync);
        errdefer r.gpa.destroy(pa);
        pa.* = try ple_async.PleAsync.init(r.gpa, r.io, &r.ngram, r.chunk_cap * ple.max_heads);
        errdefer pa.deinit(r.gpa);
        try pa.spawnWorker();
        r.ple_async = pa;
        r.ple_async_b = second;
        std.log.info("flashnext-xpu: XPU_PLE_ASYNC=1: overlapped double-buffered host PLE staging ({d}-row slabs)", .{r.chunk_cap});
    }

    /// XPU_PLE_VRAM=1: upload sharded PLE tables to GPU VRAM if free VRAM permits (with 4 GiB headroom).
    /// Falls back cleanly to host RAM PLE (and starts host warm) if free VRAM is insufficient.
    pub fn loadPleVram(r: *Runner) !bool {
        if (!ple_vram.allRanksFit(r.devs[0..r.tp], &r.ngram)) {
            r.ngram.warm();
            return false;
        }
        const heads = r.ngram.hash.heads;
        r.host_ple_hist = try st.allocHostSlice(i64, &r.devs[0], r.gpus[0..r.tp], ple.max_n);
        r.host_ple_ids = try st.allocHostSlice(i64, &r.devs[0], r.gpus[0..r.tp], r.chunk_cap * heads);
        for (0..r.tp) |rk| {
            try r.devs[rk].loadPleVram();
            r.acts[rk].d_ple_hist = try r.devs[rk].allocZero(ple.max_n * 8);
            r.acts[rk].d_ple_ids = try r.devs[rk].allocZero(r.chunk_cap * heads * 8);
            r.ple_vram_tables[rk] = try ple_vram.RankTable.upload(&r.devs[rk], &r.ngram, rk, r.tp);
            r.gpus[rk] = r.devs[rk].g;
        }
        r.ple_vram_on = true;
        r.ngram.releaseHostMmap();
        std.log.info("flashnext-xpu: XPU_PLE_VRAM=1 active ({d:.2} GiB/rank, {d} shards/rank)", .{
            @as(f64, @floatFromInt(r.ple_vram_tables[0].total_bytes)) / (1 << 30),
            r.ple_vram_tables[0].shard_hi - r.ple_vram_tables[0].shard_lo,
        });
        return true;
    }

    fn advanceHistory(history: []i64, ids: []const u32) void {
        const hlen = history.len;
        if (ids.len >= hlen) {
            for (0..hlen) |i| history[i] = @intCast(ids[ids.len - hlen + i]);
        } else if (ids.len > 0) {
            const keep = hlen - ids.len;
            for (0..keep) |i| history[i] = history[i + ids.len];
            for (0..ids.len) |i| history[keep + i] = @intCast(ids[i]);
        }
    }

    pub fn deinit(r: *Runner) void {
        r.syncAll() catch {};
        if (r.ple_async) |pa| {
            pa.deinit(r.gpa); // stops the worker and frees both scratch slices
            r.gpa.destroy(pa);
        }
        if (r.ple_async_b.len > 0) st.freeHostSlice(u16, &r.devs[0], r.gpus[0..r.tp], r.ple_async_b);
        if (r.host_moe_live_mask.len > 0) st.freeHostSlice(u64, &r.devs[0], r.gpus[0..r.tp], r.host_moe_live_mask);
        if (r.df2_packed_scratch) |sc| if (sc.meta_host.len > 0) r.devs[0].g.free(@ptrCast(sc.meta_host.ptr));
        r.graphs.deinit(r.graphDropper()); // regular lists before the context goes
        r.ms_graphs.deinit(r.graphDropper());
        for (0..r.tp) |rk| st.freeGdnChunk(&r.devs[rk], &r.acts[rk]);
        for (0..r.tp) |rk| st.freeDdTree(&r.devs[rk], &r.acts[rk]);
        for (0..r.tp) |rk| st.freePrefillW8(&r.devs[rk]);
        for (0..r.tp) |rk| st.freePrefillV2(&r.devs[rk]);
        for (0..r.tp) |rk| r.devs[rk].deinit();
        r.ngram.deinit();
        if (r.draft_ids.len > 0) r.gpa.free(r.draft_ids);
        if (r.df) |df| r.gpa.destroy(df);
        for (0..r.tp) |rk| r.gpus[rk] = r.devs[rk].g;
        ze.Gpu.closePeers(r.gpus[0..r.tp]);
        r.gpa.destroy(r);
    }

    /// XPU_FAST_Q4=1: loads the fast Q4-G32 image on every rank (1..16-row projections then run on it).
    pub fn loadFastQ4(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadQ4Fast(r.shp.ms.variant(), r.shp.moe_ishard);
            r.gpus[rk] = r.devs[rk].g; // keep the module and kernel handles tracked in gpus[rk].owned
        }
    }

    /// XPU_FUSE_STEP=1: loads the fused step images (fn_fuse_fast.cl, fn_gdn_exact.cl) on every rank. No buffers.
    pub fn loadFuse(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadFuse(r.shp.ms.variant(), r.shp.moe_ishard);
            r.gpus[rk] = r.devs[rk].g; // keep the module and kernel handles tracked in gpus[rk].owned
        }
        r.fuse_step = true;
    }

    /// XPU_VERIFY_FUSE=1: loads the verify fusion image (fn_verify_fuse.cl) on every rank. No buffers: the router's
    /// completion counter is N_ACT[2] of the rank's `n_act`, which starts zeroed and the kernel writes back to zero.
    pub fn loadVerifyFuse(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadVerifyFuse(r.shp.ms.variant(), r.shp.moe_ishard);
            r.gpus[rk] = r.devs[rk].g; // keep the module and kernel handles tracked in gpus[rk].owned
        }
        r.verify_fuse = true;
    }

    /// XPU_MOE_XMX_DPAS=1: loads the DCBD Stage 4 Layer MoE Xe2 XMX DPAS image (`fn_moe_xmx_dpas.cl`) on every rank.
    pub fn loadMoeXmx(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadMoeXmx(r.shp.ms.variant(), r.shp.moe_ishard);
            r.gpus[rk] = r.devs[rk].g; // keep the module and kernel handles tracked in gpus[rk].owned
        }
        r.moe_xmx = true;
    }

    /// XPU_FAST_PREFILL=1|2: loads the rows > 16 prefill image (fn_prefill_fast.cl) on every rank. Mode 1 uses no
    /// buffers of its own. Mode 2 places its quantized activations (pf.W8Layout) in the rank's moe_down buffer, or
    /// allocates them when they do not fit there.
    pub fn loadPrefillFast(r: *Runner, mode: pf.Mode) !void {
        if (mode == .off) return;
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            try d.loadPrefillFast(r.shp.ms.variant(), mode, r.shp.moe_ishard);
            if (d.kf_prefill.?.w8) |*w8| {
                const ms = r.shp.ms;
                const l = pf.W8Layout.initDown(ms.dims, r.shp.local_moe_w, ms.wide, ms.topk, r.chunk_cap, st.moeDownBytes(ms, r.chunk_cap), if (r.shp.moe_ishard) 4 else 2);
                w8.layout = l;
                if (l.shared) {
                    w8.base = r.acts[rk].moe_down;
                } else {
                    w8.own = try d.allocBuf(l.total);
                    w8.base = w8.own;
                }
            }
            r.gpus[rk] = d.g; // keep the module, kernel and buffer handles tracked in gpus[rk].owned
        }
    }

    /// WP-K14d V3: loads the direct-build W4A8 QMM kernels (XPU_PF_QMM4=1|2|3) on every rank.
    pub fn loadQmmv3(r: *Runner, mode: u8) !void {
        if (mode == 0) return;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadQmmv3(r.shp.ms.variant(), mode);
            r.gpus[rk] = r.devs[rk].g;
        }
    }

    /// XPU_GDN_CHUNK=1: loads the chunked-WY GDN prefill image (fn_gdn_chunk.cl) and its scratch on every rank.
    pub fn loadGdnChunk(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadGdnChunk(r.shp.ms.variant());
            try st.allocGdnChunk(&r.devs[rk], &r.acts[rk], r.shp.nv, r.chunk_cap);
            r.gpus[rk] = r.devs[rk].g; // keep the module, kernel and buffer handles tracked in gpus[rk].owned
        }
        r.gdn_chunk = true;
    }

    /// XPU_PF_MOE4=1|2: loads the 128-GRF MoE glue and 256-GRF MoE v3 W4A8 kernels onto every rank.
    pub fn loadMoeV3(r: *Runner, mode: u8) !void {
        if (mode == 0) return;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadMoeV3(r.shp.ms.variant(), r.shp.moe_ishard, mode);
            r.gpus[rk] = r.devs[rk].g;
        }
        r.pf_moe4 = mode;
    }

    /// XPU_PREFILL_V2=1: loads the v2 prefill kernels on every rank (Dev.loadPrefillV2; call it after loadPrefillFast,
    /// loadGdnChunk and the control image). The W4A8 part gets its own quantized-activation buffer (pf.V2Layout); the
    /// GDN part shrinks the chunk scratch to one 512-row sub-range (pf.gdnScratchRows).
    pub fn loadPrefillV2(r: *Runner) !void {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            try d.loadPrefillV2(r.shp.ms.variant(), r.shp.moe_ishard);
            const v = &d.kf_v2.?;
            if (v.w8) |*w| {
                const ms = r.shp.ms;
                w.layout = pf.V2Layout.init(ms.dims, ms.low, r.shp.sh_w, r.chunk_cap);
                w.base = try d.allocBuf(w.layout.total);
            }
            if (v.gdn != null and r.acts[rk].gdn_chunk != null) {
                st.freeGdnChunk(d, &r.acts[rk]);
                try st.allocGdnChunk(d, &r.acts[rk], r.shp.nv, pf.gdnScratchRows(r.chunk_cap));
            }
            r.gpus[rk] = d.g; // keep the module, kernel and buffer handles tracked in gpus[rk].owned
        }
        r.prefill_v2 = true;
    }

    /// XPU_ATTN_PREFILL=1: loads the int8 GQA-8 prefill attention image (fn_attn_prefill.cl) and its 8-row union
    /// scratch on every rank. The kernels read the int8 K/V cache only, so a bf16 cache (XPU_KV_INT8=0) keeps the
    /// stock kernels.
    pub fn loadAttnPrefill(r: *Runner) !void {
        if (!r.kv_int8) return;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadAttnPrefill();
            try st.allocAttnPrefill(&r.devs[rk], &r.acts[rk]);
            r.gpus[rk] = r.devs[rk].g; // keep the module, kernel and buffer handles tracked in gpus[rk].owned
        }
    }

    /// XPU_PF_HC4=1: loads the 128-GRF HC prefill kernels from `fn_hc_prefill.cl` (images flashnext_hcprefill /
    /// flashnext35_hcprefill) onto every rank. Call after loadPrefillFast so the image exists for the readout.
    pub fn loadHcPrefill(r: *Runner) !void {
        for (0..r.tp) |rk| {
            try r.devs[rk].loadHcPrefill(r.shp.ms.variant());
            r.gpus[rk] = r.devs[rk].g; // keep the module and kernel handles tracked in gpus[rk].owned
        }
        r.hc_pf_hc4 = true;
    }

    /// XPU_PF_HC_Q8=1: loads coalesced 8-row fn_hc_writeback_norm_pre8_q8 from the XPU_PF_HC4=1 image on every rank,
    /// so rows > 16 HC readouts with the dense W4A8 scratch (XPU_FAST_PREFILL=2) quantize NORM in the writeback + norm
    /// launch. Without XPU_PF_HC4=1 it stays off.
    pub fn loadPfHcQ8(r: *Runner) !void {
        for (0..r.tp) |rk| {
            if (!try r.devs[rk].loadPfHcQ8()) {
                std.log.warn("XPU_PF_HC_Q8: needs XPU_PF_HC4=1 (fn_hc_prefill.cl image); it stays off", .{});
                for (0..r.tp) |k| r.devs[k].hc_wbn_q8 = null;
                return;
            }
            r.gpus[rk] = r.devs[rk].g;
        }
        r.pf_hc_q8 = true;
    }

    /// XPU_TP_SP_HC=1|2: sequence-parallel HC sublayers on TP=2 prefill passes (spHcEligible). Needs the
    /// fn_hc_prefill.cl kernels (XPU_PF_HC4=1, so call after loadHcPrefill) and the dense W4A8 scratch
    /// (XPU_FAST_PREFILL=2); else it stays off.
    pub fn loadTpSpHc(r: *Runner, mode: u32) void {
        if (mode == 0) return;
        if (r.tp != 2) {
            std.log.warn("XPU_TP_SP_HC: needs tp 2 (tp is {d}); it stays off", .{r.tp});
            return;
        }
        const d0 = &r.devs[0];
        const w8 = if (d0.kf_prefill) |kp| kp.w8 else null;
        if (d0.hc_kernels == null or w8 == null) {
            std.log.warn("XPU_TP_SP_HC: needs XPU_PF_HC4=1 and XPU_FAST_PREFILL=2; it stays off", .{});
            return;
        }
        r.tp_sp_hc = @intCast(@min(mode, 2));
    }

    /// XPU_TP_SP_HC: true when this pass runs its HC sublayers of Layers 1.. sequence-parallel on TP=2.
    pub fn spHcEligible(r: *const Runner, rows: usize, graph_rec: bool, save_prompt_streams: bool, logits_mode: LogitsMode) bool {
        if (r.tp_sp_hc == 0 or r.tp != 2) return false;
        const d0 = &r.devs[0];
        const w8 = if (d0.kf_prefill) |kp| kp.w8 else null;
        return spHcEligibleArgs(.{
            .mode = r.tp_sp_hc,
            .tp = r.tp,
            .rows = rows,
            .graph_rec = graph_rec,
            .save_prompt_streams = save_prompt_streams,
            .logits_mode = logits_mode,
            // spCaptureDFlashTap averages rank 1's H slice and pushes it to rank 0, so stream-mean taps work too
            .taps_ok = true,
            .kernels = d0.hc_kernels != null and w8 != null,
            .fits = if (w8) |w| w.layout.denseFits(rows, r.shp.ms.wide) and r.comm.spFits(rows, r.shp.ms.dims) else false,
        });
    }

    /// XPU_TP_SP_HC: the posted-write ReduceScatter of the current send slots (FP32, or BF16 in mode 2).
    fn spReduceScatter(r: *Runner, rows: usize) !tp_mod.RsSlices {
        if (r.tp_sp_hc == 2) return r.comm.reduceScatterPushBf16(r.gpus[0..2], r.lists[0..2], rows, r.shp.ms.dims);
        return r.comm.reduceScatterPushF32(r.gpus[0..2], r.lists[0..2], rows, r.shp.ms.dims);
    }

    /// XPU_TP_SP_HC: ReduceScatter + the HC readout of `hc` (attn_hc or mlp_hc of layer `l`) on each rank's slice.
    fn spReadoutRs(r: *Runner, rows: usize, l: usize, mlp: bool) !void {
        const rsl = try r.spReduceScatter(rows);
        for (0..2) |rk| {
            const lw = &r.weights[rk].layers[l];
            const hc = if (mlp) lw.mlp_hc else lw.attn_hc;
            try ops.hcReadoutRsSp(&r.devs[rk], &r.acts[rk], r.shp, hc, tp_mod.spSlice(rows, rk), rsl.mine[rk], rsl.peer[rk], r.tp_sp_hc == 2, rk);
        }
    }

    /// XPU_TP_SP_HC: AllGather of both slices of `mixed` so every rank has all rows for the next mixer or MoE.
    fn spGatherMixed(r: *Runner, rows: usize) !void {
        const bufs = [2]*anyopaque{ r.acts[0].mixed, r.acts[1].mixed };
        try r.comm.allGatherBf16Direct(r.gpus[0..2], r.lists[0..2], &bufs, rows, r.shp.ms.dims);
        for (0..2) |rk| ops.mixedDirty(&r.devs[rk]);
    }

    /// XPU_TP_SP_HC: DFlash2 stream-mean tap across both ranks' H slices. Rank 0 averages its slice directly into
    /// `taps`; rank 1 averages its slice into `acts[1].branch`, pushes it to rank 0's rs_buf slot, and rank 0 copies
    /// it into `taps` at rows [max(row0, sl1.row0), rows). Bit-identical to non-SP `captureDFlashTap`.
    fn spCaptureDFlashTap(r: *Runner, taps: *anyopaque, rows: usize, tap_idx: usize, row0: usize) !void {
        if (row0 >= rows) return;
        const sl0 = tp_mod.spSlice(rows, 0);
        const sl1 = tp_mod.spSlice(rows, 1);
        if (row0 < sl0.n) {
            try r.captureDFlashTap(0, r.acts[0].h, r.acts[0].mixed, taps, sl0.n, tap_idx, row0);
        }
        const r1_start = @max(row0, sl1.row0);
        const r1_cnt = rows - r1_start;
        if (r1_cnt > 0) {
            const d1 = &r.devs[1];
            const hck = d1.hc_kernels orelse return error.SpHcUnavailable;
            try d1.launch(hck.stream_mean, .{ .x = @intCast(r1_cnt), .y = @intCast(r.shp.ms.dims / 256) }, .{
                r.acts[1].h, r.acts[1].branch, @as(i32, @intCast(r1_start)),
            });
            const stage = try r.comm.pushToRank0(r.gpus[0..2], r.lists[0..2], r.acts[1].branch, r1_cnt * r.shp.ms.dims * 2);
            try r.df.?.captureTapCopied(&r.devs[0], stage, taps, r1_cnt, tap_idx, r1_start);
        }
    }

    /// XPU_TP_SP_HC: the last layer's ReduceScatter + MoE writeback on each slice, then the last row (rank 1's)
    /// into both ranks' last_streams and into rank 0's H, where the logits readout reads it.
    fn spFinish(r: *Runner, s: *Seq, rows: usize) !void {
        const rsl = try r.spReduceScatter(rows);
        for (0..2) |rk| {
            try ops.hcWritebackRsSp(&r.devs[rk], &r.acts[rk], r.shp, tp_mod.spSlice(rows, rk), rsl.mine[rk], rsl.peer[rk], r.tp_sp_hc == 2, rk);
        }
        const wb = r.shp.ms.wide * 2;
        const last = off(r.acts[1].h, (rows - 1) * wb);
        try r.devs[1].copy(s.ranks[1].last_streams, last, wb);
        const dsts = [2]*anyopaque{ s.ranks[0].last_streams, off(r.acts[0].h, (rows - 1) * wb) };
        try r.comm.broadcastRowBf16(r.gpus[0..2], r.lists[0..2], last, &dsts, wb);
    }

    /// XPU_L0_GRAPH=1: loads the `_dpos` images (fn_graph_kv.cl), the device position and a regular queue on every
    /// rank. Only with the int8 K/V cache and the fast control kernels (XPU_KV_INT8=1, XPU_FAST_CTRL=1), whose kernels
    /// the `_dpos` ones copy; else 1..16-row passes stay on the immediate lists.
    pub fn loadGraph(r: *Runner) !void {
        if (!r.kv_int8 or !r.fast_ctrl or r.devs[0].kf_ctrl == null) return;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadGraphKv();
            if (r.acts[rk].d_pos == null) r.acts[rk].d_pos = try r.devs[rk].allocZero(64);
            r.gpus[rk] = r.devs[rk].g; // keep the module, kernel, queue and buffer handles tracked in gpus[rk].owned
        }
        if (r.host_pos.len == 0) {
            r.host_pos = try st.allocHostSlice(i32, &r.devs[0], r.gpus[0..r.tp], 1);
            r.gpus[0] = r.devs[0].g;
        }
        r.l0_graph = true;
    }

    /// XPU_MULTISLOT=1: loads the pointer-table images (fn_multislot.cl), each rank's device table and the pinned
    /// host tables. Shared passes then take up to `multislot.max_rows` rows (multislot.usable lists the conditions).
    pub fn loadMultiSlot(r: *Runner) !void {
        const shape_35 = r.shp.ms.variant() == .qwen4_35b;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadMultiSlot(shape_35);
            if (r.acts[rk].d_ms == null) r.acts[rk].d_ms = try r.devs[rk].allocZero(@sizeOf(multislot.Meta));
            r.gpus[rk] = r.devs[rk].g;
        }
        if (r.host_ms.len == 0) {
            r.host_ms = try st.allocHostSlice(multislot.Meta, &r.devs[0], r.gpus[0..r.tp], r.tp);
            r.gpus[0] = r.devs[0].g;
        }
        r.multislot = true;
    }

    /// The rows of one shared verify pass at most (the lane batches windows up to this).
    /// When XPU_FAST_Q4=1 is active, fast decode/verify kernels (`fn_qmv16_*`, `fn_moe_up_all_mr_fast`) cover up to
    /// `max_verify_rows` (16); above 16 rows ops fall back to the 64-row W4A8 prefill path, which is slower for sparse
    /// multi-stream verify. Capping at 16 under fast_q4 keeps XPU_MULTISLOT=1 (pointer-table kernels, L0 graph replay,
    /// batched DFlash-2, batched GPU race) 100% on the fast decode path.
    pub fn multiCap(r: *const Runner) usize {
        if (!multislot.usable(r)) return max_verify_rows;
        return if (r.devs[0].kf_q4 != null) max_verify_rows else multislot.max_rows;
    }

    /// XPU_DDTREE=1: loads the DDTree images (`fn_ddtree.cl` + `fn_ddtree_gdn.cl`) and allocates per-rank
    /// tree scratch (`d_tree`, `tree_gdn_state`, `tree_scores`, `host_tree`). Requires int8 KV and DFlash-2.
    pub fn loadDdTree(r: *Runner, nodes: u32, temp: f32, cut: f32) !void {
        if (!r.kv_int8 or r.df == null) return;
        const shape_35 = r.shp.ms.variant() == .qwen4_35b;
        for (0..r.tp) |rk| {
            try r.devs[rk].loadDdTree(shape_35);
            try st.allocDdTree(&r.devs[rk], &r.acts[rk]);
            if (r.acts[rk].d_pos == null) r.acts[rk].d_pos = try r.devs[rk].allocZero(64);
            r.gpus[rk] = r.devs[rk].g;
        }
        if (r.host_pos.len == 0) {
            r.host_pos = try st.allocHostSlice(i32, &r.devs[0], r.gpus[0..r.tp], 1);
        }
        r.host_tree = try st.allocHostSlice(ddtree.TreeMeta, &r.devs[0], r.gpus[0..r.tp], 1);
        r.gpus[0] = r.devs[0].g;
        r.ddtree_nodes = @intCast(@min(@max(nodes, 1), ddtree.max_draft));
        r.ddtree_temp = temp;
        r.ddtree_cut = cut;
        r.ddtree_on = true;
    }

    /// Destroys the regular lists of recorded passes that leave the cache (eviction, a freed stream, deinit).
    pub const GraphDropper = struct {
        r: *Runner,

        pub fn drop(self: GraphDropper, lists: [max_tp]ze.H) void {
            const r = self.r;
            for (0..r.tp) |rk| if (lists[rk]) |l| {
                const d = &r.devs[rk];
                // every replay waits for its queue, so this only covers one that failed
                d.g.syncQueue(d.reg_queue) catch {};
                d.g.destroyList(l);
                r.gpus[rk] = d.g;
            };
        }
    };

    pub fn graphDropper(r: *Runner) GraphDropper {
        return .{ .r = r };
    }

    /// XPU_GPU_SAMPLE=1: loads the race sampler image (fn_sample.cl) and its scratch on rank 0, where the logits are.
    pub fn loadSample(r: *Runner) !void {
        try r.devs[0].loadSample();
        try st.allocSample(&r.devs[0], &r.acts[0]);
        r.gpus[0] = r.devs[0].g; // keep the module, kernel and buffer handles tracked in gpus[0].owned
        r.host_race_pos = try st.allocHostSlice(u64, &r.devs[0], r.gpus[0..r.tp], ld.max_multi_rows);
        r.host_race_tok = try st.allocHostSlice(u32, &r.devs[0], r.gpus[0..r.tp], ld.max_multi_rows);
        r.gpus[0] = r.devs[0].g;
        r.gpu_sample = true;
    }

    /// --drafter: loads the DFlash2 drafter in `dir` onto rank 0 and gives every stream (`own` too) its ring.
    /// TP > 1: the drafter still runs on rank 0; its draft rows are resident on every rank, whose LM-head slices
    /// project them (dflashPropose), and a set of device-scope events orders the exchange without the host.
    pub fn loadDrafter(r: *Runner, dir: []const u8, tap_mixed: bool, df2_fast: bool, df2_shortlist: bool, df2_tp_topk: bool, df2_xmx_attn: bool, df2_async: bool) !void {
        if (r.has_mtp) return error.DrafterWithMtp;
        const d0 = &r.devs[0];
        const df = try dflash2.Drafter.load(r.gpa, r.io, r.ngram.pool, d0, dir, r.shp.ms.dims, r.shp.ms.layers_n, vocab, r.chunk_cap, tap_mixed, r.tp > 1);
        errdefer r.gpa.destroy(df);
        df.shortlist_enabled = df2_shortlist;
        df.tp_topk_enabled = df2_tp_topk;
        df.xmx_attn_enabled = df2_xmx_attn;
        df.async_enabled = df2_async;
        r.df2_async = df2_async;
        if (df2_fast) try d0.loadDFlash2Fast();
        if (r.tp > 1) try dflash2.tpCheck(vocab, r.tp, df.cfg.block);
        r.gpus[0] = d0.g;
        df.host_id = try st.allocHostSlice(i32, d0, r.gpus[0..r.tp], dflash2.max_async_slots * dflash2.max_block);
        df.host_p = try st.allocHostSlice(f32, d0, r.gpus[0..r.tp], dflash2.max_async_slots * dflash2.max_block);
        df.host_id_ms = try st.allocHostSlice(i32, d0, r.gpus[0..r.tp], ld.max_multi_slots * dflash2.max_block);
        df.host_p_ms = try st.allocHostSlice(f32, d0, r.gpus[0..r.tp], ld.max_multi_slots * dflash2.max_block);
        try df.initSeq(d0, &r.own.df);
        r.gpus[0] = d0.g;
        if (r.tp > 1) {
            for (1..r.tp) |rk| try r.devs[rk].g.makeResident(df.h, dflash2.max_block * dflash2.hidden * 2);
            if (df2_tp_topk) {
                const pv_b = dflash2.max_block * dflash2.topk_groups * dflash2.top_k * 4;
                const tv_b = dflash2.max_block * dflash2.top_k * 4;
                for (1..r.tp) |rk| {
                    const d = &r.devs[rk];
                    try d.loadDFlash2();
                    const tv = try d.allocZeroPeer(tv_b);
                    const ti = try d.allocZeroPeer(tv_b);
                    try d0.g.makeResident(tv, tv_b);
                    try d0.g.makeResident(ti, tv_b);
                    r.df_rk_topk[rk] = .{
                        .pv = try d.allocZero(pv_b),
                        .pi = try d.allocZero(pv_b),
                        .tv = tv,
                        .ti = ti,
                    };
                }
            }
            for (0..r.tp) |rk| r.gpus[rk] = r.devs[rk].g;
            for (0..2) |slot_i| {
                try ze.Gpu.sharedEvents(r.gpus[0..r.tp], r.df_evs[slot_i][0..r.tp]);
            }
            for (0..r.tp) |rk| r.devs[rk].g = r.gpus[rk];
        }
        r.df = df;
    }

    /// The DFlash2 tap slot read right after layer `l`'s attention readout (the output of layer l - 1), if any.
    pub fn dflashTapSlotForNextLayer(r: *const Runner, l: usize) ?usize {
        const df = r.df orelse return null;
        return df.tapSlotForNextLayer(l);
    }

    /// Slot `tap_idx` of `taps` for pass rows [row0, rows) on rank `rk`, from the streams `h` (or `mixed`).
    pub fn captureDFlashTap(r: *Runner, rk: usize, h: *anyopaque, mixed: *anyopaque, taps: *anyopaque, rows: usize, tap_idx: usize, row0: usize) !void {
        try r.df.?.captureTap(&r.devs[rk], h, mixed, taps, rows, tap_idx, row0);
    }

    /// Non-blocking DFlash2 proposal submission (`XPU_DF2_ASYNC=1`): queues embed -> trunk -> LM head -> top-16 ->
    /// `fn_df2_walk` -> D2H copy into pinned host slot `slot` (`< max_async_slots`), with ZERO host sync.
    /// Executes strictly in-order behind any deferred `keepRows` + `df.absorb` on the immediate command lists.
    pub fn dflashProposeSubmit(r: *Runner, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
        const df = r.df orelse return 0;
        try ops.checkIds(&.{anchor});
        r.cur.df.widen.observe(anchor);
        if (r.tp == 1) return df.proposeSubmit(&r.devs[0], &r.cur.df, r.weights[0].embed, r.weights[0].head, anchor, committed, want, slot);
        return r.dflashProposeTpSubmit(df, anchor, committed, want, slot, true);
    }

    /// Completes all queued async DFlash2 proposals (and any deferred commits/absorbs) with ONE host sync.
    pub fn dflashProposeSync(r: *Runner) !void {
        try r.flushDeferred();
    }

    /// Pure host collection after `dflashProposeSync()` for a proposal submitted into `slot`.
    pub fn dflashProposeCollect(r: *const Runner, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
        const df = r.df orelse return 0;
        return df.proposeCollect(slot, nd, out, probs);
    }

    /// Up to `want` DFlash2 drafts after `anchor` at the bound stream's position `committed`.
    pub fn dflashPropose(r: *Runner, anchor: u32, committed: usize, want: usize, out: []u32, probs: []f64) !usize {
        const df = r.df orelse return 0;
        try ops.checkIds(&.{anchor});
        r.cur.df.widen.observe(anchor);
        const w = @min(want, @min(out.len, probs.len));
        if (r.tp == 1) return df.propose(&r.devs[0], &r.cur.df, r.weights[0].embed, r.weights[0].head, anchor, committed, w, out, probs);
        if (r.df2_async) {
            errdefer r.dflashResetAllEvents();
            const nd = try r.dflashProposeTpSubmit(df, anchor, committed, w, 0, true);
            if (nd == 0) return 0;
            try r.dflashProposeSync();
            return df.proposeCollect(0, nd, out, probs);
        }
        return r.dflashProposeTp(df, anchor, committed, w, out, probs);
    }

    /// XPU_DDTREE=1: proposes a best-first DDTree of up to `want` (<= 7) draft nodes after `anchor`.
    /// Writes draft tokens into `out_tokens[0..n]`, their parent indices (relative to root 0 = anchor) into
    /// `out_parents[0..n]`, and edge probabilities into `out_probs[0..n]`. Returns the full `WalkResult`.
    pub fn dflashProposeTree(
        r: *Runner,
        anchor: u32,
        committed: usize,
        want: usize,
        out_tokens: []u32,
        out_parents: []i32,
        out_probs: []f64,
    ) !ddtree.WalkResult {
        const df = r.df orelse return .{ .meta = ddtree.setChainMeta(1), .n_out = 0 };
        if (!r.ddtree_on) return .{ .meta = ddtree.setChainMeta(1), .n_out = 0 };
        try ops.checkIds(&.{anchor});
        r.cur.df.widen.observe(anchor);
        const max_w = @min(want, @min(@as(usize, r.ddtree_nodes), @min(ddtree.max_draft, @min(out_tokens.len, @min(out_parents.len, out_probs.len)))));
        if (max_w == 0) return .{ .meta = ddtree.setChainMeta(1), .n_out = 0 };

        const d0 = &r.devs[0];
        const lattice_want = @min(max_w, @min(ddtree.max_lattice_depth, df.cfg.block - 1));
        const nd = try df.proposeHidden(d0, &r.cur.df, r.weights[0].embed, anchor, committed, lattice_want);
        if (nd == 0) return .{ .meta = ddtree.setChainMeta(1), .n_out = 0 };

        var have_topk = false;
        if (r.tp == 1) {
            if (df.isNarrow(&r.cur.df)) {
                try df.proposeShortlistTp1Topk(d0, r.weights[0].head, nd);
                try df.proposeSelector(d0, nd);
                have_topk = true;
            } else {
                try ops.linearBf16(d0, r.weights[0].head, df.drafts(), df.logits, nd);
                try df.proposeSelector(d0, nd);
            }
        } else if (df.tp_topk_enabled) {
            defer r.dflashResetEvents();
            try r.dflashProposeTpTopk(df, nd, df.isNarrow(&r.cur.df), &r.df_evs[r.df_ev_slot]);
            have_topk = true;
        } else {
            defer r.dflashResetEvents();
            const evs = &r.df_evs[r.df_ev_slot];
            const rows_b = nd * dflash2.hidden * 2;
            try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, evs[0]));
            for (1..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, evs[0..1].ptr));
                ops.mixedDirty(d);
                try d.copy(a.mixed, df.drafts(), rows_b);
                try ops.linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, nd);
                try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[rk]));
            }
            try ops.linearBf16(d0, r.weights[0].head, df.drafts(), r.acts[0].shard_logits, nd);
            try df.proposeSelector(d0, nd);
            try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, @intCast(r.tp - 1), evs[1..r.tp].ptr));
            const vp = r.shp.vocab_per;
            for (0..nd) |row| for (0..r.tp) |src_rk| {
                const cp = dflash2.shardCopy(row, src_rk, vocab, vp);
                try d0.copy(off(df.logits, cp.dst), off(r.acts[src_rk].shard_logits, cp.src), cp.len);
            };
        }

        const wp: ddtree.WalkParams = .{
            .n_draft = nd,
            .tree_temp = r.ddtree_temp,
            .tree_cut = r.ddtree_cut,
            .tree_nodes = max_w,
        };
        const res = if (have_topk)
            try df.proposeTreeFromTopk(d0, anchor, nd, r.acts[0].ddtree.?.tree_scores, wp)
        else
            try df.proposeFinishTree(d0, anchor, nd, r.acts[0].ddtree.?.tree_scores, wp);
        for (0..res.n_out) |i| {
            out_tokens[i] = res.draft[i];
            out_parents[i] = res.meta.parent[i + 1];
            out_probs[i] = res.cum_probs[i];
        }
        return res;
    }

    /// WP-K11b (`XPU_DF2_TP_TOPK=1`): each rank projects its LM-head slice (full or narrow shortlist), runs local
    /// `topk_1_off` + `topk_2`, and signals `evs[rk]`. Rank 0 waits on `evs[1..tp]`, copies only `[nd, 16]`
    /// `tv`/`ti` (896 B for nd=7, tp=2) into `merge_v`/`merge_i`, and merges into `df.tv`/`df.ti`.
    fn dflashProposeTpTopk(r: *Runner, df: *dflash2.Drafter, nd: usize, narrow: bool, evs: *[max_tp]ze.H) !void {
        const d0 = &r.devs[0];
        const c = df.cfg;
        const ndu: u32 = @intCast(nd);
        const mult: f32 = @floatCast(c.out_mult);
        const softcap: f32 = @floatCast(c.softcap);
        const vp = r.shp.vocab_per;
        const use_narrow = narrow and dflash2.shortlist.tpShortlistSupported(vocab, r.tp);
        const rows_b = nd * dflash2.hidden * 2;
        try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, evs[0]));
        for (1..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const tk = r.df_rk_topk[rk].?;
            const k = d.kf_df2.?;
            try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, evs[0..1].ptr));
            ops.mixedDirty(d);
            try d.copy(a.mixed, df.drafts(), rows_b);
            const head_slice = if (use_narrow) blk: {
                const sl = dflash2.shortlist.rankShortlistSlice(rk, vp).?;
                break :blk dflash2.rowView(r.weights[rk].head, sl.local_lo, sl.len);
            } else r.weights[rk].head;
            const n_cols: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(rk, vp).?.len else vp;
            const id_offset: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(rk, vp).?.global_lo else rk * vp;
            try ops.linearBf16(d, head_slice, a.mixed, a.shard_logits, nd);
            try d.launch(k.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
                a.shard_logits, @as(i32, @intCast(n_cols)), @as(i32, @intCast(id_offset)), mult, softcap, tk.pv, tk.pi,
            });
            try d.launch(k.topk_2, .{ .x = ndu }, .{ tk.pv, tk.pi, tk.tv, tk.ti });
            try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[rk]));
        }
        const head_slice0 = if (use_narrow) blk: {
            const sl = dflash2.shortlist.rankShortlistSlice(0, vp).?;
            break :blk dflash2.rowView(r.weights[0].head, sl.local_lo, sl.len);
        } else r.weights[0].head;
        const n_cols0: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(0, vp).?.len else vp;
        const id_offset0: usize = if (use_narrow) dflash2.shortlist.rankShortlistSlice(0, vp).?.global_lo else 0;
        try ops.linearBf16(d0, head_slice0, df.drafts(), r.acts[0].shard_logits, nd);
        const k0 = d0.kf_df2.?;
        try d0.launch(k0.topk_1_off, .{ .x = dflash2.topk_groups, .y = ndu }, .{
            r.acts[0].shard_logits, @as(i32, @intCast(n_cols0)), @as(i32, @intCast(id_offset0)), mult, softcap, df.pv, df.pi,
        });
        try d0.launch(k0.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(0), df.mergeSourceI(0) });
        try df.proposeSelector(d0, nd);
        try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, @intCast(r.tp - 1), evs[1..r.tp].ptr));
        const tk_b = nd * dflash2.top_k * 4;
        for (1..r.tp) |rk| {
            const tk = r.df_rk_topk[rk].?;
            try d0.copy(df.mergeSourceV(rk), tk.tv, tk_b);
            try d0.copy(df.mergeSourceI(rk), tk.ti, tk_b);
        }
        try d0.launch(k0.topk_merge, .{ .x = ndu }, .{
            df.merge_v, df.merge_i, @as(i32, @intCast(r.tp)), @as(i32, @intCast(dflash2.max_block)), df.tv, df.ti,
        });
    }

    /// Non-blocking TP > 1 proposal submission: queues drafter layers on rank 0, signals `evs[0]`, peer ranks P2P-copy
    /// `drafts()`, project their LM-head shards and signal `evs[rk]`, rank 0 projects its shard, waits on `evs[1..tp]`,
    /// gathers/merges, and queues walk + D2H copy into pinned host `slot` with ZERO host sync.
    /// When `device_reset` is true (`XPU_DF2_ASYNC=1`), rank 0 appends device-side `zeCommandListAppendEventReset`
    /// after consuming peer results and flips `df_ev_slot` so back-to-back multi-stream proposals stay race-free.
    fn dflashProposeTpSubmit(r: *Runner, df: *dflash2.Drafter, anchor: u32, committed: usize, want: usize, slot: usize, device_reset: bool) !usize {
        if (slot >= dflash2.max_async_slots) return 0;
        const d0 = &r.devs[0];
        const nd = try df.proposeHidden(d0, &r.cur.df, r.weights[0].embed, anchor, committed, want);
        if (nd == 0) return 0;
        const evs = &r.df_evs[r.df_ev_slot];
        if (df.tp_topk_enabled) {
            try r.dflashProposeTpTopk(df, nd, df.isNarrow(&r.cur.df), evs);
            if (device_reset) {
                for (0..r.tp) |rk| try ze.check(d0.g.api.zeCommandListAppendEventReset(d0.list, evs[rk]));
                d0.appended();
                r.df_ev_slot ^= 1;
            }
            try df.proposeWalkSubmit(d0, anchor, nd, slot);
            return nd;
        }
        const rows_b = nd * dflash2.hidden * 2;
        try ze.check(d0.g.api.zeCommandListAppendSignalEvent(d0.list, evs[0]));
        for (1..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try ze.check(d.g.api.zeCommandListAppendWaitOnEvents(d.list, 1, evs[0..1].ptr));
            ops.mixedDirty(d);
            try d.copy(a.mixed, df.drafts(), rows_b);
            try ops.linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, nd);
            try ze.check(d.g.api.zeCommandListAppendSignalEvent(d.list, evs[rk]));
        }
        // rank 0's own slice and the selector's projection run while the other ranks project theirs
        try ops.linearBf16(d0, r.weights[0].head, df.drafts(), r.acts[0].shard_logits, nd);
        try df.proposeSelector(d0, nd);
        try ze.check(d0.g.api.zeCommandListAppendWaitOnEvents(d0.list, @intCast(r.tp - 1), evs[1..r.tp].ptr));
        const vp = r.shp.vocab_per;
        for (0..nd) |row| for (0..r.tp) |src_rk| {
            const cp = dflash2.shardCopy(row, src_rk, vocab, vp);
            try d0.copy(off(df.logits, cp.dst), off(r.acts[src_rk].shard_logits, cp.src), cp.len);
        };
        if (device_reset) {
            for (0..r.tp) |rk| try ze.check(d0.g.api.zeCommandListAppendEventReset(d0.list, evs[rk]));
            d0.appended();
            r.df_ev_slot ^= 1;
        }
        try df.proposeFinishSubmit(d0, anchor, nd, slot);
        return nd;
    }

    /// Synchronous TP > 1 proposal (stock path when `XPU_DF2_ASYNC=0`).
    fn dflashProposeTp(r: *Runner, df: *dflash2.Drafter, anchor: u32, committed: usize, want: usize, out: []u32, probs: []f64) !usize {
        const d0 = &r.devs[0];
        const nd = try r.dflashProposeTpSubmit(df, anchor, committed, want, 0, false);
        if (nd == 0) return 0;
        defer r.dflashResetEvents();
        try d0.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// Waits for every rank (the other ranks have nothing queued after their signal), then resets the active draft events.
    fn dflashResetEvents(r: *Runner) void {
        for (1..r.tp) |rk| r.devs[rk].sync() catch {};
        r.devs[0].sync() catch {};
        for (r.df_evs[r.df_ev_slot][0..r.tp]) |ev| if (ev != null) {
            ze.check(r.devs[0].g.api.zeEventHostReset(ev)) catch {};
        };
    }

    /// Error-recovery sync: waits for every rank and host-resets both ping-pong draft event sets.
    pub fn dflashResetAllEvents(r: *Runner) void {
        r.syncAll() catch {
            for (0..r.tp) |rk| r.devs[rk].sync() catch {};
        };
        for (0..2) |slot_i| {
            for (r.df_evs[slot_i][0..r.tp]) |ev| if (ev != null) {
                ze.check(r.devs[0].g.api.zeEventHostReset(ev)) catch {};
            };
        }
        r.df_ev_slot = 0;
    }

    /// XPU_TP_SPIN=1: decode and verify AllReduces (TP=2, up to 16 rows) run on the event-free spin kernel.
    pub fn loadTpSpin(r: *Runner) !void {
        for (0..r.tp) |rk| r.gpus[rk] = r.devs[rk].g;
        try r.comm.enableSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
        for (0..r.tp) |rk| r.devs[rk].g = r.gpus[rk];
    }

    /// XPU_TP_HC_FUSE=1: fuse TP=2 spin AllReduce with HC writeback + RMSNorm (requires XPU_TP_SPIN=1 and TP=2).
    pub fn loadTpHcFuse(r: *Runner) void {
        if (r.comm.spin_mode and r.tp == 2) r.tp_hc_fuse = true;
    }

    /// DCBD Stage 3 (`XPU_DF2_PACKED=1`): load packed multi-stream DFlash-2 kernels and sub-batch scratch on TP=1.
    pub fn loadDf2Packed(r: *Runner) !void {
        const df = r.df orelse return;
        if (r.tp != 1) {
            std.log.warn("XPU_DF2_PACKED=1: supported at TP=1 (tp={d}); keeping sequential multi-slot draft submit", .{r.tp});
            return;
        }
        const d0 = &r.devs[0];
        try d0.loadDFlash2Packed();
        r.df2_packed_scratch = try df2_packed.PackedScratch.alloc(df, d0);
        r.gpus[0] = d0.g;
        r.df2_packed_on = true;
    }

    /// DCBD Stage 4 (`XPU_MOE_CUTOFF=1..512`): load prefix-safe MoE routed-expert cutoff kernels and device LIVE_MASK.
    pub fn loadMoeCutoff(r: *Runner, cap_in: u32) !void {
        if (cap_in == 0) return;
        const shape_35 = (r.shp.ms.experts_n == 256);
        r.host_moe_live_mask = try st.allocHostSlice(u64, &r.devs[0], r.gpus[0..r.tp], 1);
        r.host_moe_live_mask[0] = std.math.maxInt(u64);
        for (0..r.tp) |rk| {
            try r.devs[rk].loadMoeCutoff(shape_35);
            r.acts[rk].d_moe_live_mask = try r.devs[rk].allocZero(8);
            r.gpus[rk] = r.devs[rk].g;
        }
        r.moe_cutoff = @min(cap_in, @as(u32, @intCast(r.shp.ms.experts_n)));
    }

    pub fn lastMoeLiveMask(r: *const Runner) u64 {
        return if (r.host_moe_live_mask.len > 0) r.host_moe_live_mask[0] else std.math.maxInt(u64);
    }

    /// DCBD Stage 5 (`XPU_LAZY_HEAD=1`): build certified 2-bit XMX MSB sketch + error bounds from uploaded Q4 head.
    pub fn loadLazyHead(r: *Runner) !void {
        if (r.tp != 1) {
            std.log.warn("XPU_LAZY_HEAD=1: supported at TP=1 (tp={d}); it stays off", .{r.tp});
            return;
        }
        const head = r.weights[0].head;
        if (head.w == null or head.s == null or head.b == null or !lazy_head.eligible(head.k, head.n, 1, ld.max_multi_rows)) {
            std.log.warn("XPU_LAZY_HEAD=1: head shape ({d}x{d}) is ineligible; it stays off", .{ head.k, head.n });
            return;
        }
        const d0 = &r.devs[0];
        try d0.loadLazyHead();
        r.lazy_head_bufs = try lazy_head.DeviceBuffers.initFromUploadedHead(r.gpa, d0, head, ld.max_multi_rows);
        r.gpus[0] = d0.g;
        r.lazy_head_on = true;
    }

    pub fn syncAll(r: *Runner) !void {
        try r.comm.syncAll(r.gpus[0..r.tp], r.lists[0..r.tp]);
        for (r.devs[0..r.tp]) |*d| d.imm_dirty = false;
    }

    /// Drains any pending immediate-list work across all ranks (`imm_dirty`). No-op when every rank is already clean.
    pub fn flushDeferred(r: *Runner) !void {
        for (r.devs[0..r.tp]) |*d| if (d.imm_dirty) {
            try r.syncAll();
            return;
        };
    }

    pub const seqBytesPerRank = st.seqBytesPerRank;
    pub const initSeqValue = st.initSeqValue;
    pub const newSeq = st.newSeq;
    pub const newSeqCap = st.newSeqCap;
    pub const freeSeq = st.freeSeq;
    pub const bind = st.bind;
    pub const resetSeq = st.resetSeq;
    pub const snapBytes = st.snapBytes;
    pub const snapSave = st.snapSave;
    pub const snapRestore = st.snapRestore;
    pub const snapDrop = st.snapDrop;
    pub const gdnRank = ops.gdnRank;
    pub const attnRank = ops.attnRank;
    pub const moeRank = ops.moeRank;
    pub const pleRank = ops.pleRank;
    pub const gdnMultiRank = ops.gdnMultiRank;
    pub const attnMultiRank = ops.attnMultiRank;
    pub const verifyMulti = ops.verifyMulti;
    pub const verifyMultiOpts = ops.verifyMultiOpts;

    pub fn forwardPass(r: *Runner, ids: []const u32, inplace: bool, logits_mode: LogitsMode, save_prompt_streams: ?[max_tp]*anyopaque) !void {
        return r.forwardPassOpts(ids, inplace, logits_mode, save_prompt_streams, .{});
    }

    /// Copies the last readout row (.mixed bf16, hidden_size values) to host as f32.
    pub fn fetchRowHidden(r: *Runner, out: []f32, rows: usize) !void {
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        const hdims = r.shp.ms.dims;
        const src = off(a0.mixed, (rows - 1) * hdims * 2);
        const n = hdims * 2;
        if (d0.staging.len == 0) {
            const cap: usize = 8 << 20;
            d0.staging = @as([*]u8, @ptrCast(try d0.g.hostAlloc(cap)))[0..cap];
        }
        try d0.copy(d0.staging.ptr, src, n);
        try d0.sync();
        for (0..hdims) |i| {
            const pair = std.mem.readInt(u16, d0.staging[i * 2 ..][0..2], .little);
            const t = @as(u32, pair) << 16;
            out[i] = @as(*const f32, @ptrCast(&t)).*;
        }
    }

    /// Copies the backbone's input embedding rows for `ids` to host as f32 [ids.len, hidden_size].
    pub fn fetchEmbedRows(r: *Runner, ids: []const u32, out: []f32) !void {
        if (ids.len == 0) return;
        const d0 = &r.devs[0];
        const ew = r.weights[0].embed;
        const hdims = r.shp.ms.dims;
        const ids_bytes = ids.len * 4;
        const out_bytes = ids.len * hdims * 2;
        const ids_dev = try d0.allocBuf(ids_bytes);
        defer d0.freeBuf(ids_dev, ids_bytes);
        const out_dev = try d0.allocBuf(out_bytes);
        defer d0.freeBuf(out_dev, out_bytes);
        try d0.copyIn(ids_dev, std.mem.sliceAsBytes(ids));
        if (ew.dense) {
            try d0.launch(d0.k.embed_bf16, .{ .x = @intCast(ids.len) }, .{ ids_dev, ew.w, out_dev, @as(i32, @intCast(hdims)), @as(i32, 1) });
        } else {
            try d0.launch(d0.k.embed_q4, .{ .x = @intCast(ids.len) }, .{ ids_dev, ew.w, ew.s.?, ew.b.?, out_dev, @as(i32, @intCast(hdims)), @as(i32, 1) });
        }
        try d0.sync();
        if (d0.staging.len < out_bytes) {
            const cap: usize = @max(out_bytes, 8 << 20);
            d0.staging = @as([*]u8, @ptrCast(try d0.g.hostAlloc(cap)))[0..cap];
        }
        try d0.copy(d0.staging.ptr, out_dev, out_bytes);
        try d0.sync();
        for (0..ids.len) |row| {
            for (0..hdims) |i| {
                const pair = std.mem.readInt(u16, d0.staging[(row * hdims + i) * 2 ..][0..2], .little);
                const t = @as(u32, pair) << 16;
                out[row * hdims + i] = @as(*const f32, @ptrCast(&t)).*;
            }
        }
    }

    /// `prompt` + labels -> row at the last forward, label logits in out, and last_lse.
    pub fn promptScores(r: *Runner, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) !void {
        try r.resetSeq(r.cur);
        const step = @min(@as(usize, 64), r.chunk_cap);
        var t: usize = 0;
        while (t < prompt.len) {
            const n = @min(step, prompt.len - t);
            const last = (t + n == prompt.len);
            try r.forwardPass(prompt[t .. t + n], true, if (last) .last else .none, null);
            t += n;
        }
        const row = try r.gpa.alloc(f32, vocab);
        defer r.gpa.free(row);
        try r.fetchRowLogits(row);
        if (logits.len != labels.len) return error.ScalarNeeded;
        for (labels, 0..) |label, i| {
            if (label >= vocab) return error.LookaheadVertexTooShort;
            logits[i] = row[label];
            if (mass) r.last_lse = logsumexpF32(row);
        }
    }

    pub fn labelLogSum(r: *const Runner, labels: []const u32, logits: []f64, mass: bool) !f64 {
        _ = labels;
        _ = logits;
        _ = mass;
        return r.last_lse;
    }

    pub fn discardRows(r: *Runner) !void {
        try r.resetSeq(r.cur);
    }

    /// Final row of GB200's fetchRowLogits, row is empty.
    pub fn logsumexpF32(row: []const f32) f64 {
        var m: f64 = -std.math.inf(f64);
        for (row) |x| m = @max(m, @as(f64, x));
        var sum: f64 = 0;
        for (row) |x| sum += @exp(@as(f64, x) - m);
        return @log(sum) + m;
    }

    pub fn forwardPassOpts(r: *Runner, ids: []const u32, inplace: bool, logits_mode: LogitsMode, save_prompt_streams: ?[max_tp]*anyopaque, opts: PassOpts) !void {
        const s = r.cur;
        if (s.win_open) try r.keepRows(s.win_rows);
        try ops.checkIds(ids);
        const rows = ids.len;
        if (rows == 0 or rows > r.chunk_cap) return error.WindowTooWide;
        if (@as(usize, s.pos) + rows > s.cap) return error.PromptTooLong;
        if (!inplace and rows > max_verify_rows) return error.WindowTooWide;

        const l_rows: usize = switch (logits_mode) {
            .none => 0,
            .last => 1,
            .all => rows,
        };
        const use_cutoff = opts.moe_cutoff and !inplace and rows >= 2 and r.moe_cutoff > 0 and
            r.devs[0].kf_moe_cutoff != null and r.acts[0].d_moe_live_mask != null;
        const use_lazy = opts.greedy and l_rows > 0 and r.tp == 1 and r.lazy_head_on and r.lazy_head_bufs != null and
            lazy_head.eligible(r.weights[0].head.k, r.weights[0].head.n, l_rows, r.lazy_head_bufs.?.max_rows);
        r.moe_cutoff_active = use_cutoff;
        r.moe_cutoff_multislot = false;
        r.lazy_head_greedy = use_lazy;
        defer {
            r.moe_cutoff_active = false;
            r.lazy_head_greedy = false;
        }
        if (use_cutoff) {
            r.host_moe_live_mask[0] = if (rows >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rows)) - 1;
        } else if (r.host_moe_live_mask.len > 0) {
            r.host_moe_live_mask[0] = std.math.maxInt(u64);
        }
        const pos0: usize = s.pos;
        // --drafter: an in-place pass's taps land in the drafter's scratch, a window's in the stream's own buffer
        const df_taps: ?*anyopaque = if (r.df) |df| (if (inplace) df.taps else s.df.vtaps) else null;
        const df_row0: usize = if (r.df) |df| (if (inplace) dflash2.Cursor.firstRow(pos0, rows, df.skip_below, df.ring) else 0) else 0;
        if (!inplace) {
            s.win_pos0 = s.pos;
            s.win_rows = @intCast(rows);
            s.win_history = s.history;
            @memcpy(s.win_ids[0..rows], ids);
        }

        const graphed = r.graphConditions(rows, save_prompt_streams != null, df_row0).usable() and
            try r.graphPass(s, ids, inplace, logits_mode, df_taps, pos0);
        if (!graphed) try r.passBody(s, ids, inplace, logits_mode, save_prompt_streams, df_taps, df_row0, pos0, false);
        r.last_rows = switch (logits_mode) {
            .none => 0,
            .last => 1,
            .all => @intCast(rows),
        };
        // --drafter: absorb the pass's context rows now (queued after the readback; the next submission orders it)
        if (inplace) if (r.df) |df| {
            s.df.widen.observeSlice(ids);
            try df.absorb(&r.devs[0], &s.df, df.taps, pos0, rows, df.skip_below);
        };
        if (inplace) {
            s.pos += @intCast(rows);
            s.win_open = false;
            s.win_is_tree = false;
        } else {
            s.win_open = true;
            s.win_is_tree = false;
        }
    }

    fn graphConditions(r: *const Runner, rows: usize, save_prompt_streams: bool, df_row0: usize) graph.Conditions {
        return .{
            .enabled = r.l0_graph,
            .kv_int8 = r.kv_int8,
            .fast_ctrl = r.devs[0].kf_ctrl != null and r.acts[0].qsa_fast != null,
            .profiling = r.devs[0].prof.on,
            .rows = rows,
            .save_prompt_streams = save_prompt_streams,
            .graph_safe_comm = r.comm.isGraphSafeFor(rows * r.shp.ms.dims),
            .df_row0 = df_row0,
        };
    }

    /// XPU_L0_GRAPH=1: runs the pass as a replay of its recorded regular lists, recording them first when the cache
    /// has no entry for its key. False when the pass is past the last KV bucket, or when recording failed (the graph
    /// path is then off for the process and the caller runs the immediate pass). A failed replay is an error.
    fn graphPass(r: *Runner, s: *Seq, ids: []const u32, inplace: bool, logits_mode: LogitsMode, df_taps: ?*anyopaque, pos0: usize) !bool {
        const rows = ids.len;
        const bucket = graph.kvBucket(pos0 + rows) orelse return false;
        const key: graph.Key = .{
            .seq_ptr = @intFromPtr(s),
            .rows = @intCast(rows),
            .inplace = inplace,
            .logits_mode = @backingInt(logits_mode),
            .bucket = bucket,
            .has_df_taps = df_taps != null,
            .moe_cutoff = r.moe_cutoff_active,
            .lazy_head = r.lazy_head_greedy,
        };
        const lists = r.graphs.get(key) orelse r.recordGraph(s, ids, key, inplace, logits_mode, df_taps, pos0) catch |err| {
            std.log.warn("XPU_L0_GRAPH: recording a {d}-row pass failed ({s}); passes run on the immediate lists from now on", .{ rows, @errorName(err) });
            r.l0_graph = false;
            r.graphs.deinit(r.graphDropper());
            return false;
        };
        // the replay runs on each rank's regular queue: immediate work the pass reads (cache restores, window commits,
        // drafter absorbs) must be done first
        try r.flushDeferred();
        for (ids, 0..) |tok, i| r.host_ids[i] = @intCast(tok);
        r.host_pos[0] = @intCast(pos0);
        if (r.ple_vram_on) {
            const hlen = s.history.len;
            @memcpy(r.host_ple_hist[0..hlen], s.history[0..hlen]);
            advanceHistory(&s.history, ids);
        } else {
            try r.ngram.rows(&s.history, ids, r.host_ple[0 .. rows * r.shp.ms.dims]);
        }
        for (0..r.tp) |rk| try r.devs[rk].g.execList(r.devs[rk].reg_queue, lists[rk]);
        for (0..r.tp) |rk| try r.devs[rk].g.syncQueue(r.devs[rk].reg_queue);
        if (r.tp > 1) try r.comm.checkSpinErr();
        return true;
    }

    /// Records the pass of `key` into one closed regular list a rank and adds it to the cache. Nothing runs.
    fn recordGraph(r: *Runner, s: *Seq, ids: []const u32, key: graph.Key, inplace: bool, logits_mode: LogitsMode, df_taps: ?*anyopaque, pos0: usize) ![max_tp]ze.H {
        if (r.tp > 1) try r.syncAll() else try r.flushDeferred(); // ensures comm.step == 0 and drains deferred imm work
        var lists: [max_tp]ze.H = @splat(null);
        errdefer r.graphDropper().drop(lists);
        for (0..r.tp) |rk| {
            lists[rk] = try r.devs[rk].g.regularList(0);
            r.gpus[rk] = r.devs[rk].g;
        }
        const saved_step = r.comm.step;
        const saved_spin_used = r.comm.spin_used;
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            d.list = lists[rk];
            r.lists[rk] = lists[rk];
            d.graph_dpos = r.acts[rk].d_pos.?;
            d.graph_bucket = key.bucket;
        }
        defer {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                d.list = d.imm_list;
                r.lists[rk] = d.imm_list;
                d.graph_dpos = null;
                d.graph_bucket = 0;
            }
            r.comm.step = saved_step;
            r.comm.spin_used = saved_spin_used;
        }
        try r.passBody(s, ids, inplace, logits_mode, null, df_taps, 0, pos0, true);
        for (0..r.tp) |rk| try r.devs[rk].g.closeList(lists[rk]);
        if (r.graphs.put(key, lists)) |old| r.graphDropper().drop(old.lists);
        return lists;
    }

    /// The device work of one pass. `graph`: recording (XPU_L0_GRAPH=1, tp 1): the caller stages the ids, the PLE rows
    /// and pos0 in pinned host memory before each replay, the pass copies pos0 to the device first, and nothing waits.
    fn passBody(r: *Runner, s: *Seq, ids: []const u32, inplace: bool, logits_mode: LogitsMode, save_prompt_streams: ?[max_tp]*anyopaque, df_taps: ?*anyopaque, df_row0: usize, pos0: usize, comptime graph_rec: bool) !void {
        const rows = ids.len;
        // XPU_TP_SP_HC: Layers 1.. run every HC sublayer on half the rows a rank (ReduceScatter, slice readout, AllGather)
        const sp_hc = r.spHcEligible(rows, graph_rec, save_prompt_streams != null, logits_mode);
        const fuse_hc = !sp_hc and r.tp_hc_fuse and rows > 1 and r.comm.spinHcNormEligible(rows, r.shp.ms.dims);
        // XPU_PLE_ASYNC=1: check if chunk t was prefetched during chunk t-1's Layers 1..39; else kick off slot 0
        // before Embed + Layer 0 so host PLE gather overlaps with GPU Layer 0. Decode (rows <= 16) stays inline.
        var ple_slot: ?ple_async.Match = null;
        if (!r.ple_vram_on and !graph_rec and rows > 16) if (r.ple_async) |pa| {
            const ple_dims = r.shp.ms.dims;
            if (pa.findPrefetched(@intFromPtr(s), pos0, ple_async.hashChunk(&s.history, ids), rows * ple_dims)) |m| {
                advanceHistory(&s.history, ids);
                ple_slot = m;
            } else {
                const gen = try pa.startFromTokens(0, r.ngram.hash, &s.history, ids, r.host_ple[0 .. rows * ple_dims], pos0, @intFromPtr(s));
                advanceHistory(&s.history, ids);
                ple_slot = .{ .slot = 0, .gen = gen };
            }
        };
        // Stage token IDs into USM & queue async DMA + Embed + ALL of Layer 0 BEFORE host PLE gather!
        if (!graph_rec) for (ids, 0..) |tok, i| {
            r.host_ids[i] = @intCast(tok);
        };
        var br_dst: [max_tp]*anyopaque = undefined;
        var h_ptrs: [max_tp]*anyopaque = undefined;
        var inj_ptrs: [max_tp]*anyopaque = undefined;
        var norm_ptrs: [max_tp]*anyopaque = undefined;
        for (0..r.tp) |rk| {
            br_dst[rk] = r.acts[rk].branch;
            h_ptrs[rk] = r.acts[rk].h;
            inj_ptrs[rk] = r.acts[rk].inj;
            norm_ptrs[rk] = r.acts[rk].norm;
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            if (graph_rec) try d.copy(a.d_pos.?, r.host_pos.ptr, 4);
            try d.copy(a.ids, r.host_ids.ptr, rows * 4);
            const ew = r.weights[rk].embed;
            if (ew.dense) {
                try d.launch(d.k.embed_bf16, .{ .x = @intCast(rows) }, .{ a.ids, ew.w, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
            } else {
                try d.launch(d.k.embed_q4, .{ .x = @intCast(rows) }, .{ a.ids, ew.w, ew.s.?, ew.b.?, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
            }
            if (r.moe_cutoff_active) {
                try d.launch(d.kf_moe_cutoff.?.init, .{ .x = 1 }, .{ a.d_moe_live_mask.?, @as(i32, @intCast(rows)) });
            }
        }

        // Queue Layer 0 across all TP GPUs so hardware executes Layer 0 in parallel with CPU PLE gather!
        {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[0];
                try ops.hcReadout(d, a, lw.attn_hc, a.h, a.dummy, a.dummy, 0, rows);
                const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                try r.gdnRank(rk, lw, 0, &s.ranks[rk], rows, inplace, out_dst);
            }
            if (fuse_hc) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[0].mlp_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[0];
                    try ops.hcReadoutPostNorm(d, a, lw.mlp_hc, rows);
                    const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                    try r.moeRank(rk, lw, rows, moe_dst);
                }
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[0];
                    try ops.hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, rows);
                    const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                    try r.moeRank(rk, lw, rows, moe_dst);
                }
            }
            try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
            // Write Layer 0's MoE branch back into H before Layer 1 PLE runs!
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(rows), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
            }
        }

        // Gather Layer 1 PLE n-gram embeddings (GPU VRAM when XPU_PLE_VRAM=1, else host RAM while GPUs run Layer 0)
        if (r.ple_vram_on) {
            const hlen = s.history.len;
            if (!graph_rec) {
                @memcpy(r.host_ple_hist[0..hlen], s.history[0..hlen]);
                advanceHistory(&s.history, ids);
            }
            for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].d_ple_hist.?, r.host_ple_hist.ptr, hlen * 8);
            try ple_vram.gatherLinear(r.devs[0..r.tp], r.gpus[0..r.tp], r.lists[0..r.tp], r.acts[0..r.tp], r.ple_vram_tables[0..r.tp], &r.comm, r.ngram.hash.heads, r.shp.ms.dims, rows);
            for (0..r.tp) |rk| try r.pleRank(rk, &r.weights[rk].layers[1], &s.ranks[rk], rows, inplace);
        } else {
            const ple_dims = r.shp.ms.dims;
            if (ple_slot) |m| {
                const pa = r.ple_async.?;
                const slab = try pa.awaitAndConsume(m.slot, m.gen);
                for (0..r.tp) |rk| {
                    try r.devs[rk].copy(r.acts[rk].ple_emb, slab.ptr, rows * ple_dims * 2);
                    try r.pleRank(rk, &r.weights[rk].layers[1], &s.ranks[rk], rows, inplace);
                }
                if (r.ple_next_tokens) |next_toks| if (next_toks.len > 16) {
                    const alt: usize = 1 - m.slot;
                    const alt_buf = if (alt == 0) r.host_ple else r.ple_async_b;
                    _ = try pa.startFromTokens(alt, r.ngram.hash, &s.history, next_toks, alt_buf[0 .. next_toks.len * ple_dims], pos0 + rows, @intFromPtr(s));
                };
            } else {
                // During L0 graph recording (`graph_rec == true`), `graphPass` already staged `r.host_ple`,
                // but the recorded command list MUST still record the H2D copy and `pleRank`!
                if (!graph_rec) try r.ngram.rows(&s.history, ids, r.host_ple[0 .. rows * ple_dims]);
                for (0..r.tp) |rk| {
                    try r.devs[rk].copy(r.acts[rk].ple_emb, r.host_ple.ptr, rows * ple_dims * 2);
                    try r.pleRank(rk, &r.weights[rk].layers[1], &s.ranks[rk], rows, inplace);
                }
            }
        }

        // Queue Layers 1..47!
        var pending_br: i32 = 0; // Layer 0's MoE was already written back prior to Layer 1 PLE
        var attn_norm_ready = false;
        for (1..r.shp.ms.layers_n) |l| {
            if (sp_hc) {
                if (pending_br == 0) {
                    // SP entry after Layer 1 PLE: both ranks pass it before any peer write lands in their mixed
                    try r.comm.barrierEvents(r.gpus[0..2], r.lists[0..2]);
                    for (0..2) |rk| try ops.hcReadoutSp(&r.devs[rk], &r.acts[rk], r.shp, r.weights[rk].layers[l].attn_hc, tp_mod.spSlice(rows, rk));
                } else {
                    try r.spReadoutRs(rows, l, false);
                }
                try r.spGatherMixed(rows);
            } else for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                if (attn_norm_ready) {
                    try ops.hcReadoutPostNorm(d, a, lw.attn_hc, rows);
                } else {
                    try ops.hcReadout(d, a, lw.attn_hc, a.h, a.branch, a.inj, pending_br, rows);
                }
            }
            attn_norm_ready = false;
            // a.h now holds layer l - 1's output (written back by the readout), a.mixed layer l's attention input
            if (df_taps) |taps| {
                if (r.dflashTapSlotForNextLayer(l)) |tap_idx| {
                    if (sp_hc and !r.df.?.tap_mixed) {
                        try r.spCaptureDFlashTap(taps, rows, tap_idx, df_row0);
                    } else {
                        try r.captureDFlashTap(0, r.acts[0].h, r.acts[0].mixed, taps, rows, tap_idx, df_row0);
                    }
                }
            }
            for (0..r.tp) |rk| {
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                if (lw.linear) {
                    try r.gdnRank(rk, lw, ld.linearIndex(l), &s.ranks[rk], rows, inplace, out_dst);
                } else {
                    try r.attnRank(rk, lw, s.ranks[rk].layerKv(ld.attnIndex(l)), pos0, rows, out_dst);
                }
            }
            if (sp_hc) {
                try r.spReadoutRs(rows, l, true);
                try r.spGatherMixed(rows);
            } else if (fuse_hc) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l].mlp_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[l];
                    try ops.hcReadoutPostNorm(d, a, lw.mlp_hc, rows);
                }
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[l];
                    try ops.hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, rows);
                }
            }
            for (0..r.tp) |rk| {
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                try r.moeRank(rk, lw, rows, moe_dst);
            }
            if (sp_hc) {
                // the MoE partials stay in the send slots: the next layer's attention readout (or spFinish) reduces them
                pending_br = 1;
            } else if (fuse_hc and l + 1 < r.shp.ms.layers_n) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l + 1].attn_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                attn_norm_ready = true;
                pending_br = 0;
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                pending_br = 1;
            }
        }

        // Finalize Layer 47 MoE writeback into `a.h` ([rows, 10240] bf16)
        if (sp_hc) try r.spFinish(s, rows) else for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(rows), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
            if (save_prompt_streams) |dsts| {
                try d.copy(dsts[rk], a.h, rows * r.shp.ms.wide * 2);
            }
            // Save verify/step hidden streams for MTP draftKept, and last row into last_streams!
            if (rows <= max_verify_rows) {
                try d.copy(s.ranks[rk].verify_streams, a.h, rows * r.shp.ms.wide * 2);
            }
            try d.copy(s.ranks[rk].last_streams, off(a.h, (rows - 1) * r.shp.ms.wide * 2), r.shp.ms.wide * 2);
        }

        // Final head & argmax reduction if requested
        if (logits_mode != .none) {
            const l_rows: usize = if (logits_mode == .last) 1 else rows;
            const h_off: usize = if (logits_mode == .last) (rows - 1) * r.shp.ms.wide * 2 else 0;
            if (r.lazy_head_greedy) {
                const d0 = &r.devs[0];
                const a0 = &r.acts[0];
                try ops.hcReadout(d0, a0, r.weights[0].mixer, off(a0.h, h_off), a0.dummy, a0.dummy, 0, l_rows);
                try r.lazy_head_bufs.?.launchGreedyArgmax(d0, d0.kf_lazy_head.?, r.weights[0].head, a0.mixed, l_rows, a0.out_tok.?);
                if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
                try d0.copy(r.host_tok.ptr, a0.out_tok.?, l_rows * 4);
                if (!graph_rec) try d0.sync();
                return;
            }
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                try ops.hcReadout(d, a, r.weights[rk].mixer, off(a.h, h_off), a.dummy, a.dummy, 0, l_rows);
                try ops.linearBf16(d, r.weights[rk].head, a.mixed, a.shard_logits, l_rows);
            }
            if (!graph_rec) {
                try r.syncAll();
            } else if (r.tp > 1) {
                try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
            }
            if (r.tp > 1) {
                const d0 = &r.devs[0];
                const dst_base = r.acts[0].logits_bf16.?;
                const vp = r.shp.vocab_per;
                for (0..l_rows) |row_i| {
                    for (0..r.tp) |src_rk| {
                        const dst = off(dst_base, (row_i * vocab + src_rk * vp) * 2);
                        const src = off(r.acts[src_rk].shard_logits, row_i * vp * 2);
                        try d0.copy(dst, src, vp * 2);
                    }
                }
            }
            // Compute argmax + LSE on Rank 0 and copy out_tok to host USM!
            const d0 = &r.devs[0];
            const a0 = &r.acts[0];
            try d0.launch(d0.k.logits_part, .{ .x = 256, .y = @intCast(l_rows) }, .{
                a0.logits_bf16.?, @as(i32, vocab), a0.part_v.?, a0.part_i.?, a0.part_s.?,
            });
            try d0.launch(d0.k.logits_best, .{ .x = @intCast(l_rows) }, .{
                a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.?,
            });
            if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
            try d0.copy(r.host_tok.ptr, a0.out_tok.?, l_rows * 4);
            if (!graph_rec) try d0.sync();
        } else {
            if (!graph_rec) try r.syncAll();
        }
    }

    /// Commit the first `kept` (`1 .. win_rows`) rows of a pending `verifyRows` / `verifyMulti` window!
    pub fn keepRows(r: *Runner, kept: u32) !void {
        try r.keepRowsSeq(r.cur, kept);
    }

    pub fn keepRowsSeq(r: *Runner, s: *Seq, kept: u32) !void {
        if (!s.win_open) return;
        if (kept == 0 or kept > s.win_rows) return error.CannotRewind;
        if (s.win_is_tree) {
            if (kept > ddtree.max_nodes) return error.CannotRewind;
            var prefix_path: [ddtree.max_nodes]u32 = undefined;
            for (0..kept) |i| prefix_path[i] = @intCast(i);
            return r.keepRowsPathSeq(s, prefix_path[0..kept]);
        }
        return r.keepRowsLinearSeq(s, kept);
    }

    fn keepRowsLinearSeq(r: *Runner, s: *Seq, kept: u32) !void {
        if (!s.win_open) return;
        if (kept == 0 or kept > s.win_rows) return error.CannotRewind;

        const k: usize = kept;
        const k_i: i32 = @intCast(k);
        const nk_i: i32 = @intCast(r.shp.nk);
        const nv_i: i32 = @intCast(r.shp.nv);
        const st_b = r.shp.nv * 128 * 128 * 4;

        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const rs = &s.ranks[rk];

            // Advance Layer 1 PLE dilated conv window by `k` rows
            try d.launch(d.k.shift_window, .{ .x = @intCast((r.shp.ms.wide + 255) / 256) }, .{
                rs.ple_tail, rs.saved_ple_nrow, @as(i64, @intCast(r.shp.ms.wide)), k_i, @as(i32, @intCast(ple_tail_n)), @as(i32, @intCast(r.shp.ms.wide)),
            });

            if (kept == s.win_rows) {
                // Fast path: all verified rows accepted — copy precomputed end-states & shift conv windows!
                for (0..r.shp.ms.linear_n) |li| {
                    try d.copy(rs.state[li], rs.tmp_state[li], st_b);
                    try d.launch(d.k.shift_window, .{ .x = @intCast((r.shp.gdn_conv + 255) / 256) }, .{
                        rs.conv[li], rs.saved_proj[li], @as(i64, @intCast(r.shp.gdn_pw)), k_i, @as(i32, 3), @as(i32, @intCast(r.shp.gdn_conv)),
                    });
                }
            } else {
                // Partial acceptance: replay ONLY the lightweight GDN recurrence over `k` saved projection rows!
                for (0..r.shp.ms.layers_n) |l| {
                    if (!ld.linearLayer(l)) continue;
                    const li = ld.linearIndex(l);
                    const lw = &r.weights[rk].layers[l];
                    if (ops.gdnExact(d, r.shp, k)) |gx| {
                        // the fused step also writes the gated output rows to a.gout (scratch, unused here)
                        try ops.gdnStep(d, gx, r.shp, lw, rs.saved_proj[li], rs.conv[li], rs.state[li], rs.state[li], a.gout, k, true);
                        continue;
                    }
                    try d.launch(d.k.gdn_front, .{ .x = @intCast(k), .y = @intCast(r.shp.nk + r.shp.nv) }, .{
                        rs.saved_proj[li], rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, a.gq, a.gk, a.gv, a.ggb, nk_i, nv_i,
                    });
                    try d.launch(d.k.gdn_rows, .{ .x = 16, .y = @intCast(r.shp.nv) }, .{
                        a.gq, a.gk, a.gv, a.ggb, rs.state[li], rs.state[li], k_i, a.ys, nk_i, nv_i,
                    });
                    try d.launch(d.k.shift_window, .{ .x = @intCast((r.shp.gdn_conv + 255) / 256) }, .{
                        rs.conv[li], rs.saved_proj[li], @as(i64, @intCast(r.shp.gdn_pw)), k_i, @as(i32, 3), @as(i32, @intCast(r.shp.gdn_conv)),
                    });
                }
            }
            // Keep last accepted row's streams in `last_streams` as well
            try d.copy(rs.last_streams, off(rs.verify_streams, (k - 1) * r.shp.ms.wide * 2), r.shp.ms.wide * 2);
        }

        // --drafter: the kept rows' taps become context
        if (r.df) |df| {
            s.df.widen.observeSlice(s.win_ids[0..k]);
            try df.absorb(&r.devs[0], &s.df, s.df.vtaps.?, s.win_pos0, k, 0);
        }

        if (kept < s.win_rows) {
            var hist = s.win_history;
            for (s.win_ids[0..k]) |tok| hist = .{ hist[1], @intCast(tok) };
            s.history = hist;
        }
        s.pos = s.win_pos0 + kept;
        s.win_open = false;
        s.win_is_tree = false;
    }

    /// XPU_DDTREE=1: verify an `n_nodes` (`1..16`) tree (`ids[0]` = anchor, `parents[0] == -1`, DFS pre-order).
    /// Supports both L0 graph replay (`graph.Key.is_tree = true`) and immediate submission.
    pub fn verifyTree(r: *Runner, ids: []const u32, parents: []const i32) !void {
        return r.verifyTreeOpts(ids, parents, .{});
    }

    pub fn verifyTreeOpts(r: *Runner, ids: []const u32, parents: []const i32, opts: PassOpts) !void {
        if (!r.ddtree_on) return error.DdTreeOff;
        if (ids.len == 0 or ids.len > ddtree.max_nodes or parents.len != ids.len) return error.WindowTooWide;
        try ops.checkIds(ids);
        const s = r.cur;
        if (s.win_open) try r.keepRowsSeq(s, s.win_rows);
        if (s.pos + ids.len > s.cap) return error.PromptTooLong;

        const meta = try ddtree.finalizeMetaI32(parents);
        r.last_tree_meta = meta;
        s.win_tree_meta = meta;
        const pos0 = s.pos;
        const rows = ids.len;

        const use_cutoff = opts.moe_cutoff and rows >= 2 and r.moe_cutoff > 0 and
            r.devs[0].kf_moe_cutoff != null and r.acts[0].d_moe_live_mask != null;
        const use_lazy = opts.greedy and rows > 0 and r.tp == 1 and r.lazy_head_on and r.lazy_head_bufs != null and
            lazy_head.eligible(r.weights[0].head.k, r.weights[0].head.n, rows, r.lazy_head_bufs.?.max_rows);
        r.moe_cutoff_active = use_cutoff;
        r.moe_cutoff_multislot = false;
        r.moe_cutoff_tree = use_cutoff;
        r.lazy_head_greedy = use_lazy;
        defer {
            r.moe_cutoff_active = false;
            r.moe_cutoff_tree = false;
            r.lazy_head_greedy = false;
        }
        if (r.host_moe_live_mask.len > 0) {
            r.host_moe_live_mask[0] = if (rows >= 64) ~@as(u64, 0) else ((@as(u64, 1) << @intCast(rows)) - 1);
        }

        s.win_pos0 = pos0;
        s.win_rows = @intCast(rows);
        s.win_history = s.history;
        @memcpy(s.win_ids[0..rows], ids);
        s.win_open = true;
        s.win_is_tree = true;

        const df_taps: ?*anyopaque = if (r.df != null) s.df.vtaps else null;
        const can_graph = (graph.Conditions{
            .enabled = r.l0_graph,
            .kv_int8 = r.kv_int8,
            .fast_ctrl = r.fast_ctrl and r.devs[0].kf_ctrl != null and r.acts[0].qsa_fast != null,
            .profiling = r.devs[0].prof.on,
            .rows = rows,
            .save_prompt_streams = false,
            .graph_safe_comm = r.comm.isGraphSafe(),
            .df_row0 = 0,
        }).usable();

        if (can_graph and try r.graphPassTree(s, ids, &meta, df_taps, pos0)) {
            r.last_rows = @intCast(rows);
            return;
        }
        r.host_pos[0] = @intCast(pos0);
        r.host_tree[0] = meta;
        try r.passBodyTree(s, ids, &meta, df_taps, pos0, false);
        try r.syncAll();
        r.last_rows = @intCast(rows);
    }

    fn graphPassTree(r: *Runner, s: *Seq, ids: []const u32, meta: *const ddtree.TreeMeta, df_taps: ?*anyopaque, pos0: usize) !bool {
        const rows = ids.len;
        const bucket = graph.kvBucket(pos0 + rows) orelse return false;
        const key: graph.Key = .{
            .seq_ptr = @intFromPtr(s),
            .rows = @intCast(rows),
            .inplace = false,
            .logits_mode = @backingInt(LogitsMode.all),
            .bucket = bucket,
            .has_df_taps = df_taps != null,
            .is_tree = true,
            .moe_cutoff = r.moe_cutoff_active,
            .lazy_head = r.lazy_head_greedy,
        };
        const lists = r.graphs.get(key) orelse r.recordGraphTree(s, ids, meta, key, df_taps, pos0) catch |err| {
            std.log.warn("XPU_L0_GRAPH: recording a {d}-row tree pass failed ({s}); passes run on the immediate lists from now on", .{ rows, @errorName(err) });
            r.l0_graph = false;
            r.graphs.deinit(r.graphDropper());
            return false;
        };
        try r.flushDeferred();
        for (ids, 0..) |tok, i| r.host_ids[i] = @intCast(tok);
        r.host_pos[0] = @intCast(pos0);
        r.host_tree[0] = meta.*;
        if (r.ple_vram_on) {
            try ple.Ngram.treeIds(r.ngram.hash, &s.history, ids, meta.parent[0..rows], r.host_ple_ids[0 .. rows * r.ngram.hash.heads]);
        } else {
            try r.ngram.rowsTree(&s.history, ids, meta.parent[0..rows], r.host_ple[0 .. rows * r.shp.ms.dims]);
        }
        for (0..r.tp) |rk| try r.devs[rk].g.execList(r.devs[rk].reg_queue, lists[rk]);
        for (0..r.tp) |rk| try r.devs[rk].g.syncQueue(r.devs[rk].reg_queue);
        if (r.tp > 1) try r.comm.checkSpinErr();
        return true;
    }

    fn recordGraphTree(r: *Runner, s: *Seq, ids: []const u32, meta: *const ddtree.TreeMeta, key: graph.Key, df_taps: ?*anyopaque, pos0: usize) ![max_tp]ze.H {
        if (r.tp > 1) try r.syncAll() else try r.flushDeferred();
        var lists: [max_tp]ze.H = @splat(null);
        errdefer r.graphDropper().drop(lists);
        for (0..r.tp) |rk| {
            lists[rk] = try r.devs[rk].g.regularList(0);
            r.gpus[rk] = r.devs[rk].g;
        }
        const saved_step = r.comm.step;
        const saved_spin_used = r.comm.spin_used;
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            d.list = lists[rk];
            r.lists[rk] = lists[rk];
            d.graph_dpos = r.acts[rk].d_pos.?;
            d.graph_bucket = key.bucket;
        }
        defer {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                d.list = d.imm_list;
                r.lists[rk] = d.imm_list;
                d.graph_dpos = null;
                d.graph_bucket = 0;
            }
            r.comm.step = saved_step;
            r.comm.spin_used = saved_spin_used;
        }
        try r.passBodyTree(s, ids, meta, df_taps, pos0, true);
        for (0..r.tp) |rk| try r.devs[rk].g.closeList(lists[rk]);
        if (r.graphs.put(key, lists)) |old| r.graphDropper().drop(old.lists);
        return lists;
    }

    fn passBodyTree(r: *Runner, s: *Seq, ids: []const u32, meta: *const ddtree.TreeMeta, df_taps: ?*anyopaque, pos0: usize, comptime graph_rec: bool) !void {
        const rows = ids.len;
        const fuse_hc = r.tp_hc_fuse and rows > 1 and r.comm.spinHcNormEligible(rows, r.shp.ms.dims);
        if (!graph_rec) for (ids, 0..) |tok, i| {
            r.host_ids[i] = @intCast(tok);
        };
        var br_dst: [max_tp]*anyopaque = undefined;
        var h_ptrs: [max_tp]*anyopaque = undefined;
        var inj_ptrs: [max_tp]*anyopaque = undefined;
        var norm_ptrs: [max_tp]*anyopaque = undefined;
        for (0..r.tp) |rk| {
            br_dst[rk] = r.acts[rk].branch;
            h_ptrs[rk] = r.acts[rk].h;
            inj_ptrs[rk] = r.acts[rk].inj;
            norm_ptrs[rk] = r.acts[rk].norm;
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try d.copy(a.d_pos.?, r.host_pos.ptr, 4);
            try d.copy(a.ddtree.?.d_tree, r.host_tree.ptr, @sizeOf(ddtree.TreeMeta));
            try d.copy(a.ids, r.host_ids.ptr, rows * 4);
            const ew = r.weights[rk].embed;
            if (ew.dense) {
                try d.launch(d.k.embed_bf16, .{ .x = @intCast(rows) }, .{ a.ids, ew.w, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
            } else {
                try d.launch(d.k.embed_q4, .{ .x = @intCast(rows) }, .{ a.ids, ew.w, ew.s.?, ew.b.?, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });
            }
            if (r.moe_cutoff_active) {
                try d.launch(d.kf_moe_cutoff.?.init, .{ .x = 1 }, .{ a.d_moe_live_mask.?, @as(i32, @intCast(rows)) });
            }
        }

        // Layer 0 (GDN tree) in parallel with CPU PLE gather
        {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[0];
                try ops.hcReadout(d, a, lw.attn_hc, a.h, a.dummy, a.dummy, 0, rows);
                const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                try ops.gdnRankTree(r, rk, lw, 0, &s.ranks[rk], rows, out_dst);
            }
            if (fuse_hc) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[0].mlp_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[0];
                    try ops.hcReadoutPostNorm(d, a, lw.mlp_hc, rows);
                    const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                    try ops.moeRank(r, rk, lw, rows, moe_dst);
                }
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[0];
                    try ops.hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, rows);
                    const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                    try ops.moeRank(r, rk, lw, rows, moe_dst);
                }
            }
            try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(rows), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
            }
        }

        if (r.ple_vram_on) {
            const heads = r.ngram.hash.heads;
            if (!graph_rec) try ple.Ngram.treeIds(r.ngram.hash, &s.history, ids, meta.parent[0..rows], r.host_ple_ids[0 .. rows * heads]);
            for (0..r.tp) |rk| try r.devs[rk].copy(r.acts[rk].d_ple_ids.?, r.host_ple_ids.ptr, rows * heads * 8);
            try ple_vram.gatherIds(r.devs[0..r.tp], r.gpus[0..r.tp], r.lists[0..r.tp], r.acts[0..r.tp], r.ple_vram_tables[0..r.tp], &r.comm, heads, r.shp.ms.dims, rows);
            for (0..r.tp) |rk| try ops.pleRankTree(r, rk, &r.weights[rk].layers[1], &s.ranks[rk], rows);
        } else {
            if (!graph_rec) try r.ngram.rowsTree(&s.history, ids, meta.parent[0..rows], r.host_ple[0 .. rows * r.shp.ms.dims]);
            for (0..r.tp) |rk| {
                try r.devs[rk].copy(r.acts[rk].ple_emb, r.host_ple.ptr, rows * r.shp.ms.dims * 2);
                try ops.pleRankTree(r, rk, &r.weights[rk].layers[1], &s.ranks[rk], rows);
            }
        }

        var pending_br: i32 = 0;
        var attn_norm_ready = false;
        for (1..r.shp.ms.layers_n) |l| {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                if (attn_norm_ready) {
                    try ops.hcReadoutPostNorm(d, a, lw.attn_hc, rows);
                } else {
                    try ops.hcReadout(d, a, lw.attn_hc, a.h, a.branch, a.inj, pending_br, rows);
                }
            }
            attn_norm_ready = false;
            if (df_taps) |taps| {
                if (r.dflashTapSlotForNextLayer(l)) |tap_idx| {
                    try r.captureDFlashTap(0, r.acts[0].h, r.acts[0].mixed, taps, rows, tap_idx, 0);
                }
            }
            for (0..r.tp) |rk| {
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                if (lw.linear) {
                    try ops.gdnRankTree(r, rk, lw, ld.linearIndex(l), &s.ranks[rk], rows, out_dst);
                } else {
                    try ops.attnRankTree(r, rk, lw, s.ranks[rk].layerKv(ld.attnIndex(l)), pos0, rows, out_dst);
                }
            }
            if (fuse_hc) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l].mlp_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[l];
                    try ops.hcReadoutPostNorm(d, a, lw.mlp_hc, rows);
                }
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                for (0..r.tp) |rk| {
                    const d = &r.devs[rk];
                    const a = &r.acts[rk];
                    const lw = &r.weights[rk].layers[l];
                    try ops.hcReadout(d, a, lw.mlp_hc, a.h, a.branch, a.inj, 1, rows);
                }
            }
            for (0..r.tp) |rk| {
                const a = &r.acts[rk];
                const lw = &r.weights[rk].layers[l];
                const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
                try ops.moeRank(r, rk, lw, rows, moe_dst);
            }
            if (fuse_hc and l + 1 < r.shp.ms.layers_n) {
                var scale_ptrs: [max_tp]*anyopaque = undefined;
                for (0..r.tp) |rk| scale_ptrs[rk] = r.weights[rk].layers[l + 1].attn_hc.scale;
                try r.comm.allReduceHcNormSpin(r.gpus[0..r.tp], r.lists[0..r.tp], null, h_ptrs[0..r.tp], inj_ptrs[0..r.tp], scale_ptrs[0..r.tp], norm_ptrs[0..r.tp], eps, rows, r.shp.ms.dims);
                attn_norm_ready = true;
                pending_br = 0;
            } else {
                try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], rows * r.shp.ms.dims);
                pending_br = 1;
            }
        }

        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try d.launch(d.k.hc_writeback_only, .{ .x = @intCast(rows), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.h, a.branch, a.inj, @as(i32, 1) });
            try d.copy(s.ranks[rk].verify_streams, a.h, rows * r.shp.ms.wide * 2);
            try d.copy(s.ranks[rk].last_streams, off(a.h, (rows - 1) * r.shp.ms.wide * 2), r.shp.ms.wide * 2);
        }

        // Final head & argmax over all `rows` tree nodes
        if (r.lazy_head_greedy) {
            const d0 = &r.devs[0];
            const a0 = &r.acts[0];
            try ops.hcReadout(d0, a0, r.weights[0].mixer, a0.h, a0.dummy, a0.dummy, 0, rows);
            try r.lazy_head_bufs.?.launchGreedyArgmax(d0, d0.kf_lazy_head.?, r.weights[0].head, a0.mixed, rows, a0.out_tok.?);
            if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
            try d0.copy(r.host_tok.ptr, a0.out_tok.?, rows * 4);
            return;
        }
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            try ops.hcReadout(d, a, r.weights[rk].mixer, a.h, a.dummy, a.dummy, 0, rows);
            const dst = if (r.tp == 1) a.logits_bf16.? else a.shard_logits;
            try ops.linearBf16(d, r.weights[rk].head, a.mixed, dst, rows);
        }
        if (!graph_rec) {
            try r.syncAll();
        } else if (r.tp > 1) {
            try r.comm.barrierSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
        }
        if (r.tp > 1) {
            const d0 = &r.devs[0];
            const a0 = &r.acts[0];
            const vp = r.shp.vocab_per;
            for (0..rows) |row| for (0..r.tp) |src_rk| {
                const cp = dflash2.shardCopy(row, src_rk, vocab, vp);
                try d0.copy(off(a0.logits_bf16.?, cp.dst), off(r.acts[src_rk].shard_logits, cp.src), cp.len);
            };
        }
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        try d0.launch(d0.k.logits_part, .{ .x = 256, .y = @intCast(rows) }, .{
            a0.logits_bf16.?, @as(i32, vocab), a0.part_v.?, a0.part_i.?, a0.part_s.?,
        });
        try d0.launch(d0.k.logits_best, .{ .x = @intCast(rows) }, .{
            a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.?,
        });
        if (r.moe_cutoff_active) try d0.copy(r.host_moe_live_mask.ptr, a0.d_moe_live_mask.?, 8);
        try d0.copy(r.host_tok.ptr, a0.out_tok.?, rows * 4);
        try d0.copy(r.host_best.ptr, a0.out_best.?, rows * 16);
    }

    /// XPU_DDTREE=1: commit an arbitrary accepted root-to-node `path` (`path[0] == 0`, `1 <= path.len <= win_rows`).
    pub fn keepRowsPath(r: *Runner, path: []const u32) !void {
        return r.keepRowsPathSeq(r.cur, path);
    }

    pub fn keepRowsPathSeq(r: *Runner, s: *Seq, path: []const u32) !void {
        if (!s.win_open) return;
        if (path.len == 0 or path.len > s.win_rows or path.len > ddtree.max_nodes or path[0] != 0) return error.CannotRewind;

        // If the open window was verified by a linear pass (not verifyTree), delegate to keepRowsLinearSeq.
        if (!r.ddtree_on or !s.win_is_tree) {
            for (path, 0..) |p, i| if (p != i) return error.CannotRewind;
            return r.keepRowsLinearSeq(s, @intCast(path.len));
        }

        const k = path.len;
        const k_i: i32 = @intCast(k);
        const pos0 = s.win_pos0;
        const pos0_i: i32 = @intCast(pos0);
        var is_first_chain = (s.win_rows == s.win_tree_meta.n_nodes and k == @as(usize, s.win_tree_meta.first_leaf) + 1);
        for (path, 0..) |p, i| {
            if (p >= s.win_rows) return error.CannotRewind;
            if (p != i) is_first_chain = false;
        }
        const path_packed = ddtree.packPath(path);

        const nk_i: i32 = @intCast(r.shp.nk);
        const nv_i: i32 = @intCast(r.shp.nv);
        const nkv_i: i32 = @intCast(r.shp.nkv);
        const st_b = r.shp.nv * 128 * 128 * 4;
        const b0 = pos0 / ld.index_ratio;
        const b1 = (pos0 + k) / ld.index_ratio;

        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const kd = d.kf_ddtree.?;
            const rs = &s.ranks[rk];

            // 1. Shift Layer 1 PLE tail along `path`
            try d.launch(kd.shift_ple, .{ .x = @intCast((r.shp.ms.wide + 255) / 256) }, .{
                rs.ple_tail, rs.saved_ple_nrow, k_i, @as(i32, @intCast(r.shp.ms.wide)), path_packed,
            });

            // 2. Compact KV + IKC along `path`, then pool any 4-token blocks completed by [pos0, pos0 + k)
            for (0..r.shp.ms.layers_n) |l| {
                if (ld.linearLayer(l)) continue;
                const ai = ld.attnIndex(l);
                const kv = rs.layerKv(ai);
                const lw = &r.weights[rk].layers[l];
                if (k > 1) {
                    try d.launch(kd.compact_kv, .{ .x = @intCast(r.shp.nkv + 1) }, .{
                        kv.kc, kv.kc_s.?, kv.vc, kv.vc_s.?, kv.ikc, pos0_i, k_i, nkv_i, path_packed,
                    });
                }
                if (b1 > b0) {
                    try d.launch(d.kf_kv.?.qsa_pool_int8, .{ .x = @intCast(b1 - b0) }, .{
                        kv.ikc, kv.pooled, kv.pooled_s.?, pos0_i, lw.ik_scale.?, r.weights[rk].inv_freq, @as(f32, 1e-6), k_i,
                    });
                }
            }

            // 3. Update GDN state + conv windows
            if (is_first_chain) {
                for (0..r.shp.ms.linear_n) |li| {
                    try d.copy(rs.state[li], rs.tmp_state[li], st_b);
                    try d.launch(d.k.shift_window, .{ .x = @intCast((r.shp.gdn_conv + 255) / 256) }, .{
                        rs.conv[li], rs.saved_proj[li], @as(i64, @intCast(r.shp.gdn_pw)), k_i, @as(i32, 3), @as(i32, @intCast(r.shp.gdn_conv)),
                    });
                }
            } else {
                const a = &r.acts[rk];
                const gdn_pw_i: i32 = @intCast(r.shp.gdn_pw);
                const gdn_c_i: i32 = @intCast(r.shp.gdn_conv);
                const conv_wg: u32 = @intCast((r.shp.gdn_conv + 255) / 256);
                for (0..r.shp.ms.layers_n) |l| {
                    if (!ld.linearLayer(l)) continue;
                    const li = ld.linearIndex(l);
                    const lw = &r.weights[rk].layers[l];
                    try d.launch(kd.gdn_replay_front, .{ .x = @intCast(k), .y = @intCast(r.shp.nk + r.shp.nv) }, .{
                        rs.saved_proj[li], rs.conv[li], lw.cw.?, lw.a_log.?, lw.dt.?, path_packed, a.gk, a.gv, a.ggb, nk_i, nv_i,
                    });
                    try d.launch(kd.gdn_replay_rec, .{ .x = 16, .y = @intCast(r.shp.nv) }, .{
                        a.gk, a.gv, a.ggb, rs.state[li], k_i, nk_i, nv_i,
                    });
                    try d.launch(kd.gdn_shift_conv, .{ .x = conv_wg }, .{
                        rs.conv[li], rs.saved_proj[li], gdn_pw_i, k_i, gdn_c_i, path_packed,
                    });
                }
            }

            // 4. Compact verify_streams along `path` and update last_streams
            if (k > 1) {
                try d.launch(kd.compact_rows, .{ .x = @intCast((r.shp.ms.wide + 255) / 256) }, .{
                    rs.verify_streams, k_i, @as(i32, @intCast(r.shp.ms.wide)), path_packed,
                });
            }
            try d.copy(rs.last_streams, off(rs.verify_streams, (k - 1) * r.shp.ms.wide * 2), r.shp.ms.wide * 2);
        }

        // 5. Compact DFlash-2 vtaps along `path` before absorbing into the drafter ring
        if (r.df) |df| {
            if (k > 1) {
                const tw = df.cfg.ntaps * dflash2.hidden;
                try r.devs[0].launch(r.devs[0].kf_ddtree.?.compact_rows, .{ .x = @intCast((tw + 255) / 256) }, .{
                    s.df.vtaps.?, k_i, @as(i32, @intCast(tw)), path_packed,
                });
            }
            for (path) |p| s.df.widen.observe(s.win_ids[p]);
            try df.absorb(&r.devs[0], &s.df, s.df.vtaps.?, pos0, k, 0);
        }

        // 6. Advance PLE history along accepted path tokens
        var hist = s.win_history;
        for (path) |p| hist = .{ hist[1], @intCast(s.win_ids[p]) };
        s.history = hist;
        s.pos = @intCast(pos0 + k);
        s.win_open = false;
        s.win_is_tree = false;
    }

    pub const MtpPick = struct { token: u32, prob: f64 };

    /// Run the MTP head over `tokens` (`1 .. chunk_rows`) with per-rank main-model streams `in_streams` at `mtp_pos0`.
    pub fn forwardMtp(r: *Runner, tokens: []const u32, in_streams: [max_tp]*anyopaque, mtp_pos0: usize, last: bool, score: bool) !?MtpPick {
        if (!r.has_mtp or tokens.len == 0) return null;
        try ops.checkIds(tokens);
        const m = tokens.len;
        if (m > r.chunk_cap or mtp_pos0 + m > r.cur.cap) return error.PromptTooLong;

        for (tokens, 0..) |tok, i| r.host_ids[i] = @intCast(tok);
        var br_dst: [max_tp]*anyopaque = undefined;

        for (0..r.tp) |rk| {
            br_dst[rk] = r.acts[rk].branch;
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const mw = &r.weights[rk].mtp.?;
            try d.copy(a.ids, r.host_ids.ptr, m * 4);

            // 1. Embedding branch: embed (1 stream) -> rmsnorm [2560] -> fc_embedding [2560, 2560] -> mtp_branch
            const ew = r.weights[rk].embed;
            if (ew.dense) {
                try d.launch(d.k.embed_bf16, .{ .x = @intCast(m) }, .{ a.ids, ew.w, a.ple_keys, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, 1) });
            } else {
                try d.launch(d.k.embed_q4, .{ .x = @intCast(m) }, .{ a.ids, ew.w, ew.s.?, ew.b.?, a.ple_keys, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, 1) });
            }
            ops.mixedDirty(d);
            try d.launch(d.k.rmsnorm_rows, .{ .x = @intCast(m) }, .{ a.ple_keys, @as(i32, @intCast(r.shp.ms.dims)), mw.norm_e, a.mixed, eps, @as(i32, @intCast(r.shp.ms.dims)) });
            try ops.linearBf16(d, mw.fc_e, a.mixed, a.mtp_branch, m);

            // 2. Hidden branch: rmsnorm whole [10240] row -> fc_hidden on `4 * m` rows -> ple_gated [m, 10240]
            try d.launch(d.k.rmsnorm_rows, .{ .x = @intCast(m) }, .{ in_streams[rk], @as(i32, @intCast(r.shp.ms.wide)), mw.norm_h, a.norm, eps, @as(i32, @intCast(r.shp.ms.wide)) });
            try ops.linearBf16(d, mw.fc_h, a.norm, a.ple_gated, streams * m);

            // 3. Add embedding branch into all 4 streams -> a.h [m, 10240]
            try d.launch(d.k.add_streams, .{ .x = @intCast(m), .y = @intCast(r.shp.ms.dims / 256) }, .{ a.mtp_branch, a.ple_gated, a.h, @as(i32, @intCast(r.shp.ms.dims)), @as(i32, @intCast(streams)) });

            // 4. MTP Attention sub-block over `m` rows at `mtp_pos0`
            try ops.hcReadout(d, a, mw.layer.attn_hc, a.h, a.dummy, a.dummy, 0, m);
            const rs = &r.cur.ranks[rk];
            const out_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            try r.attnRank(rk, &mw.layer, rs.mtpKv(), mtp_pos0, m, out_dst);
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], m * r.shp.ms.dims);

        if (!last) {
            try r.syncAll();
            return null;
        }

        // 5. Only the last row `m - 1` needs MoE + output stream writeback (+ optional draft scoring)!
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const mw = &r.weights[rk].mtp.?;
            const h_last = off(a.h, (m - 1) * r.shp.ms.wide * 2);
            const br_last = off(a.branch, (m - 1) * r.shp.ms.dims * 4);
            const inj_last = off(a.inj, (m - 1) * streams * 2);

            try ops.hcReadout(d, a, mw.layer.mlp_hc, h_last, br_last, inj_last, 1, 1);
            const moe_dst = if (r.tp > 1) r.comm.currentSendBuf(rk) else a.branch;
            try r.moeRank(rk, &mw.layer, 1, moe_dst);
        }
        try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst[0..r.tp], r.shp.ms.dims);

        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            const a = &r.acts[rk];
            const mw = &r.weights[rk].mtp.?;
            const h_last = off(a.h, (m - 1) * r.shp.ms.wide * 2);
            try d.launch(d.k.hc_writeback_only, .{ .x = 1, .y = @intCast(r.shp.ms.dims / 256) }, .{ h_last, a.branch, a.inj, @as(i32, 1) });
            try d.copy(r.cur.ranks[rk].mtp_out, h_last, r.shp.ms.wide * 2);
            if (score and mw.draft_len > 0) {
                try ops.hcReadout(d, a, mw.mixer, r.cur.ranks[rk].mtp_out, a.dummy, a.dummy, 0, 1);
                try ops.linearBf16(d, mw.draft, a.mixed, a.shard_dlogits.?, 1);
            }
        }
        try r.syncAll();

        if (!score) return null;

        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        if (r.tp > 1) {
            for (0..r.tp) |src_rk| {
                const mw = &r.weights[src_rk].mtp.?;
                if (mw.draft_len == 0) continue;
                try d0.copy(off(a0.dlogits_bf16.?, mw.draft_lo * 2), r.acts[src_rk].shard_dlogits.?, mw.draft_len * 2);
            }
        }
        const n_draft: i32 = @intCast(r.draft_ids.len);
        try d0.launch(d0.k.logits_part, .{ .x = 256, .y = 1 }, .{
            a0.dlogits_bf16.?, n_draft, a0.part_v.?, a0.part_i.?, a0.part_s.?,
        });
        try d0.launch(d0.k.logits_best, .{ .x = 1 }, .{
            a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.?,
        });
        try d0.copy(r.host_tok.ptr, a0.out_tok.?, 4);
        try d0.copy(r.host_best.ptr, a0.out_best.?, 16);
        try d0.sync();

        const col: usize = @intCast(r.host_tok[0]);
        const max_v: f64 = r.host_best[0];
        const lse_v: f64 = r.host_best[1];
        return .{
            .token = r.draft_ids[col],
            .prob = @exp(max_v - lse_v),
        };
    }

    // Sampling & Logits Readout Helpers (Rank 0)

    pub fn rowCandidates(r: *Runner, row: u32, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        try d0.launch(d0.k.topk64_part, .{ .x = 256 }, .{
            a0.logits_bf16.?, @as(i32, vocab), @as(i32, @intCast(row)), a0.top64_v.?, a0.top64_i.?,
        });
        try d0.copy(r.host_topv.ptr, a0.top64_v.?, 256 * 64 * 4);
        try d0.copy(r.host_topi.ptr, a0.top64_i.?, 256 * 64 * 4);
        try d0.sync();

        // Merge each of the 256 sorted 64-element runs on CPU in O(256 * k) (< 15 us!)
        var cursor: [256]usize = @splat(0);
        const want = @min(k, 64);
        for (0..want) |out_idx| {
            var best_v: f32 = -std.math.inf(f32);
            var best_id: i32 = std.math.maxInt(i32);
            var best_g: usize = 0;
            for (0..256) |g| {
                const c = cursor[g];
                if (c >= 64) continue;
                const v = r.host_topv[g * 64 + c];
                const id = r.host_topi[g * 64 + c];
                if (v > best_v or (v == best_v and id < best_id)) {
                    best_v = v;
                    best_id = id;
                    best_g = g;
                }
            }
            cursor[best_g] += 1;
            v_out[out_idx] = best_v;
            id_out[out_idx] = @intCast(best_id);
        }
    }

    /// Non-blocking race sample submission for rows `base .. base + positions.len` into disjoint slot `[base..]`.
    pub fn sampleRaceSubmit(r: *Runner, base: usize, positions: []const u64, seed: u64, temperature: f64) !void {
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        const ks = d0.kf_sample orelse return error.GpuSampleOff;
        const sc = a0.race orelse return error.GpuSampleOff;
        const rows = positions.len;
        if (rows == 0 or rows > max_verify_rows or base + rows > ld.max_multi_rows or base + rows > r.last_rows) return error.WindowTooWide;
        @memcpy(r.host_race_pos[base .. base + rows], positions);
        const pos_d = off(sc.pos, base * 8);
        const part_off = base * ld.race_parts * 4;
        const s_d = off(sc.s, part_off);
        const k_d = off(sc.k, part_off);
        const i_d = off(sc.i, part_off);
        const tok_d = off(sc.tok, base * 4);
        try d0.copy(pos_d, r.host_race_pos[base..].ptr, rows * 8);
        const inv_t: f32 = @floatCast(1.0 / @max(temperature, 1e-6)); // gpu_rule.rule's 1 / T
        try d0.launch(ks.race_part, .{ .x = ld.race_parts, .y = @intCast(rows) }, .{
            a0.logits_bf16.?, a0.out_best.?,            pos_d,                     s_d,                             k_d,   i_d,
            @as(i32, vocab),  @as(i32, @intCast(base)), @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), inv_t,
        });
        try d0.launch(ks.race_final, .{ .x = @intCast(rows) }, .{ s_d, k_d, i_d, tok_d });
        try d0.copy(r.host_race_tok[base..].ptr, tok_d, rows * 4);
    }

    pub fn sampleRaceFinish(r: *Runner) !void {
        try r.devs[0].sync();
    }

    pub fn sampleRaceCollect(r: *const Runner, base: usize, rows: usize, out: []u32) !void {
        if (out.len < rows or base + rows > r.host_race_tok.len) return error.WindowTooWide;
        for (out[0..rows], r.host_race_tok[base .. base + rows]) |*o, t| {
            if (t == race_none) return error.NonfiniteLogits;
            if (t >= vocab) return error.InvalidTokenId;
            o.* = t;
        }
    }

    /// XPU_GPU_SAMPLE=1: one token for each logits row `base .. base + positions.len` of the last forward, drawn by the
    /// keyed Gumbel race (fn_sample.cl) at `positions[r]` with `seed` and `temperature` (top_k 0, top_p 1, min_p 0).
    /// Only the tokens come back to the host. A nonfinite logit in a row is error.NonfiniteLogits.
    pub fn sampleRaceRows(r: *Runner, base: usize, positions: []const u64, seed: u64, temperature: f64, out: []u32) !void {
        try r.sampleRaceSubmit(base, positions, seed, temperature);
        try r.sampleRaceFinish();
        try r.sampleRaceCollect(base, positions.len, out);
    }

    pub fn fetchRowLogits(r: *Runner, out: []f32) !void {
        const rows = out.len / vocab;
        const d0 = &r.devs[0];
        const a0 = &r.acts[0];
        for (0..rows) |row_i| {
            const src = off(a0.logits_bf16.?, row_i * vocab * 2);
            try d0.launch(d0.k.bf16_to_f32, .{ .x = (vocab + 255) / 256 }, .{ src, a0.row_f32.?, @as(i32, vocab) });
            try d0.sync();
            // Copy through host USM or direct Ze copy
            const dst_bytes = std.mem.sliceAsBytes(out[row_i * vocab ..][0..vocab]);
            if (d0.staging.len == 0) {
                const cap: usize = 8 << 20;
                d0.staging = @as([*]u8, @ptrCast(try d0.g.hostAlloc(cap)))[0..cap];
            }
            var done: usize = 0;
            while (done < dst_bytes.len) {
                const n = @min(d0.staging.len, dst_bytes.len - done);
                try d0.copy(d0.staging.ptr, off(a0.row_f32.?, done), n);
                try d0.sync();
                @memcpy(dst_bytes[done .. done + n], d0.staging[0..n]);
                done += n;
            }
        }
    }
};
