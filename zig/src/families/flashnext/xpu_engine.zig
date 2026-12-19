//! Qwen3.8 Flash Next (qwen4_exp) XPU Engine adapter for `native/xpu_lane.zig` and standalone `xpu-flashnext`.
const std = @import("std");
const core = @import("core");
pub const ple = @import("xpu_ple.zig");
pub const ld = @import("xpu_load.zig");
pub const fwd = @import("xpu_forward.zig");
pub const sam_proposer = @import("xpu_sam_proposer.zig");
pub const df2_packed = fwd.df2_packed;

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn nowSec() f64 {
    return @as(f64, @floatFromInt(nowNs())) * 1e-9;
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

pub const Options = struct {
    context: usize = 16384,
    tp: usize = 4,
    mtp: bool = true,
    busy_rows: u32 = ld.chunk_rows,
    solo_rows: u32 = ld.default_solo_rows,
    mtp_drafts: u32 = 6,
    mtp_conf: f64 = -0.4,
    kv_int8: bool = false, // XPU_KV_INT8=1
    /// XPU_FAST_Q4: run 1..16-row Q4 projections on the fast image (fn_q4_fast.cl).
    fast_q4: bool = false,
    /// XPU_FAST_CTRL=1: run the fn_ctrl_fast.cl control kernels (QSA select, MoE compact/combine/top-k, HC norm, GDN step).
    fast_ctrl: bool = false,
    /// XPU_FUSE_STEP=1: run the fused GDN step (fn_gdn_exact.cl) and the fused MoE step (fn_fuse_fast.cl) on 1..16 rows.
    fuse_step: bool = false,
    /// XPU_VERIFY_FUSE=1: run the 2..16-row verify critical path on fn_verify_fuse.cl (fused router + route, routed +
    /// shared down + combine, HC up-mix). Opt in; it stacks on XPU_FAST_Q4=1 and XPU_FUSE_STEP=1, TP, XPU_L0_GRAPH=1.
    verify_fuse: bool = false,
    /// XPU_MOE_XMX_DPAS=1: run 1..48-row Layer MoE gate + up + SwiGLU and down projections on the Xe2 XMX DPAS kernels
    /// (`fn_moe_xmx_dpas.cl`). Opt in (default false); compatible with TP, XPU_L0_GRAPH=1, DDTree, and XPU_MULTISLOT=1.
    moe_xmx: bool = false,
    /// XPU_FAST_PREFILL: 0 stock, 1 the rows > 16 Q4 projections on the fast BF16 prefill kernels, 2 on the per-group
    /// W4A8 int8 kernels (fn_prefill_fast.cl; xpu_prefill.zig Mode).
    fast_prefill: u32 = 0,
    /// XPU_GPU_SAMPLE=1: draw sampled rows (top_k 0, top_p 1, min_p 0) with the GPU race (fn_sample.cl), not on the host.
    gpu_sample: bool = false,
    /// --drafter / XPU_DRAFTER: a DFlash2 drafter folder; it drafts instead of the MTP head (TP 1, 2 or 4).
    drafter: ?[]const u8 = null,
    /// XPU_HOST_CACHE=1: prompt-cache snapshots live in host RAM instead of VRAM.
    host_cache: bool = false,
    /// XPU_HOST_CACHE_FAST=1: parallel double-buffered async save and restore of the host-RAM snapshots.
    host_cache_fast: bool = false,
    /// XPU_GDN_CHUNK=1: run the >= 64-row Gated DeltaNet prefill on the chunked-WY kernels (fn_gdn_chunk.cl).
    gdn_chunk: bool = false,
    /// XPU_PF_GDN4=1: full-range GDN4 prefill (front_fast + prep_v3 + scan_v2 + norm_fast).
    pf_gdn4: bool = false,
    /// XPU_PREFILL_V2=1: the v2 prefill kernels (256 x 256 W4A8 tiles, wider MoE tiles, fused int8 epilogues, 4-row HC
    /// norm, 512-row GDN sub-ranges) where their v1 images are loaded (xpu_prefill.zig v2 section).
    prefill_v2: bool = false,
    /// XPU_ATTN_PREFILL=1: run the rows > 16 int8 GQA-8 attention on the one-pass prefill kernel (fn_attn_prefill.cl).
    attn_prefill: bool = false,
    /// XPU_PF_QSA4: 0=off, 1=tile8_v4, 2=tile8_v4s, 3=prep_pf only.
    pf_qsa4: u32 = 0,
    /// XPU_PF_HC4=1: 128-GRF HC prefill kernels (down_pre128, upmix_pre128).
    hc_pf_hc4: bool = false,
    /// XPU_PF_QMM4=1|2|3: direct-build 256-GRF W4A8 QMM kernels (256x128, 128x256, 128x128) + fn_router_dpas_v2.
    pf_qmm4: u32 = 0,
    /// XPU_PF_MOE4=1|2: 128-GRF MoE glue + 256-GRF v3 MoE W4A8 kernels (1=128x128/down_v3, 2=64x256/stock down).
    pf_moe4: u32 = 0,
    /// XPU_TP_SPIN=1: TP=2 decode and verify AllReduces on the event-free peer-store spin kernel (tp.cl).
    tp_spin: bool = false,
    /// XPU_TP_HC_FUSE=1: fuse TP=2 spin AllReduce with HC writeback + RMSNorm (requires XPU_TP_SPIN=1 and TP=2).
    tp_hc_fuse: bool = false,
    /// XPU_PF_HC_Q8=1: rows > 16 HC writeback + norm also quantizes NORM for hc_down in one launch (needs XPU_PF_HC4=1
    /// and XPU_FAST_PREFILL=2).
    pf_hc_q8: bool = false,
    /// XPU_TP_SP_HC: 0 off; 1 or 2 runs TP=2 prefill HC sublayers sequence-parallel over posted P2P writes (1: FP32
    /// ReduceScatter, bit-exact; 2: BF16 ReduceScatter). Needs XPU_PF_HC4=1 and XPU_FAST_PREFILL=2.
    tp_sp_hc: u32 = 0,
    /// XPU_PLE_VRAM=1: shard Layer 1 PLE n-gram table into GPU VRAM (falls back to host RAM if < 4 GiB headroom).
    ple_vram: bool = false,
    /// XPU_PLE_ASYNC=1: overlap the host PLE gather with Layer 0 via the double-buffered async staging.
    ple_async: bool = false,
    /// XPU_MOE_ISHARD=1: shard Qwen4-35B routed MoE experts along intermediate width I=512->256/rank on TP=2.
    moe_ishard: bool = false,
    /// XPU_L0_GRAPH=1: replay 1..16-row passes from recorded Level Zero regular command lists (xpu_graph.zig); needs
    /// XPU_KV_INT8=1 and XPU_FAST_CTRL=1 (plus XPU_TP_SPIN=1 when TP=2), else it stays off.
    l0_graph: bool = false,
    /// XPU_MULTISLOT=1: shared verify passes of up to 48 rows (6 streams of 8) on the pointer-table kernels
    /// (xpu_multislot.zig), recorded and replayed with XPU_L0_GRAPH=1; DFlash-2 drafts every stream before one wait.
    multislot: bool = false,
    /// XPU_DFLASH2_TAP_MODE: true (mixed, default for RadixArk Qwen4-35B-A3B-Dflash2) captures next layer's attention input; false (mean) averages the 4 mHC streams.
    dflash2_tap_mixed: bool = true,
    /// XPU_DF2_FAST=1: run the fused DFlash2 trunk and register-Q attention kernels (fn_df2_fast.cl).
    df2_fast: bool = false,
    /// XPU_DF2_SHORTLIST=1: in-place Qwen4 draft LM-head shortlist with hysteresis auto-widening.
    df2_shortlist: bool = false,
    /// XPU_DF2_TP_TOPK=1: per-rank DFlash2 top-16 + P2P merge on TP > 1.
    df2_tp_topk: bool = false,
    /// XPU_DF2_XMX_ATTN=1: 128-GRF XMX DPAS single-pass DFlash2 block attention (`fn_df2_block_attn_xmx`).
    df2_xmx_attn: bool = false,
    /// XPU_DF2_ASYNC=1: async commit/absorb/propose pipelining and batched multi-stream DFlash2 drafting.
    df2_async: bool = false,
    /// XPU_DF2_PACKED=1: packed multi-stream TP=1 DFlash2 proposal across concurrent sessions.
    df2_packed: bool = false,
    /// XPU_DDTREE=1: 16-node (`c = 1 + 1`) best-first DDTree speculative verification (requires XPU_KV_INT8=1 and DFlash2).
    ddtree: bool = false,
    ddtree_nodes: u32 = 15,
    ddtree_temp: f64 = 1.0,
    ddtree_cut: f64 = 0.05,
    vision_dir: ?[]const u8 = null,
    vision_marks: [3]u32 = .{ 248053, 248056, 248054 },
};

pub const Engine = struct {
    pub const Sequence = fwd.Seq;
    pub const Snapshot = fwd.Snap;

    gpa: std.mem.Allocator,
    r: *fwd.Runner,
    max_len: usize,
    busy_rows: u32,
    solo_rows: u32,
    mtp_drafts: u32,
    mtp_conf: f64,
    load_seconds: f64,
    vision_marks: [3]u32 = .{ 248053, 248056, 248054 },
    head: ?u8 = null,
    own: fwd.Seq = undefined,
    decision_seq: ?*fwd.Seq = null,
    seqs: [64]?*fwd.Seq = @splat(null),
    m: struct { pos: u32 = 0 } = .{},

    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        const t0 = nowSec();
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        const cap_in = @max(@as(usize, o.busy_rows), @as(usize, o.solo_rows));
        const runner = try fwd.Runner.initTp(gpa, io, dir, o.context, o.tp, o.mtp and o.drafter == null, cap_in, o.kv_int8, o.fast_ctrl, o.host_cache, o.ple_vram, o.moe_ishard);
        runner.host_cache_fast = o.host_cache_fast;
        if (o.fast_q4) runner.loadFastQ4() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.fuse_step) runner.loadFuse() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.verify_fuse) runner.loadVerifyFuse() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.moe_xmx) runner.loadMoeXmx() catch |err| {
            runner.deinit();
            return err;
        };
        runner.loadPrefillFast(.fromInt(o.fast_prefill)) catch |err| {
            runner.deinit();
            return err;
        };
        if (o.gdn_chunk) runner.loadGdnChunk() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.vision_dir) |vdir| {
            runner.vis_tower = fwd.xpu_vision.Tower.load(gpa, io, &runner.devs[0], vdir, .{}) catch |err| {
                runner.deinit();
                return err;
            };
            for (1..o.tp) |rk| {
                runner.vis_kernels[rk] = fwd.xpu_vision.VisionKernels.load(&runner.devs[rk]) catch |err| {
                    runner.deinit();
                    return err;
                };
            }
        }
        runner.gdn_fast = o.pf_gdn4;
        if (o.prefill_v2) runner.loadPrefillV2() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.attn_prefill) runner.loadAttnPrefill() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.hc_pf_hc4) runner.loadHcPrefill() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.pf_hc_q8) runner.loadPfHcQ8() catch |err| {
            runner.deinit();
            return err;
        };
        runner.loadTpSpHc(o.tp_sp_hc);
        if (o.pf_qmm4 > 0) runner.loadQmmv3(@intCast(o.pf_qmm4)) catch |err| {
            runner.deinit();
            return err;
        };
        if (o.pf_moe4 > 0) runner.loadMoeV3(@intCast(o.pf_moe4)) catch |err| {
            runner.deinit();
            return err;
        };
        if (o.tp_spin) runner.loadTpSpin() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.tp_hc_fuse) runner.loadTpHcFuse();
        runner.pf_qsa4 = fwd.ops.pfQsa4Mode(o.pf_qsa4);
        if (o.ple_vram) _ = try runner.loadPleVram();
        if (o.ple_async) runner.loadPleAsync() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.l0_graph) runner.loadGraph() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.multislot) {
            runner.loadMultiSlot() catch |err| {
                runner.deinit();
                return err;
            };
            if (fwd.multislot.usable(runner))
                std.log.info("XPU_MULTISLOT: shared verify passes of up to {d} rows on the pointer-table kernels (graph={})", .{ fwd.multislot.max_rows, runner.l0_graph })
            else
                std.log.warn("XPU_MULTISLOT: needs XPU_KV_INT8=1, XPU_FAST_CTRL=1 and a GQA-8 model; shared passes keep 16 rows", .{});
        }
        if (o.gpu_sample) runner.loadSample() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.drafter) |dd| runner.loadDrafter(dd, o.dflash2_tap_mixed, o.df2_fast, o.df2_shortlist, o.df2_tp_topk, o.df2_xmx_attn, o.df2_async) catch |err| {
            std.log.err("the DFlash2 drafter in {s} did not load: {s}", .{ dd, @errorName(err) });
            runner.deinit();
            return err;
        };
        if (o.df2_packed) runner.loadDf2Packed() catch |err| {
            runner.deinit();
            return err;
        };
        if (o.ddtree) runner.loadDdTree(o.ddtree_nodes, @floatCast(o.ddtree_temp), @floatCast(o.ddtree_cut)) catch |err| {
            runner.deinit();
            return err;
        };
        e.* = .{
            .gpa = gpa,
            .r = runner,
            .max_len = o.context,
            .busy_rows = @intCast(@min(@max(@as(usize, o.busy_rows), 1), runner.chunk_cap)),
            .solo_rows = @intCast(@min(@max(@as(usize, o.solo_rows), 1), runner.chunk_cap)),
            .mtp_drafts = @min(@max(o.mtp_drafts, 1), 15),
            .mtp_conf = o.mtp_conf,
            .load_seconds = nowSec() - t0,
            .head = if (runner.has_mtp or runner.df != null) 1 else null,
            .own = runner.own,
            .m = .{ .pos = 0 },
        };
        e.own.slot = 0;
        e.seqs[0] = &e.own;
        e.r.bind(&e.own);
        return e;
    }

    /// The prompt-cache home for the startup banner: "host" (XPU_HOST_CACHE=1), "host-fast" (with
    /// XPU_HOST_CACHE_FAST=1) or "vram" (stock).
    pub fn cacheName(e: *const Engine) []const u8 {
        if (!e.r.host_cache) return "vram";
        return if (e.r.host_cache_fast) "host-fast" else "host";
    }

    /// The Q4 kernel set for the startup banner: "fast" (XPU_FAST_Q4=1) or "ref" (stock).
    pub fn q4Name(e: *const Engine) []const u8 {
        return if (e.r.devs[0].kf_q4 != null) "fast" else "ref";
    }

    /// The control kernel set for the startup banner: "fast" (XPU_FAST_CTRL=1) or "ref" (stock).
    pub fn ctrlName(e: *const Engine) []const u8 {
        return if (e.r.devs[0].kf_ctrl != null) "fast" else "ref";
    }

    /// The rows > 16 Q4 kernel set for the startup banner: "bf16" (XPU_FAST_PREFILL=1), "w4a8" (2) or "ref" (stock).
    pub fn prefillName(e: *const Engine) []const u8 {
        const kp = e.r.devs[0].kf_prefill orelse return "ref";
        return if (kp.w8 != null) "w4a8" else "bf16";
    }

    /// The step fusion for the startup banner: "on" (XPU_FUSE_STEP=1) or "off" (stock launches).
    pub fn fuseName(e: *const Engine) []const u8 {
        return if (e.r.fuse_step) "on" else "off";
    }

    /// The verify fusion for the startup banner: "on" (XPU_VERIFY_FUSE=1) or "off".
    pub fn verifyFuseName(e: *const Engine) []const u8 {
        return if (e.r.verify_fuse) "on" else "off";
    }

    /// The Layer MoE Xe2 XMX DPAS path for the startup banner: "on" (XPU_MOE_XMX_DPAS=1) or "off".
    pub fn moeXmxName(e: *const Engine) []const u8 {
        return if (e.r.moe_xmx) "on" else "off";
    }

    /// The GDN prefill for the startup banner: "on" (XPU_GDN_CHUNK=1, chunked-WY) or "off" (fn_gdn_rows).
    pub fn gdnChunkName(e: *const Engine) []const u8 {
        return if (e.r.gdn_chunk) "on" else "off";
    }

    /// The v2 prefill kernels for the startup banner: "on" (XPU_PREFILL_V2=1) or "off".
    pub fn prefillV2Name(e: *const Engine) []const u8 {
        return if (e.r.prefill_v2) "on" else "off";
    }

    /// The rows > 16 int8 attention for the startup banner: "fast" (XPU_ATTN_PREFILL=1 on an int8 cache) or "ref".
    pub fn attnPrefillName(e: *const Engine) []const u8 {
        return if (e.r.devs[0].kf_attnprefill != null) "fast" else "ref";
    }

    /// The TP AllReduce for the startup banner: "spin" (XPU_TP_SPIN=1 on TP=2) or "events".
    pub fn tpSpinName(e: *const Engine) []const u8 {
        return if (e.r.comm.spin_mode) "spin" else "events";
    }

    /// The TP+HC fusion for the startup banner: "on" (XPU_TP_HC_FUSE=1 with XPU_TP_SPIN=1 on TP=2) or "off".
    pub fn tpHcFuseName(e: *const Engine) []const u8 {
        return if (e.r.tp_hc_fuse) "on" else "off";
    }

    /// The fused HC writeback + norm + q8 for the startup banner: "on" (XPU_PF_HC_Q8=1 with XPU_PF_HC4=1) or "off".
    pub fn pfHcQ8Name(e: *const Engine) []const u8 {
        return if (e.r.pf_hc_q8) "on" else "off";
    }

    /// The TP=2 sequence-parallel HC for the startup banner: "fp32", "bf16" (XPU_TP_SP_HC=1, 2 when usable) or "off".
    pub fn tpSpHcName(e: *const Engine) []const u8 {
        return switch (e.r.tp_sp_hc) {
            1 => "fp32",
            2 => "bf16",
            else => "off",
        };
    }

    /// The PLE table location for the startup banner: "vram" (XPU_PLE_VRAM=1 active) or "host".
    pub fn pleName(e: *const Engine) []const u8 {
        if (e.r.ple_async != null) return "host-async";
        return if (e.r.ple_vram_on) "vram" else "host";
    }

    /// The routed MoE sharding for the startup banner: "ishard" (XPU_MOE_ISHARD=1 on TP=2 35B) or "expert".
    pub fn moeShardName(e: *const Engine) []const u8 {
        return if (e.r.shp.moe_ishard) "ishard" else "expert";
    }

    /// The 1..16-row pass submission for the startup banner: "graph" (XPU_L0_GRAPH=1 with an int8 cache and the fast
    /// control kernels) or "immediate".
    pub fn l0GraphName(e: *const Engine) []const u8 {
        return if (e.r.l0_graph) "graph" else "immediate";
    }

    /// The sampler for the startup banner: "gpu" (XPU_GPU_SAMPLE=1) or "host" (stock).
    pub fn sampleName(e: *const Engine) []const u8 {
        return if (e.gpuSampleOn()) "gpu" else "host";
    }

    /// Sampled rows with top_k 0, top_p 1 and min_p 0 race on the device (XPU_GPU_SAMPLE=1).
    pub fn gpuSampleOn(e: *const Engine) bool {
        return e.r.gpu_sample;
    }

    /// The last forward's kept row (row 0) drawn on the device at `position` (`gpuSampleOn` only).
    pub fn raceKept(e: *Engine, position: u64, seed: u64, temperature: f64) !u32 {
        var out: [1]u32 = undefined;
        try e.r.sampleRaceRows(0, &.{position}, seed, temperature, &out);
        return out[0];
    }

    /// The last forward's rows `base .. base + positions.len` drawn on the device, row r at `positions[r]`.
    pub fn raceRows(e: *Engine, base: usize, positions: []const u64, seed: u64, temperature: f64, out: []u32) !void {
        try e.r.sampleRaceRows(base, positions, seed, temperature, out);
    }

    pub fn raceSubmit(e: *Engine, base: usize, positions: []const u64, seed: u64, temperature: f64) !void {
        try e.r.sampleRaceSubmit(base, positions, seed, temperature);
    }

    pub fn raceFinish(e: *Engine) !void {
        try e.r.sampleRaceFinish();
    }

    pub fn raceCollect(e: *const Engine, base: usize, rows: usize, out: []u32) !void {
        try e.r.sampleRaceCollect(base, rows, out);
    }

    pub fn maxDrafts(e: *const Engine) u32 {
        if (e.r.df) |df| {
            if (e.ddtreeOn()) return e.r.ddtree_nodes;
            return @intCast(df.cfg.block - 1);
        }
        return e.mtp_drafts;
    }

    /// A loaded DFlash2 drafter runs one fixed block pass per draft round; the MTP head chains steps.
    pub fn fixedDraftBlock(e: *const Engine) bool {
        return e.r.df != null;
    }

    /// --drafter: in-place passes until the next call belong to a prompt of `len` tokens, so only its last window
    /// becomes the drafter's context (0: every row does, as in decode).
    pub fn draftPromptLen(e: *Engine, len: usize) void {
        if (e.r.df) |df| df.skip_below = len -| df.cfg.window;
    }

    /// The drafter for the startup banner: "dflash2", "mtp" or "none".
    pub fn draftName(e: *const Engine) []const u8 {
        return if (e.r.df != null) "dflash2" else if (e.r.has_mtp) "mtp" else "none";
    }

    pub fn df2AsyncOn(e: *const Engine) bool {
        return e.r.df != null and e.r.df2_async;
    }

    pub fn flushDeferred(e: *Engine) !void {
        try e.r.flushDeferred();
    }

    pub fn dflashResetAllEvents(e: *Engine) void {
        e.r.dflashResetAllEvents();
    }

    /// Up to `depth` DFlash2 drafts after `anchor`, the token at the bound stream's position.
    fn dflashDrafts(e: *Engine, anchor: u32, depth: u32, out: []u32, probs: []f64) !usize {
        const room = e.r.cur.cap -| (@as(usize, e.m.pos) + 1);
        return e.r.dflashPropose(anchor, e.m.pos, @min(@as(usize, depth), room), out, probs);
    }

    /// Non-blocking DFlash2 proposal submission into `slot` (`< max_async_slots`), NO host sync.
    pub fn draftSubmitFirst(e: *Engine, first: u32, depth: u32, slot: usize) !usize {
        if (e.r.df == null) return 0;
        const room = e.r.cur.cap -| (@as(usize, e.m.pos) + 1);
        return e.r.dflashProposeSubmit(first, e.m.pos, @min(@as(usize, depth), room), slot);
    }

    /// Non-blocking DFlash2 proposal submission after kept rows into `slot` (`< max_async_slots`), NO host sync.
    pub fn draftSubmitKept(e: *Engine, follow: []const u32, depth: u32, slot: usize) !usize {
        if (e.r.df == null or follow.len == 0) return 0;
        return e.draftSubmitFirst(follow[follow.len - 1], depth, slot);
    }

    /// Completes all queued async DFlash2 proposals with ONE host sync.
    pub fn draftFinish(e: *Engine) !void {
        try e.r.dflashProposeSync();
    }

    /// Pure host collection after `draftFinish()` for `slot`.
    pub fn draftCollect(e: *const Engine, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
        return e.r.dflashProposeCollect(slot, nd, out, probs);
    }

    pub fn deinit(e: *Engine) void {
        const gpa = e.gpa;
        e.r.own = e.own;
        e.r.cur = &e.r.own;
        e.r.deinit();
        gpa.destroy(e);
    }

    pub fn vocab(_: *const Engine) usize {
        return ld.vocab;
    }

    pub fn isEos(e: *const Engine, token: u32) bool {
        return @as(i64, @intCast(token)) == e.r.eos;
    }

    pub fn allocatedBytesPerRank(e: *const Engine) usize {
        return e.r.devs[0].allocated;
    }

    pub fn newSeq(e: *Engine) !*Sequence {
        for (1..e.seqs.len) |idx| if (e.seqs[idx] == null) {
            const s = try e.r.newSeq();
            s.slot = @intCast(idx);
            e.seqs[idx] = s;
            return s;
        };
        return error.TooManyStreams;
    }

    pub fn freeSeq(e: *Engine, s: *Sequence) void {
        s.clearMedia(e.r);
        if (s == &e.own) return;
        if (e.r.ple_async) |pa| pa.discardPending();
        if (e.r.cur == s) e.bind(&e.own);
        if (s.slot < e.seqs.len and e.seqs[s.slot] == s) e.seqs[s.slot] = null;
        e.r.freeSeq(s);
    }

    pub fn clearMedia(e: *Engine, s: *Sequence) void {
        s.clearMedia(e.r);
    }

    pub fn slotOf(_: *const Engine, s: *const Sequence) u32 {
        return s.slot;
    }

    pub fn bind(e: *Engine, s: *Sequence) void {
        e.r.cur.pos = e.m.pos;
        e.r.bind(s);
        e.m.pos = s.pos;
    }

    pub fn reset(e: *Engine) !void {
        if (e.r.ple_async) |pa| pa.discardPending();
        e.r.cur.clearMedia(e.r);
        try e.r.resetSeq(e.r.cur);
        e.m.pos = 0;
    }

    pub fn attachMedia(e: *Engine, ids: []const u32, images: anytype) !void {
        const r = e.r;
        const s = r.cur;
        s.clearMedia(r);
        const tower = &(r.vis_tower orelse return error.VisionNotLoaded);

        const layout = try core.qwen_vl.rope.Layout.init(ids, images, .{
            .start = e.vision_marks[0],
            .image = e.vision_marks[1],
            .end = e.vision_marks[2],
        }, 2);

        var n_llm_total: u32 = 0;
        for (images) |img| n_llm_total += img.tokens;

        const src_idx_host = try e.gpa.alloc(i32, ids.len);
        defer e.gpa.free(src_idx_host);
        @memset(src_idx_host, -1);

        var llm_off: u32 = 0;
        for (images) |img| {
            for (0..img.tokens) |k| {
                src_idx_host[img.at + k] = @intCast(llm_off + k);
            }
            llm_off += img.tokens;
        }

        const rope_pos_host = try e.gpa.alloc(i32, 3 * ids.len);
        defer e.gpa.free(rope_pos_host);
        for (0..ids.len) |p| {
            const pos3 = layout.position(@intCast(p));
            rope_pos_host[p] = @intCast(pos3[0]);
            rope_pos_host[ids.len + p] = @intCast(pos3[1]);
            rope_pos_host[2 * ids.len + p] = @intCast(pos3[2]);
        }

        const vis_bytes: usize = @as(usize, n_llm_total) * 2048 * 2;
        const idx_bytes: usize = ids.len * 4;
        const rope_bytes: usize = ids.len * 3 * 4;

        var med: fwd.st.MediaState = .{
            .n_prompt = @intCast(ids.len),
            .rope_delta = layout.shift,
            .n_llm = n_llm_total,
        };
        errdefer {
            for (0..r.tp) |rk| {
                const d = &r.devs[rk];
                if (med.vis_feats[rk]) |p| d.freeBuf(p, vis_bytes);
                if (med.src_idx[rk]) |p| d.freeBuf(p, idx_bytes);
                if (med.rope_pos[rk]) |p| d.freeBuf(p, rope_bytes);
            }
        }

        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            med.vis_feats[rk] = try d.g.deviceAlloc(vis_bytes);
            med.src_idx[rk] = try d.upload(std.mem.sliceAsBytes(src_idx_host));
            med.rope_pos[rk] = try d.upload(std.mem.sliceAsBytes(rope_pos_host));
        }

        // Encode each image on Rank 0
        var feat_off: usize = 0;
        for (images) |img| {
            const px_bf16 = try e.gpa.alloc(u16, img.pixels.len);
            defer e.gpa.free(px_bf16);
            for (img.pixels, 0..) |f, i| {
                const u: u32 = @bitCast(f);
                px_bf16[i] = @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
            }
            const out_ptr: *anyopaque = @ptrFromInt(@intFromPtr(med.vis_feats[0].?) + feat_off);
            try tower.encode(px_bf16, img.gh, img.gw, out_ptr);
            feat_off += @as(usize, img.tokens) * 2048 * 2;
        }
        try r.devs[0].sync();

        // Broadcast vis_feats[0] to follower ranks if tp > 1
        if (r.tp > 1) {
            const host_vis = try e.gpa.alloc(u8, vis_bytes);
            defer e.gpa.free(host_vis);
            try r.devs[0].copy(host_vis.ptr, med.vis_feats[0].?, host_vis.len);
            for (1..r.tp) |rk| {
                try r.devs[rk].copy(med.vis_feats[rk].?, host_vis.ptr, vis_bytes);
                try r.devs[rk].sync();
            }
        }

        s.media = med;
    }

    pub fn sync(e: *Engine) !void {
        try e.r.syncAll();
    }

    pub fn feed(e: *Engine, token: u32, logits: bool) !void {
        try e.r.forwardPass(&.{token}, true, if (logits) .last else .none, null);
        e.m.pos = e.r.cur.pos;
    }

    pub fn stepRow(e: *Engine, token: u32) !void {
        try e.r.forwardPass(&.{token}, true, .last, null);
        e.m.pos = e.r.cur.pos;
    }

    pub fn verifyRows(e: *Engine, ids: []const u32) !void {
        try e.r.forwardPass(ids, false, .all, null);
    }

    /// The readout hidden outward: after `forwardPass` with `.none`, copy the last token's readout.mixed
    /// row (bf16, r.shp.ms.dims values) to host. No decode, no logits.
    pub fn readoutHidden(e: *Engine, prompt: []const u32, hidden: []f32) !void {
        const prev_cur = e.r.cur;
        const prev_pos = e.m.pos;
        if (e.decision_seq == null) e.decision_seq = try e.r.newSeqCap(4096);
        const ds = e.decision_seq.?;
        if (prompt.len > ds.cap) return error.WindowTooWide;
        e.r.bind(ds);
        try e.r.resetSeq(ds);
        const step = @min(@as(usize, 64), e.r.chunk_cap);
        var t: usize = 0;
        while (t < prompt.len) {
            const n = @min(step, prompt.len - t);
            const last = (t + n == prompt.len);
            try e.r.forwardPass(prompt[t .. t + n], true, if (last) .last else .none, null);
            t += n;
        }
        try e.r.fetchRowHidden(hidden, 1);
        e.r.bind(prev_cur);
        e.m.pos = prev_pos;
    }

    /// The backbone's input embedding rows for `ids`, f32 [ids.len, hidden_size].
    pub fn fetchEmbedRows(e: *Engine, ids: []const u32, out: []f32) !void {
        try e.r.fetchEmbedRows(ids, out);
    }

    /// Baseline decision: label logits at the row after `prompt` + the vocab logsumexp when `mass`.
    pub fn score(e: *Engine, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) error{ Failed, Unsupported }!f64 {
        const prev_cur = e.r.cur;
        const prev_pos = e.m.pos;
        if (e.decision_seq == null) e.decision_seq = e.r.newSeqCap(4096) catch return error.Failed;
        const ds = e.decision_seq.?;
        if (prompt.len > ds.cap) return error.Failed;
        e.r.bind(ds);
        e.r.promptScores(prompt, labels, logits, mass) catch {
            e.r.bind(prev_cur);
            e.m.pos = prev_pos;
            return error.Failed;
        };
        const out = e.r.labelLogSum(labels, logits, mass) catch {
            e.r.bind(prev_cur);
            e.m.pos = prev_pos;
            return error.Failed;
        };
        e.r.bind(prev_cur);
        e.m.pos = prev_pos;
        return out;
    }

    pub fn df2PackedOn(e: *const Engine) bool {
        return e.r.df2_packed_on;
    }

    pub fn ddtreeOn(e: *const Engine) bool {
        return e.r.ddtree_on;
    }

    pub fn verifyTree(e: *Engine, ids: []const u32, parents: []const i32) !void {
        try e.r.verifyTree(ids, parents);
    }

    pub fn keepPath(e: *Engine, path: []const u32) !void {
        try e.r.keepRowsPath(path);
        e.m.pos = @intCast(e.r.cur.pos);
    }

    /// XPU_MULTISLOT=1: one stream's draft request for `draftBatch`, taken on the bound stream after its keep.
    pub fn draftJob(e: *Engine, anchor: u32, depth: u32) fwd.multislot.DraftJob {
        const room = e.r.cur.cap -| (@as(usize, e.m.pos) + 1);
        return .{ .seq = e.r.cur, .anchor = anchor, .committed = e.m.pos, .want = @min(@as(usize, depth), room) };
    }

    /// XPU_MULTISLOT=1 with DFlash-2: several streams' drafts with one host wait (multislot.batchDraftUsable).
    pub fn draftBatchOn(e: *const Engine) bool {
        return fwd.multislot.batchDraftUsable(e.r);
    }

    pub fn draftBatch(e: *Engine, jobs: []const fwd.multislot.DraftJob, outs: []const []u32, probs: []const []f64, counts: []usize) !void {
        try fwd.multislot.draftMany(e.r, jobs, outs, probs, counts);
    }

    /// The rows of one shared verify pass at most: 48 with XPU_MULTISLOT=1 (when usable), else 16.
    pub fn multiCap(e: *const Engine) usize {
        return e.r.multiCap();
    }

    pub fn verifyMulti(e: *Engine, slots_in: []const u32, wins: []const []const u32) !void {
        var sqs: [8]*Sequence = undefined;
        if (slots_in.len > sqs.len) return error.WindowTooWide;
        for (slots_in, 0..) |sl, i| sqs[i] = e.seqs[sl] orelse return error.UnknownStream;
        try e.r.verifyMulti(sqs[0..slots_in.len], wins);
    }

    pub fn keepRows(e: *Engine, c: u32) !void {
        try e.r.keepRows(c);
        e.m.pos = e.r.cur.pos;
    }

    pub fn argmax(e: *Engine) !u32 {
        return @intCast(e.r.host_tok[0]);
    }

    pub fn rowTokens(e: *Engine, out: []i32) !void {
        @memcpy(out, e.r.host_tok[0..out.len]);
    }

    pub fn candidates(e: *Engine, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
        try e.r.rowCandidates(0, k, v_out, id_out);
    }

    pub fn rowCandidates(e: *Engine, row: u32, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
        try e.r.rowCandidates(row, k, v_out, id_out);
    }

    pub fn fetchLogits(e: *Engine, out: []f32) !void {
        try e.r.fetchRowLogits(out[0..ld.vocab]);
    }

    pub fn rowLogits(e: *Engine, out: []f32) !void {
        try e.r.fetchRowLogits(out);
    }

    pub fn prefillWindows(e: *Engine, head_ids: []const u32, rows: u32) !void {
        const step = @min(@as(usize, @max(rows, 1)), e.r.chunk_cap);
        var t: usize = 0;
        while (t < head_ids.len) {
            const n = @min(step, head_ids.len - t);
            const next_n = @min(step, head_ids.len - (t + n));
            e.r.ple_next_tokens = if (next_n > 16) head_ids[t + n .. t + n + next_n] else null;
            defer e.r.ple_next_tokens = null;
            try e.r.forwardPass(head_ids[t .. t + n], true, .none, null);
            e.m.pos = e.r.cur.pos;
            t += n;
        }
    }

    pub fn prefillSpan(e: *Engine, prompt: []const u32, from: usize, to: usize, rows: u32) !void {
        if (e.m.pos != from) return error.PositionMismatch;
        const step = @min(@as(usize, @max(rows, 1)), e.r.chunk_cap);
        var save_dsts: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| save_dsts[rk] = e.r.acts[rk].prompt_streams;

        e.draftPromptLen(prompt.len);
        defer e.draftPromptLen(0);
        var t: usize = from;
        while (t < to) {
            const n = @min(step, to - t);
            const last = (t + n == prompt.len);
            // Look ahead into the full prompt (not just `to`) so stepped server chunks overlap Layer 1..39 too.
            const next_n = @min(step, prompt.len - (t + n));
            e.r.ple_next_tokens = if (next_n > 16) prompt[t + n .. t + n + next_n] else null;
            defer e.r.ple_next_tokens = null;
            try e.r.forwardPass(prompt[t .. t + n], true, if (last) .last else .none, if (e.r.has_mtp) save_dsts else null);
            e.m.pos = e.r.cur.pos;
            const absorb = if (last) n - 1 else n;
            if (absorb > 0 and e.r.has_mtp) {
                _ = try e.r.forwardMtp(prompt[t + 1 .. t + 1 + absorb], save_dsts, t, false, false);
            }
            t += n;
        }
    }

    pub fn draftFirstProbs(e: *Engine, first: u32, depth: u32, out: []u32, probs: []f64) !usize {
        if (e.r.df != null) return e.dflashDrafts(first, depth, out, probs);
        var st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].last_streams;
        const pk = try e.r.forwardMtp(&.{first}, st, e.m.pos - 1, depth > 0, depth > 0);
        return e.chainDraftsProbs(pk, depth, out, probs);
    }

    pub fn draftKeptProbs(e: *Engine, follow: []const u32, start: u32, depth: u32, out: []u32, probs: []f64) !usize {
        // the anchor is the target's token after the last kept row, at the position the kept rows end
        if (e.r.df != null) return if (follow.len == 0) 0 else e.dflashDrafts(follow[follow.len - 1], depth, out, probs);
        var st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].verify_streams;
        const pk = try e.r.forwardMtp(follow, st, start, depth > 0, depth > 0);
        return e.chainDraftsProbs(pk, depth, out, probs);
    }

    pub fn draftFirst(e: *Engine, first: u32, depth: u32, out: []u32) !usize {
        var probs: [16]f64 = undefined;
        return e.draftFirstProbs(first, depth, out, &probs);
    }

    pub fn draftKept(e: *Engine, follow: []const u32, start: u32, depth: u32, out: []u32) !usize {
        var probs: [16]f64 = undefined;
        return e.draftKeptProbs(follow, start, depth, out, &probs);
    }

    pub fn draftFirstTree(e: *Engine, first: u32, depth: u32, out_tokens: []u32, out_parents: []i32, out_probs: []f64) !usize {
        const room = e.r.cur.cap -| (e.m.pos + 1);
        const want = @min(@as(usize, depth), room);
        if (want == 0) return 0;
        const res = try e.r.dflashProposeTree(first, e.m.pos, want, out_tokens, out_parents, out_probs);
        return res.n_out;
    }

    pub fn draftKeptTree(e: *Engine, follow: []const u32, _: u32, depth: u32, out_tokens: []u32, out_parents: []i32, out_probs: []f64) !usize {
        if (follow.len == 0) return 0;
        return e.draftFirstTree(follow[follow.len - 1], depth, out_tokens, out_parents, out_probs);
    }

    fn chainDraftsProbs(e: *Engine, first: ?fwd.Runner.MtpPick, depth: u32, out: []u32, probs: []f64) !usize {
        const room = e.r.cur.cap -| (e.m.pos + 1);
        const lim = @min(@min(@as(usize, depth), @as(usize, e.mtp_drafts)), @min(@min(out.len, probs.len), room));
        if (lim == 0 or first == null) return 0;
        const conf = e.mtp_conf;
        var prod: f64 = 1.0;
        var n: usize = 0;
        var cur = first.?;
        var mtp_st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| mtp_st[rk] = e.r.cur.ranks[rk].mtp_out;
        var j: usize = 0;
        while (j < lim) : (j += 1) {
            var propose = true;
            var more = true;
            if (conf > 0) {
                const low = cur.prob < conf;
                if (low and j > 0) {
                    propose = false;
                    more = false;
                } else {
                    more = !low;
                }
            } else if (conf < 0) {
                prod *= cur.prob;
                if (prod < -conf) {
                    propose = (j == 0);
                    more = false;
                }
            }
            if (!propose) break;
            out[n] = cur.token;
            probs[n] = cur.prob;
            n += 1;
            if (!more or j + 1 >= lim) break;
            cur = (try e.r.forwardMtp(out[n - 1 .. n], mtp_st, e.m.pos + (n - 1), true, true)).?;
        }
        return n;
    }

    pub fn snapBytes(e: *const Engine, at: u32) u64 {
        return e.r.snapBytes(at);
    }

    pub fn snapSave(e: *Engine, at: u32) !*Snapshot {
        e.r.cur.pos = e.m.pos;
        return e.r.snapSave(at);
    }

    pub fn snapRestore(e: *Engine, sn: *const Snapshot) !void {
        if (e.r.ple_async) |pa| pa.discardPending();
        e.r.cur.clearMedia(e.r);
        try e.r.snapRestore(sn);
        e.m.pos = e.r.cur.pos;
    }

    pub fn snapDrop(e: *Engine, sn: *Snapshot) void {
        e.r.snapDrop(sn);
    }

    pub fn timeRounds(e: *Engine, ms: []f64) !f64 {
        e.r.ngram.waitWarm();
        var ids: [64]u32 = undefined;
        for (&ids, 0..) |*x, i| x.* = 1000 + @as(u32, @intCast(i)) * 37;
        try e.reset();
        try e.prefillSpan(&ids, 0, ids.len, 64);
        var g: [ld.max_verify_rows]i32 = undefined;
        var runs: [5]f64 = undefined;
        for (ms, 1..) |*out, width| {
            for (&runs) |*rv| {
                const base_pos = e.m.pos;
                const t0 = nowNs();
                try e.verifyRows(ids[0..width]);
                try e.rowTokens(g[0..width]);
                e.r.cur.history = e.r.cur.win_history;
                e.r.cur.win_open = false;
                e.r.cur.win_is_tree = false;
                e.r.cur.pos = base_pos;
                rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            out.* = median(&runs);
        }
        if (e.r.df) |df| {
            // one proposal yields block - 1 drafts at once: its time a draft
            var dd: [16]u32 = undefined;
            var pp: [16]f64 = undefined;
            const want: u32 = @intCast(df.cfg.block - 1);
            for (&runs) |*rv| {
                const t0 = nowNs();
                _ = try e.draftFirstProbs(ids[0], want, &dd, &pp);
                rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            try e.reset();
            return median(&runs) / @as(f64, @floatFromInt(want));
        }
        var d: [1]u32 = undefined;
        _ = try e.draftFirst(ids[0], 1, &d);
        var mtp_st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| mtp_st[rk] = e.r.cur.ranks[rk].mtp_out;
        for (&runs) |*rv| {
            const t0 = nowNs();
            _ = try e.r.forwardMtp(&d, mtp_st, e.m.pos, true, true);
            rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        }
        try e.reset();
        return median(&runs);
    }
};

test {
    _ = @import("xpu_dflash2_config.zig");
    _ = @import("xpu_host_cache_test.zig");
    _ = @import("xpu_host_cache_dma_test.zig");
    _ = @import("xpu_dflash2_test.zig");
    _ = @import("xpu_df2_fast_test.zig");
    _ = @import("xpu_df2_shortlist_test.zig");
    _ = @import("xpu_kv_test.zig");
    _ = @import("xpu_q4fast_test.zig");
    _ = @import("xpu_ctrlfast_test.zig");
    _ = @import("xpu_fuse_test.zig");
    _ = @import("xpu_verify_fuse_test.zig");
    _ = @import("xpu_prefill_test.zig");
    _ = @import("xpu_moe_v3_test.zig");
    _ = @import("xpu_gdn_chunk_test.zig");
    _ = @import("xpu_attn_prefill_test.zig");
    _ = @import("xpu_k10a_test.zig");
    _ = @import("xpu_tp_hc_fuse_test.zig");
    _ = @import("xpu_tp_sphc_test.zig");
    _ = @import("xpu_ple_vram_test.zig");
    _ = @import("xpu_moe_ishard_test.zig");
    _ = @import("xpu_graph_test.zig");
    _ = @import("xpu_multislot_test.zig");
    _ = @import("xpu_ddtree_test.zig");
    _ = @import("xpu_sample_test.zig");
    _ = @import("xpu_sam_proposer.zig");
    _ = @import("xpu_dcbd_host_test.zig");
    _ = @import("xpu_df2_packed_test.zig");
    _ = @import("xpu_moe_xmx_test.zig");
}

test "flashnext xpu: TP={1,2,4} sharding geometry and invalid degree refusal" {
    try std.testing.expectError(error.InvalidTpDegree, ld.TpShape.forTp(0));
    try std.testing.expectError(error.InvalidTpDegree, ld.TpShape.forTp(3));
    const s1 = try ld.TpShape.forTp(1);
    const s2 = try ld.TpShape.forTp(2);
    const s4 = try ld.TpShape.forTp(4);
    try std.testing.expectEqual(@as(usize, 512), s1.local_e);
    try std.testing.expectEqual(@as(usize, 256), s2.local_e);
    try std.testing.expectEqual(@as(usize, 128), s4.local_e);
    try std.testing.expectEqual(@as(usize, 2), s1.nkv);
    try std.testing.expectEqual(@as(usize, 1), s2.nkv);
    try std.testing.expectEqual(@as(usize, 1), s4.nkv);
    try std.testing.expectEqual(ld.vocab, s4.vocab_per * 4);
}

test "flashnext xpu: 35B TP={1,2,4} sharding geometry and ModelShape.fromConfig" {
    const ms125 = ld.ModelShape.fn125b;
    const ms35 = ld.ModelShape.qwen4_35b;
    try std.testing.expectEqual(@as(usize, 2560), ms125.dims);
    try std.testing.expectEqual(@as(usize, 2048), ms35.dims);
    try std.testing.expectEqual(@as(usize, 48), ms125.layers_n);
    try std.testing.expectEqual(@as(usize, 40), ms35.layers_n);
    try std.testing.expectEqual(@as(usize, 512), ms125.experts_n);
    try std.testing.expectEqual(@as(usize, 256), ms35.experts_n);
    try std.testing.expectEqual(@as(usize, 10), ms125.topk);
    try std.testing.expectEqual(@as(usize, 8), ms35.topk);
    try std.testing.expectEqual(@as(usize, 640), ms125.moe_w);
    try std.testing.expectEqual(@as(usize, 512), ms35.moe_w);

    const cfg125 =
        \\{"model_type":"qwen4_exp","hidden_size":2560,"num_hidden_layers":48,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"num_attention_heads":24,"linear_num_value_heads":48}
    ;
    const cfg35 =
        \\{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"num_attention_heads":16,"linear_num_value_heads":32}
    ;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const from125 = try ld.ModelShape.fromConfigBytes(a, cfg125);
    const from35 = try ld.ModelShape.fromConfigBytes(a, cfg35);
    try std.testing.expectEqual(ms125.dims, from125.dims);
    try std.testing.expectEqual(ms35.dims, from35.dims);
    try std.testing.expectEqual(.qwen4_35b, from35.variant());
    try std.testing.expectEqual(.fn125b, from125.variant());

    const s35_1 = try ld.TpShape.forTpShape(1, ms35);
    const s35_2 = try ld.TpShape.forTpShape(2, ms35);
    const s35_4 = try ld.TpShape.forTpShape(4, ms35);
    try std.testing.expectEqual(@as(usize, 256), s35_1.local_e);
    try std.testing.expectEqual(@as(usize, 128), s35_2.local_e);
    try std.testing.expectEqual(@as(usize, 64), s35_4.local_e);
    try std.testing.expectEqual(@as(usize, 32), s35_1.nv);
    try std.testing.expectEqual(@as(usize, 16), s35_2.nv);
    try std.testing.expectEqual(@as(usize, 8), s35_4.nv);
    try std.testing.expectEqual(@as(usize, 16), s35_1.nq);
    try std.testing.expectEqual(@as(usize, 8), s35_2.nq);
    try std.testing.expectEqual(@as(usize, 4), s35_4.nq);
    try std.testing.expectEqual(@as(usize, 2), s35_1.nkv);
    try std.testing.expectEqual(@as(usize, 1), s35_2.nkv);
    try std.testing.expectEqual(@as(usize, 1), s35_4.nkv);
    try std.testing.expectEqual(@as(usize, 512), s35_1.sh_w);
    try std.testing.expectEqual(@as(usize, 256), s35_2.sh_w);
    try std.testing.expectEqual(@as(usize, 128), s35_4.sh_w);

    const s125_1 = try ld.TpShape.forTpShape(1, ms125);
    const s125_4 = try ld.TpShape.forTpShape(4, ms125);
    try std.testing.expectEqual(@as(usize, 512), s125_1.local_e);
    try std.testing.expectEqual(@as(usize, 128), s125_4.local_e);

    try std.testing.expectError(error.UnsupportedFlashNextShape, ld.ModelShape.fromConfigBytes(a,
        \\{"hidden_size":4096,"num_hidden_layers":48,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,"num_attention_heads":24,"linear_num_value_heads":48}
    ));
}

test "flashnext xpu: token IDs at or past vocab are refused before upload" {
    try fwd.ops.checkIds(&.{ 0, 1, ld.vocab - 1 });
    try std.testing.expectError(error.InvalidTokenId, fwd.ops.checkIds(&.{ld.vocab}));
    try std.testing.expectError(error.InvalidTokenId, fwd.ops.checkIds(&.{ 42, ld.vocab + 7 }));
}

test "flashnext xpu: PLE n-gram hash resets across EOS boundary" {
    const h = try ple.Hash.init(.{
        .vocab = 248320,
        .ngram = 3,
        .per = 2,
        .base = 1009,
        .divisor = 2,
        .shards = 4,
        .seed = 9973,
        .eos = 248044,
        .ple_dim = 2560,
        .ple_index = 1,
    });
    var a: [4]i64 = undefined;
    var b: [4]i64 = undefined;
    try ple.lastIds(h, &.{ 111, 248044 }, 77, &a);
    try ple.lastIds(h, &.{ 248044, 248044 }, 77, &b);
    try std.testing.expectEqualSlices(i64, &b, &a);
}

test "flashnext xpu: PackJob packs 16-column coalesced DPAS tiles and zero-pads partial tail columns" {
    const n: usize = 19;
    const groups: usize = 2;
    const nb_total: usize = 2;
    var w_in: [n * groups * 4]u32 = undefined;
    var s_in: [n * groups]u16 = undefined;
    var b_in: [n * groups]u16 = undefined;
    for (0..n) |col| for (0..groups) |g| {
        s_in[col * groups + g] = @intCast(col * 10 + g + 1);
        b_in[col * groups + g] = @intCast(col * 20 + g + 3);
        for (0..4) |q| w_in[(col * groups + g) * 4 + q] = @intCast((col + 1) * 1000 + g * 100 + q);
    };
    var w_out: [nb_total * groups * 64]u32 = @splat(0xdeadbeef);
    var s_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    var b_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    const job: ld.PackJob = .{
        .w_in = std.mem.sliceAsBytes(&w_in),
        .s_in = std.mem.sliceAsBytes(&s_in),
        .b_in = std.mem.sliceAsBytes(&b_in),
        .w_out = &w_out,
        .s_out = &s_out,
        .b_out = &b_out,
        .n = n,
        .groups = groups,
        .nb_total = nb_total,
        .per = 1,
    };
    job.packRange(0, nb_total);
    for (0..nb_total) |nb| for (0..groups) |g| {
        const tg = nb * groups + g;
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col < n) {
                try std.testing.expectEqual(@as(u16, @intCast(col * 10 + g + 1)), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, @intCast(col * 20 + g + 3)), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, @intCast((col + 1) * 1000 + g * 100 + q)), w_out[tg * 64 + q * 16 + lane]);
            } else {
                try std.testing.expectEqual(@as(u16, 0), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, 0), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, 0), w_out[tg * 64 + q * 16 + lane]);
            }
        }
    };
}
