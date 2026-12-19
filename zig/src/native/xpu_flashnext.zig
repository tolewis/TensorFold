//! Qwen3.8 Flash Next (`qwen4_exp`) on the XPU server: TP={1,2,4} over Level Zero P2P + Host RAM PLE + MTP drafting.
const std = @import("std");
const core = @import("core");
const api = @import("engine_api");
const lanes = @import("lanes");
const lane = @import("xpu_lane.zig");
const admit = @import("xpu_admit.zig");
const fn_xpu = @import("flashnext_xpu");
const Allocator = std.mem.Allocator;

const default_context: i64 = 16384;
const max_context: i64 = 262144;

const Spec = struct {
    pub const model_type = "qwen4_exp";
    pub const name = "flashnext-xpu";
    pub const Engine = fn_xpu.Engine;
    pub const chunk_invariant = true;
    pub const cache_rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = false, .chunk = 1, .chunk_starts = false };

    pub fn promptRows(e: *const Engine) u32 {
        return e.busy_rows;
    }

    pub fn soloRows(e: *const Engine) u32 {
        return e.solo_rows;
    }
};

pub fn parseChunkOpts(chunk_raw: ?[]const u8, solo_raw: ?[]const u8) !struct { busy: u32, solo: u32 } {
    const max_c = fn_xpu.ld.max_chunk_rows;
    const busy: usize = if (chunk_raw) |s| blk: {
        const n = std.fmt.parseInt(usize, s, 10) catch return error.BadChunk;
        if (n == 0 or n > max_c) return error.BadChunk;
        break :blk n;
    } else fn_xpu.ld.chunk_rows;
    const solo: usize = if (solo_raw) |s|
        lanes.solo_chunk.parse(s, .{ .busy = busy, .most = max_c }) catch return error.BadChunkSolo
    else
        @max(busy, fn_xpu.ld.default_solo_rows);
    return .{ .busy = @intCast(busy), .solo = @intCast(solo) };
}

var stopping = std.atomic.Value(bool).init(false);
var prev_int: std.posix.Sigaction = undefined;
var prev_term: std.posix.Sigaction = undefined;

fn onStopSignal(sig: std.posix.SIG) callconv(.c) void {
    stopping.store(true, .release);
    const prev = if (sig == .INT) prev_int else prev_term;
    const f = prev.handler.handler orelse return;
    if (f != std.posix.SIG.DFL and f != std.posix.SIG.IGN) f(sig);
}

fn chainStopHandlers() void {
    const act: std.posix.Sigaction = .{ .handler = .{ .handler = onStopSignal }, .mask = std.posix.sigemptyset(), .flags = 0 };
    std.posix.sigaction(.INT, &act, &prev_int);
    std.posix.sigaction(.TERM, &act, &prev_term);
}

const Hosted = struct {
    gpa: Allocator,
    engine: *fn_xpu.Engine,
    backend: lane.Xpu(Spec),
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    sam_factory: fn_xpu.sam_proposer.SamFactory = .{},
    startup: []u8 = &.{},
    cache: ?api.prompt_cache.Store = null,
    peak_bytes: u64 = 0,

    fn readMem(ptr: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const h: *Hosted = @ptrCast(@alignCast(ptr orelse return null));
        const active: u64 = @as(u64, h.engine.allocatedBytesPerRank()) * @as(u64, h.engine.r.tp);
        if (active > h.peak_bytes) h.peak_bytes = active;
        const m: api.Memory = .{ .active = active, .cache = 0, .peak = h.peak_bytes };
        if (reset_peak) h.peak_bytes = active;
        return m;
    }

    fn close(p: *anyopaque) void {
        const h: *Hosted = @ptrCast(@alignCast(p));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        h.backend.deinit();
        h.engine.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }
};

pub fn resolveTp(o: api.Open) !usize {
    if (try @import("sys").environment.read(?u32, "XPU_TP", null)) |tp| return tp;
    return o.tp;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, .{ .xpu = true })) |why| {
        problem.* = why;
        return null;
    }
    const tp = try resolveTp(o);
    if (tp != 1 and tp != 2 and tp != 4) {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine supports --tp 1, 2 or 4 for Qwen3.8 Flash Next, not {d}", .{tp});
        return null;
    }
    const window: i64 = o.context orelse default_context;
    if (window <= 0 or window > max_context) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside Qwen3.8 Flash Next's {d}-token window", .{ window, max_context });
        return null;
    }
    const mtp_env = try settings.read(?bool, "XPU_MTP", null);
    // --drafter: the DFlash2 drafter drafts instead of the MTP head
    const drafter: ?[]const u8 = if (o.drafts) o.drafter else null;
    const want_mtp = if (mtp_env == false or drafter != null) false else o.drafts;
    const tap_mixed = (try settings.read(u32, "XPU_DFLASH2_TAP_MODE", 1)) == 1;
    const chunk_busy: u32 = try settings.read(u32, "XPU_CHUNK", @intCast(fn_xpu.ld.chunk_rows));
    const solo_default: u32 = @max(chunk_busy, @as(u32, @intCast(fn_xpu.ld.default_solo_rows)));
    const chunk_solo: u32 = try settings.read(u32, "XPU_CHUNK_SOLO", solo_default);
    if (chunk_solo < chunk_busy or chunk_solo > fn_xpu.ld.max_chunk_rows) {
        problem.* = try std.fmt.allocPrint(
            a,
            "invalid XPU_CHUNK_SOLO: expected a whole row count from {d} to {d}",
            .{ chunk_busy, fn_xpu.ld.max_chunk_rows },
        );
        return null;
    }
    const chunks = .{ .busy = chunk_busy, .solo = chunk_solo };
    const mtp_depth: u32 = try settings.read(u32, "XPU_MTP_DEPTH", 6);
    const mtp_conf: f64 = try settings.read(f64, "XPU_MTP_CONF", -0.4);
    const kv_int8: bool = try settings.read(bool, "XPU_KV_INT8", false);
    const host_cache: bool = try settings.read(bool, "XPU_HOST_CACHE", false);
    const host_cache_fast: bool = try settings.read(bool, "XPU_HOST_CACHE_FAST", false);
    const fast_q4: bool = try settings.read(bool, "XPU_FAST_Q4", false);
    const fast_ctrl: bool = try settings.read(bool, "XPU_FAST_CTRL", false);
    const fuse_step: bool = try settings.read(bool, "XPU_FUSE_STEP", false);
    const verify_fuse: bool = try settings.read(bool, "XPU_VERIFY_FUSE", false);
    const moe_xmx: bool = try settings.read(bool, "XPU_MOE_XMX_DPAS", false);
    const fast_prefill: u32 = try settings.read(u32, "XPU_FAST_PREFILL", 0);
    const gdn_chunk: bool = try settings.read(bool, "XPU_GDN_CHUNK", false);
    const pf_gdn4: bool = try settings.read(bool, "XPU_PF_GDN4", false);
    const prefill_v2: bool = try settings.read(bool, "XPU_PREFILL_V2", false);
    const attn_prefill: bool = try settings.read(bool, "XPU_ATTN_PREFILL", false);
    const pf_qsa4: u32 = try settings.read(u32, "XPU_PF_QSA4", 0);
    const hc_pf_hc4: bool = try settings.read(bool, "XPU_PF_HC4", false);
    const pf_qmm4: u32 = try settings.read(u32, "XPU_PF_QMM4", 0);
    const pf_moe4: u32 = try settings.read(u32, "XPU_PF_MOE4", 0);
    const tp_spin: bool = try settings.read(bool, "XPU_TP_SPIN", false);
    const tp_hc_fuse: bool = try settings.read(bool, "XPU_TP_HC_FUSE", false);
    const pf_hc_q8: bool = try settings.read(bool, "XPU_PF_HC_Q8", false);
    const tp_sp_hc: u32 = try settings.read(u32, "XPU_TP_SP_HC", 0);
    const ple_vram: bool = try settings.read(bool, "XPU_PLE_VRAM", false);
    const ple_async: bool = try settings.read(bool, "XPU_PLE_ASYNC", false);
    const moe_ishard: bool = try settings.read(bool, "XPU_MOE_ISHARD", false);
    const l0_graph: bool = try settings.read(bool, "XPU_L0_GRAPH", false);
    const multislot: bool = try settings.read(bool, "XPU_MULTISLOT", false);
    const gpu_sample: bool = try settings.read(bool, "XPU_GPU_SAMPLE", false);
    const df2_fast: bool = try settings.read(bool, "XPU_DF2_FAST", false);
    const df2_shortlist: bool = try settings.read(bool, "XPU_DF2_SHORTLIST", false);
    const df2_tp_topk: bool = try settings.read(bool, "XPU_DF2_TP_TOPK", false);
    const df2_xmx_attn: bool = try settings.read(bool, "XPU_DF2_XMX_ATTN", false);
    const df2_async: bool = try settings.read(bool, "XPU_DF2_ASYNC", false);
    const df2_packed: bool = try settings.read(bool, "XPU_DF2_PACKED", false);
    const sam_copy_on: bool = try settings.read(bool, "XPU_SAM_COPY", false);
    const root_copies: bool = try settings.read(bool, "XPU_ROOT_COPIES", false);
    const copy_match: i64 = try settings.read(i64, "XPU_COPY_MATCH", if (root_copies) 4 else 8);
    const sam_min_match: i64 = try settings.read(i64, "XPU_COPY_MATCH", 4);
    const ddtree_on: bool = try settings.read(bool, "XPU_DDTREE", false);
    const ddtree_nodes: u32 = try settings.read(u32, "XPU_DDTREE_NODES", 15);
    const ddtree_temp: f64 = try settings.read(f64, "XPU_DDTREE_TEMP", 1.0);
    const ddtree_cut: f64 = try settings.read(f64, "XPU_DDTREE_CUT", 0.05);

    const vision_dir: ?[]const u8 = if (o.vision != null) blk: {
        if (std.c.getenv("XPU_VISION_WEIGHTS")) |p| break :blk try gpa.dupe(u8, std.mem.span(p));
        const p1 = try std.fmt.allocPrint(gpa, "{s}/model-visual.safetensors", .{o.dir});
        if (std.Io.Dir.cwd().access(io, p1, .{})) |_| break :blk p1 else |_| gpa.free(p1);
        const p2 = try std.fmt.allocPrint(gpa, "{s}/../vision/model-visual.safetensors", .{o.dir});
        if (std.Io.Dir.cwd().access(io, p2, .{})) |_| break :blk p2 else |_| gpa.free(p2);
        break :blk try gpa.dupe(u8, o.dir);
    } else null;
    defer if (vision_dir) |vd| gpa.free(vd);

    const engine = fn_xpu.Engine.init(gpa, io, o.dir, .{
        .context = @intCast(window),
        .tp = tp,
        .mtp = want_mtp,
        .busy_rows = chunks.busy,
        .solo_rows = chunks.solo,
        .mtp_drafts = mtp_depth,
        .mtp_conf = mtp_conf,
        .kv_int8 = kv_int8,
        .host_cache = host_cache,
        .host_cache_fast = host_cache_fast,
        .fast_q4 = fast_q4,
        .fast_ctrl = fast_ctrl,
        .fuse_step = fuse_step,
        .verify_fuse = verify_fuse,
        .moe_xmx = moe_xmx,
        .fast_prefill = fast_prefill,
        .gdn_chunk = gdn_chunk,
        .pf_gdn4 = pf_gdn4,
        .prefill_v2 = prefill_v2,
        .attn_prefill = attn_prefill,
        .pf_qsa4 = pf_qsa4,
        .hc_pf_hc4 = hc_pf_hc4,
        .pf_qmm4 = pf_qmm4,
        .pf_moe4 = pf_moe4,
        .tp_spin = tp_spin,
        .tp_hc_fuse = tp_hc_fuse,
        .pf_hc_q8 = pf_hc_q8,
        .tp_sp_hc = tp_sp_hc,
        .ple_vram = ple_vram,
        .ple_async = ple_async,
        .moe_ishard = moe_ishard,
        .l0_graph = l0_graph,
        .multislot = multislot,
        .gpu_sample = gpu_sample,
        .drafter = drafter,
        .dflash2_tap_mixed = tap_mixed,
        .df2_fast = df2_fast,
        .df2_shortlist = df2_shortlist,
        .df2_tp_topk = df2_tp_topk,
        .df2_xmx_attn = df2_xmx_attn,
        .df2_async = df2_async,
        .df2_packed = df2_packed,
        .ddtree = ddtree_on,
        .ddtree_nodes = ddtree_nodes,
        .ddtree_temp = ddtree_temp,
        .ddtree_cut = ddtree_cut,
        .vision_dir = vision_dir,
    }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine could not load Qwen3.8 Flash Next from {s} at tp={d}: {s}", .{ o.dir, tp, @errorName(err) });
        return null;
    };
    errdefer engine.deinit();

    // Compute free VRAM on Rank 0 to size prompt cache & admit concurrent streams
    const mem_opt = engine.r.devs[0].g.memory() catch null;
    const mem_free: u64 = if (mem_opt) |m| m.free else 0;
    const mem_size: u64 = if (mem_opt) |m| m.size else 0;
    const want_cache: u64 = std.math.lossyCast(u64, (o.prompt_cache_gib orelse 2.0) * (1 << 30));
    const margin: u64 = 2 << 30;
    const per_seq = engine.r.seqBytesPerRank(@intCast(window));
    // First sequence (`own`) is already allocated inside `engine.r.devs[0].allocated`!
    const ask_extra: u32 = if (o.lanes > 1) @min(o.lanes - 1, 31) else 0;
    // Host mode keeps snapshots out of VRAM, so no VRAM is withheld for the prompt cache.
    const want_vram_reserve: u64 = if (host_cache) 0 else want_cache;
    const extra = admit.streamsThatFit(
        .{ .free = mem_free, .size = mem_size, .allocated = engine.r.devs[0].allocated },
        margin,
        want_vram_reserve,
        per_seq,
        ask_extra,
        31,
    );
    const streams_n: u32 = 1 + extra;

    const h = try gpa.create(Hosted);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.engine = engine;
    h.sam_factory = .{ .min_match = sam_min_match };
    h.cache = null;
    h.startup = &.{};
    h.peak_bytes = @as(u64, engine.allocatedBytesPerRank()) * @as(u64, tp);

    h.backend = try lane.Xpu(Spec).init(gpa, engine);
    errdefer h.backend.deinit();
    h.backend.root_copies = root_copies;
    h.backend.copy_match = copy_match;
    h.backend.halt = &stopping;
    h.backend.started = chainStopHandlers;
    try h.backend.measure();
    if (h.backend.facts().exact_width > 1) h.backend.streams = streams_n;

    const facts = h.backend.facts();
    h.cfg = try lanes.Config.init(gpa, facts, facts.exact_width, facts.exact_width - 1);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.backend.backend(), h.clock.clock());
    errdefer h.core.deinit();

    const drafted = facts.exact_width > 1;

    const variant = engine.r.shp.ms.name();
    const vram_gib = @as(f64, @floatFromInt(engine.allocatedBytesPerRank())) / (1 << 30);
    const ple_gib = @as(f64, @floatFromInt(engine.r.ngram.total_bytes)) / (1 << 30);
    const p1 = try std.fmt.allocPrint(
        gpa,
        "Intel GPU engine: {s} (tp={d}, {d:.2} GiB/GPU, {d:.1} GiB PLE in host RAM, context {d}{s}; {d} stream(s); mtp={}, draft={s}, mtp_depth={d}, mtp_conf={d:.2}, kv={s}, q4={s}, prefill={s}, ctrl={s}, fuse={s}, verify_fuse={s}, gdn_chunk={s}, prefill_v2={s}",
        .{
            variant,
            tp,
            vram_gib,
            ple_gib,
            window,
            if (!drafted) ", plain decode" else if (engine.r.df != null) ", DFlash2 drafts on" else ", MTP drafts on",
            h.backend.streams,
            engine.head != null,
            engine.draftName(),
            mtp_depth,
            mtp_conf,
            if (kv_int8) "int8" else "bf16",
            engine.q4Name(),
            engine.prefillName(),
            engine.ctrlName(),
            engine.fuseName(),
            engine.verifyFuseName(),
            engine.gdnChunkName(),
            engine.prefillV2Name(),
        },
    );
    defer gpa.free(p1);
    h.startup = try std.fmt.allocPrint(
        gpa,
        "{s}, attn_prefill={s}, tp_ar={s}, tp_hc_fuse={s}, pf_hc_q8={s}, tp_sp_hc={s}, ple={s}, moe_shard={s}, moe_xmx={s}, l0_graph={s}, multislot={s}, sample={s}, cache={s}, root_copies={s}, copy_match={d}, sam_copy={s}, df2_packed={s}, vision={s}, chunk_busy={d}, chunk_solo={d}, vram={d:.2} GiB, ple_ram={d:.2} GiB, streams={d})",
        .{
            p1,
            engine.attnPrefillName(),
            engine.tpSpinName(),
            engine.tpHcFuseName(),
            engine.pfHcQ8Name(),
            engine.tpSpHcName(),
            engine.pleName(),
            engine.moeShardName(),
            engine.moeXmxName(),
            engine.l0GraphName(),
            if (multislot) "on" else "off",
            engine.sampleName(),
            engine.cacheName(),
            if (root_copies) "on" else "off",
            copy_match,
            if (sam_copy_on) "on" else "off",
            if (engine.df2PackedOn()) "on" else "off",
            if (o.vision != null) "on" else "off",
            chunks.busy,
            chunks.solo,
            vram_gib,
            ple_gib,
            h.backend.streams,
        },
    );

    const vis_marks: [3]u32 = .{ 248053, 248056, 248054 };
    const vis_offer: ?api.Vision = if (o.vision) |vo| blk: {
        const VisPrepare = struct {
            fn f(ctx: *anyopaque, alloc: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
                const eng: *fn_xpu.Engine = @ptrCast(@alignCast(ctx));
                const cfg: core.qwen_vl.Config = .{
                    .depth = 0,
                    .hidden = 0,
                    .heads = 0,
                    .intermediate = 0,
                    .out_hidden = 0,
                    .patch = 16,
                    .temporal = 2,
                    .merge = 2,
                    .positions = 0,
                    .image_token = vis_marks[1],
                    .vision_start = vis_marks[0],
                    .vision_end = vis_marks[2],
                    .min_pixels = 65536,
                    .max_pixels = 16777216,
                    .rescale = 1.0 / 255.0,
                    .mean = .{ 0.5, 0.5, 0.5 },
                    .std = .{ 0.5, 0.5, 0.5 },
                };
                const p = try core.qwen_vl.geometry.prepare(eng.r.io, alloc, bytes, cfg, max_tokens);
                return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
            }
        };
        break :blk .{
            .ctx = engine,
            .prepare = VisPrepare.f,
            .image_token = vis_marks[1],
            .markers = &vis_marks,
            .wrap = null,
            .image_tokens = vo.image_tokens,
            .max_images = vo.max_images,
            .image_share = vo.image_share,
            .explain = core.qwen_vl.geometry.problem,
        };
    } else null;

    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = Spec.name,
        .lanes = h.backend.streams,
        .context_window = @intCast(window),
        .context_fitted = true,
        .startup = h.startup,
        .vision = vis_offer,
        .draft_sources = .{ .drafter = if (engine.r.df != null) .{ .kind = "DFlash2", .name = o.drafter_name orelse o.drafter orelse "" } else null },
    });
    if (sam_copy_on) {
        h.host.proposers = .{
            .ctx = &h.sam_factory,
            .make = fn_xpu.sam_proposer.SamFactory.make,
            .free = fn_xpu.sam_proposer.SamFactory.free,
        };
    }

    const left_after_streams = mem_free -| (@as(u64, extra) * per_seq);
    const cache_budget: u64 = fn_xpu.ld.resolveCacheBudget(host_cache, drafted, want_cache, left_after_streams, margin, tp);
    if (drafted and cache_budget > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, h.backend.snapshots(), Spec.cache_rules, cache_budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
    }
    h.host.memory = .{ .ctx = h, .read = Hosted.readMem };
    h.host.explain = .{ .text = lane.explain };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Hosted.close, .ctx = h };
}

test "Flash Next XPU keeps explicit --tp 1 and refuses invalid --tp before device access" {
    try std.testing.expectEqual(@as(usize, 1), try resolveTp(.{ .tp = 1 }));
    try std.testing.expectEqual(@as(usize, 4), try resolveTp(.{ .tp = 4 }));
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    try std.testing.expect(try open(arena.allocator(), std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "qwen4_exp", .tp = 3 }, &problem) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1, 2 or 4") != null);
}
