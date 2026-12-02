//! One TP rank of DeepSeek-V4.1-Flash loaded for serving: the weights, kernels, caches and buffers the layer gate sets
//! up (layer_main.zig), for a pool of draft.max_streams streams (MultiDecoder's slots: each stream's window rings,
//! positional stores and drafter rings in its slot, its compressed rows in its extent of one shared plane), and the
//! primitives a lane round runs on them. Both ranks run the same primitives in the same order (lanes.zig sends them
//! to rank 1): a prompt's chunks into its stream's slot and extent (fill), one round over every stream's window and
//! the windows' taps absorbed (verify), and the drafter's batched pass (pass). Every primitive is the gates' own code
//! path (prompt.zig, round.zig, draft.zig) with no checks.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const rank_cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const prompt2d = @import("prompt2d.zig");
const round = @import("round.zig");
const draft = @import("draft.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const ops_mod = @import("ops.zig");
const exact = @import("exact.zig");
const cublas = @import("cublas.zig");
const comm_mod = @import("comm.zig");
const link = @import("link.zig");
const ring2d = @import("ring2d.zig");
const rdma = @import("rdma.zig");
const rdma_env = @import("rdma_env.zig");
const neighbor = @import("neighbor.zig");
const prompt_rows = @import("prompt_rows.zig");
const q4_head = @import("q4_head.zig");
const loop_adapter = @import("loop_adapter.zig");
const loop_kernels = @import("loop_kernels.zig");
const tri_basic = @import("tri_basic.zig");
const dump_mod = @import("dump.zig");

/// The served prompt chunk (TF_DS_PREFILL_CHUNK): a prompt runs in chunks that start at its multiples.
pub const chunk_rows = 4096;
/// Rows between resume points: the served build's 2048-row grid. Kept states land on it; a pass is cut short to end at
/// the next one it keeps, so a longer pass resumes where a 2048-row pass would.
pub const resume_rows = 2048;
/// The pool's streams (--parallel 4).
pub const max_streams = draft.max_streams;
/// The pool's streams when unset (--parallel 4).
pub const max_streams_default = draft.default_streams;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const ring_bytes = 4456448;

pub const Options = struct {
    model_dir: []const u8, // config.json
    cache_dir: []const u8, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    kit_dir: []const u8, // a gate dir's layout: aot/, cubins/, rope-{plain,compressed}-{cos,sin}.f32, engram.json
    aot_dir: ?[]const u8 = null, // the recorded Triton set (aot.json and its cubins; null: kit_dir/aot)
    rank: u32,
    world: u32,
    master: [4]u8,
    port: u16,
    engram_dir: ?[]const u8 = null, // the Engram tables (none: a checkpoint without Engram layers)
    token_map: ?[]const u8 = null, // the compressed token map (the lane's JSON cache)
    pool: usize = 1 << 18, // positions of the streams' shared plane (their extents together)
    context: usize = 0, // a stream's extent at most (its prompt, budget and a round's rows; 0: the pool)
    drafts: bool = true, // load the DSpark drafter
    rdma_devices: ?[]const u8 = null, // the decode gathers over RDMA on these devices (comma separated), else NCCL: TP2's
    // ring (rdma.zig), or at world 4 the 2D split's decode-size exchanges over its rings (ring2d.zig)
    rdma_kernels: ?[]const u8 = null, // world 4: the rings' kernels' image (rdma_gather.cu's fatbin; null: the embedded one)
    graphs: bool = false, // the rounds' stretches as CUDA graphs (round.Graphs)
    graph_cap: usize = 0, // the captured stretches kept at most, least recently replayed out first (TF_DS_GRAPH_CAP; 0: all)
    side: bool = false, // the mixes' side work on a stream of its own (round.Round.useSide)
    prefetch: bool = false, // the paced L2 prefetch (round.Round.usePrefetch)
    engram_aio: bool = false, // a round's Engram reads by Linux AIO on O_DIRECT (else the reader pool)
    arena_bytes: usize = 0, // the device arena's first block (0: it grows from 256 MiB blocks as the buffers ask)
    round_rows: usize = round.default_rows, // a round's rows at most (TF_DS_ROUND_ROWS; the four-node lane's 48)
    streams: usize = draft.default_streams, // the pool's streams (--parallel; the four-node lane's 16)
    round_ms: ?[]const f64 = null, // the lane core's round costs by rows (TF_DS_ROUND_MS; null: the served ROUND_MS)
    vision_bias: ?[]const u8 = null, // gate_bias_vl.safetensors (null: the kit's vision/): the image-span routing bias
    loop: ?loop_adapter.Settings = null, // TF_DS_LOOP_ADAPTER and its switches (null: unset, the stock engine)
};

/// TF_DS_2D_GU=parity (the served switch): the 2D split's experts with half the gate / up blocks a pair and the ninth by
/// expert parity (plan.Split.parity); the rank cache must be one written for it.
pub fn parityGU() bool {
    const v = std.c.getenv("TF_DS_2D_GU") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "parity");
}

/// The parity split's decode gate / up in one launch (experts_par.cu, the same bits); TF_DS_PAR_ONE=0: the served
/// build's launches (main, then the rest's grouping and gate / up, beside it on a stream of its own with --side).
pub fn parOne() bool {
    const v = std.c.getenv("TF_DS_PAR_ONE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// TF_DS_X3GM_PREFILL=1: a TP2 rank's prompt-chunk experts through x3gm (x3gm_prefill.cu, exl3_experts.X3gm), each
/// layer the rank cache's widths admit; off (unset or anything else): the served kernels.
pub fn x3gmPrefill() bool {
    const v = std.c.getenv("TF_DS_X3GM_PREFILL") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// TF_DS_RDMA_FUSE=1: the decode gathers' stage and collect kernels as one grid (rdma_gather.cu dsv41_rdma_fused);
/// off (unset or anything else): the served pair.
pub fn rdmaFuse() bool {
    const v = std.c.getenv("TF_DS_RDMA_FUSE") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    host: std.heap.ArenaAllocator, // allocations that live as long as the model
    io: std.Io,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    cfg: Config,
    rank: u32,
    world: u32,
    streams: usize, // the pool's streams (Options.streams)
    round_ms: []const f64, // the lane core's round costs by rows (Options.round_ms, else draft.round_ms)
    pool_cap: usize,
    ctx_cap: usize, // a stream's extent at most (Options.context, else the pool)
    cache_dir: std.Io.Dir,
    cache_file: std.Io.File,
    ix: rank_cache.Index,
    w: weights.Weights,
    fan: prompt2d.Fan,
    comm: comm_mod.Comm,
    rdma_mod: ?cuda.Module = null, // the RDMA kernels (TP2's ring or world 4's rings)
    q4_mod: ?cuda.Module = null, // TF_DS_DRAFT_HEAD_Q4=1: the drafter head's Q4 kernels (q4_head.cu)
    loop: ?*loop_adapter.Loop = null, // TF_DS_LOOP_ADAPTER: the loaded bundle
    loop_arena: ?prompt.Arena = null, // its tensors (loaded before the ranks' check, so before m.arena)
    dump: ?*dump_mod.Capture = null, // tf-dsv41-dump on rank 0: fillChunk's states captured (null: serving, no capture)
    rings_pass: []const []const u64 = &.{}, // the loop's ring tables by pass (0: m.rings; full and think_only, depth >= 2)
    ring_view_pass: [][]u64 = &.{}, // a filling stream's slot of them
    ring: ?*rdma.Ring = null,
    set: cuda.aot.Set,
    pf: exl3_prefill.Kernels,
    lg: exl3_linear.Kernels,
    exk: exl3_experts.Kernels,
    ops: ops_mod.Ops,
    ex: exact.Exact,
    par: ?exl3_experts2d.ParKernels, // the parity split's one-launch gate / up (parOne)
    rope_buf: cuda.DeviceBuffer,
    arena: prompt.Arena,
    eng: prompt.Engine,
    ch: prompt.Chunk,
    caches: prompt.Caches,
    blas: cublas.Blas,
    rings: []u64, // each layer's window rings, max_streams slots
    ring_view: []u64, // a filling stream's slot of them
    rd: round.Round,
    graphs: ?round.Graphs = null,
    pgraphs: ?draft.PassGraphs = null, // the drafter pass as CUDA graphs (with graphs)
    dpool: ?draft.Pool = null,
    dr: ?draft.Drafter = null,
    tables: ?engram_io.Tables = null,
    epool: ?*engram_io.Pool = null,
    aio: ?*engram_aio.Aio = null,
    paio: ?*engram_aio.Aio = null, // the prompt chunks' Engram reads, on a ring of their own
    eh: ?prompt.EngramHost = null,
    host_pos: []i64,
    ids64: []i64,
    vocab: usize,
    logits: []f32, // round.max_rows rows of logits on the host
    amax: u64, // u32 [round.max_rows]: a round's greedy tokens on the device (roundArgmax)
    amax_host: [round.max_rows]u32 = undefined,
    // the stream a fill is running: its slot and its view of the caches (its extent from base)
    fill_slot: usize = 0,
    // the prompt a fill's chunks come from (the caller's, set for the fill) and the thread reading the next chunk's
    // Engram rows during this one (fillChunk), joined before the prompt can change (joinAhead)
    fill_seq: []const i32 = &.{},
    ahead: ?std.Thread = null,
    // the next prompt pass's rows at most (the lanes' pass rule): the Engram read-ahead reads that many, no more
    next_rows: usize = chunk_rows,
    view: prompt.Caches = undefined,
    // the filling prompt's image spans and their rows (setImages; cleared by fillBegin)
    spans: std.ArrayList(prompt.Span) = .empty,
    img_buf: ?cuda.DeviceBuffer = null,
    // profiling (lanes' --profile): the last round's forward and absorb, synchronized apart (ns)
    prof: bool = false,
    timer: ?*round.PhaseTimer = null, // a profile's GPU time by phase (eager rounds)
    ptimer: ?*round.PhaseTimer = null, // the same for prompt chunks (fills), a chunk a 'round'
    t_enqueue: u64 = 0, // the host's time to issue the forward (the GPU idle before it)
    // Model.useClock: the rounds' GPU clock gaps summed (ns; gap i = clock i + 1 - clock i: the forward's start to
    // the first stretch, then each stretch, then the wait before the next), and the rounds counted
    clk_ph: [256]u64 = @splat(0), // by the phase of the clock that ends it
    clk_cnt: [256]u64 = @splat(0),
    clk_rounds: u64 = 0,
    t_forward: u64 = 0,
    t_absorb: u64 = 0,
    // world 4: the 2D split's exchanges (prompt2d.zig, TP4's), with the RDMA rings when asked
    two: ?prompt2d.Two = null,
    rdma_rings: ?ring2d.Rings = null,
    neighbor_gather: ?neighbor.Gather = null,
    // watchPeers: a peer rank that stops stops this one too (link.Watch)
    watch: link.Watch = .{},

    /// Loads rank o.rank's weights from the lane's rank cache, links the ranks (rank 0 listens on o.port), opens NCCL
    /// and sets up every buffer. Needs `ctx` current on this thread.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, o: Options) !*Model {
        if (o.world != 2 and o.world != 4) return error.UnsupportedWorld; // TP2, or the four-node 2D split (prompt2d.zig)
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| prompt.replay_floor = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike
        try prompt.splitEnv(); // TF_DS_IDX_SPLIT: every rank alike too
        prompt.gemm_over = try prompt_rows.gemmFromEnv(); // TF_DS_PROMPT_GEMM_ROWS: every rank alike too
        prompt.aliasEnv(); // TF_DS_PROMPT_ALIAS: this rank's memory only
        m.spans = .empty;
        m.img_buf = null;
        m.host = std.heap.ArenaAllocator.init(gpa);
        errdefer m.host.deinit();
        const a = m.host.allocator();
        m.io = io;
        m.ctx = ctx;
        m.rank = o.rank;
        m.world = o.world;
        if (o.streams == 0 or o.streams > max_streams) return error.BadStreams;
        m.streams = o.streams;
        if (std.c.getenv("TF_DS_L2_SKIP")) |v| round.l2_skip = std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0;
        for ([_][:0]const u8{ "TF_DS_L2_ATTN_MB", "TF_DS_L2_MOE_MB", "TF_DS_L2_NEXT_MB", "TF_DS_L2_STRETCH_END_MB" }, 0..) |name, i| {
            if (std.c.getenv(name)) |v| round.l2_mb[i] = std.fmt.parseInt(u64, std.mem.span(v), 10) catch round.l2_mb[i];
        }
        if (std.c.getenv("TF_EXL3_L2_DELAY_NS")) |v| ops_mod.l2_delay_ns = std.fmt.parseInt(c_longlong, std.mem.span(v), 10) catch ops_mod.l2_delay_ns;
        if (std.c.getenv("TF_EXL3_L2_RATE_GBPS")) |v| ops_mod.l2_rate_gbps = std.fmt.parseFloat(f64, std.mem.span(v)) catch ops_mod.l2_rate_gbps;
        m.round_ms = o.round_ms orelse &draft.round_ms;
        if (m.round_ms.len == 0) return error.BadRoundMs;
        m.pool_cap = o.pool;
        m.ctx_cap = if (o.context != 0) @min(o.context, o.pool) else o.pool;
        m.fill_slot = 0;
        m.prof = false;
        m.timer = null;
        m.ptimer = null;
        m.t_enqueue = 0;
        m.t_forward = 0;
        m.t_absorb = 0;
        m.dpool = null;
        m.dr = null;
        m.tables = null;
        m.epool = null;
        m.aio = null;
        m.paio = null;
        m.eh = null;
        m.rdma_mod = null;
        m.q4_mod = null;
        m.loop = null;
        m.loop_arena = null;
        m.dump = null;
        m.rings_pass = &.{};
        m.ring_view_pass = &.{};
        m.ring = null;
        m.graphs = null;
        m.pgraphs = null;
        m.two = null;
        m.rdma_rings = null;
        m.neighbor_gather = null;
        m.watch = .{};
        const d = ctx.d;
        m.cfg = try Config.read(a, io, o.model_dir);
        const c = &m.cfg;
        m.stream = try cuda.Stream.init(d, true);
        errdefer m.stream.deinit();

        // the weights (and the DSpark blocks) from the lane's rank cache
        m.cache_dir = try std.Io.Dir.cwd().openDir(io, o.cache_dir, .{ .iterate = true });
        errdefer m.cache_dir.close(io);
        const cache_name = try rank_cache.find(a, io, m.cache_dir, o.rank, o.world);
        m.ix = try rank_cache.open(gpa, io, m.cache_dir, cache_name);
        errdefer m.ix.deinit();
        m.cache_file = try m.cache_dir.openFile(io, cache_name, .{});
        errdefer m.cache_file.close(io);
        var sp = try prompt2d.split(o.rank, o.world);
        sp.parity = sp.pair != null and parityGU(); // TF_DS_2D_GU=parity: the balanced experts split
        // (TF_DS_LOOP_ADAPTER: the shared experts of the loop's layers as linears too, its separate shared path's)
        m.w = try weights.loadWith(gpa, d, .{ .cache = .{ .file = m.cache_file, .index = &m.ix, .io = io } }, c.*, sp, .{ .dspark = o.drafts, .want_shared = o.loop != null });
        errdefer m.w.deinit();
        if (o.drafts and m.w.dspark == null) return error.NoDrafter;

        // TF_DS_LOOP_ADAPTER: the bundle (TP2 only), before the ranks' check so its hash goes into it
        errdefer if (m.loop_arena) |*x| x.deinit();
        errdefer if (m.loop) |lp| lp.deinit(gpa);
        if (o.loop) |ls| {
            if (o.world != 2 or sp.pair != null) return error.LoopNeedsTP2;
            m.loop_arena = try prompt.Arena.init(d, 0);
            m.loop = try loop_adapter.load(gpa, io, d, &m.loop_arena.?, m.stream, c.*, ls, o.rank, o.world, &m.w);
            const lp = m.loop.?;
            std.log.info("TF_DS_LOOP_ADAPTER={s}: mode {s}, depth {d} of {d} passes, scale {d}, CD omega {d} ({s}), {d} bytes, bundle {x:0>8}", .{ ls.dir, @tagName(ls.mode), ls.depth, lp.passes, lp.scale, ls.omega, @tagName(ls.cd_ref), lp.bytes, lp.sha32 });
            if (o.graphs and o.graph_cap > 0 and o.graph_cap < 128 and ls.mode != .anchor_only)
                std.log.warn("TF_DS_LOOP_ADAPTER: TF_DS_GRAPH_CAP={d} with the loop's graph keys (the round's passes in each key): a cap below the working set recaptures (watch the CUDA graphs log line)", .{o.graph_cap});
        }

        const neighbor_rdma = try neighbor.configured();
        if (neighbor_rdma and o.world != 4) return error.NotFourNodes;
        if (neighbor_rdma and o.rdma_devices != null) return error.NeighborDisallowsStockRdma;
        const neighbor_gid = if (neighbor_rdma) try neighbor.gidIndex() else 0;

        // the ranks' link and NCCL (rank 0 listens: rank 1 retries its connect while rank 0 loads)
        m.fan = try prompt2d.Fan.open(io, o.master, o.port, o.rank, o.world);
        errdefer m.fan.close();
        // every rank's streams, pool, round rows, rails, drafter, replay floor, indexer split and GEMM rows checked against rank 0's
        m.comm = try m.fan.commChecked(o.rank, o.world, .{
            .world = o.world,
            .streams = @intCast(o.streams),
            .round_rows = @intCast(o.round_rows),
            .rails = if (o.rdma_devices) |list| @intCast(std.mem.count(u8, list, ",") + 1) else 0,
            .drafts = @intFromBool(o.drafts),
            .replay_floor = @intFromBool(prompt.replay_floor),
            .idx_split = @intCast(prompt.split_from),
            .neighbor_rdma = @intFromBool(neighbor_rdma),
            .gemm_rows = prompt_rows.wire(prompt.gemm_over),
            .loop_depth = if (o.loop) |ls| ls.depth else 0,
            .loop_mode = if (o.loop) |ls| @intFromEnum(ls.mode) else 0,
            .loop_sha = if (m.loop) |lp| lp.sha32 else 0,
            .loop_omega = if (o.loop) |ls| @bitCast(ls.omega) else 0,
            .loop_ref = if (o.loop) |ls| @intFromEnum(ls.cd_ref) else 0,
            .loop_scale = if (m.loop) |lp| @bitCast(lp.scale) else 0,
            .pool = o.pool,
        });
        errdefer m.comm.deinit();
        // TP2: the decode gathers' RDMA ring (both ranks connect before either returns)
        if (sp.pair == null and o.rdma_devices != null) {
            const list = o.rdma_devices.?;
            if (!cuda.kernels.available) return error.NoKernelImages;
            m.rdma_mod = try cuda.Module.load(d, cuda.kernels.dsv41_rdma);
            var devices: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |dev| try devices.append(a, dev);
            const rk = if (rdmaFuse()) try rdma.Kernels.loadFused(m.rdma_mod.?) else try rdma.Kernels.load(m.rdma_mod.?);
            m.ring = try openRing(gpa, d, rk, devices.items, o.rank, &m.comm, m.stream);
        }
        errdefer if (m.ring) |r| r.destroy(gpa);
        errdefer if (m.rdma_mod) |*x| x.unload();
        errdefer if (m.q4_mod) |*x| x.unload();

        // kernels: the recorded Triton set, the served extension cubins, the torch-op images
        m.set = try cuda.aot.Set.load(gpa, io, d, ctx.device, o.aot_dir orelse try std.fs.path.join(a, &.{ o.kit_dir, "aot" }));
        errdefer m.set.deinit();
        m.pf = try exl3_prefill.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear.cubin"));
        errdefer m.pf.unload();
        m.lg = try exl3_linear.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear_grouped.cubin"));
        errdefer m.lg.unload();
        m.exk = try exl3_experts.Kernels.load(d, try readKit(a, io, o.kit_dir, "experts.cubin"), try readKit(a, io, o.kit_dir, "experts_cb.cubin"), exl3_linear.codebook_mul1);
        errdefer m.exk.unload();
        if (!cuda.kernels.available) return error.NoKernelImages;
        if (x3gmPrefill() and sp.pair == null) {
            const ex0 = m.w.layers[0].experts;
            const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
            m.exk.x3 = try exl3_experts.X3gm.load(d, cuda.kernels.dsv41_x3gm, sms, chunk_rows * (c.top_k + 1), ex0.count);
            for (m.w.layers) |lay| try m.exk.x3.?.admit(d, a, lay.experts);
            std.log.info("TF_DS_X3GM_PREFILL=1: x3gm prompt experts in {d} of {d} layers", .{ m.exk.x3.?.n_layers, m.w.layers.len });
        }
        m.ops = try ops_mod.Ops.load(d, cuda.kernels.torch_pointwise, cuda.kernels.torch_movement, cuda.kernels.dsv41_ops);
        errdefer m.ops.unload();
        m.ex = try exact.Exact.load(d, cuda.kernels.dsv41_torch);
        errdefer m.ex.unload();
        m.par = if (sp.parity and parOne()) try exl3_experts2d.ParKernels.load(d, cuda.kernels.dsv41_experts_par) else null;
        errdefer if (m.par) |*x| x.unload();

        // the RoPE tables (the served build's bits: torch CPU pow and polar), every position a stream reaches
        const half = c.rope_dim / 2;
        const rope_rows = m.ctx_cap + round.max_rows + 1;
        m.rope_buf = try cuda.DeviceBuffer.alloc(d, 4 * rope_rows * half * 4);
        errdefer m.rope_buf.free();
        {
            const part = try gpa.alloc(u8, rope_rows * half * 4);
            defer gpa.free(part);
            for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, j| {
                var f = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ o.kit_dir, name }), .{});
                defer f.close(io);
                if (try f.readPositionalAll(io, part, 0) != part.len) return error.ShortRopeTable; // a table of fewer rows than a stream's context
                try m.rope_buf.upload(j * part.len, part);
            }
        }
        const tbl = rope_rows * half * 4;
        const rope: prompt.Rope = .{ .cos = m.rope_buf.ptr, .sin = m.rope_buf.ptr + tbl };
        const rope_c: prompt.Rope = .{ .cos = m.rope_buf.ptr + 2 * tbl, .sin = m.rope_buf.ptr + 3 * tbl };

        m.arena = try prompt.Arena.init(d, o.arena_bytes);
        errdefer m.arena.deinit();
        // world 4 (layer_main's setup): the 2D exchanges' buffers, and with rdma_devices their rings (whose infos go
        // round over NCCL world 4)
        errdefer if (m.neighbor_gather) |*ng| ng.close(gpa);
        errdefer if (m.rdma_rings) |*x| x.close(gpa);
        if (sp.pair != null) {
            m.two = try prompt2d.Two.init(c, &m.w, &m.arena, sp, chunk_rows);
            if (neighbor_rdma) {
                m.rdma_mod = try cuda.Module.load(d, cuda.kernels.dsv41_rdma);
                m.neighbor_gather = try neighbor.Gather.open(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), o.rank, &m.comm, m.stream, neighbor_gid);
                m.two.?.neighbor_gather = &m.neighbor_gather.?;
            }
            if (o.rdma_devices) |devs| {
                const image: []const u8 = if (o.rdma_kernels) |path|
                    try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 26), .@"16", null)
                else if (cuda.kernels.available) cuda.kernels.dsv41_rdma else return error.NoRdmaKernels;
                m.rdma_mod = try cuda.Module.load(d, image);
                var devices: std.ArrayList([]const u8) = .empty;
                var dit = std.mem.splitScalar(u8, devs, ',');
                while (dit.next()) |x| try devices.append(a, x);
                m.rdma_rings = try ring2d.Rings.open(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, .{ .max_bytes = ring_bytes, .gid_index = try rdma_env.servedGidIndex() }, &m.comm, m.stream);
                m.two.?.rings = &m.rdma_rings.?;
            }
        }
        m.eng = .{ .d = d, .s = m.stream, .t = .{ .set = &m.set, .stream = m.stream }, .blas = undefined, .comm = &m.comm, .pf = &m.pf, .lin = &m.lg, .ex = &m.exk, .ops = &m.ops, .exact = &m.ex, .c = c, .w = &m.w, .world = sp.world, .plain = rope, .compressed = rope_c, .ring = m.ring, .two = if (m.two) |*t| t else null };
        m.eng.round_rows = o.round_rows;
        if (m.par) |*x| m.eng.par = x;
        m.eng.loop = m.loop; // (before the chunk and the round: their loop scratch)
        m.ch = try prompt.Chunk.init(&m.eng, &m.arena, chunk_rows, m.ctx_cap); // a stream's keys at most
        m.caches = try prompt.Caches.init(&m.eng, &m.arena, o.pool, m.streams);
        m.blas = try cublas.Blas.open(m.stream, m.ch.blas_ws);
        errdefer m.blas.close();
        m.eng.blas = &m.blas;
        m.rings = try a.alloc(u64, c.layers);
        m.ring_view = try a.alloc(u64, c.layers);
        for (m.rings) |*r| {
            r.* = try m.arena.take(m.streams * m.eng.ringBytes());
            try d.check(d.api.cuMemsetD8Async(r.*, 0, m.streams * m.eng.ringBytes(), m.stream.handle), "cuMemsetD8Async");
        }
        if (m.loop) |lp| if (lp.s.mode != .anchor_only and lp.s.depth >= 2) {
            // the loop's passes 1 .. depth - 1: rings of their own for the core layers, the base rings' layout
            const rb = m.streams * m.eng.ringBytes();
            const tabs = try a.alloc([]const u64, lp.s.depth);
            m.ring_view_pass = try a.alloc([]u64, lp.s.depth);
            tabs[0] = m.rings;
            m.ring_view_pass[0] = m.ring_view;
            for (1..lp.s.depth) |p| {
                const t = try a.alloc(u64, c.layers);
                @memcpy(t, m.rings);
                for (lp.core_lo..lp.core_hi) |li| {
                    t[li] = try m.arena.take(rb);
                    try d.check(d.api.cuMemsetD8Async(t[li], 0, rb, m.stream.handle), "cuMemsetD8Async");
                }
                tabs[p] = t;
                m.ring_view_pass[p] = try a.alloc(u64, c.layers);
                @memset(m.ring_view_pass[p], 0);
            }
            m.rings_pass = tabs;
            m.eng.loop_rings = tabs;
            m.eng.loop_ring_rows = m.streams * (c.window + prompt.ring_extra);
            std.log.info("TF_DS_LOOP_ADAPTER: {d} pass rings of {d} layers, {d} bytes", .{ lp.s.depth - 1, lp.core_hi - lp.core_lo, (lp.s.depth - 1) * (lp.core_hi - lp.core_lo) * rb });
        };
        m.rd = try round.Round.init(&m.eng, &m.arena, a, m.ctx_cap); // a round's deepest bucket: a stream's context
        m.amax = try m.arena.take(round.max_rows * 4);
        if (o.graphs) m.graphs = round.Graphs.init(gpa, o.graph_cap);
        if (o.side) try m.rd.useSide(&m.eng);
        if (o.prefetch) try m.rd.usePrefetch(&m.eng);
        if (m.two) |t| if (t.ir != 0 and o.side and m.par == null) try m.rd.usePar(&m.eng); // parity in two launches: the rest beside the main gate / up
        if (o.drafts) {
            m.dpool = try draft.Pool.init(&m.eng, &m.arena, m.streams);
            m.dr = try draft.Drafter.init(&m.eng, &m.arena, sp);
            if (q4_head.draftOn()) {
                // the drafter's head as a Q4 copy of this rank's EXL3 head (the target keeps the EXL3 head)
                const hw = m.w.head;
                if (!q4_head.supported(hw)) return error.UnsupportedQ4Head;
                m.q4_mod = try cuda.Module.load(d, if (cuda.kernels.available) cuda.kernels.dsv41_q4_head else return error.NoQ4HeadKernels);
                const qk = try q4_head.Kernels.load(m.q4_mod.?);
                // one piece (an arena block of its own, its exact size): the words, then the scales
                const words = try m.arena.take(q4_head.wordBytes(hw.n, hw.k) + q4_head.scaleBytes(hw.n, hw.k));
                m.dr.?.q4 = try q4_head.Head.build(d, m.stream, qk, hw, words, words + q4_head.wordBytes(hw.n, hw.k));
                std.log.info("TF_DS_DRAFT_HEAD_Q4=1: the drafter's head in Q4, {d} x {d}, {d} bytes of words and scales (passes of up to {d} rows)", .{ hw.n, hw.k, q4_head.wordBytes(hw.n, hw.k) + q4_head.scaleBytes(hw.n, hw.k), q4_head.max_rows });
            }
            if (o.graphs) {
                m.pgraphs = draft.PassGraphs.init(gpa);
                m.dr.?.graphs = &m.pgraphs.?;
            }
        }
        try m.synchronize();
        try d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize"); // the setup's legacy-stream copies too

        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        if (o.engram_dir) |edir| {
            const map_text = try std.Io.Dir.cwd().readFileAlloc(io, o.token_map orelse return error.NoTokenMap, a, .limited(1 << 26));
            const map = try std.json.parseFromSliceLeaky([]i32, a, map_text, .{});
            const EngramJson = struct { multipliers: [][]i64 };
            const ej_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ o.kit_dir, "engram.json" }), a, .limited(1 << 26));
            const ej = try std.json.parseFromSliceLeaky(EngramJson, a, ej_text, .{ .ignore_unknown_fields = true });
            var mult: [engram.max_layers][engram.max_ngram]i64 = @splat(@splat(0));
            for (ej.multipliers, 0..) |row, l| for (row, 0..) |v, k| {
                mult[l][k] = v;
            };
            m.tables = try engram_io.Tables.open(gpa, io, edir);
            m.epool = try engram_io.Pool.init(gpa, io, 64);
            m.eh = try prompt.EngramHost.init(a, c, engram.Hasher.init(c.*, map, mult), &m.tables.?, m.epool.?, sp.rank, sp.world, chunk_rows);
            if (o.engram_aio) {
                // a round's reads, 2 x 12 x its rows at most: 1,024 slots for each 16 rows of the round-row setting
                m.aio = try engram_aio.Aio.init(gpa, io, 1024 * ((o.round_rows + 15) / 16));
                m.eh.?.aio = m.aio;
                // a prompt chunk's reads (2 x 12 x 2,048 at most): a ring of 4,096 slots (32 MiB), 1,024 rows a batch
                m.paio = try engram_aio.Aio.init(gpa, io, 4096);
                m.eh.?.paio = m.paio;
            }
        } else if (c.engram_layers.slice().len > 0) return error.NoEngramTables;

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        if (c.vision) {
            const path = o.vision_bias orelse try std.fs.path.join(a, &.{ o.kit_dir, "vision", "gate_bias_vl.safetensors" });
            m.loadVisionBias(path) catch |err| if (o.vision_bias != null or err != error.FileNotFound) return err;
        }

        m.host_pos = try a.alloc(i64, chunk_rows);
        m.ids64 = try a.alloc(i64, chunk_rows);
        m.vocab = sp.world * (if (m.two) |t| t.hw[0] + t.hw[1] else m.w.head.n); // 2D: both pairs' vocabulary parts
        m.logits = try a.alloc(f32, round.max_rows * m.vocab);
        return m;
    }

    pub fn close(m: *Model) void {
        m.joinAhead();
        m.stream.synchronize() catch {};
        if (m.img_buf) |*b| b.free();
        m.spans.deinit(m.gpa);
        if (m.graphs) |*g| g.deinit();
        if (m.pgraphs) |*g| g.deinit();
        if (m.timer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.ptimer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        m.rd.dropSide(&m.eng);
        m.rd.dropPrefetch();
        m.rd.dropPar();
        if (m.aio) |x| x.deinit();
        if (m.paio) |x| x.deinit();
        if (m.epool) |p| p.deinit(m.gpa);
        if (m.tables) |*t| t.close();
        if (m.neighbor_gather) |*ng| ng.close(m.gpa);
        if (m.rdma_rings) |*r| r.close(m.gpa);
        m.blas.close();
        m.arena.deinit();
        m.rope_buf.free();
        if (m.par) |*x| x.unload();
        m.ex.unload();
        m.ops.unload();
        m.exk.unload();
        m.lg.unload();
        m.pf.unload();
        m.set.deinit();
        if (m.ring) |r| {
            r.stop();
            r.destroy(m.gpa);
        }
        if (m.rdma_mod) |*x| x.unload();
        if (m.q4_mod) |*x| x.unload();
        if (m.loop) |lp| lp.deinit(m.gpa);
        if (m.loop_arena) |*x| x.deinit();
        m.comm.deinit();
        m.watch.stop(); // (still watching up to here: a wait above on a rank that went ends this process)
        m.fan.close();
        m.w.deinit();
        m.cache_file.close(m.io);
        m.ix.deinit();
        m.cache_dir.close(m.io);
        m.stream.deinit();
        m.host.deinit();
        m.gpa.destroy(m);
    }

    fn synchronize(m: *Model) !void {
        try m.stream.synchronize();
        if (m.neighbor_gather) |*ng| try ng.check();
    }

    /// TP2's RDMA ring for the decode gathers: created on both ranks, the queue-pair infos exchanged over NCCL,
    /// connected, and started once both are (an all-gather as the barrier).
    pub fn openRing(gpa: std.mem.Allocator, d: *const cuda.Driver, k: rdma.Kernels, devices: []const []const u8, rank: u32, comm: *const comm_mod.Comm, stream: cuda.Stream) !*rdma.Ring {
        if (comm.world != 2) return error.NotTwoRanks;
        const r = try rdma.Ring.create(gpa, d, k, devices, rank, 2, .{ .max_bytes = ring_bytes, .gid_index = try rdma_env.servedGidIndex(), .cpu = rdma_env.proxyCpus()[0], .fuse = k.fused != null });
        errdefer r.destroy(gpa);
        const per = @sizeOf(rdma.Info);
        const mine = [2]rdma.Info{ r.info(0), r.info(1) };
        var dev = try cuda.DeviceBuffer.alloc(d, 3 * 2 * per);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try comm.allGather(dev.ptr, dev.ptr + 2 * per, 2 * per, .u8, stream);
        try stream.synchronize();
        var all: [2][2]rdma.Info = undefined;
        try dev.download(2 * per, std.mem.sliceAsBytes(&all));
        try r.connect(&.{ all[0][rank], all[1][rank] });
        // every queue pair ready on both ranks before either sends
        try comm.allGather(dev.ptr, dev.ptr + 2 * per, 1, .u8, stream);
        try stream.synchronize();
        try r.start();
        return r;
    }

    fn readKit(a: std.mem.Allocator, io: std.Io, kit: []const u8, name: []const u8) ![]const u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", name }), a, .limited(1 << 28), .@"16", null);
    }

    /// The link to the other rank (rank 0's to rank 1, rank 1's to rank 0).
    pub fn peer(m: *const Model) link.Link {
        return m.fan.links[0].?;
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(m: *const Model) []const ?link.Link {
        return m.fan.links[0 .. m.world - 1];
    }

    /// From here on a peer rank that stops stops this one too, with a line that names it (link.Watch): rank 0 watches
    /// its followers, a follower rank 0. The server's rank 0 and the lane followers watch; rank 0's done (Lanes.deinit),
    /// a follower reading it (follow) and close end the watch.
    pub fn watchPeers(m: *Model) !void {
        if (m.world < 2 or m.watch.thread != null) return;
        m.watch = .{ .rank = m.rank };
        if (m.rank == 0) {
            for (m.followers(), 1..) |l, r| if (l) |x| try m.watch.add(x, @intCast(r));
        } else try m.watch.add(m.peer(), 0);
        try m.watch.start();
    }

    /// Ends watchPeers' watch: this process ends its links itself now.
    pub fn unwatch(m: *Model) void {
        m.watch.stop();
    }

    /// Whether this rank's GPU context has failed for good: after a fault in a kernel (an illegal address, a trap)
    /// every later call returns that fault, the stream's query too (which logs it); a context that survived a failed
    /// call answers done or busy.
    pub fn contextFailed(m: *Model) bool {
        _ = m.stream.done() catch return true;
        return false;
    }

    pub fn drafting(m: *const Model) bool {
        return m.dr != null;
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (before the prompt it reads changes or goes).
    pub fn joinAhead(m: *Model) void {
        if (m.ahead) |th| th.join();
        m.ahead = null;
    }

    /// TF_DS_LOOP_MODE=think_only: only rows inside a think block loop (their flag goes on the round's wire).
    pub fn thinkOnly(m: *const Model) bool {
        return if (m.loop) |lp| lp.s.mode == .think_only else false;
    }

    /// The loop's core layers [lo, hi): its pass rings' (0, 0 without the loop).
    fn loopCore(m: *const Model) [2]usize {
        const lp = m.loop orelse return .{ 0, 0 };
        return .{ lp.core_lo, lp.core_hi };
    }

    /// A kept prompt state's own bytes (the prompt cache's snapshots; the compressed plane stays in the stream's
    /// extent): one slot's window ring of every layer and positional stores of every ratio-2 layer.
    pub fn snapBytes(m: *const Model) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var n: usize = m.rings.len * m.eng.ringBytes();
        const core = loopCore(m);
        if (m.rings_pass.len > 1) n += (m.rings_pass.len - 1) * (core[1] - core[0]) * m.eng.ringBytes(); // the loop's pass rings
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            if (k != 0) n += pb;
            if (sc != 0) n += pb;
        }
        return n;
    }

    /// Slot `slot`'s own state into `buf` (save: true) or back from it, in the stream's order (no wait): with the
    /// extent's compressed rows, the state a prompt pass stands in at a chunk end.
    pub fn snapCopy(m: *Model, slot: usize, buf: u64, save: bool) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var at = buf;
        for (m.rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
        // the loop's pass rings, pass after pass (none without them)
        if (m.rings_pass.len > 1) for (m.rings_pass[1..]) |tab| for (tab[loopCore(m)[0]..loopCore(m)[1]]) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        };
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try m.copyState(live + slot * pb, at, pb, save);
                at += pb;
            };
        }
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to` (a kept prompt
    /// resumed in another extent while a live stream holds its own), in the stream's order: every kv-source layer's
    /// codes and scales and its index keys, the rows view() places at those positions.
    pub fn copyExtent(m: *Model, from: usize, to: usize, at: usize) !void {
        const c = m.eng.c;
        const cs = &m.caches;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (from % r != 0 or to % r != 0 or at % r != 0) return error.BadView;
            const n = at / r;
            try m.copySpan(cs.comp_codes[i], from / r, to / r, n, c.head_dim / 2);
            try m.copySpan(cs.comp_scales[i], from / r, to / r, n, c.head_dim / 16);
            if (lay.idx_wk != null) {
                try m.copySpan(cs.idx_codes[i], from / r, to / r, n, c.index_head_dim / 2);
                try m.copySpan(cs.idx_scales[i], from / r, to / r, n, c.index_head_dim / 32);
            }
        }
    }

    fn copySpan(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        const d = m.ctx.d;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(plane + to * row, plane + from * row, n * row, m.stream.handle), "cuMemcpyDtoDAsync");
    }

    fn copyState(m: *Model, live: u64, kept: u64, bytes: usize, save: bool) !void {
        const d = m.ctx.d;
        const dst = if (save) kept else live;
        const src = if (save) live else kept;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, m.stream.handle), "cuMemcpyDtoDAsync");
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device: Gate.forward's bias at
    /// image-span positions.
    fn loadVisionBias(m: *Model, path: []const u8) !void {
        const core = @import("core");
        var f = try core.safetensors.File.open(m.gpa, m.io, path);
        defer f.close(m.io);
        var nb: [64]u8 = undefined;
        for (m.w.layers, 0..) |*lay, i| {
            const t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias_vl", .{i})) orelse return error.MissingVisionBias;
            if (!t.is(.f32, &.{m.cfg.experts})) return error.BadVisionBias;
            const dst = try m.arena.take(t.bytes.len);
            const tmp = try m.gpa.dupe(u8, t.bytes); // (a copy out of the file mapping first: see vit.zig)
            defer m.gpa.free(tmp);
            try m.ctx.d.check(m.ctx.d.api.cuMemcpyHtoD_v2(dst, tmp.ptr, tmp.len), "cuMemcpyHtoD");
            lay.gate_b_vl = dst;
        }
    }

    /// The filling prompt's image spans (absolute positions, in order) and their rows bf16 [tokens, hidden] from the
    /// host, after fillBegin and before its chunks.
    pub fn setImages(m: *Model, spans: []const prompt.Span, rows: []const u8) !void {
        if (rows.len > 0) {
            if (m.img_buf == null or m.img_buf.?.len < rows.len) {
                if (m.img_buf) |*b| b.free();
                m.img_buf = null;
                m.img_buf = try cuda.DeviceBuffer.alloc(m.ctx.d, rows.len);
            }
            const d = m.ctx.d;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(m.img_buf.?.ptr, rows.ptr, rows.len, m.stream.handle), "cuMemcpyHtoDAsync");
            try m.synchronize(); // (the caller's rows may go once this returns)
        }
        m.spans.clearRetainingCapacity();
        try m.spans.appendSlice(m.gpa, spans);
        m.ch.spans = m.spans.items;
        m.ch.img_rows = if (m.img_buf) |b| b.ptr else 0;
    }

    pub fn fillBegin(m: *Model, slot: usize, base: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        if (m.eh) |*eh| { // rows read ahead for another prompt are not this one's, even at the same positions
            eh.ahead_start = std.math.maxInt(usize);
            eh.ahead_ready = .{ false, false };
        }
        m.spans.clearRetainingCapacity();
        m.ch.spans = &.{};
        m.view = try m.caches.view(&m.eng, slot, base);
        for (m.rings, m.ring_view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        if (m.rings_pass.len > 1) for (m.rings_pass[1..], m.ring_view_pass[1..]) |tab, view| {
            for (tab, view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        };
        m.fill_slot = slot;
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids through the chunk's end) through every
    /// layer with the served bounded replay (replay = the prompt's length - the window: an encoder-only chunk stops at
    /// the decoder's first layer). A chunk that reaches the head leaves the logits of its last row in ch.head_g and,
    /// drafting, its DSpark taps absorbed into the slot's drafter rings. True when it reached the head.
    pub fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        if (n == 0 or n > chunk_rows or seq.len != start + n) return error.BadChunk;
        // dump mode: no bounded replay, every row through every layer (null: the caller's replay, as served)
        const rp = if (m.dump != null) 0 else replay;
        const e = &m.eng;
        const c = e.c;
        const ch = &m.ch;
        // an image position's id is negative in the sequence (its n-grams dead for Engram): its embedding's id is the
        // image token's, which its span row then replaces
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        var shared: prompt.Shared = .{};
        const pt = m.ptimer;
        if (pt) |t| try t.mark(m.stream, .start);
        try prompt.begin(e, ch, m.ids64[0..n], start, m.host_pos);
        if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        if (pt) |t| try t.mark(m.stream, .embed);
        const taps = m.dr != null;
        var floor: usize = 0;
        var kv_done: ?usize = null;
        // Engram rows read ahead on a thread while the GPU runs the layers before them (the served reader pool's
        // overlap): this chunk's both layers' during the chunk before it (m.ahead), else the first layer's from the
        // chunk's start and the next's once the first is applied
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        defer if (ahead) |th| th.join();
        if (m.eh) |*eh| {
            if (ahead != null and (eh.ahead_start != start or eh.ahead_n < n)) {
                ahead.?.join();
                ahead = null;
            }
            // rows read ahead that ended before a round or a piece's end are this chunk's when they cover it, both layers
            const whole = eh.ahead_start == start and eh.ahead_n >= n and eh.ahead_err == null and eh.ahead_ready[0] and (c.engram_layers.slice().len < 2 or eh.ahead_ready[1]);
            if (ahead == null and !whole) {
                eh.ahead_start = start;
                eh.ahead_n = n;
                eh.ahead_ready = .{ false, false };
                eh.ahead_err = null;
                ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0) }) catch null;
            }
        }
        // TF_DS_LOOP_ADAPTER (full; anchor_only's one pass): the core again on the decoder rows, each pass from the
        // entry of the anchor and the pass before, its rings its own (think_only: one pass, the rings filled after)
        const lc: ?*prompt.LoopScratch = if (ch.loop) |*x| x else null;
        defer if (lc) |x| {
            x.on = false;
        }; // M3: an error exit never leaves on
        const T: usize = if (m.loop) |lp| (if (lp.s.mode == .full) lp.s.depth else 1) else 1;
        const anchor_only = if (m.loop) |lp| lp.s.mode == .anchor_only else false;
        var lpass: usize = 0;
        var li: usize = 0;
        while (li < c.layers) : (li += 1) {
            if (lc) |x| {
                x.on = m.loop.?.on(li, lpass, T);
                x.pass = @intCast(lpass);
                x.t = @intCast(T);
                x.mask_on = 0; // every prompt row
            }
            if (li == c.layers / 2) {
                if (!try prompt.replayCut(e, ch, &m.view, &shared, li, rp, m.host_pos)) {
                    // encoder-only: no synchronize either (as at the chunk's end below), so the next chunk's host steps
                    // run while this one's last layers do; the profile alone waits
                    if (pt) |t| {
                        try m.synchronize();
                        try t.finish();
                    }
                    return false;
                }
                floor = rp;
                kv_done = li;
                // dump mode: the kv source's new rows (ratio 1: one a position) as fp4_store got them, RoPE'd latents
                // and index keys (bf16, before FP4)
                if (m.dump) |dc| {
                    if (li != dc.kv_layer or e.w.layers[li].ratio != 1) return error.DumpLayout;
                    try dc.grab(e, .kv, ch.lat2, ch.start, ch.n);
                    try dc.grab(e, .ik, ch.ik, ch.start, ch.n);
                }
            }
            if (e.w.layers[li].engram_wkv != null) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                if (ahead) |th| {
                    th.join();
                    ahead = null;
                }
                if (eh.ahead_err) |err| return err;
                try prompt.engramApply(e, ch, eh, li, seq);
                const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
                const ne = @min(2, c.engram_layers.slice().len);
                if (j + 1 < ne) {
                    if (!eh.ahead_ready[j + 1])
                        ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1 }) catch null;
                } else if (m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr) {
                    // the next chunk's rows while this one's layers run
                    const nn = @min(m.next_rows, m.fill_seq.len - start - n);
                    eh.ahead_start = start + n;
                    eh.ahead_n = nn;
                    eh.ahead_ready = .{ false, false };
                    eh.ahead_err = null;
                    m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, c, m.fill_seq[0 .. start + n + nn], start + n, nn }) catch null;
                }
                if (pt) |t| try t.mark(m.stream, .engram);
            }
            // a DSpark tap reads the streams after the layer's Engram (_forward_k's order); in the core, its last lpass's
            if (taps and lpass + 1 >= T) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
            const enter = lc != null and li == m.loop.?.core_lo and lpass == 0 and (T > 1 or anchor_only);
            if (enter) {
                if (ch.n > lc.?.rows) return error.LoopShape;
                if (!anchor_only) try copyDev(e, lc.?.anchor_pre, ch.pre, ch.n * c.hc * 4);
            }
            const anchor_dump = if (m.dump) |dc| li == dc.anchor_layer and lpass == 0 else false;
            if (anchor_dump) try m.dump.?.grab(e, .anchor_pre, ch.pre, ch.start, ch.n); // L24's pre_lag
            try prompt.attnMixes(e, ch, li);
            if (anchor_dump) try m.dump.?.grab(e, .anchor_h, ch.h, ch.start, ch.n); // L23's output, posted
            if (enter) {
                const x = lc.?;
                const lp = m.loop.?;
                if (anchor_only) {
                    // its one lpass from entry(anchor, anchor), the mix again (non-posted) on what the entry wrote
                    try loop_kernels.entry(&lp.k, e.s, lp.entryFor(1).args(.anchor_only), .anchor_only, ch.h, ch.h, ch.h_alt, c.hidden, c.hidden, c.hc, ch.n, 0, .{ .st = x.est, .z = x.ez });
                    std.mem.swap(u64, &ch.h, &ch.h_alt);
                    try prompt.attnMixes(e, ch, li);
                } else try copyDev(e, x.anchor, ch.h, ch.n * c.hc * c.hidden * 2);
            }
            if (pt) |t| try t.mark(m.stream, .mix_attn);
            const ring = if (lpass > 0) m.ring_view_pass[lpass][li] else m.ring_view[li];
            try prompt.attention(e, ch, &m.view, &shared, li, ring, floor, kv_done != null and kv_done.? == li);
            if (pt) |t| try t.mark(m.stream, .attn);
            try prompt.gather(e, ch, ch.pa, ch.ga);
            if (pt) |t| try t.mark(m.stream, .gather_a);
            try prompt.ffnMixes(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .mix_ffn);
            try prompt.moe(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .moe);
            try prompt.gather(e, ch, ch.pm, ch.gm);
            if (pt) |t| try t.mark(m.stream, .gather_m);
            prompt.endLayer(ch);
            if (m.dump) |dc| if (li == dc.exit_layer and (lpass == 0 or lpass == dc.last_pass)) {
                // dump mode: the exit's posted streams into the capture's own buffer (the post stays pending) and its
                // FFN pre_out: s0 on pass 0, the loop's last pass's before LoopCD
                if (ch.n > dc.post_rows) return error.DumpShape;
                try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, dc.post, e.world, ch.n, c.hidden);
                const last = lpass > 0;
                try dc.grab(e, if (last) .r_h else .s0_h, dc.post, ch.start, ch.n);
                try dc.grab(e, if (last) .r_pre else .s0_pre, ch.pre, ch.start, ch.n);
            };
            // the core's exit (decode's rule, round.stretch): the lpass's output posted into s[lpass]; the next lpass's
            // entry, or after the last LoopCD (omega 0: the post stays pending for L36's mix)
            if (lc) |x| if (T > 1 and li + 1 == m.loop.?.core_hi) {
                const lp = m.loop.?;
                const rows = ch.n;
                const last = lpass + 1 == T;
                if (!last or lp.s.omega != 0) {
                    try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, x.s[lpass], e.world, rows, c.hidden);
                    ch.pending = false;
                }
                if (!last) {
                    const np = lpass + 1;
                    const sc: loop_kernels.EntryScratch = .{ .st = x.est, .z = x.ez };
                    try loop_kernels.entry(&lp.k, e.s, lp.entryFor(np).args(.full), .full, x.anchor, x.s[lpass], ch.h, c.hidden, c.hidden, c.hc, rows, 0, sc);
                    if (lp.mixer[np]) |mx| if (!mx.zero) try loop_kernels.entryMixer(&lp.k, e.s, mx.args(), ch.h, x.s[lpass], c.hidden, c.hidden, c.hc, rows, 0, sc);
                    try copyDev(e, ch.pre, x.anchor_pre, rows * c.hc * 4);
                    lpass = np;
                    li = lp.core_lo - 1; // (the loop's step makes it core_lo)
                    continue;
                }
                if (lp.s.omega != 0) {
                    const ref = if (lp.s.cd_ref == .first) x.s[0] else x.s[lpass - 1];
                    try loop_kernels.loopCd(&lp.k, e.s, x.s[lpass], ref, c.hidden, lp.s.omega, c.hidden, c.hc, rows, 0, ch.h);
                }
            };
        }
        if (lc) |x| x.on = false;
        // think_only: the decoder chunk's base rings of the core copied into every lpass ring of the slot (lpass-0 K/V
        // where a later looped round reads them)
        if (m.thinkOnly() and m.rings_pass.len > 1) {
            const core = loopCore(m);
            for (m.ring_view_pass[1..]) |view| for (core[0]..core[1]) |l| try copyDev(e, view[l], m.ring_view[l], e.ringBytes());
        }
        try prompt.head(e, ch);
        if (pt) |t| try t.mark(m.stream, .head);
        if (m.dr) |*dr| {
            // its taps (the tap layers side by side) into the slot's drafter rings
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
        // no synchronize: the next chunk's host steps (its first Engram layer's hashing, table reads and decode, ~0.14 s
        // at 2,048 rows) run while this chunk's kernels do; readers of the results (the prompt's logits) synchronize.
        // The profile (--profile 2) times a chunk to its end, so it alone waits.
        if (pt) |t| {
            try m.synchronize();
            try t.finish();
        }
        return true;
    }

    /// The loop's device copies in the stream's order.
    fn copyDev(e: *const prompt.Engine, dst: u64, src: u64, bytes: usize) !void {
        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.s.handle), "cuMemcpyDtoDAsync");
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn promptLogits(m: *const Model) u64 {
        return m.ch.head_g;
    }

    /// One round over every stream's window (rows.windows, each with its stream's slot and extent), then each window
    /// whose stream drafts has its rows' taps absorbed into its slot's drafter rings at its positions (the served
    /// eager absorb: rows past the ones the round keeps sit where the drafter never reads, and the next window
    /// overwrites them). absorb[i]: window i's stream drafts.
    pub fn verify(m: *Model, rows: round.Rows, absorb: []const bool) !void {
        const e = &m.eng;
        if (m.prof) try m.synchronize(); // (the GPU idle, so the issue time shows whether the host keeps it fed)
        const t0 = m.now();
        try round.forward(e, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.pool_cap, null, if (m.graphs) |*g| g else null);
        if (m.prof) {
            m.t_enqueue = m.now() - t0;
            try m.synchronize();
            m.t_forward = m.now() - t0;
            if (m.timer) |t| try t.finish();
            if (m.rd.clk != 0) {
                var h: [1 + 2 * round.Round.max_clocks]u64 = undefined;
                const d = m.ctx.d;
                try d.check(d.api.cuMemcpyDtoH_v2(&h, m.rd.clk, h.len * 8), "cuMemcpyDtoH");
                const n = @min(h[0], round.Round.max_clocks);
                for (1..n) |i| {
                    const tag = h[2 + 2 * i] & 0xff;
                    m.clk_ph[tag] += h[1 + 2 * i] -% h[1 + 2 * (i - 1)];
                    m.clk_cnt[tag] += 1;
                }
                m.clk_rounds += 1;
            }
        }
        const t1 = m.now();
        if (m.dr) |*dr| {
            const wins = rows.windows orelse return error.BadRound;
            var items: [max_streams]draft.Item = undefined;
            var n: usize = 0;
            for (wins, absorb) |win, yes| {
                if (!yes) continue;
                items[n] = .{ .slot = @intCast(rows.slots.?[win.row]), .taps = m.rd.taps + win.row * dr.taps_w * 2, .n = win.n, .start = @intCast(rows.pos[win.row]) };
                n += 1;
            }
            if (n > 0) try dr.absorbMany(e, &m.ch, &m.dpool.?, items[0..n]);
        }
        try m.synchronize();
        if (m.prof) m.t_absorb = m.now() - t1;
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn useClock(m: *Model, marks: u8) !void {
        m.rd.clk_marks = marks == 1 or marks == 3;
        // TF_DS_CLOCK_RATIO: the compress ratio whose layers mode 3 times (2 unless set)
        const r: u8 = if (std.c.getenv("TF_DS_CLOCK_RATIO")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 2 else 2;
        m.rd.clk_ratio = if (marks == 3) r else null;
        m.rd.clk_layers = marks == 2 or marks == 3;
        if (m.rd.clk == 0) m.rd.clk = try m.arena.take((1 + 2 * round.Round.max_clocks) * 8);
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn usePhaseTimer(m: *Model) !void {
        if (m.timer != null) return;
        const t = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(t);
        t.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.timer = t;
        const pt = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(pt);
        pt.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.ptimer = pt;
        m.rd.timer = t;
    }

    /// The monotonic clock (ns).
    pub fn now(m: *const Model) u64 {
        return @intCast(std.Io.Timestamp.now(m.io, .awake).nanoseconds);
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    /// The round's greedy tokens, R rows (the device's argmax of the round's logits, as sampling.argmax), on the host.
    pub fn roundArgmax(m: *Model, R: usize) ![]const u32 {
        const d = m.ctx.d;
        try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax);
        try m.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(&m.amax_host, m.amax, R * 4), "cuMemcpyDtoH");
        return m.amax_host[0..R];
    }

    pub fn roundLogits(m: *Model, R: usize) ![]const f32 {
        const d = m.ctx.d;
        try m.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(m.logits.ptr, m.rd.logits, R * m.vocab * 4), "cuMemcpyDtoH");
        return m.logits[0 .. R * m.vocab];
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn promptLogitsHost(m: *Model) ![]const f32 {
        const d = m.ctx.d;
        try m.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(m.logits.ptr, m.ch.head_g, m.vocab * 4), "cuMemcpyDtoH");
        return m.logits[0..m.vocab];
    }

    /// The drafter's batched pass for N streams: each one's pending token at position q0 in its slot (its rings hold
    /// its positions below q0), `steps` drafts each (the drafter's drafts and confidences on the host).
    pub fn pass(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize) !void {
        if (m.dr == null) return error.NoDrafter;
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        for (q0, slots) |q, s| pool.absorbed[@intCast(s)] = @intCast(q);
        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, null);
    }
};
