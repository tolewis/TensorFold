//! RadixArk/Qwen4-35B-A3B-Dflash2 (z-lab DFlash2DraftModel) as the FlashNext XPU drafter (`--drafter`, XPU_DRAFTER).
//!
//! The target's taps (by default the mean of the four mHC streams after layers 19, 23, 27, 31 and 35) feed the
//! context: fc, hidden_norm, then each layer's k_proj (k_norm, RoPE at the token's position) and v_proj into a
//! per-stream ring of `window` positions. A proposal runs the anchor and the mask rows through the drafter's layers
//! against that ring, the target's own LM head, the top 16 of each row and the candidate selector's greedy walk.
//! Every drafter matrix runs as MLX affine Q4-G32 in the 16-column DPAS tile layout (quantized on the host at load);
//! the norms, the conv base kernels and the selector codebooks stay BF16.
const std = @import("std");
const core = @import("core");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const ddtree = @import("xpu_ddtree.zig");
const host_pool = @import("host_pool.zig");
pub const config = @import("xpu_dflash2_config.zig");
pub const shortlist = @import("xpu_df2_shortlist.zig");

const Dev = ld.Dev;
const Q4 = ld.Q4;
const off = ld.off;
pub const DConfig = config.DConfig;

/// The shape fn_dflash2.cl is built for (DConfig.check refuses another).
pub const hidden: usize = 2048;
pub const kv_width: usize = 256; // kv_heads x head_dim: one K or V row of a token
pub const qkv_width: usize = 2560; // q 2048 | k 256 | v 256
pub const q_heads: usize = 16;
pub const max_block: usize = 16;
/// Maximum concurrent async DFlash-2 proposal slots in one batched `draftFn` submission (`XPU_DF2_ASYNC=1`).
pub const max_async_slots: usize = 32;
/// fn_df2_attend: keys a work-group, floats a (row, head, chunk) partial.
pub const attend_chunk: usize = 128;
pub const part_floats: usize = 136;
/// fn_df2_topk16_stage1: work-groups a row and the most logits one holds in local memory.
pub const topk_groups: usize = 32;
pub const topk_slice: usize = 8192;
pub const top_k: usize = 16;
pub const max_merge_sources: usize = 16;

// ---------------------------------------------------------------------------------------------------------------
// BF16 and the host quantizer.

pub fn bfVal(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// f32 to BF16 bits, rounding to nearest even (a NaN stays a quiet NaN).
pub fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn rbf(f: f32) f32 {
    return bfVal(toBf(f));
}

/// Clipping factors the quantizer tries on a group's [min, max] range; the least squared error wins.
const shrink = [_]f32{ 1.0, 0.96, 0.92, 0.88, 0.84, 0.80 };

/// One group of 32 to MLX affine 4-bit: element i is nibble i % 8 of word i / 8, value q * scale + bias.
pub fn quantGroup(x: *const [32]f32, words: *[4]u32) struct { s: u16, b: u16 } {
    var lo = x[0];
    var hi = x[0];
    for (x[1..]) |v| {
        lo = @min(lo, v);
        hi = @max(hi, v);
    }
    var best_err = std.math.inf(f32);
    var best_s: u16 = 0;
    var best_b: u16 = toBf(lo);
    for (shrink) |f| {
        const mid = 0.5 * (lo + hi);
        const half = 0.5 * (hi - lo) * f;
        const s_bits = toBf(2.0 * half / 15.0);
        const b_bits = toBf(mid - half);
        const s = bfVal(s_bits);
        const b = bfVal(b_bits);
        var err: f32 = 0;
        for (x) |v| {
            const d = @as(f32, @floatFromInt(level(v, s, b))) * s + b - v;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_s = s_bits;
            best_b = b_bits;
        }
        if (hi == lo) break;
    }
    const s = bfVal(best_s);
    const b = bfVal(best_b);
    words.* = @splat(0);
    for (x, 0..) |v, i| words[i / 8] |= @as(u32, level(v, s, b)) << @intCast(4 * (i % 8));
    return .{ .s = best_s, .b = best_b };
}

fn level(v: f32, s: f32, b: f32) u4 {
    if (!(s > 0)) return 0;
    return @intFromFloat(std.math.clamp(@round((v - b) / s), 0, 15));
}

/// Element `i` of MLX Q4 row `row` (`k` columns): q * scale + bias as the kernels compute it.
pub fn dequant(w: []const u32, s: []const u16, b: []const u16, k: usize, row: usize, i: usize) f32 {
    const q: f32 = @floatFromInt((w[(row * k + i) / 8] >> @intCast(4 * (i % 8))) & 15);
    const g = (row * k + i) / 32;
    return q * bfVal(s[g]) + bfVal(b[g]);
}

/// BF16 rows [n, k] (little-endian bytes) to MLX Q4-G32: w [n, k / 8] u32, scales and biases [n, k / 32] bf16.
pub const QuantJob = struct {
    src: []const u8,
    k: usize,
    w: []u32,
    s: []u16,
    b: []u16,
    n: usize,
    per: usize,

    pub fn rows(j: *const QuantJob, lo: usize, hi: usize) void {
        const groups = j.k / 32;
        var x: [32]f32 = undefined;
        for (lo..hi) |row| for (0..groups) |g| {
            const at = (row * j.k + g * 32) * 2;
            for (&x, 0..) |*v, i| v.* = bfVal(std.mem.readInt(u16, j.src[at + 2 * i ..][0..2], .little));
            const gi = row * groups + g;
            const r = quantGroup(&x, j.w[gi * 4 ..][0..4]);
            j.s[gi] = r.s;
            j.b[gi] = r.b;
        };
    }

    fn part(ctx: *const anyopaque, idx: usize) anyerror!void {
        const j: *const QuantJob = @ptrCast(@alignCast(ctx));
        const lo = @min(j.n, idx * j.per);
        j.rows(lo, @min(j.n, lo + j.per));
    }
};

pub fn quantize(pool: ?*host_pool.Pool, src: []const u8, n: usize, k: usize, w: []u32, s: []u16, b: []u16) !void {
    if (k % 32 != 0 or src.len != n * k * 2 or w.len != n * k / 8 or s.len != n * k / 32 or b.len != s.len) return error.UnexpectedTensor;
    const parts: usize = if (pool != null and n >= 256) @min(host_pool.max_parts, n / 64) else 1;
    const job: QuantJob = .{ .src = src, .k = k, .w = w, .s = s, .b = b, .n = n, .per = (n + parts - 1) / parts };
    if (parts > 1) try pool.?.run(parts, .{ .ctx = &job, .run = QuantJob.part }) else job.rows(0, n);
}

/// Output rows [lo, lo + len) of a tile-packed Q4 matrix (`lo` a multiple of 16): a view at byte offsets.
pub fn rowView(q: Q4, lo: usize, len: usize) Q4 {
    std.debug.assert(lo % 16 == 0 and lo + len <= q.n);
    const at = viewOffsets(q.k, lo);
    return .{ .w = off(q.w.?, at.w), .s = off(q.s.?, at.sb), .b = off(q.b.?, at.sb), .n = len, .k = q.k };
}

/// Byte offsets of output row `lo` (a multiple of 16) in the [ceil(n / 16), k / 32, 4, 16] tile layout.
pub fn viewOffsets(k: usize, lo: usize) struct { w: usize, sb: usize } {
    const groups = k / 32;
    return .{ .w = (lo / 16) * groups * 64 * 4, .sb = (lo / 16) * groups * 16 * 2 };
}

// ---------------------------------------------------------------------------------------------------------------
// Context cursors.

/// The positions a stream's ring holds: [from, end), of which a proposal reads the last window - 1.
pub const Cursor = struct {
    from: usize = 0,
    end: usize = 0,

    /// The first row of an `n`-row pass at `pos0` worth absorbing: rows below `skip_below` (a prompt's rows older
    /// than its last window) and rows the same pass would overwrite in a `ring`-row ring are left out.
    pub fn firstRow(pos0: usize, n: usize, skip_below: usize, ring: usize) usize {
        const keep = @max(skip_below, (pos0 + n) -| ring);
        return @min(n, keep -| pos0);
    }

    /// Rows [pos0 + lo, pos0 + n) were absorbed: a gap (or a rewind before `from`) restarts the context there.
    pub fn absorbed(c: *Cursor, pos0: usize, n: usize, lo: usize) void {
        const p = pos0 + lo;
        if (p > c.end or p < c.from) c.from = p;
        c.end = pos0 + n;
    }

    /// The anchor row's first live context position when the block starts at `committed`.
    pub fn first(c: Cursor, committed: usize, window: usize) usize {
        return @max(c.from, committed -| (window - 1));
    }
};

/// A stream's drafter state: the K/V ring of every layer, the taps of an open verify window and the cursors.
pub const SeqState = struct {
    ring: ?*anyopaque = null, // [layers, 2 (K, V), ring, 256] bf16
    vtaps: ?*anyopaque = null, // [max_verify_rows, ntaps, 2048] bf16
    cur: Cursor = .{},
    widen: shortlist.WidenTracker = .{},
};

// ---------------------------------------------------------------------------------------------------------------
// The device drafter.

pub const Layer = struct {
    in_ln: *anyopaque, // [2048] bf16
    post_ln: *anyopaque,
    q_norm: *anyopaque, // [128] bf16
    k_norm: *anyopaque,
    a_base: *anyopaque, // attention_conv.base_kernel [2, 2, 2048] bf16
    m_base: *anyopaque, // mlp_conv.base_kernel
    qkv: Q4, // [2560, 2048]: q | k | v
    kv: Q4, // rows 2048 .. 2560 of qkv: the context's k | v
    o: Q4, // [2048, 2048]
    gate_up: Q4, // [2 * inter, 2048]: gate | up
    down: Q4, // [2048, inter]
    a_dyn: Q4, // attention_conv.kernel_projection [512, 2048]
    m_dyn: Q4, // mlp_conv.kernel_projection
};

pub const Drafter = struct {
    cfg: DConfig,
    tap_mixed: bool,
    ring: usize,
    chunk_cap: usize,
    vocab: usize,
    weight_bytes: usize,
    fc: Q4, // [2048, ntaps * 2048]
    hp: Q4, // candidate_selector.hidden_projection [256, 2048]
    hidden_norm: *anyopaque,
    norm: *anyopaque,
    pcb: *anyopaque, // predecessor_codebook [vocab, 256] bf16
    scb: *anyopaque, // successor_codebook
    inv_freq: *anyopaque, // [64] f32
    layers: [config.max_layers]Layer = undefined,
    // scratch
    taps: *anyopaque, // [chunk_cap, ntaps, 2048] bf16: the taps of an in-place pass and of verifyMulti
    ctx_a: *anyopaque, // [chunk_cap, 2048] bf16
    ctx_b: *anyopaque,
    ctx_kv: *anyopaque, // [chunk_cap, 512] bf16
    x: *anyopaque, // [16, 2048] bf16: the residual
    h: *anyopaque,
    h2: *anyopaque,
    ao: *anyopaque,
    o: *anyopaque,
    dyn: *anyopaque, // [16, 512] bf16
    qkv: *anyopaque, // [16, 2560] bf16
    qb: *anyopaque, // [16, 2048] bf16
    kb: *anyopaque, // [16, 256] bf16
    vb: *anyopaque,
    gu: *anyopaque, // [16, 2 * inter] bf16
    act: *anyopaque, // [16, inter] bf16
    part: *anyopaque, // [16, 16, chunks, 136] f32
    logits: *anyopaque, // [block - 1, vocab] bf16
    logits_tail: *anyopaque, // [max_block, shortlist.tail_rows] bf16 (WP-K11b TP=1 shortlist tail)
    pv: *anyopaque, // [block - 1, 32, 16] f32
    pi: *anyopaque, // [block - 1, 32, 16] i32
    tv: *anyopaque, // [block - 1, 16] f32
    ti: *anyopaque, // [block - 1, 16] i32
    merge_v: *anyopaque, // [max_merge_sources, max_block, 16] f32 (WP-K11b shortlist / TP top-16 merge)
    merge_i: *anyopaque, // [max_merge_sources, max_block, 16] i32
    hid: *anyopaque, // [block - 1, 256] bf16
    out_id: *anyopaque, // [16] i32
    out_p: *anyopaque, // [16] f32
    host_id: []i32 = &.{},
    host_p: []f32 = &.{},
    // XPU_MULTISLOT=1 batched propose: stream i's drafts and probabilities at [i * max_block ..] (pinned)
    host_id_ms: []i32 = &.{},
    host_p_ms: []f32 = &.{},
    /// Rows of a prompt below this position are not absorbed (Engine.prefillSpan: the prompt's last window).
    skip_below: usize = 0,
    shortlist_enabled: bool = false,
    tp_topk_enabled: bool = false,
    xmx_attn_enabled: bool = false,
    async_enabled: bool = false,

    /// Loads `dir` (config.json, model.safetensors) onto `d` for a target of `target_layers` layers, `dims` hidden
    /// and `vocab` tokens. Every matrix is quantized to Q4-G32 on the host.
    /// `peer_h` (TP > 1): the residual stream `h`, whose draft rows the other ranks copy over P2P, is uncompressed.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, pool: ?*host_pool.Pool, d: *Dev, dir: []const u8, dims: usize, target_layers: usize, vocab: usize, chunk_cap: usize, tap_mixed: bool, peer_h: bool) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        const cfg = try DConfig.parse(gpa, text);
        if (cfg.hidden != dims) return error.DrafterHiddenMismatch;
        if (cfg.vocab != vocab or cfg.mask_id >= vocab) return error.DrafterVocabMismatch;
        if ((vocab + topk_groups - 1) / topk_groups > topk_slice) return error.DrafterVocabMismatch;
        // a tap is read right after the next layer's attention readout, so the last target layer cannot be one
        for (cfg.tapList()) |t| if (t + 1 >= target_layers) return error.DrafterTapOutOfRange;
        try d.loadDFlash2();

        const st_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(st_path);
        var file = try core.safetensors.File.open(gpa, io, st_path);
        defer {
            file.release(gpa);
            file.close(io);
        }
        const before = d.allocated;
        const inv = invFreq(cfg.theta);
        var l: Loader = .{ .gpa = gpa, .pool = pool, .d = d, .file = &file };

        const df = try gpa.create(Drafter);
        errdefer gpa.destroy(df);
        const inter = cfg.inter;
        df.* = .{
            .cfg = cfg,
            .tap_mixed = tap_mixed,
            .ring = cfg.window,
            .chunk_cap = chunk_cap,
            .vocab = vocab,
            .weight_bytes = 0,
            .fc = try l.q4(&.{"fc.weight"}, &.{hidden}, cfg.ntaps * hidden),
            .hp = try l.q4(&.{"candidate_selector.hidden_projection.weight"}, &.{cfg.sel_rank}, hidden),
            .hidden_norm = try l.raw("hidden_norm.weight", &.{hidden}),
            .norm = try l.raw("norm.weight", &.{hidden}),
            .pcb = try l.raw("candidate_selector.predecessor_codebook", &.{ vocab, cfg.sel_rank }),
            .scb = try l.raw("candidate_selector.successor_codebook", &.{ vocab, cfg.sel_rank }),
            .inv_freq = try d.upload(std.mem.sliceAsBytes(&inv)),
            .taps = undefined,
            .ctx_a = undefined,
            .ctx_b = undefined,
            .ctx_kv = undefined,
            .x = undefined,
            .h = undefined,
            .h2 = undefined,
            .ao = undefined,
            .o = undefined,
            .dyn = undefined,
            .qkv = undefined,
            .qb = undefined,
            .kb = undefined,
            .vb = undefined,
            .gu = undefined,
            .act = undefined,
            .part = undefined,
            .logits = undefined,
            .logits_tail = undefined,
            .pv = undefined,
            .pi = undefined,
            .tv = undefined,
            .ti = undefined,
            .merge_v = undefined,
            .merge_i = undefined,
            .hid = undefined,
            .out_id = undefined,
            .out_p = undefined,
        };
        for (0..cfg.layers) |i| {
            var nb: [8][96]u8 = undefined;
            const p = struct {
                fn name(buf: *[96]u8, li: usize, leaf: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, leaf });
                }
            }.name;
            const qkv = try l.q4(&.{
                try p(&nb[0], i, "self_attn.q_proj.weight"),
                try p(&nb[1], i, "self_attn.k_proj.weight"),
                try p(&nb[2], i, "self_attn.v_proj.weight"),
            }, &.{ hidden, kv_width, kv_width }, hidden);
            df.layers[i] = .{
                .in_ln = try l.raw(try p(&nb[3], i, "input_layernorm.weight"), &.{hidden}),
                .post_ln = try l.raw(try p(&nb[4], i, "post_attention_layernorm.weight"), &.{hidden}),
                .q_norm = try l.raw(try p(&nb[5], i, "self_attn.q_norm.weight"), &.{cfg.head_dim}),
                .k_norm = try l.raw(try p(&nb[6], i, "self_attn.k_norm.weight"), &.{cfg.head_dim}),
                .a_base = try l.raw(try p(&nb[0], i, "attention_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden }),
                .m_base = try l.raw(try p(&nb[1], i, "mlp_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden }),
                .qkv = qkv,
                .kv = rowView(qkv, hidden, 2 * kv_width),
                .o = try l.q4(&.{try p(&nb[2], i, "self_attn.o_proj.weight")}, &.{hidden}, hidden),
                .gate_up = try l.q4(&.{
                    try p(&nb[3], i, "mlp.gate_proj.weight"),
                    try p(&nb[4], i, "mlp.up_proj.weight"),
                }, &.{ inter, inter }, hidden),
                .down = try l.q4(&.{try p(&nb[5], i, "mlp.down_proj.weight")}, &.{hidden}, inter),
                .a_dyn = try l.q4(&.{try p(&nb[6], i, "attention_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden),
                .m_dyn = try l.q4(&.{try p(&nb[7], i, "mlp_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden),
            };
        }
        df.weight_bytes = d.allocated - before;

        const rows = max_block;
        const draft_rows = cfg.block - 1;
        df.taps = try d.allocZero(chunk_cap * cfg.ntaps * hidden * 2);
        df.ctx_a = try d.allocZero(chunk_cap * hidden * 2);
        df.ctx_b = try d.allocZero(chunk_cap * hidden * 2);
        df.ctx_kv = try d.allocZero(chunk_cap * 2 * kv_width * 2);
        df.x = try d.allocZero(rows * hidden * 2);
        df.h = if (peer_h) try d.allocZeroPeer(rows * hidden * 2) else try d.allocZero(rows * hidden * 2);
        df.h2 = try d.allocZero(rows * hidden * 2);
        df.ao = try d.allocZero(rows * hidden * 2);
        df.o = try d.allocZero(rows * hidden * 2);
        df.dyn = try d.allocZero(rows * cfg.dynWidth() * 2);
        df.qkv = try d.allocZero(rows * qkv_width * 2);
        df.qb = try d.allocZero(rows * hidden * 2);
        df.kb = try d.allocZero(rows * kv_width * 2);
        df.vb = try d.allocZero(rows * kv_width * 2);
        df.gu = try d.allocZero(rows * 2 * inter * 2);
        df.act = try d.allocZero(rows * inter * 2);
        df.part = try d.allocZero(rows * q_heads * df.maxChunks() * part_floats * 4);
        df.logits = try d.allocZero(draft_rows * vocab * 2);
        df.logits_tail = try d.allocZero(rows * shortlist.tail_rows * 2);
        df.pv = try d.allocZero(draft_rows * topk_groups * top_k * 4);
        df.pi = try d.allocZero(draft_rows * topk_groups * top_k * 4);
        df.tv = try d.allocZero(draft_rows * top_k * 4);
        df.ti = try d.allocZero(draft_rows * top_k * 4);
        df.merge_v = try d.allocZero(max_merge_sources * rows * top_k * 4);
        df.merge_i = try d.allocZero(max_merge_sources * rows * top_k * 4);
        df.hid = try d.allocZero(draft_rows * cfg.sel_rank * 2);
        df.out_id = try d.allocZero(max_block * 4);
        df.out_p = try d.allocZero(max_block * 4);
        d.dropStaging();
        return df;
    }

    /// Partial chunks of the longest key stream: window - 1 context keys and a full block.
    pub fn maxChunks(df: *const Drafter) usize {
        return (df.cfg.window - 1 + max_block + attend_chunk - 1) / attend_chunk;
    }

    /// A stream's drafter bytes (the ring and the verify window's taps).
    pub fn seqBytes(df: *const Drafter) usize {
        return df.ringBytes() + df.vtapsBytes();
    }

    pub fn ringBytes(df: *const Drafter) usize {
        return df.cfg.layers * 2 * df.ring * kv_width * 2;
    }

    fn vtapsBytes(df: *const Drafter) usize {
        return ld.max_verify_rows * df.cfg.ntaps * hidden * 2;
    }

    fn ringK(df: *const Drafter, ss: *const SeqState, l: usize) *anyopaque {
        return off(ss.ring.?, (2 * l) * df.ring * kv_width * 2);
    }

    fn ringV(df: *const Drafter, ss: *const SeqState, l: usize) *anyopaque {
        return off(ss.ring.?, (2 * l + 1) * df.ring * kv_width * 2);
    }

    pub fn initSeq(df: *const Drafter, d: *Dev, ss: *SeqState) !void {
        ss.* = .{ .ring = try d.allocZero(df.ringBytes()), .vtaps = try d.allocZero(df.vtapsBytes()) };
    }

    pub fn freeSeq(df: *const Drafter, d: *Dev, ss: *SeqState) void {
        if (ss.ring) |p| d.freeBuf(p, df.ringBytes());
        if (ss.vtaps) |p| d.freeBuf(p, df.vtapsBytes());
        ss.* = .{};
    }

    /// No context: the cursors restart and the ring holds zeros.
    pub fn resetSeq(df: *const Drafter, d: *Dev, ss: *SeqState) !void {
        try d.zeroBuf(ss.ring.?, df.ringBytes());
        ss.cur = .{};
        ss.widen.reset();
    }

    pub fn isNarrow(df: *const Drafter, ss: *const SeqState) bool {
        return df.shortlist_enabled and !ss.widen.widened and df.vocab == shortlist.vocab_qwen4;
    }

    pub fn mergeSourceV(df: *const Drafter, src: usize) *anyopaque {
        return off(df.merge_v, src * max_block * top_k * 4);
    }

    pub fn mergeSourceI(df: *const Drafter, src: usize) *anyopaque {
        return off(df.merge_i, src * max_block * top_k * 4);
    }

    /// The target slot for the tap read right after layer `l`'s attention readout (tap layer l - 1), if any.
    pub fn tapSlotForNextLayer(df: *const Drafter, l: usize) ?usize {
        for (df.cfg.tapList(), 0..) |t, i| if (t + 1 == l) return i;
        return null;
    }

    /// Slot `tap` of `taps` for rows [row0, rows) of a pass: the mean of H's four streams, or a copy of `mixed`.
    pub fn captureTap(df: *const Drafter, d: *Dev, h: *anyopaque, mixed: *anyopaque, taps: *anyopaque, rows: usize, tap: usize, row0: usize) !void {
        if (row0 >= rows) return;
        const k = d.kf_df2.?;
        const grid: ze.GroupCount = .{ .x = @intCast(rows - row0), .y = hidden / 256 };
        const args = .{ taps, @as(i32, @intCast(tap)), @as(i32, @intCast(df.cfg.ntaps)), @as(i32, @intCast(row0)) };
        if (df.tap_mixed) try d.launch(k.tap_copy, grid, .{mixed} ++ args) else try d.launch(k.tap_hc_mean, grid, .{h} ++ args);
    }

    /// XPU_TP_SP_HC: copies `count` pre-averaged BF16 rows from `src` ([count, 2048]) into `taps` starting at `dst_row0`.
    pub fn captureTapCopied(df: *const Drafter, d: *Dev, src: *anyopaque, taps: *anyopaque, count: usize, tap: usize, dst_row0: usize) !void {
        if (count == 0) return;
        const k = d.kf_df2.?;
        const grid: ze.GroupCount = .{ .x = @intCast(count), .y = hidden / 256 };
        const dst = ld.off(taps, dst_row0 * df.cfg.ntaps * hidden * 2);
        try d.launch(k.tap_copy, grid, .{ src, dst, @as(i32, @intCast(tap)), @as(i32, @intCast(df.cfg.ntaps)), @as(i32, 0) });
    }

    /// The context K/V of pass rows [0, n) at `pos0` (taps [n, ntaps, 2048]) into the stream's ring. Launches only.
    pub fn absorb(df: *Drafter, d: *Dev, ss: *SeqState, taps: *anyopaque, pos0: usize, n: usize, skip_below: usize) !void {
        const lo = Cursor.firstRow(pos0, n, skip_below, df.ring);
        const m = n - lo;
        if (m > 0) {
            if (m > df.chunk_cap) return error.WindowTooWide;
            const k = d.kf_df2.?;
            const eps: f32 = @floatCast(df.cfg.eps);
            const tw = df.cfg.ntaps * hidden * 2;
            try ops.linearBf16(d, df.fc, off(taps, lo * tw), df.ctx_a, m);
            try d.launch(k.rmsnorm, .{ .x = @intCast(m) }, .{ df.ctx_a, df.hidden_norm, df.ctx_b, eps });
            for (0..df.cfg.layers) |l| {
                const lw = &df.layers[l];
                try ops.linearBf16(d, lw.kv, df.ctx_b, df.ctx_kv, m);
                try d.launch(k.ctx_kv, .{ .x = @intCast(m), .y = @intCast(df.cfg.kv_heads) }, .{
                    df.ctx_kv, lw.k_norm, df.inv_freq, df.ringK(ss, l), df.ringV(ss, l), @as(i32, @intCast(pos0 + lo)), @as(i32, @intCast(df.ring)), eps,
                });
            }
        }
        ss.cur.absorbed(pos0, n, lo);
    }

    /// Whether `fn_df2_block_attn_xmx` applies for this block (`XPU_DF2_XMX_ATTN=1`, rows <= 8, 2 KV / 16 Q heads).
    pub fn useXmxAttn(df: *const Drafter, rows: usize) bool {
        return df.xmx_attn_enabled and rows > 0 and rows <= 8 and df.cfg.kv_heads == 2 and q_heads == 16;
    }

    /// Up to `want` (at most block - 1) greedy drafts after `anchor` at position `committed`, with the target's embed
    /// `ew` and full-vocabulary LM head `head` (TP=1): none when the ring does not end at `committed`.
    pub fn propose(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, head: Q4, anchor: u32, committed: usize, want: usize, out: []u32, probs: []f64) !usize {
        const nd = try df.proposeSubmit(d, ss, ew, head, anchor, committed, @min(want, @min(out.len, probs.len)), 0);
        if (nd == 0) return 0;
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// Non-blocking TP=1 proposal submission (`XPU_DF2_ASYNC=1`): queues embed -> trunk -> LM head -> top-16 ->
    /// `fn_df2_walk` -> D2H copy into pinned host slot `slot` (`< max_async_slots`), with ZERO `d.sync()`.
    /// Caller must synchronize `d` before calling `proposeCollect(slot, nd, out, probs)`.
    pub fn proposeSubmit(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, head: Q4, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
        if (head.n != df.vocab or slot >= max_async_slots) return 0;
        const nd = try df.proposeHidden(d, ss, ew, anchor, committed, want);
        if (nd == 0) return 0;
        if (df.isNarrow(ss)) {
            try df.proposeShortlistTp1Topk(d, head, nd);
            try df.proposeSelector(d, nd);
            try df.proposeWalkSubmit(d, anchor, nd, slot);
            return nd;
        }
        try ops.linearBf16(d, head, df.drafts(), df.logits, nd);
        try df.proposeSelector(d, nd);
        try df.proposeFinishSubmit(d, anchor, nd, slot);
        return nd;
    }

    /// Pure host collection after GPU sync for a proposal submitted into `slot`.
    pub fn proposeCollect(df: *const Drafter, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
        const base = slot * max_block;
        for (0..nd) |i| {
            out[i] = @intCast(df.host_id[base + i]);
            probs[i] = df.host_p[base + i];
        }
        return nd;
    }

    /// WP-K11b TP=1 shortlist: projects `[0, 98304)` and `[248000, 248320)` in-place via `rowView`,
    /// runs offset-aware `topk_1_off` + `topk_2` on each slice, and merges into `df.tv` / `df.ti`.
    pub fn proposeShortlistTp1Topk(df: *Drafter, d: *Dev, head: Q4, nd: usize) !void {
        const c = df.cfg;
        const k = d.kf_df2.?;
        const ndu: u32 = @intCast(nd);
        const mult: f32 = @floatCast(c.out_mult);
        const softcap: f32 = @floatCast(c.softcap);
        const head_slice = rowView(head, 0, shortlist.head_rows);
        try ops.linearBf16(d, head_slice, df.drafts(), df.logits, nd);
        try d.launch(k.topk_1_off, .{ .x = topk_groups, .y = ndu }, .{
            df.logits, @as(i32, @intCast(shortlist.head_rows)), @as(i32, 0), mult, softcap, df.pv, df.pi,
        });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(0), df.mergeSourceI(0) });

        const tail_slice = rowView(head, shortlist.tail_lo, shortlist.tail_rows);
        try ops.linearBf16(d, tail_slice, df.drafts(), df.logits_tail, nd);
        try d.launch(k.topk_1_off, .{ .x = topk_groups, .y = ndu }, .{
            df.logits_tail, @as(i32, @intCast(shortlist.tail_rows)), @as(i32, @intCast(shortlist.tail_lo)), mult, softcap, df.pv, df.pi,
        });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(1), df.mergeSourceI(1) });

        try d.launch(k.topk_merge, .{ .x = ndu }, .{
            df.merge_v, df.merge_i, @as(i32, 2), @as(i32, @intCast(max_block)), df.tv, df.ti,
        });
    }

    /// The final-norm hidden rows of drafts 1 .. nd (rows 1 .. nd of `h`, [nd, 2048] bf16).
    pub fn drafts(df: *const Drafter) *anyopaque {
        return off(df.h, hidden * 2);
    }

    /// Queues the drafter's embed and layers for up to `want` (at most block - 1) drafts after `anchor` at `committed`
    /// and returns the draft count `nd`: the last layer leaves the final-norm rows in `drafts()`. 0 (nothing queued)
    /// when the ring does not end at `committed`.
    pub fn proposeHidden(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, anchor: u32, committed: usize, want: usize) !usize {
        const c = df.cfg;
        const nd = @min(want, c.block - 1);
        if (nd == 0 or ss.cur.end != committed) return 0;
        // causal: a row sees no later row, so only rows 0 .. nd run
        const rows = if (c.causal) nd + 1 else c.block;
        const k = d.kf_df2.?;
        const eps: f32 = @floatCast(c.eps);
        const ri: u32 = @intCast(rows);
        const span: u32 = hidden / 256;
        const anchor_i: i32 = @intCast(anchor);
        const mask_i: i32 = @intCast(c.mask_id);
        const first = ss.cur.first(committed, c.window);
        const at: i32 = @intCast(committed);
        const use_xmx = df.useXmxAttn(rows);
        const xmx_ints = .{ at, @as(i32, @intCast(first)), at, @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intCast(rows)), @as(i32, @intFromBool(c.causal)) };
        if (d.kf_df2_fast) |kf| {
            if (ew.dense) {
                try d.launch(kf.embed_norm_bf16, .{ .x = ri }, .{ ew.w, df.layers[0].in_ln, df.x, df.h, anchor_i, mask_i, eps });
            } else {
                try d.launch(kf.embed_norm_q4, .{ .x = ri }, .{ ew.w, ew.s.?, ew.b.?, df.layers[0].in_ln, df.x, df.h, anchor_i, mask_i, eps });
            }
            const nk = committed - first + rows;
            const fast_span: usize = if (nk <= 256) 256 else attend_chunk;
            const fast_chunks = @max(@as(usize, 1), (nk + fast_span - 1) / fast_span);
            const fast_attend_ints = .{ at, @as(i32, @intCast(first)), at, @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intCast(rows)), @as(i32, @intFromBool(c.causal)), @as(i32, @intCast(fast_chunks)), @as(i32, @intCast(fast_span)) };
            for (0..c.layers) |l| {
                const lw = &df.layers[l];
                const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln else df.norm;
                try d.launch(kf.cproj_conv0, .{ .x = 8 }, .{ lw.a_dyn.w, lw.a_dyn.s, lw.a_dyn.b, df.h, lw.a_base, df.dyn, df.h2, @as(i32, @intCast(rows)) });
                try ops.linearBf16(d, lw.qkv, df.h2, df.qkv, rows);
                try d.launch(k.block_qkv, .{ .x = ri, .y = @intCast(q_heads + c.kv_heads) }, .{ df.qkv, lw.q_norm, lw.k_norm, df.inv_freq, df.qb, df.kb, df.vb, at, eps });
                if (use_xmx) {
                    try d.launch(k.block_attn_xmx, .{ .x = @intCast(c.kv_heads) }, .{ df.qb, df.kb, df.vb, df.ringK(ss, l), df.ringV(ss, l), df.ao } ++ xmx_ints);
                } else {
                    try d.launch(kf.attend_fast, .{ .x = @intCast(c.kv_heads), .y = ri, .z = @intCast(fast_chunks) }, .{ df.qb, df.kb, df.vb, df.ringK(ss, l), df.ringV(ss, l), df.ao, df.part } ++ fast_attend_ints);
                    if (fast_chunks > 1) try d.launch(k.attend_merge, .{ .x = q_heads, .y = ri }, .{ df.part, df.ao, @as(i32, @intCast(fast_chunks)) });
                }
                try ops.linearBf16(d, lw.o, df.ao, df.o, rows);
                try d.launch(kf.conv_res_norm, .{ .x = ri }, .{ df.o, df.dyn, lw.a_base, df.x, lw.post_ln, df.h, eps });
                try d.launch(kf.cproj_conv0, .{ .x = 8 }, .{ lw.m_dyn.w, lw.m_dyn.s, lw.m_dyn.b, df.h, lw.m_base, df.dyn, df.h2, @as(i32, @intCast(rows)) });
                try ops.linearBf16(d, lw.gate_up, df.h2, df.gu, rows);
                try d.launch(k.silu_mul, .{ .x = ri, .y = @intCast(c.inter / 256) }, .{ df.gu, df.act, @as(i32, @intCast(c.inter)) });
                try ops.linearBf16(d, lw.down, df.act, df.o, rows);
                try d.launch(kf.conv_res_norm, .{ .x = ri }, .{ df.o, df.dyn, lw.m_base, df.x, next_norm, df.h, eps });
            }
            return nd;
        }
        if (ew.dense) {
            try d.launch(k.embed_bf16, .{ .x = ri, .y = span }, .{ ew.w, df.x, anchor_i, mask_i });
        } else {
            try d.launch(k.embed_q4, .{ .x = ri, .y = span }, .{ ew.w, ew.s.?, ew.b.?, df.x, anchor_i, mask_i });
        }
        try d.launch(k.rmsnorm, .{ .x = ri }, .{ df.x, df.layers[0].in_ln, df.h, eps });

        const chunks = (committed - first + rows + attend_chunk - 1) / attend_chunk;
        const attend_ints = .{ at, @as(i32, @intCast(first)), at, @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intCast(rows)), @as(i32, @intFromBool(c.causal)), @as(i32, @intCast(chunks)) };
        for (0..c.layers) |l| {
            const lw = &df.layers[l];
            const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln else df.norm;
            // attention: conv prepare, q/k/v, attention, o, conv finish, residual
            try ops.linearBf16(d, lw.a_dyn, df.h, df.dyn, rows);
            try d.launch(k.conv, .{ .x = ri }, .{ df.h, df.dyn, lw.a_base, df.h2, @as(i32, 0) });
            try ops.linearBf16(d, lw.qkv, df.h2, df.qkv, rows);
            try d.launch(k.block_qkv, .{ .x = ri, .y = @intCast(q_heads + c.kv_heads) }, .{ df.qkv, lw.q_norm, lw.k_norm, df.inv_freq, df.qb, df.kb, df.vb, at, eps });
            if (use_xmx) {
                try d.launch(k.block_attn_xmx, .{ .x = @intCast(c.kv_heads) }, .{ df.qb, df.kb, df.vb, df.ringK(ss, l), df.ringV(ss, l), df.ao } ++ xmx_ints);
            } else {
                try d.launch(k.attend, .{ .x = @intCast(c.kv_heads), .y = ri, .z = @intCast(chunks) }, .{ df.qb, df.kb, df.vb, df.ringK(ss, l), df.ringV(ss, l), df.part } ++ attend_ints);
                try d.launch(k.attend_merge, .{ .x = q_heads, .y = ri }, .{ df.part, df.ao, @as(i32, @intCast(chunks)) });
            }
            try ops.linearBf16(d, lw.o, df.ao, df.o, rows);
            try d.launch(k.conv, .{ .x = ri }, .{ df.o, df.dyn, lw.a_base, df.h2, @as(i32, 1) });
            try d.launch(k.add_rmsnorm, .{ .x = ri }, .{ df.x, df.h2, lw.post_ln, df.h, eps });
            // MLP: conv prepare, gate | up, SiLU product, down, conv finish, residual (then the next layer's norm)
            try ops.linearBf16(d, lw.m_dyn, df.h, df.dyn, rows);
            try d.launch(k.conv, .{ .x = ri }, .{ df.h, df.dyn, lw.m_base, df.h2, @as(i32, 0) });
            try ops.linearBf16(d, lw.gate_up, df.h2, df.gu, rows);
            try d.launch(k.silu_mul, .{ .x = ri, .y = @intCast(c.inter / 256) }, .{ df.gu, df.act, @as(i32, @intCast(c.inter)) });
            try ops.linearBf16(d, lw.down, df.act, df.o, rows);
            try d.launch(k.conv, .{ .x = ri }, .{ df.o, df.dyn, lw.m_base, df.h2, @as(i32, 1) });
            try d.launch(k.add_rmsnorm, .{ .x = ri }, .{ df.x, df.h2, next_norm, df.h, eps });
        }
        return nd;
    }

    /// Queues the candidate selector's hidden projection of the `nd` draft rows (reads `drafts()` only).
    pub fn proposeSelector(df: *Drafter, d: *Dev, nd: usize) !void {
        try ops.linearBf16(d, df.hp, df.drafts(), df.hid, nd);
    }

    /// Non-blocking walk + D2H copy into pinned host `slot` (NO `d.sync()`).
    pub fn proposeWalkSubmit(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const k = d.kf_df2.?;
        const base = slot * max_block;
        try d.launch(k.walk, .{ .x = 1 }, .{ df.tv, df.ti, df.hid, df.pcb, df.scb, @as(i32, @intCast(anchor)), @as(i32, @intCast(nd)), @as(i32, @intCast(df.vocab)), df.out_id, df.out_p });
        try d.copy(df.host_id[base..].ptr, df.out_id, nd * 4);
        try d.copy(df.host_p[base..].ptr, df.out_p, nd * 4);
    }

    /// XPU_MULTISLOT=1: `proposeWalkFromTopk` without the host wait: the walk, then the drafts and probabilities
    /// copied into stream `slot`'s pinned outputs. The drafter's scratch is reused by the next stream's work, which
    /// the in-order list runs after these copies. `readSlot` takes them after the caller's one wait.
    pub fn proposeWalkSubmitSlot(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const k = d.kf_df2.?;
        try d.launch(k.walk, .{ .x = 1 }, .{ df.tv, df.ti, df.hid, df.pcb, df.scb, @as(i32, @intCast(anchor)), @as(i32, @intCast(nd)), @as(i32, @intCast(df.vocab)), df.out_id, df.out_p });
        try d.copy(df.host_id_ms[slot * max_block ..].ptr, df.out_id, nd * 4);
        try d.copy(df.host_p_ms[slot * max_block ..].ptr, df.out_p, nd * 4);
    }

    /// XPU_MULTISLOT=1: `proposeFinish` without the host wait (the top 16 of each row, then proposeWalkSubmitSlot).
    pub fn proposeFinishSubmitSlot(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const c = df.cfg;
        const k = d.kf_df2.?;
        const ndu: u32 = @intCast(nd);
        try d.launch(k.topk_1, .{ .x = topk_groups, .y = ndu }, .{ df.logits, @as(i32, @intCast(df.vocab)), @as(f32, @floatCast(c.out_mult)), @as(f32, @floatCast(c.softcap)), df.pv, df.pi });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.tv, df.ti });
        try df.proposeWalkSubmitSlot(d, anchor, nd, slot);
    }

    /// XPU_MULTISLOT=1, TP=1: `propose` of one stream of a batch into pinned slot `slot`, no host wait. Returns `nd`.
    pub fn proposeSubmitSlot(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, head: Q4, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
        if (head.n != df.vocab) return 0;
        const nd = try df.proposeHidden(d, ss, ew, anchor, committed, @min(want, max_block - 1));
        if (nd == 0) return 0;
        if (df.isNarrow(ss)) {
            try df.proposeShortlistTp1Topk(d, head, nd);
            try df.proposeSelector(d, nd);
            try df.proposeWalkSubmitSlot(d, anchor, nd, slot);
            return nd;
        }
        try ops.linearBf16(d, head, df.drafts(), df.logits, nd);
        try df.proposeSelector(d, nd);
        try df.proposeFinishSubmitSlot(d, anchor, nd, slot);
        return nd;
    }

    /// Stream `slot`'s `nd` drafts and probabilities of a batched propose (after the host wait).
    pub fn readSlot(df: *const Drafter, slot: usize, nd: usize, out: []u32, probs: []f64) void {
        for (0..nd) |i| {
            out[i] = @intCast(df.host_id_ms[slot * max_block + i]);
            probs[i] = df.host_p_ms[slot * max_block + i];
        }
    }

    /// Non-blocking top-16 + walk + D2H copy into pinned host `slot` (NO `d.sync()`).
    pub fn proposeFinishSubmit(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const c = df.cfg;
        const k = d.kf_df2.?;
        const ndu: u32 = @intCast(nd);
        try d.launch(k.topk_1, .{ .x = topk_groups, .y = ndu }, .{ df.logits, @as(i32, @intCast(df.vocab)), @as(f32, @floatCast(c.out_mult)), @as(f32, @floatCast(c.softcap)), df.pv, df.pi });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.tv, df.ti });
        try df.proposeWalkSubmit(d, anchor, nd, slot);
    }

    /// With `df.tv` / `df.ti` already populated (`[nd, 16]`) and the selector's projection queued:
    /// runs `fn_df2_walk` and reads back drafts and probabilities (syncs `d`).
    pub fn proposeWalkFromTopk(df: *Drafter, d: *Dev, anchor: u32, nd: usize, out: []u32, probs: []f64) !usize {
        try df.proposeWalkSubmit(d, anchor, nd, 0);
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// With the full-vocabulary logits of the `nd` draft rows in `logits` and the selector's projection queued:
    /// the top 16 of each row, the selector's walk, and the drafts and their probabilities read back (syncs `d`).
    pub fn proposeFinish(df: *Drafter, d: *Dev, anchor: u32, nd: usize, out: []u32, probs: []f64) !usize {
        try df.proposeFinishSubmit(d, anchor, nd, 0);
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// XPU_DDTREE=1: with `df.tv` / `df.ti` already populated (`[nd, 16]`), runs `fn_df2_lattice`, reads `[nd, 16]`
    /// `ti` and `[nd, 16, 16]` `scores` back to host, and builds the best-first DDTree on CPU.
    pub fn proposeTreeFromTopk(
        df: *Drafter,
        d: *Dev,
        anchor: u32,
        nd: usize,
        tree_scores: *anyopaque,
        params: ddtree.WalkParams,
    ) !ddtree.WalkResult {
        const kd = d.kf_ddtree.?;
        const ndu: u32 = @intCast(nd);
        try d.launch(kd.df2_lattice, .{ .x = ndu, .y = ddtree.topk }, .{
            df.tv, df.ti, df.hid, df.pcb, df.scb, @as(i32, @intCast(anchor)), @as(i32, @intCast(nd)), @as(i32, @intCast(df.vocab)), tree_scores,
        });
        var cand_ids: [ddtree.max_lattice_depth * ddtree.topk]i32 = @splat(-1);
        var scores: [ddtree.max_lattice_depth * ddtree.topk * ddtree.topk]f32 = @splat(-std.math.inf(f32));
        try d.copy(&cand_ids, df.ti, nd * ddtree.topk * @sizeOf(i32));
        try d.copy(&scores, tree_scores, nd * ddtree.topk * ddtree.topk * @sizeOf(f32));
        try d.sync();
        var wp = params;
        wp.n_draft = nd;
        wp.vocab_limit = @intCast(df.vocab);
        return ddtree.buildDdTree(cand_ids[0 .. nd * ddtree.topk], scores[0 .. nd * ddtree.topk * ddtree.topk], wp);
    }

    /// XPU_DDTREE=1: runs `topk_1` + `topk_2` + `fn_df2_lattice`, reads `[nd, 16]` `ti` and `[nd, 16, 16]` `scores`
    /// back to host, and builds the best-first DDTree on CPU.
    pub fn proposeFinishTree(
        df: *Drafter,
        d: *Dev,
        anchor: u32,
        nd: usize,
        tree_scores: *anyopaque,
        params: ddtree.WalkParams,
    ) !ddtree.WalkResult {
        const c = df.cfg;
        const k = d.kf_df2.?;
        const ndu: u32 = @intCast(nd);
        try d.launch(k.topk_1, .{ .x = topk_groups, .y = ndu }, .{ df.logits, @as(i32, @intCast(df.vocab)), @as(f32, @floatCast(c.out_mult)), @as(f32, @floatCast(c.softcap)), df.pv, df.pi });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.tv, df.ti });
        return df.proposeTreeFromTopk(d, anchor, nd, tree_scores, params);
    }
};

/// TP > 1 drafting: the drafter runs on rank 0, every rank projects the draft rows on its contiguous LM-head slice
/// of `vocab / tp` rows, and rank 0 gathers the slices into the [nd, vocab] logits. Refuses a vocabulary that does
/// not split evenly and a block whose draft rows exceed the `max_verify_rows` rows of each rank's shard buffer.
pub fn tpCheck(vocab: usize, tp: usize, block: usize) !void {
    if (tp == 0 or vocab % tp != 0) return error.DrafterVocabSplit;
    if (block < 2 or block - 1 > ld.max_verify_rows or block > max_block) return error.DrafterBlockTooWide;
}

/// Byte offsets of one gather copy: row `row` of rank `src_rk`'s [rows, vp] bf16 shard into the [rows, vocab] logits.
pub const ShardCopy = struct { dst: usize, src: usize, len: usize };

pub fn shardCopy(row: usize, src_rk: usize, vocab: usize, vp: usize) ShardCopy {
    return .{ .dst = (row * vocab + src_rk * vp) * 2, .src = row * vp * 2, .len = vp * 2 };
}

/// RoPE inverse frequencies of a 128-wide head (HF default rope): 1 / theta^(2i / 128), i < 64.
pub fn invFreq(theta: f64) [64]f32 {
    var inv: [64]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / 128.0));
    return inv;
}

const Loader = struct {
    gpa: std.mem.Allocator,
    pool: ?*host_pool.Pool,
    d: *Dev,
    file: *const core.safetensors.File,

    fn bf16(l: *Loader, name: []const u8, shape: []const usize) ![]const u8 {
        const t = l.file.get(name) orelse {
            std.log.err("dflash2 drafter: {s} is missing", .{name});
            return error.MissingTensor;
        };
        if (!t.is(.bf16, shape)) {
            std.log.err("dflash2 drafter: {s} is not BF16 {any}", .{ name, shape });
            return error.UnexpectedTensor;
        }
        return t.bytes;
    }

    fn raw(l: *Loader, name: []const u8, shape: []const usize) !*anyopaque {
        return l.d.upload(try l.bf16(name, shape));
    }

    /// The named [rows[i], k] BF16 matrices stacked by rows, quantized and tile-packed as one Q4 matrix.
    fn q4(l: *Loader, names: []const []const u8, rows: []const usize, k: usize) !Q4 {
        var n: usize = 0;
        for (rows) |r| n += r;
        const w = try l.gpa.alloc(u32, n * k / 8);
        defer l.gpa.free(w);
        const s = try l.gpa.alloc(u16, n * k / 32);
        defer l.gpa.free(s);
        const b = try l.gpa.alloc(u16, n * k / 32);
        defer l.gpa.free(b);
        var at: usize = 0;
        for (names, rows) |name, r| {
            const src = try l.bf16(name, &.{ r, k });
            try quantize(l.pool, src, r, k, w[at * k / 8 ..][0 .. r * k / 8], s[at * k / 32 ..][0 .. r * k / 32], b[at * k / 32 ..][0 .. r * k / 32]);
            at += r;
        }
        return ld.packAndUploadQ4(l.gpa, l.pool, l.d, std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(s), std.mem.sliceAsBytes(b), n, k);
    }
};
