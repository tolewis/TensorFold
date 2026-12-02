//! Inkling 2 Mini DFlash 2 on the XPU backend: the block drafter of incoai/Inkling-2-Mini-DFlash2 (Apache 2.0) for the
//! shared lane rounds, beside DSpark (`dspark.zig`), which stays the fallback. Committed target features feed a
//! five-layer block of eight rows (the pending token and seven masks) in one pass; the 16 best logits of each row and a
//! rank-256 pair score trace one chain, drawn with the target's own keyed rule so a draft and the target's later draw
//! meet on the same noise. Every step queues on the target's stream, which the drafter waits for before it reads.
const std = @import("std");
const xpu = @import("xpu");
const rt = xpu.rt;
const lanes = @import("lanes");
const images = @import("inkling2_xpu_images");
const gpu_rule = lanes.gpu_rule;
const Model = @import("model.zig").Model;
const dense_kernels = @import("dense.zig");
const dense_q8 = @import("dense_q8.zig");
const dense_nvfp4 = @import("dense_nvfp4.zig");
const glue = @import("glue.zig");
const ds = @import("dspark_kernels.zig");
const k = @import("dflash2_kernels.zig");
const fk = @import("dflash2_fast_kernels.zig");
const weight_loader = @import("dflash2_weights.zig");
const state = @import("dflash2_state.zig");
const head_lazy = @import("head_lazy.zig");
const proxy4 = @import("proxy4.zig");
pub const loader = weight_loader;

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = k.Ref;
const hidden = state.hidden;
const topk = k.topk;
const mask_token: u32 = 200056;
extern "c" fn fflush(stream: ?*std.c.FILE) c_int;

fn at(buf: xpu.DeviceBuffer, off: usize) Ref {
    return if (buf.ptr) |p| @ptrFromInt(@intFromPtr(p) + off) else null;
}
fn offset(p: Ref, off: usize) Ref {
    return @ptrFromInt(@intFromPtr(p.?) + off);
}
fn r(t: weight_loader.Tensor) Ref {
    return t.buf.ptr;
}
fn bf(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// A pseudo-random token id for the fuzz switch: a splitmix-style mix of the seed, the position and the step, so a run
/// repeats exactly.
fn fuzzId(seed: u64, position: u64, step: usize) u32 {
    var x = seed ^ (position *% 0x9E3779B97F4A7C15) ^ (@as(u64, @intCast(step)) *% 0xBF58476D1CE4E5B9);
    x ^= x >> 33;
    x *%= 0xFF51AFD7ED558CCD;
    x ^= x >> 33;
    x *%= 0xC4CEB9FE1A85EC53;
    x ^= x >> 33;
    return @intCast(x % weight_loader.valid_vocabulary);
}

/// Encodes `n` host rows of `k` bf16 values to q8.zig's blocks on the card: codes, then the scales after `n * k` bytes.
fn uploadQ8Rows(dev: *rt.Runtime, gpa: std.mem.Allocator, host: []const u16, n: usize, width: usize) !rt.Buffer {
    const q8 = @import("q8.zig");
    const chunk: usize = 4096;
    var buf = try dev.alloc(q8.bytes(n, width));
    errdefer buf.free();
    const codes = try gpa.alloc(u8, chunk * width);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u16, chunk * (width / q8.block));
    defer gpa.free(scales);
    var row: usize = 0;
    while (row < n) {
        const m = @min(chunk, n - row);
        q8.encodeRows(host[row * width ..][0 .. m * width], m, width, codes[0 .. m * width], scales[0 .. m * (width / q8.block)]);
        const code_base = @intFromPtr(buf.ptr.?) + row * width;
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(code_base), .len = m * width }, codes[0 .. m * width]);
        const base = @intFromPtr(buf.ptr.?) + q8.scaleOffset(n, width) + row * (width / q8.block) * 2;
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(base), .len = m * (width / q8.block) * 2 }, std.mem.sliceAsBytes(scales[0 .. m * (width / q8.block)]));
        try dev.sync();
        row += m;
    }
    return buf;
}

/// WP-3A (TF_DFLASH2_PROXY4=1): encodes `n` host rows of `k` bf16 values to proxy4.zig's block-32 4-bit proxy on the
/// card: the code plane then the scales, the layout head_lazy.cl's proxy loop reads.
fn uploadProxy4Rows(dev: *rt.Runtime, gpa: std.mem.Allocator, host: []const u16, n: usize, width: usize) !rt.Buffer {
    const chunk: usize = 4096;
    var buf = try dev.alloc(proxy4.bytes(n, width));
    errdefer buf.free();
    const codes = try gpa.alloc(u8, chunk * (width / 2));
    defer gpa.free(codes);
    const scales = try gpa.alloc(u16, chunk * (width / proxy4.block));
    defer gpa.free(scales);
    var row: usize = 0;
    while (row < n) {
        const m = @min(chunk, n - row);
        proxy4.encodeRows(host[row * width ..][0 .. m * width], m, width, codes[0 .. m * (width / 2)], scales[0 .. m * (width / proxy4.block)]);
        const code_base = @intFromPtr(buf.ptr.?) + row * (width / 2);
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(code_base), .len = m * (width / 2) }, codes[0 .. m * (width / 2)]);
        const base = @intFromPtr(buf.ptr.?) + proxy4.scaleOffset(n, width) + row * (width / proxy4.block) * 2;
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(base), .len = m * (width / proxy4.block) * 2 }, std.mem.sliceAsBytes(scales[0 .. m * (width / proxy4.block)]));
        try dev.sync();
        row += m;
    }
    return buf;
}

/// DPAS-tiled 4-bit proxy of `n` host rows of `width` bf16 values for XMX DPAS batched draft head.
fn uploadProxy4DpasRows(dev: *rt.Runtime, gpa: std.mem.Allocator, host: []const u16, n: usize, width: usize) !rt.Buffer {
    const chunk_rows: usize = 4096; // 256 tiles of 16 rows
    const nb = width / proxy4.block;
    var buf = try dev.alloc(proxy4.dpasBytes(n, width));
    errdefer buf.free();
    const codes = try gpa.alloc(u8, chunk_rows * (width / 2));
    defer gpa.free(codes);
    const scales = try gpa.alloc(u16, chunk_rows * nb);
    defer gpa.free(scales);
    var row: usize = 0;
    while (row < n) {
        const m = @min(chunk_rows, n - row);
        const tiles = proxy4.dpasTiles(m);
        const cbytes = tiles * 16 * (width / 2);
        const sbytes = tiles * 16 * nb * 2;
        proxy4.encodeDpasTiles(host[row * width ..][0 .. m * width], m, width, codes[0..cbytes], scales[0 .. tiles * 16 * nb]);
        const t0 = row / 16;
        const code_base = @intFromPtr(buf.ptr.?) + t0 * 16 * (width / 2);
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(code_base), .len = cbytes }, codes[0..cbytes]);
        const scale_base = @intFromPtr(buf.ptr.?) + proxy4.dpasScaleOffset(n, width) + t0 * 16 * nb * 2;
        try dev.upload(.{ .rt = dev, .ptr = @ptrFromInt(scale_base), .len = sbytes }, std.mem.sliceAsBytes(scales[0 .. tiles * 16 * nb]));
        try dev.sync();
        row += m;
    }
    return buf;
}

/// WP-3A (TF_DFLASH2_ROUND_MS): eight positive comma-separated floats, the round costs of 1 to 8 window rows.
pub fn parseRoundMs(text: []const u8, out: *[8]f32) bool {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |tok| {
        if (n >= 8) return false;
        const v = std.fmt.parseFloat(f32, std.mem.trim(u8, tok, " \t")) catch return false;
        if (!(v > 0) or !std.math.isFinite(v)) return false;
        out[n] = v;
        n += 1;
    }
    return n == 8;
}

/// Multi-row cost curve (`TF_DFLASH2_SHARED_COSTS=w1:ms1,w2:ms2,...`, up to 32 points, width 1..64, positive ms).
pub fn parseCostCurve(text: []const u8, out: *[32]lanes.config.Cost) usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |tok| {
        if (n >= out.len) return 0;
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) return 0;
        const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse return 0;
        const w = std.fmt.parseInt(u32, std.mem.trim(u8, trimmed[0..colon], " \t"), 10) catch return 0;
        const ms = std.fmt.parseFloat(f64, std.mem.trim(u8, trimmed[colon + 1 ..], " \t")) catch return 0;
        if (w == 0 or w > 64 or !(ms > 0) or !std.math.isFinite(ms)) return 0;
        out[n] = .{ .width = w, .ms = ms };
        n += 1;
    }
    return n;
}

/// Where a drafted round's drafter time goes (`TF_DFLASH2_TIMES=1` logs a line every 50 holds).
const Times = struct {
    on: bool = false,
    /// `TF_DFLASH2_TIMES=2`: wait after the layers and after the head, so each section's device time is measured.
    split: bool = false,
    holds: u64 = 0,
    holds_split: u64 = 0,
    layers: u64 = 0,
    head: u64 = 0,
    selector: u64 = 0,
    launches: u64 = 0,
    absorbs: u64 = 0,
    absorb: u64 = 0,
    block: u64 = 0,
    download: u64 = 0,
    chain: u64 = 0,
};

/// The noise rows of the block: the target's embedding table rows through its embedding norm (what the drafter was
/// trained on: raw rows draft almost nothing, 1.02 tokens a round against 4.6 offline), or the raw rows (`TF_DFLASH2_EMBED=raw`).
const EmbedMode = enum { raw, normed };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    ctx: *const xpu.Context,
    stream: xpu.Stream,
    weights: weight_loader.Loaded,
    module: xpu.Module,
    kernels: k.Kernels,
    spark_module: xpu.Module,
    spark: ds.Kernels,
    scratch: state.Scratch,
    /// A split rank keeps only its vocabulary slice of the target's unembedding. The block's base head reads every row,
    /// so the drafter holds the full matrix itself when the target's is a slice. The DFlash 2 file has no unembedding;
    /// the rows come from the target checkpoint.
    unembed: ?rt.Buffer = null,
    /// The same rows re-encoded to q8.zig's Q8_0 blocks when `TF_DFLASH2_Q8=1`: the draft head then runs the target's q8
    /// head, which reads about half the bytes of the bf16 table. Drafts only change speed, so the rounding cannot change
    /// an output; it can change acceptance.
    unembed_q8: ?rt.Buffer = null,
    /// The draft head's vocabulary: `TF_DFLASH2_VOCAB=N` keeps the first N rows of the unembedding, so a round reads
    /// N rows a position instead of every row. Drafts only change speed, so a smaller head cannot change an output.
    vocab: u32 = state.vocabulary,
    /// WP-3A (TF_DFLASH2_PROXY4=1): the block-32 4-bit proxy of the unembedding the fused draft head reads. It is the
    /// target's own proxy when that one covers every row (borrowed, never freed here), else the drafter's copy.
    unembed_q4: ?Ref = null,
    /// Whether `unembed_q4` is this drafter's allocation (freed in `deinit`).
    unembed_q4_owned: bool = false,
    /// True when `unembed_q4` is stored in DPAS tile-16 layout (`tf_ink2_draft_head_q4_dpas_batch`).
    unembed_q4_dpas: bool = false,
    /// WP-3A: the `head_lazy` image's kernels for the fused proxy draft head, loaded only with the switch.
    lazy_module: ?xpu.Module = null,
    lazy_kernels: ?head_lazy.Kernels = null,
    /// WP-4A2 (TF_DFLASH2_FAST=1): the `dflash2_fast` image, loaded only with the switch. Null keeps every main kernel.
    fast_module: ?xpu.Module = null,
    fast: ?fk.Kernels = null,
    /// The real token id of a kept column when the head covers only the top N rows of the unembedding.
    index: ?[]u32 = null,
    capacity: usize = 1,
    contexts: std.AutoHashMapUnmanaged(*Stream, state.Lane) = .empty,
    host_ids: [state.max_batch + 1]u32 = @splat(mask_token),
    top_v: []f32,
    top_i: []i32,
    sel: []u16,
    embed_mode: EmbedMode = .normed,
    /// `TF_DFLASH2_FUSE=0` keeps one launch a projection, for an A/B against the fused ones.
    fuse: bool = true,
    /// `TF_DFLASH2_HEADCHECK=1`: the block's bf16 base head keeps its own table too, and one hold compares the two
    /// heads' top lists (a diagnostic, off by default).
    head_check: bool = false,
    head_checked: bool = false,
    /// `TF_DFLASH2_FUZZ=<seed>`: every proposed token is replaced by a pseudo-random id, so acceptance is near 0. The
    /// output must still equal plain decode; a difference means the verify's rollback misses state.
    fuzz: ?u64 = null,
    /// The most drafts a round may ask (block length minus one); `TF_DFLASH2_DEPTH=1..7` sets it for measurement.
    /// Three drafts (a four-row window): the paired 40k/125k sweep of 2026-11-25 (same prompts each length, per prompt)
    /// puts the best at four rows at 125k (82.3 tok/s, 40.2 ms a round) and at four or six rows at 40k (82.6/92.7);
    /// eight rows costs 41.1 ms at 40k and 59.1 ms at 125k for no more tokens a round than six.
    depth_cap: u32 = 3,
    /// `TF_DFLASH2_FORCE=1`: seven drafts every round. Unset keeps the scheduler. Code wins, chat loses (2026-11-24).
    force: bool = false,
    /// `TF_DFLASH2_PRICE=0`: omit built-in window_costs so shared rounds are not throttled by the 968102c8a table.
    price: bool = true,
    /// `TF_DFLASH2_PLAIN_GUARD=0`: disable plain-round competition guard.
    plain_guard: bool = true,
    /// `TF_DFLASH2_BATCHED=0`: disable batched shared absorb+hold calls (default on).
    batched: bool = true,
    /// `TF_DFLASH2_CHANCES=1`: report calibrated landing probabilities for held drafts (`chancesFn`).
    chances_on: bool = false,
    /// `TF_DFLASH2_CHANCES_SHARED=1`: report calibrated chances on shared multi-stream rounds too.
    chances_shared: bool = false,
    /// `TF_DFLASH2_CONFIDENCE=<0..1>`: confidence floor for verifying drafts (implies chances + chances_shared).
    confidence: ?f64 = null,
    /// Empirical landing calibration table (greedy vs sampled, 16 half-nat bins) matching CUDA mini_dflash.
    landing: lanes.draft_tree.Landing = .{},
    /// WP-3A (TF_DFLASH2_ROUND_MS / TF_DFLASH2_SHARED_COSTS): the round costs the depth rule prices by window rows.
    round_costs: [32]lanes.config.Cost = defaultRoundCosts(),
    round_costs_len: usize = round_ms.len,
    /// `TF_DFLASH2_FULL=1`: draw all seven positions of every block (the rest are not offered), and log how often each matches.
    full: bool = false,
    times: Times = .{},
    /// Diagnostic trace (`TF_DFLASH2_TRACE=file`): every absorb and the first blocks' intermediates, for replay against a reference.
    trace: ?*std.c.FILE = null,
    trace_blocks: u32 = 0,
    trace_absorbs: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const Model, drafter_dir: []const u8, target_dir: []const u8) !*Drafter {
        const ctx = target.ctx orelse return error.Inkling2NoKernels;
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const stream = target.r.stream(ctx);
        var weights = try weight_loader.load(gpa, io, ctx, stream, drafter_dir);
        errdefer weights.deinit();
        // The fold reads the full unembedding. A split rank keeps only its vocab slice on the device, so the full rows
        // come from the target checkpoint file (the DFlash 2 drafter file does not hold the unembedding).
        const full: usize = weight_loader.vocabulary * weight_loader.hidden;
        var own_unembed: ?rt.Buffer = null;
        errdefer if (own_unembed) |*b| b.free();
        var own_unembed_q8: ?rt.Buffer = null;
        errdefer if (own_unembed_q8) |*b| b.free();
        var own_unembed_q4: ?rt.Buffer = null;
        errdefer if (own_unembed_q4) |*b| b.free();
        const q8_head = if (std.c.getenv("TF_DFLASH2_Q8")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        // WP-3A (TF_DFLASH2_PROXY4=1): the fused 4-bit draft head. On one GPU the target's own proxy already covers every
        // row, so the drafter borrows it (no copy, no load, and `deinit` does not free it); a split placement, a target
        // without one, or a smaller vocabulary makes the drafter's own copy.
        const proxy4_head = if (std.c.getenv("TF_DFLASH2_PROXY4")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const proxy4_dpas = proxy4_head and (if (std.c.getenv("TF_DFLASH2_PROXY4_DPAS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true);
        const head_check = q8_head and std.c.getenv("TF_DFLASH2_HEADCHECK") != null;
        var d_index: ?[]u32 = null;
        errdefer if (d_index) |ix| gpa.free(ix);
        var d_vocab: u32 = state.vocabulary;
        const want: usize = if (std.c.getenv("TF_DFLASH2_VOCAB")) |v| std.math.clamp(std.fmt.parseInt(usize, std.mem.span(v), 10) catch weight_loader.vocabulary, 256, weight_loader.vocabulary) else weight_loader.vocabulary;
        var borrow_q4: ?Ref = null;
        if (proxy4_head and !proxy4_dpas and !target.options.place.split() and target.weights.unembed_q4 != null and want >= weight_loader.vocabulary) {
            borrow_q4 = target.weights.unembed_q4.?.buf.ptr;
            d_vocab = state.vocabulary;
        }
        if (target.weights.unembed.bytes / 2 != full or want < weight_loader.vocabulary or q8_head or (proxy4_head and borrow_q4 == null)) {
            const host = try gpa.alloc(u16, full);
            defer gpa.free(host);
            var ldr = try xpu.loader.Loader.init(gpa, target.r, target_dir);
            defer ldr.deinit();
            const inf = try ldr.info("model.llm.unembed.weight");
            try xpu.loader.readExact(inf.fd, std.mem.sliceAsBytes(host), inf.off);
            if (want >= weight_loader.vocabulary) {
                if (proxy4_head and borrow_q4 == null) {
                    // the same rows the target's proxy holds: 200,058 of the checkpoint's 201,024
                    own_unembed_q4 = if (proxy4_dpas)
                        try uploadProxy4DpasRows(target.r, gpa, host[0 .. state.vocabulary * weight_loader.hidden], state.vocabulary, weight_loader.hidden)
                    else
                        try uploadProxy4Rows(target.r, gpa, host[0 .. state.vocabulary * weight_loader.hidden], state.vocabulary, weight_loader.hidden);
                    d_vocab = state.vocabulary;
                } else if (proxy4_head) {
                    // borrowed: no copy
                } else if (q8_head) {
                    // The block's head reads `state.vocabulary` rows (200,058), not the codebook's padded 201,024.
                    own_unembed_q8 = try uploadQ8Rows(target.r, gpa, host[0 .. state.vocabulary * weight_loader.hidden], state.vocabulary, weight_loader.hidden);
                    if (head_check) {
                        own_unembed = try target.r.alloc(full * 2);
                        try target.r.upload(.{ .rt = target.r, .ptr = own_unembed.?.ptr, .len = full * 2 }, std.mem.sliceAsBytes(host));
                        try target.r.sync();
                    }
                } else {
                    own_unembed = try target.r.alloc(full * 2);
                    try target.r.upload(.{ .rt = target.r, .ptr = own_unembed.?.ptr, .len = full * 2 }, std.mem.sliceAsBytes(host));
                    try target.r.sync();
                }
            }
            // `TF_DFLASH2_VOCAB=N`: keep the N rows with the largest norm, a stand-in for frequency, and remember their
            // ids so a kept column maps back to its real token. Drafts only change speed, so this cannot change output.
            if (want < weight_loader.vocabulary) {
                const hidden_n = weight_loader.hidden;
                const norms = try gpa.alloc(f32, weight_loader.vocabulary);
                defer gpa.free(norms);
                for (0..weight_loader.vocabulary) |ri| {
                    var n: f64 = 0;
                    const row = host[ri * hidden_n ..][0..hidden_n];
                    for (row) |v| {
                        const f: f32 = @bitCast(@as(u32, v) << 16);
                        n += @as(f64, f) * @as(f64, f);
                    }
                    norms[ri] = @floatCast(n);
                }
                const idx = try gpa.alloc(u32, weight_loader.vocabulary);
                defer gpa.free(idx);
                for (idx, 0..) |*v, i| v.* = @intCast(i);
                const Ctx = struct {
                    n: []const f32,
                    fn less(c: @This(), a: u32, b: u32) bool { return c.n[a] > c.n[b] or (c.n[a] == c.n[b] and a < b); }
                };
                std.mem.sort(u32, idx, Ctx{ .n = norms }, Ctx.less);
                const index = try gpa.alloc(u32, want);
                errdefer gpa.free(index);
                const small = try gpa.alloc(u16, want * hidden_n);
                defer gpa.free(small);
                for (0..want) |i| {
                    index[i] = idx[i];
                    @memcpy(small[i * hidden_n ..][0..hidden_n], host[idx[i] * hidden_n ..][0..hidden_n]);
                }
                const gath = if (proxy4_dpas) try uploadProxy4DpasRows(target.r, gpa, small, want, hidden_n) else if (proxy4_head) try uploadProxy4Rows(target.r, gpa, small, want, hidden_n) else if (q8_head) try uploadQ8Rows(target.r, gpa, small, want, hidden_n) else blk: {
                    const b = try target.r.alloc(want * hidden_n * 2);
                    try target.r.upload(.{ .rt = target.r, .ptr = b.ptr, .len = want * hidden_n * 2 }, std.mem.sliceAsBytes(small));
                    try target.r.sync();
                    break :blk b;
                };
                if (proxy4_head) {
                    if (own_unembed_q4) |*b| b.free();
                    own_unembed_q4 = gath;
                } else if (q8_head) {
                    if (own_unembed_q8) |*b| b.free();
                    own_unembed_q8 = gath;
                } else {
                    if (own_unembed) |*b| b.free();
                    own_unembed = gath;
                }
                d_index = index;
                d_vocab = @intCast(want);
            }
        }
        var module = try xpu.Module.loadNative(ctx, &images.dflash2);
        errdefer module.unload();
        var kernels = try k.Kernels.load(module, false);
        errdefer kernels.deinit();
        var spark_module = try xpu.Module.loadNative(ctx, &images.dspark);
        errdefer spark_module.unload();
        var spark = try ds.Kernels.load(spark_module, false);
        errdefer spark.deinit();
        var lazy_module: ?xpu.Module = null;
        errdefer if (lazy_module) |*lm| lm.unload();
        var lazy_kernels: ?head_lazy.Kernels = null;
        errdefer if (lazy_kernels) |*lk| lk.deinit();
        if (proxy4_head) {
            lazy_module = try xpu.Module.loadNative(ctx, &images.head_lazy);
            lazy_kernels = try head_lazy.Kernels.loadModule(lazy_module.?);
        }
        var fast_module: ?xpu.Module = null;
        errdefer if (fast_module) |*fm| fm.unload();
        var fast: ?fk.Kernels = null;
        errdefer if (fast) |*f| f.deinit();
        if (fk.fromEnv()) {
            fast_module = try xpu.Module.loadNative(ctx, &images.dflash2_fast);
            fast = try fk.Kernels.load(fast_module.?);
        }
        var scratch = try state.Scratch.init(ctx);
        errdefer scratch.deinit();
        const top_v = try gpa.alloc(f32, state.max_draft_rows * state.lists);
        errdefer gpa.free(top_v);
        const top_i = try gpa.alloc(i32, state.max_draft_rows * state.lists);
        errdefer gpa.free(top_i);
        const sel = try gpa.alloc(u16, state.max_draft_rows * state.rank);
        errdefer gpa.free(sel);
        d.* = .{ .gpa = gpa, .target = target, .ctx = ctx, .stream = stream, .weights = weights, .module = module, .kernels = kernels, .spark_module = spark_module, .spark = spark, .scratch = scratch, .top_v = top_v, .top_i = top_i, .sel = sel, .unembed = own_unembed, .unembed_q8 = own_unembed_q8, .index = d_index, .vocab = d_vocab, .head_check = head_check, .unembed_q4 = if (borrow_q4) |q| q else if (own_unembed_q4) |b| b.ptr else null, .unembed_q4_owned = own_unembed_q4 != null, .unembed_q4_dpas = proxy4_dpas and own_unembed_q4 != null, .lazy_module = lazy_module, .lazy_kernels = lazy_kernels, .fast_module = fast_module, .fast = fast };
        d.times = .{ .on = std.c.getenv("TF_DFLASH2_TIMES") != null };
        if (std.c.getenv("TF_DFLASH2_TIMES")) |v| d.times.split = std.mem.eql(u8, std.mem.span(v), "2");
        d.full = std.c.getenv("TF_DFLASH2_FULL") != null;
        if (std.c.getenv("TF_DFLASH2_TRACE")) |path| d.trace = std.c.fopen(path, "wb");
        if (std.c.getenv("TF_DFLASH2_DEPTH")) |v| {
            const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 7;
            d.depth_cap = std.math.clamp(n, 1, 7);
        }
        if (std.c.getenv("TF_DFLASH2_FORCE")) |v| d.force = !std.mem.eql(u8, std.mem.span(v), "0") and std.mem.span(v).len != 0;
        if (std.c.getenv("TF_DFLASH2_PRICE")) |v| d.price = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DFLASH2_PLAIN_GUARD")) |v| d.plain_guard = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DFLASH2_BATCHED")) |v| d.batched = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DFLASH2_CONFIDENCE")) |v| {
            const c = std.fmt.parseFloat(f64, std.mem.trim(u8, std.mem.span(v), " \t")) catch null;
            if (c) |cf| if (std.math.isFinite(cf) and cf >= 0 and cf <= 1) {
                d.confidence = cf;
            };
        }
        d.chances_on = if (std.c.getenv("TF_DFLASH2_CHANCES")) |v|
            std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1'
        else
            d.confidence != null;
        d.chances_shared = if (std.c.getenv("TF_DFLASH2_CHANCES_SHARED")) |v|
            std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1'
        else
            d.confidence != null;
        if (std.c.getenv("TF_DFLASH2_ROUND_MS")) |v| {
            var ms: [8]f32 = undefined;
            if (parseRoundMs(std.mem.span(v), &ms)) {
                for (0..8) |i| d.round_costs[i] = .{ .width = @intCast(i + 1), .ms = @as(f64, ms[i]) };
                d.round_costs_len = 8;
                std.log.info("dflash2: round ms {d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1}", .{ ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7] });
            } else std.log.warn("dflash2: TF_DFLASH2_ROUND_MS needs eight positive comma-separated floats; the built-in costs stay", .{});
        }
        if (std.c.getenv("TF_DFLASH2_SHARED_COSTS")) |v| {
            var pts: [32]lanes.config.Cost = undefined;
            const n = parseCostCurve(std.mem.span(v), &pts);
            if (n > 0) {
                @memcpy(d.round_costs[0..n], pts[0..n]);
                d.round_costs_len = n;
                std.log.info("dflash2: shared cost curve ({d} pts, max width {d}, {d:.1} ms)", .{ n, pts[n - 1].width, pts[n - 1].ms });
            } else std.log.warn("dflash2: invalid TF_DFLASH2_SHARED_COSTS; keeping built-in costs", .{});
        }
        std.log.info("dflash2: depth_cap {d}, {s}, batched {s}, chances {s}, shared {s}, conf {?d:.2}, plain_guard {s}", .{
            d.depth_cap,
            if (d.force) "force" else if (d.price) "priced" else "unpriced",
            if (d.batched) "on" else "off",
            if (d.chances_on) "on" else "off",
            if (d.chances_shared) "on" else "off",
            d.confidence,
            if (d.plain_guard) "on" else "off",
        });
        std.log.info("dflash2: dense weights {s}", .{if (d.weights.weights.fc.q4) "nvfp4 (ngen)" else if (d.weights.weights.fc.dpas) "q8 DPAS tiles" else if (d.weights.weights.fc.q8) "q8" else "bf16"});
        if (d.fast != null) std.log.info("dflash2: fast kernels on (coalesced 8-row attn, fused conv+norm, parallel qk)", .{});
        if (d.unembed_q4 != null) std.log.info("dflash2: draft head 4-bit proxy{s}, {d} rows ({s})", .{ if (d.unembed_q4_dpas) " (XMX DPAS)" else "", d.vocab, if (d.unembed_q4_owned) "this drafter's" else "borrowed from the target" });
        if (std.c.getenv("TF_DFLASH2_EMBED")) |v| {
            if (std.mem.eql(u8, std.mem.span(v), "raw")) d.embed_mode = .raw;
        }
        if (std.c.getenv("TF_DFLASH2_FUSE")) |v| d.fuse = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DFLASH2_FUZZ")) |v| d.fuzz = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 1;
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.stream.synchronize() catch {};
        if (d.trace) |f| _ = std.c.fclose(f);
        var it = d.contexts.valueIterator();
        while (it.next()) |lane| lane.deinit();
        d.contexts.deinit(d.gpa);
        d.gpa.free(d.sel);
        d.gpa.free(d.top_i);
        if (d.index) |ix| d.gpa.free(ix);
        d.gpa.free(d.top_v);
        if (d.unembed) |*b| b.free();
        if (d.unembed_q8) |*b| b.free();
        // WP-3A: only this drafter's own proxy is freed; a borrowed target tensor belongs to the target.
        if (d.unembed_q4_owned) {
            if (d.unembed_q4) |p| {
                const len = if (d.unembed_q4_dpas) proxy4.dpasBytes(d.vocab, weight_loader.hidden) else proxy4.bytes(d.vocab, weight_loader.hidden);
                var b = rt.Buffer{ .rt = d.target.r, .ptr = p, .len = len };
                b.free();
            }
        }
        if (d.fast) |*f| f.deinit();
        if (d.fast_module) |*fm| fm.unload();
        if (d.lazy_kernels) |*lk| lk.deinit();
        if (d.lazy_module) |*lm| lm.unload();
        d.scratch.deinit();
        d.spark.deinit();
        d.spark_module.unload();
        d.kernels.deinit();
        d.module.unload();
        d.weights.deinit();
        d.gpa.destroy(d);
    }

    fn traceRecord(d: *Drafter, tag: u8, parts: []const []const u8) void {
        const f = d.trace orelse return;
        const n: u32 = @intCast(parts.len);
        _ = std.c.fwrite(@ptrCast(&tag), 1, 1, f);
        _ = std.c.fwrite(@ptrCast(&n), 4, 1, f);
        for (parts) |part| {
            const len: u64 = part.len;
            _ = std.c.fwrite(@ptrCast(&len), 8, 1, f);
            if (part.len > 0) _ = std.c.fwrite(part.ptr, 1, part.len, f);
        }
        _ = fflush(f);
    }

    /// Copies `n` device bytes to the host (waits), then writes them as the record's second part after `head`.
    fn traceDevice(d: *Drafter, tag: u8, head: []const u8, src: Ref, n: usize) void {
        if (d.trace == null) return;
        const host = d.gpa.alloc(u8, n) catch return;
        defer d.gpa.free(host);
        d.stream.copy(host.ptr, src, n) catch return;
        d.stream.synchronize() catch return;
        d.traceRecord(tag, &.{ head, host });
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        return d.weights.fixedBytes() + state.scratchBytes();
    }

    /// The attention partials live in the fixed scratch; nothing grows with the window.
    pub fn scoreBytes(_: usize) u64 {
        return state.scratchBytes();
    }

    /// A stream's rings are the window's, whatever the target's context.
    pub fn streamBytes(_: usize) u64 {
        return state.laneBytes();
    }

    pub fn setContext(d: *Drafter, window: u32) !void {
        if (window == 0 or window > 1048576) return error.DFlash2LaneGeometry;
        if (d.contexts.count() != 0) return error.DFlash2ContextActive;
        d.capacity = window;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash 2", .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .chances = chancesFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &weight_loader.tap_list;
    }

    /// Round ms by window rows on 968102c8a (plain 15.8, 27 at 1.5 drafts, 44 at 7). The depth rule prices expected tokens a ms from these.
    const round_ms = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 15.8 },
        .{ .width = 2, .ms = 25.4 },
        .{ .width = 3, .ms = 28.0 },
        .{ .width = 4, .ms = 30.1 },
        .{ .width = 5, .ms = 35.8 },
        .{ .width = 6, .ms = 39.1 },
        .{ .width = 7, .ms = 41.5 },
        .{ .width = 8, .ms = 42.6 },
    };
    /// Card code acceptance is about 4.8 to 5.0 tokens a round. This seed starts at seven drafts. Chat's lower rate learns down to about three.
    const accept_prior = [_]f64{ 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78 };

    fn defaultRoundCosts() [32]lanes.config.Cost {
        var out: [32]lanes.config.Cost = @splat(.{ .width = 1, .ms = 15.8 });
        @memcpy(out[0..round_ms.len], &round_ms);
        return out;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{
            .fixed_block = true,
            .depth = d.depth_cap,
            .step_ms = 0,
            .plain_guard = d.plain_guard,
            .batched = d.batched,
            .force_depth = d.force,
            .prior = &accept_prior,
            .window_costs = if (d.price) d.round_costs[0..d.round_costs_len] else &.{},
            .stream_bytes = @intCast(state.laneBytes()),
            .chances = d.chances_on,
            .slack = if (d.chances_on) d.depth_cap else 0,
            .confidence_floor = d.confidence,
        };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        if (!d.chances_on) return false;
        const lane = d.contexts.getPtr(s) orelse return false;
        if (d.contexts.count() > 1 and !d.chances_shared) return false;
        if (out.len == 0) return true;
        if (lane.held_len == 0) {
            // Restored-whole prompt cache hit using filler rows: report 0 chance so confidence_floor keeps only 1 row
            // instead of raising NoDraftProbabilities.
            if (d.confidence == null) return false;
            @memset(out, 0.0);
            return true;
        }
        if (out.len > lane.held_len and d.confidence == null) return false;
        const sampled = s.sampling != null;
        var run: f64 = 1.0;
        for (out, 0..) |*o, i| {
            if (i < lane.held_len) {
                run *= d.landing.chance(sampled, lane.own_logp[i]);
                o.* = run;
            } else {
                o.* = 0.0;
            }
        }
        return true;
    }

    fn observe(d: *Drafter, lane: *const state.Lane, item: dr.Absorb) void {
        if (!d.chances_on or lane.held_len == 0 or item.start != lane.anchor or item.prompt) return;
        const rows: usize = @intCast(item.features.rows);
        if (rows == 0) return;
        const kept = @min(rows - 1, lane.held_len);
        const sampled = item.stream.sampling != null;
        for (0..kept) |i| d.landing.observe(sampled, lane.own_logp[i], true);
        if (kept < lane.held_len and item.follow.len > kept) d.landing.observe(sampled, lane.own_logp[kept], item.follow[kept] == lane.held[kept]);
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.contains(stream)) return error.DraftStreamOpen;
        const lane = try state.Lane.init(d.ctx);
        errdefer {
            var owned = lane;
            owned.deinit();
        }
        try d.contexts.put(d.gpa, stream, lane);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        if (d.contexts.fetchRemove(stream)) |entry| {
            var lane = entry.value;
            d.stream.synchronize() catch {};
            lane.deinit();
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = d.contexts.getPtr(stream) orelse return error.DraftStreamUnknown;
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    /// out[rows][n] = bf16(input[rows][width] . weight[n][width]) on the target's dense matvec, on its q8 matvec when
    /// the drafter's dense weights were re-encoded at load (`TF_DFLASH2_Q8=1`), or on the nGEN NVFP4 kernel
    /// (`TF_DFLASH2_Q4=1`, WP-4A).
    fn project(d: *Drafter, weight: weight_loader.Tensor, input: Ref, out: Ref, rows: usize, n: u32, width: u32) !void {
        const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
        if (weight.q4) return dense_nvfp4.project(&p.dense_nvfp4, d.stream, input, &.{.{ .w = r(weight), .y = out, .n = n }}, width, @intCast(rows));
        if (weight.q8) {
            if (weight.dpas) {
                const sc = try dense_q8.dpasScratch(d.stream, @intCast(rows), width);
                try dense_q8.quantRows(&p.dense_q8, d.stream, input, sc, @intCast(rows), width);
                return dense_q8.dpasDense(&p.dense_q8, d.stream, sc.qc, sc.qs, r(weight), out, @intCast(rows), n, width);
            }
            return dense_q8.dense(&p.dense_q8, d.stream, r(weight), input, out, null, @intCast(rows), n, width);
        }
        try dense_kernels.dense(&p.dense, d.stream, r(weight), input, out, @intCast(rows), n, width);
    }

    /// q, k and v of one layer in one launch (`dense_q8_seg8`, three segments), when all three weights are q8 and the
    /// fusion is on. Returns false when the caller must run the three separate launches.
    fn projectQkv(d: *Drafter, layer: weight_loader.Layer, input: Ref, q: Ref, kk: Ref, v: Ref, rows: usize) !bool {
        if (d.fuse and layer.q.q4 and layer.k.q4 and layer.v.q4) {
            // WP-4A: the three NVFP4 segments in one nGEN launch, X read once a chunk.
            const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
            try dense_nvfp4.project(&p.dense_nvfp4, d.stream, input, &.{ .{ .w = r(layer.q), .y = q, .n = state.query }, .{ .w = r(layer.k), .y = kk, .n = state.kv }, .{ .w = r(layer.v), .y = v, .n = state.kv } }, hidden, @intCast(rows));
            return true;
        }
        if (!d.fuse or rows > 8 or layer.q.dpas or !(layer.q.q8 and layer.k.q8 and layer.v.q8)) return false;
        const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
        try dense_q8.seg8(&p.dense_q8, d.stream, .{ input, input, input, null, null }, .{ r(layer.q), r(layer.k), r(layer.v), null, null }, .{ q, kk, v, null, null }, .{ state.query, state.kv, state.kv, 0, 0 }, hidden, @intCast(rows));
        return true;
    }

    /// gate and up of one layer in one launch, the same rule.
    fn projectGateUp(d: *Drafter, layer: weight_loader.Layer, input: Ref, gate: Ref, up: Ref, rows: usize) !bool {
        if (d.fuse and layer.gate.q4 and layer.up.q4) {
            const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
            try dense_nvfp4.project(&p.dense_nvfp4, d.stream, input, &.{ .{ .w = r(layer.gate), .y = gate, .n = state.intermediate }, .{ .w = r(layer.up), .y = up, .n = state.intermediate } }, hidden, @intCast(rows));
            return true;
        }
        if (!d.fuse or rows > 8 or layer.gate.dpas or !(layer.gate.q8 and layer.up.q8)) return false;
        const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
        try dense_q8.seg8(&p.dense_q8, d.stream, .{ input, input, null, null, null }, .{ r(layer.gate), r(layer.up), null, null, null }, .{ gate, up, null, null, null }, .{ state.intermediate, state.intermediate, 0, 0, 0 }, hidden, @intCast(rows));
        return true;
    }

    /// Committed rows enter every layer's key and value ring: fc over the four taps, its norm, then each layer's k and v.
    fn absorbRows(d: *Drafter, lane: *const state.Lane, taps: Ref, start: u64, rows: usize) !void {
        const s = d.stream;
        const sc = &d.scratch;
        const w = &d.weights.weights;
        const n: u32 = @intCast(rows);
        try d.project(w.fc, taps, at(sc.fc, 0), rows, hidden, 4 * hidden);
        if (d.fast) |*f| {
            try fk.residualNorm(f, s, at(sc.fc, 0), at(sc.fc, 0), r(w.hidden_norm), at(sc.junk, 0), at(sc.hn, 0), n, true);
        } else try ds.residualNorm(&d.spark, s, at(sc.fc, 0), at(sc.fc, 0), r(w.hidden_norm), at(sc.junk, 0), at(sc.hn, 0), n, true);
        if (d.trace != null and d.trace_absorbs < 2) d.traceDevice('M', std.mem.asBytes(&start), at(sc.hn, 0), rows * hidden * 2);
        for (w.layers, 0..) |layer, i| {
            if (d.fuse and layer.k.q4 and layer.v.q4) {
                // WP-4A: k and v as two NVFP4 segments of one launch (up to 64 rows: 8 work-groups along y).
                const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
                try dense_nvfp4.project(&p.dense_nvfp4, s, at(sc.hn, 0), &.{ .{ .w = r(layer.k), .y = at(sc.ck, 0), .n = state.kv }, .{ .w = r(layer.v), .y = at(sc.cv, 0), .n = state.kv } }, hidden, n);
            } else {
                try d.project(layer.k, at(sc.hn, 0), at(sc.ck, 0), rows, state.kv, hidden);
                try d.project(layer.v, at(sc.hn, 0), at(sc.cv, 0), rows, state.kv, hidden);
            }
            if (d.fast) |*f| {
                try fk.commitContext(f, s, at(sc.ck, 0), at(sc.cv, 0), r(layer.k_norm), at(lane.k[i], 0), at(lane.v[i], 0), @intCast(start), n, state.ring);
            } else try k.commitContext(&d.kernels, s, at(sc.ck, 0), at(sc.cv, 0), r(layer.k_norm), at(lane.k[i], 0), at(lane.v[i], 0), @intCast(start), n, state.ring);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        errdefer d.stream.synchronize() catch {};
        const t_absorb = nowNs();
        defer if (d.times.on) {
            d.times.absorb += nowNs() - t_absorb;
            d.times.absorbs += 1;
        };
        const row_bytes = 4 * hidden * 2;
        var need_sync = d.times.on or d.trace != null;
        // Fast batched multi-stream absorb: project all streams' committed taps through fc and each layer's k/v once,
        // then scatter each stream's rows into its own context ring.
        var can_batch = items.len >= 2 and d.trace == null;
        var total_rows: usize = 0;
        if (can_batch) {
            for (items) |item| {
                const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
                const features = item.features;
                if (features.space != .device or features.dtype != .bf16 or features.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
                if (item.rows != null) return error.TreesNotBuilt;
                if (features.rows == 0 or features.rows > 1048576) return error.DraftFeaturesUnsupported;
                if (item.start < lane.end) return error.DraftContextGap;
                const end = item.start + features.rows;
                if (end > 1048576) return error.DraftContextGap;
                if (item.prompt) can_batch = false;
                if (item.prompt or !item.propose) need_sync = true;
                total_rows += features.rows;
            }
            if (total_rows == 0 or total_rows > state.absorb_rows) can_batch = false;
        }
        if (can_batch) {
            const s = d.stream;
            const sc = &d.scratch;
            const w = &d.weights.weights;
            var dst_row: usize = 0;
            for (items) |item| {
                const lane = d.contexts.getPtr(item.stream).?;
                d.observe(lane, item);
                if (item.start > lane.end) lane.from = item.start;
                const source: Ref = @ptrFromInt(item.features.buffer);
                const rows: usize = @intCast(item.features.rows);
                try s.copy(at(sc.taps_batch, dst_row * row_bytes), offset(source, item.features.offset), rows * row_bytes);
                dst_row += rows;
            }
            const n: u32 = @intCast(total_rows);
            try d.project(w.fc, at(sc.taps_batch, 0), at(sc.fc, 0), total_rows, hidden, 4 * hidden);
            if (d.fast) |*f| {
                try fk.residualNorm(f, s, at(sc.fc, 0), at(sc.fc, 0), r(w.hidden_norm), at(sc.junk, 0), at(sc.hn, 0), n, true);
            } else try ds.residualNorm(&d.spark, s, at(sc.fc, 0), at(sc.fc, 0), r(w.hidden_norm), at(sc.junk, 0), at(sc.hn, 0), n, true);
            for (w.layers, 0..) |layer, i| {
                if (d.fuse and layer.k.q4 and layer.v.q4) {
                    const p = if (d.target.pipelines) |*x| x else return error.Inkling2NoKernels;
                    try dense_nvfp4.project(&p.dense_nvfp4, s, at(sc.hn, 0), &.{ .{ .w = r(layer.k), .y = at(sc.ck, 0), .n = state.kv }, .{ .w = r(layer.v), .y = at(sc.cv, 0), .n = state.kv } }, hidden, n);
                } else {
                    try d.project(layer.k, at(sc.hn, 0), at(sc.ck, 0), total_rows, state.kv, hidden);
                    try d.project(layer.v, at(sc.hn, 0), at(sc.cv, 0), total_rows, state.kv, hidden);
                }
                var off_row: usize = 0;
                for (items) |item| {
                    const lane = d.contexts.getPtr(item.stream).?;
                    const rows: u32 = @intCast(item.features.rows);
                    const kv_off = off_row * state.kv * 2;
                    if (d.fast) |*f| {
                        try fk.commitContext(f, s, at(sc.ck, kv_off), at(sc.cv, kv_off), r(layer.k_norm), at(lane.k[i], 0), at(lane.v[i], 0), @intCast(item.start), rows, state.ring);
                    } else try k.commitContext(&d.kernels, s, at(sc.ck, kv_off), at(sc.cv, kv_off), r(layer.k_norm), at(lane.k[i], 0), at(lane.v[i], 0), @intCast(item.start), rows, state.ring);
                    off_row += rows;
                }
            }
            for (items) |item| {
                const lane = d.contexts.getPtr(item.stream).?;
                lane.end = item.start + item.features.rows;
                lane.held_len = 0;
                d.trace_absorbs += 1;
            }
            if (need_sync) try d.stream.synchronize();
            return;
        }
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            const features = item.features;
            if (features.space != .device or features.dtype != .bf16 or features.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (features.rows == 0 or features.rows > 1048576) return error.DraftFeaturesUnsupported;
            if (item.start < lane.end) return error.DraftContextGap;
            if (item.prompt or !item.propose) need_sync = true;
            d.observe(lane, item);
            if (item.start > lane.end) lane.from = item.start;
            const end = item.start + features.rows;
            if (end > 1048576) return error.DraftContextGap;
            const source: Ref = @ptrFromInt(features.buffer);
            if (d.trace != null) {
                const meta = [_]u64{ item.start, features.rows, lane.from, lane.end };
                d.traceRecord('F', &.{ std.mem.sliceAsBytes(&meta), std.mem.sliceAsBytes(item.follow) });
                d.traceDevice('G', std.mem.asBytes(&item.start), offset(source, features.offset), @as(usize, features.rows) * row_bytes);
            }
            var position = item.start;
            // Only the last window of a long prompt can ever be read; the earlier rows are skipped.
            if (end - position > state.ring) {
                position = end - state.ring;
                lane.from = position;
            }
            while (position < end) {
                const rows: usize = @intCast(@min(state.absorb_rows, end - position));
                const from = features.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                try d.absorbRows(lane, offset(source, from), position, rows);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
            d.trace_absorbs += 1;
        }
        if (need_sync) try d.stream.synchronize();
    }

    /// One block: the pending token at `anchor` and seven masks through the five layers, then the candidates of `rows`
    /// draft rows. The device work is queued; the candidate lists and the selector rows are queued to the host.
    fn encodeBlock(d: *Drafter, lane: *const state.Lane, pending: u32, anchor: u64, rows: u32, debug: bool) !void {
        const s = d.stream;
        const sc = &d.scratch;
        const w = &d.weights.weights;
        const target = d.target;
        const p = if (target.pipelines) |*x| x else return error.Inkling2NoKernels;
        const table = target.weights.embed.buf.ptr.?;
        const row_bytes: usize = hidden * 2;
        const committed: u32 = @intCast(lane.end);
        const from: u32 = @intCast(lane.from);
        switch (d.embed_mode) {
            .raw => try ds.initializeRows(&d.spark, s, offset(table, @as(usize, pending) * row_bytes), offset(table, @as(usize, mask_token) * row_bytes), at(sc.x, 0)),
            .normed => {
                d.host_ids[0] = pending;
                d.host_ids[1] = mask_token;
                try sc.ids.upload(s, 0, std.mem.sliceAsBytes(d.host_ids[0..2]));
                try glue.embedNorm(&p.glue, s, at(sc.ids, 0), table, target.weights.embed_norm.buf.ptr, at(sc.y, 0), 2);
                try ds.initializeRows(&d.spark, s, at(sc.y, 0), at(sc.y, row_bytes), at(sc.x, 0));
            },
        }
        const fast: ?*const fk.Kernels = if (d.fast) |*f| f else null;
        if (fast) |f| {
            try fk.residualNorm(f, s, at(sc.x, 0), at(sc.resid, 0), r(w.layers[0].input_norm), at(sc.resid, 0), at(sc.y, 0), 8, true);
        } else try ds.residualNorm(&d.spark, s, at(sc.x, 0), at(sc.resid, 0), r(w.layers[0].input_norm), at(sc.resid, 0), at(sc.y, 0), 8, true);
        const t_layers = nowNs();
        const l0 = xpu.profile.launches;
        if (debug) d.traceDevice('X', &.{0xff}, at(sc.x, 0), 8 * hidden * 2);
        for (w.layers, 0..) |layer, i| {
            // attention: dynamic conv in, q k v, block attention, o, dynamic conv out
            try d.project(layer.attn_kernel, at(sc.y, 0), at(sc.dyn, 0), 8, k.dyn_width, hidden);
            try k.conv(&d.kernels, s, at(sc.y, 0), at(sc.dyn, 0), r(layer.attn_base), at(sc.conv, 0), 8);
            if (!(try d.projectQkv(layer, at(sc.conv, 0), at(sc.q_raw, 0), at(sc.k_raw, 0), at(sc.v_raw, 0), 8))) {
                try d.project(layer.q, at(sc.conv, 0), at(sc.q_raw, 0), 8, state.query, hidden);
                try d.project(layer.k, at(sc.conv, 0), at(sc.k_raw, 0), 8, state.kv, hidden);
                try d.project(layer.v, at(sc.conv, 0), at(sc.v_raw, 0), 8, state.kv, hidden);
            }
            if (fast) |f| {
                try fk.blockQk(f, s, at(sc.q_raw, 0), at(sc.k_raw, 0), r(layer.q_norm), r(layer.k_norm), at(sc.q, 0), at(sc.kb, 0), @intCast(anchor));
                try fk.attend(f, s, at(sc.q, 0), at(sc.kb, 0), at(sc.v_raw, 0), at(lane.k[i], 0), at(lane.v[i], 0), at(sc.part, 0), at(sc.attn, 0), committed, state.ring, from);
            } else {
                try k.blockQk(&d.kernels, s, at(sc.q_raw, 0), at(sc.k_raw, 0), r(layer.q_norm), r(layer.k_norm), at(sc.q, 0), at(sc.kb, 0), @intCast(anchor));
                try k.attend(&d.kernels, s, at(sc.q, 0), at(sc.kb, 0), at(sc.v_raw, 0), at(lane.k[i], 0), at(lane.v[i], 0), at(sc.part, 0), at(sc.attn, 0), committed, state.ring, from);
            }
            if (debug) {
                const tag: [2]u8 = .{ @intCast(i), 0 };
                d.traceDevice('Q', &tag, at(sc.q, 0), 8 * state.query * 2);
                d.traceDevice('K', &tag, at(sc.kb, 0), 8 * state.kv * 2);
                d.traceDevice('V', &tag, at(sc.v_raw, 0), 8 * state.kv * 2);
                d.traceDevice('T', &tag, at(sc.attn, 0), 8 * state.query * 2);
            }
            try d.project(layer.o, at(sc.attn, 0), at(sc.out, 0), 8, hidden, state.query);
            if (fast) |f| {
                try fk.convResidualNorm(f, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.attn_base), 2 * hidden * 2), at(sc.resid, 0), r(layer.post_norm), at(sc.next_resid, 0), at(sc.y, 0), 8);
            } else {
                try k.conv(&d.kernels, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.attn_base), 2 * hidden * 2), at(sc.conv, 0), 8);
                try ds.residualNorm(&d.spark, s, at(sc.conv, 0), at(sc.resid, 0), r(layer.post_norm), at(sc.next_resid, 0), at(sc.y, 0), 8, false);
            }
            // MLP
            try d.project(layer.mlp_kernel, at(sc.y, 0), at(sc.dyn, 0), 8, k.dyn_width, hidden);
            try k.conv(&d.kernels, s, at(sc.y, 0), at(sc.dyn, 0), r(layer.mlp_base), at(sc.conv, 0), 8);
            if (!(try d.projectGateUp(layer, at(sc.conv, 0), at(sc.gate, 0), at(sc.up, 0), 8))) {
                try d.project(layer.gate, at(sc.conv, 0), at(sc.gate, 0), 8, state.intermediate, hidden);
                try d.project(layer.up, at(sc.conv, 0), at(sc.up, 0), 8, state.intermediate, hidden);
            }
            try xpu.launch.dispatch(d.spark.swiglu, s, .{ (8 * state.intermediate + 255) / 256, 1, 1 }, .{ at(sc.gate, 0), at(sc.up, 0), at(sc.act, 0), @as(u32, 8 * state.intermediate) });
            try d.project(layer.down, at(sc.act, 0), at(sc.out, 0), 8, hidden, state.intermediate);
            const last = i + 1 == w.layers.len;
            const next_norm = if (last) w.norm else w.layers[i + 1].input_norm;
            if (fast) |f| {
                try fk.convResidualNorm(f, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.mlp_base), 2 * hidden * 2), at(sc.next_resid, 0), r(next_norm), at(sc.resid, 0), if (last) at(sc.final, 0) else at(sc.y, 0), 8);
            } else {
                try k.conv(&d.kernels, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.mlp_base), 2 * hidden * 2), at(sc.conv, 0), 8);
                try ds.residualNorm(&d.spark, s, at(sc.conv, 0), at(sc.next_resid, 0), r(next_norm), at(sc.resid, 0), if (last) at(sc.final, 0) else at(sc.y, 0), 8, false);
            }
            if (debug) {
                const tag: [2]u8 = .{ @intCast(i), 0 };
                d.traceDevice('R', &tag, at(sc.resid, 0), 8 * hidden * 2);
                d.traceDevice('N', &tag, if (last) at(sc.final, 0) else at(sc.y, 0), 8 * hidden * 2);
            }
        }
        // rows 1 .. rows of the final norm: the unembedding once for all of them, the 16 best of each, the selector rows
        const draft_rows = at(sc.final, row_bytes);
        if (d.times.split) try d.stream.synchronize();
        const t_head = nowNs();
        if (d.times.split) {
            d.times.layers += t_head - t_layers;
            d.times.holds_split += 1;
        }
        const unembed_ptr = if (d.unembed) |b| b.ptr else target.weights.unembed.buf.ptr;
        if (d.unembed_q4) |q4| {
            // WP-3A (TF_DFLASH2_PROXY4=1): the proxy head names each row's 16 candidates itself, so no logits row and no
            // topKeep launch; the lists are tf_ink2_dflash2_topk's layout, so `merge` is unchanged.
            const lk = if (d.lazy_kernels) |*x| x else return error.Inkling2NoKernels;
            if (d.unembed_q4_dpas) {
                try head_lazy.draftHeadQ4DpasBatch(lk, s, draft_rows, q4, at(sc.top_v, 0), at(sc.top_i, 0), d.vocab, rows);
            } else try head_lazy.draftHeadQ4Topk(lk, s, draft_rows, q4, at(sc.top_v, 0), at(sc.top_i, 0), d.vocab, rows);
        } else {
            if (d.unembed_q8) |b| {
                try dense_q8.draftHead(&p.dense_q8, s, b.ptr, draft_rows, at(sc.base, 0), rows, d.vocab);
            } else try ds.base(&d.spark, s, unembed_ptr, draft_rows, at(sc.base, 0), rows, d.vocab);
            try k.topKeep(&d.kernels, s, at(sc.base, 0), d.vocab, d.vocab, rows, at(sc.top_v, 0), at(sc.top_i, 0));
        }
        if (d.times.split) try d.stream.synchronize();
        const t_sel = nowNs();
        if (d.times.split) {
            d.times.head += t_sel - t_head;
        }
        try d.project(w.selector, draft_rows, at(sc.sel, 0), rows, state.rank, hidden);
        try sc.top_v.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_v[0 .. rows * state.lists]));
        try sc.top_i.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_i[0 .. rows * state.lists]));
        try sc.sel.downloadAsync(s, 0, std.mem.sliceAsBytes(d.sel[0 .. rows * state.rank]));
        if (d.times.split) {
            try d.stream.synchronize();
            d.times.selector += nowNs() - t_sel;
        }
        if (d.times.on) d.times.launches += xpu.profile.launches - l0;
    }

    /// Row `row`'s 16 best (value, id) from its 256 lists, value descending then id ascending.
    fn merge(d: *const Drafter, row: usize, ids: *[topk]u32, vals: *[topk]f32) void {
        var bv: [topk]f32 = @splat(-std.math.inf(f32));
        var bi: [topk]i32 = @splat(std.math.maxInt(i32));
        const base = row * state.lists;
        for (0..state.lists) |j| {
            const v = d.top_v[base + j];
            const ix = d.top_i[base + j];
            if (ix == std.math.maxInt(i32)) continue;
            if (v < bv[topk - 1] or (v == bv[topk - 1] and ix > bi[topk - 1])) continue;
            var at_: usize = topk - 1;
            while (at_ > 0 and (v > bv[at_ - 1] or (v == bv[at_ - 1] and ix < bi[at_ - 1]))) : (at_ -= 1) {
                bv[at_] = bv[at_ - 1];
                bi[at_] = bi[at_ - 1];
            }
            bv[at_] = v;
            bi[at_] = ix;
        }
        for (0..topk) |j| {
            ids[j] = if (bi[j] == std.math.maxInt(i32)) 0 else if (d.index) |ix| ix[@intCast(bi[j])] else @intCast(bi[j]);
            vals[j] = bv[j];
        }
    }

    const DrawOut = struct { token: u32, own_logp: f64 };

    /// Log-softmax probability of candidate `picked` among `scores` (capped 30*tanh scale, matching CUDA mini_dflash).
    fn ownLogp(scores: [topk]f32, picked: usize) f64 {
        var s_max: f32 = -std.math.inf(f32);
        for (scores) |sc_| s_max = @max(s_max, sc_);
        var z_prob: f64 = 0;
        for (scores) |sc_| z_prob += @exp(@as(f64, sc_ - s_max));
        const lp = @as(f64, scores[picked] - s_max) - @log(@max(z_prob, 1e-30));
        return if (std.math.isFinite(lp)) @min(@as(f64, 0.0), lp) else -20.0;
    }

    /// One draft: the 16 candidates of row `row`, scored by the logit plus the pair term with the previous token (the
    /// selector row, the predecessor's codebook row, the candidate's), capped after the sum, then drawn by the target's rule.
    fn draw(d: *Drafter, row: usize, previous: u32, sampling: ?lanes.sampling.Sampling, position: u32) !DrawOut {
        var ids: [topk]u32 = undefined;
        var vals: [topk]f32 = undefined;
        d.merge(row, &ids, &vals);
        var left: [state.rank]f32 = undefined;
        const pred_row = d.weights.pred[@as(usize, previous) * state.rank ..][0..state.rank];
        const sel_row = d.sel[row * state.rank ..][0..state.rank];
        for (&left, pred_row, sel_row) |*o, p, h| o.* = bf(p) * bf(h);
        var scores: [topk]f32 = undefined;
        for (ids, vals, &scores) |id, v, *out| {
            const succ_row = d.weights.succ[@as(usize, id) * state.rank ..][0..state.rank];
            var e: f32 = 0;
            for (left, succ_row) |a, b| e += a * bf(b);
            out.* = 30.0 * std.math.tanh((v + e) / 30.0);
        }
        const sm = sampling orelse {
            var best: usize = 0;
            for (1..topk) |j| {
                if (scores[j] > scores[best] or (scores[j] == scores[best] and ids[j] < ids[best])) best = j;
            }
            return .{ .token = ids[best], .own_logp = ownLogp(scores, best) };
        };
        const inv_t = gpu_rule.rule(sm).inv_t;
        var cands: [topk]gpu_rule.Cand = undefined;
        var m: f32 = -std.math.inf(f32);
        for (&cands, scores, 0..) |*c, sc_, j| {
            c.* = .{ .v = sc_ * inv_t, .i = @intCast(j) };
            m = @max(m, c.v);
        }
        std.mem.sort(gpu_rule.Cand, &cands, {}, gpu_rule.better);
        var z: f32 = 0;
        for (cands) |c| z += @exp(c.v - m);
        const tok = gpu_rule.pick(&cands, m, z, sm, position, &ids);
        var picked_idx: usize = 0;
        for (ids, 0..) |id, j| if (id == tok) {
            picked_idx = j;
            break;
        };
        return .{ .token = tok, .own_logp = ownLogp(scores, picked_idx) };
    }

    /// Diagnostic: the same rows through the bf16 base head, then how many of row 0's top-list ids match the q8 head's.
    fn headCompare(d: *Drafter, lane: *const state.Lane, depth: u32) !void {
        const s = d.stream;
        const sc = &d.scratch;
        var a_v: [state.lists]f32 = undefined;
        var a_i: [state.lists]i32 = undefined;
        @memcpy(&a_v, d.top_v[0..state.lists]);
        @memcpy(&a_i, d.top_i[0..state.lists]);
        const unembed = if (d.unembed) |b| b.ptr else d.target.weights.unembed.buf.ptr;
        try ds.base(&d.spark, s, unembed, at(sc.final, hidden * 2), at(sc.base, 0), depth, d.vocab);
        try k.topKeep(&d.kernels, s, at(sc.base, 0), d.vocab, d.vocab, depth, at(sc.top_v, 0), at(sc.top_i, 0));
        try sc.top_v.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_v[0 .. depth * state.lists]));
        try sc.top_i.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_i[0 .. depth * state.lists]));
        try s.synchronize();
        var same: usize = 0;
        var sum: f64 = 0;
        for (0..state.lists) |j| {
            if (a_i[j] == d.top_i[j]) same += 1;
            sum += @abs(@as(f64, a_v[j]) - @as(f64, d.top_v[j]));
        }
        std.log.info("dflash2 headcheck: row 0 top-list ids {d}/{d} match the bf16 head, mean |dv| {d:.3}, committed {d}", .{ same, state.lists, sum / @as(f64, @floatFromInt(state.lists)), lane.end });
    }

    /// Batched multi-stream hold pass for 2..state.max_batch streams: runs all 5 NVFP4 layers, the 4-bit proxy draft
    /// head, selector, and host download ONCE for all streams together (reading every weight matrix once in L2/HBM and
    /// synchronizing once instead of once per stream). Per-stream blockQk + attend loop over each stream's own ring.
    fn holdBatch(d: *Drafter, items: []const dr.Hold) anyerror!void {
        const S = items.len;
        std.debug.assert(S >= 2 and S <= state.max_batch);
        var stream_lanes: [state.max_batch]*state.Lane = undefined;
        var anchors: [state.max_batch]u64 = undefined;
        var offered: [state.max_batch]u32 = undefined;
        var depths: [state.max_batch]u32 = undefined;
        var total_drafts: u32 = 0;
        for (items, 0..) |item, si| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            const off: u32 = @min(item.depth, 7);
            const dep: u32 = if (d.full) 7 else off;
            stream_lanes[si] = lane;
            anchors[si] = anchor;
            offered[si] = off;
            depths[si] = dep;
            total_drafts += dep;
        }
        const s = d.stream;
        const sc = &d.scratch;
        const w = &d.weights.weights;
        const target = d.target;
        const p = if (target.pipelines) |*x| x else return error.Inkling2NoKernels;
        const table = target.weights.embed.buf.ptr.?;
        const row_bytes: usize = hidden * 2;
        const M: u32 = @intCast(S * state.block);
        const fast: ?*const fk.Kernels = if (d.fast) |*f| f else null;
        const t0 = nowNs();
        switch (d.embed_mode) {
            .raw => {
                for (items, 0..) |item, si| {
                    try ds.initializeRows(&d.spark, s, offset(table, @as(usize, item.pending) * row_bytes), offset(table, @as(usize, mask_token) * row_bytes), at(sc.x, si * state.block * row_bytes));
                }
            },
            .normed => {
                for (items, 0..) |item, si| d.host_ids[si] = item.pending;
                d.host_ids[S] = mask_token;
                try sc.ids.upload(s, 0, std.mem.sliceAsBytes(d.host_ids[0 .. S + 1]));
                try glue.embedNorm(&p.glue, s, at(sc.ids, 0), table, target.weights.embed_norm.buf.ptr, at(sc.y, 0), @intCast(S + 1));
                const mask_row = at(sc.y, S * row_bytes);
                for (0..S) |si| {
                    try ds.initializeRows(&d.spark, s, at(sc.y, si * row_bytes), mask_row, at(sc.x, si * state.block * row_bytes));
                }
            },
        }
        if (fast) |f| {
            try fk.residualNorm(f, s, at(sc.x, 0), at(sc.resid, 0), r(w.layers[0].input_norm), at(sc.resid, 0), at(sc.y, 0), M, true);
        } else try ds.residualNorm(&d.spark, s, at(sc.x, 0), at(sc.resid, 0), r(w.layers[0].input_norm), at(sc.resid, 0), at(sc.y, 0), M, true);
        const t_layers = nowNs();
        const l0 = xpu.profile.launches;
        for (w.layers, 0..) |layer, i| {
            try d.project(layer.attn_kernel, at(sc.y, 0), at(sc.dyn, 0), M, k.dyn_width, hidden);
            try k.conv(&d.kernels, s, at(sc.y, 0), at(sc.dyn, 0), r(layer.attn_base), at(sc.conv, 0), M);
            if (!(try d.projectQkv(layer, at(sc.conv, 0), at(sc.q_raw, 0), at(sc.k_raw, 0), at(sc.v_raw, 0), M))) {
                try d.project(layer.q, at(sc.conv, 0), at(sc.q_raw, 0), M, state.query, hidden);
                try d.project(layer.k, at(sc.conv, 0), at(sc.k_raw, 0), M, state.kv, hidden);
                try d.project(layer.v, at(sc.conv, 0), at(sc.v_raw, 0), M, state.kv, hidden);
            }
            for (0..S) |si| {
                const lane = stream_lanes[si];
                const q_off = si * state.block * state.query * 2;
                const kv_off = si * state.block * state.kv * 2;
                const committed: u32 = @intCast(lane.end);
                const from: u32 = @intCast(lane.from);
                if (fast) |f| {
                    try fk.blockQk(f, s, at(sc.q_raw, q_off), at(sc.k_raw, kv_off), r(layer.q_norm), r(layer.k_norm), at(sc.q, q_off), at(sc.kb, kv_off), @intCast(anchors[si]));
                    try fk.attend(f, s, at(sc.q, q_off), at(sc.kb, kv_off), at(sc.v_raw, kv_off), at(lane.k[i], 0), at(lane.v[i], 0), at(sc.part, 0), at(sc.attn, q_off), committed, state.ring, from);
                } else {
                    try k.blockQk(&d.kernels, s, at(sc.q_raw, q_off), at(sc.k_raw, kv_off), r(layer.q_norm), r(layer.k_norm), at(sc.q, q_off), at(sc.kb, kv_off), @intCast(anchors[si]));
                    try k.attend(&d.kernels, s, at(sc.q, q_off), at(sc.kb, kv_off), at(sc.v_raw, kv_off), at(lane.k[i], 0), at(lane.v[i], 0), at(sc.part, 0), at(sc.attn, q_off), committed, state.ring, from);
                }
            }
            try d.project(layer.o, at(sc.attn, 0), at(sc.out, 0), M, hidden, state.query);
            if (fast) |f| {
                try fk.convResidualNorm(f, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.attn_base), 2 * hidden * 2), at(sc.resid, 0), r(layer.post_norm), at(sc.next_resid, 0), at(sc.y, 0), M);
            } else {
                try k.conv(&d.kernels, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.attn_base), 2 * hidden * 2), at(sc.conv, 0), M);
                try ds.residualNorm(&d.spark, s, at(sc.conv, 0), at(sc.resid, 0), r(layer.post_norm), at(sc.next_resid, 0), at(sc.y, 0), M, false);
            }
            try d.project(layer.mlp_kernel, at(sc.y, 0), at(sc.dyn, 0), M, k.dyn_width, hidden);
            try k.conv(&d.kernels, s, at(sc.y, 0), at(sc.dyn, 0), r(layer.mlp_base), at(sc.conv, 0), M);
            if (!(try d.projectGateUp(layer, at(sc.conv, 0), at(sc.gate, 0), at(sc.up, 0), M))) {
                try d.project(layer.gate, at(sc.conv, 0), at(sc.gate, 0), M, state.intermediate, hidden);
                try d.project(layer.up, at(sc.conv, 0), at(sc.up, 0), M, state.intermediate, hidden);
            }
            try xpu.launch.dispatch(d.spark.swiglu, s, .{ (M * state.intermediate + 255) / 256, 1, 1 }, .{ at(sc.gate, 0), at(sc.up, 0), at(sc.act, 0), M * state.intermediate });
            try d.project(layer.down, at(sc.act, 0), at(sc.out, 0), M, hidden, state.intermediate);
            const last = i + 1 == w.layers.len;
            const next_norm = if (last) w.norm else w.layers[i + 1].input_norm;
            if (fast) |f| {
                try fk.convResidualNorm(f, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.mlp_base), 2 * hidden * 2), at(sc.next_resid, 0), r(next_norm), at(sc.resid, 0), if (last) at(sc.final, 0) else at(sc.y, 0), M);
            } else {
                try k.conv(&d.kernels, s, at(sc.out, 0), at(sc.dyn, 288 * 2), offset(r(layer.mlp_base), 2 * hidden * 2), at(sc.conv, 0), M);
                try ds.residualNorm(&d.spark, s, at(sc.conv, 0), at(sc.next_resid, 0), r(next_norm), at(sc.resid, 0), if (last) at(sc.final, 0) else at(sc.y, 0), M, false);
            }
        }
        // Compact each stream's draft rows [1 .. 1 + depth] into sc.draft_h[0 .. total_drafts]
        var drow: usize = 0;
        for (0..S) |si| {
            const n_d: usize = depths[si];
            try s.copy(at(sc.draft_h, drow * row_bytes), at(sc.final, (si * state.block + 1) * row_bytes), n_d * row_bytes);
            drow += n_d;
        }
        if (d.times.split) try d.stream.synchronize();
        const t_head = nowNs();
        if (d.times.split) {
            d.times.layers += t_head - t_layers;
            d.times.holds_split += S;
        }
        const lk = if (d.lazy_kernels) |*x| x else return error.Inkling2NoKernels;
        if (d.unembed_q4_dpas) {
            try head_lazy.draftHeadQ4DpasBatch(lk, s, at(sc.draft_h, 0), d.unembed_q4.?, at(sc.top_v, 0), at(sc.top_i, 0), d.vocab, total_drafts);
        } else try head_lazy.draftHeadQ4TopkBatch(lk, s, at(sc.draft_h, 0), d.unembed_q4.?, at(sc.top_v, 0), at(sc.top_i, 0), d.vocab, total_drafts);
        if (d.times.split) try d.stream.synchronize();
        const t_sel = nowNs();
        if (d.times.split) d.times.head += t_sel - t_head;
        try d.project(w.selector, at(sc.draft_h, 0), at(sc.sel, 0), total_drafts, state.rank, hidden);
        try sc.top_v.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_v[0 .. total_drafts * state.lists]));
        try sc.top_i.downloadAsync(s, 0, std.mem.sliceAsBytes(d.top_i[0 .. total_drafts * state.lists]));
        try sc.sel.downloadAsync(s, 0, std.mem.sliceAsBytes(d.sel[0 .. total_drafts * state.rank]));
        try d.stream.synchronize();
        if (d.times.split) d.times.selector += nowNs() - t_sel;
        if (d.times.on) d.times.launches += xpu.profile.launches - l0;
        const t1 = nowNs();
        var row_base: usize = 0;
        for (items, 0..) |item, si| {
            const lane = stream_lanes[si];
            const depth = depths[si];
            var previous = item.pending;
            const base_position = std.math.cast(u32, item.position) orelse return error.DraftDepth;
            for (0..depth) |step| {
                const position = std.math.add(u32, base_position, @intCast(step)) catch return error.DraftDepth;
                const drawn = try d.draw(row_base + step, previous, item.sampling, position);
                previous = drawn.token;
                if (previous >= state.vocabulary) return error.DraftNonfinite;
                lane.held[step] = previous;
                lane.own_logp[step] = drawn.own_logp;
            }
            if (d.fuzz) |seed| {
                for (0..depth) |step| lane.held[step] = fuzzId(seed, item.position, step);
            }
            lane.anchor = anchors[si];
            lane.held_len = offered[si];
            row_base += depth;
        }
        if (d.times.on) {
            const prev = d.times.holds;
            d.times.holds += S;
            d.times.block += t1 - t0;
            d.times.chain += nowNs() - t1;
            if ((d.times.holds / 50) > (prev / 50)) {
                const t = d.times;
                const ms = struct {
                    fn of(ns: u64, n: u64) f64 {
                        return @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(@max(n, 1)));
                    }
                }.of;
                std.log.info("dflash2 times: holds {d} | per hold: block + download {d:.2} ms, host chain {d:.2} ms | absorb {d:.2} ms each ({d})", .{ t.holds, ms(t.block, t.holds), ms(t.chain, t.holds), ms(t.absorb, t.absorbs), t.absorbs });
                if (t.split and t.holds_split > 0) std.log.info("dflash2 split: holds {d} | per hold: layers {d:.2} ms, head {d:.2} ms, selector and download {d:.2} ms | launches {d} ({d:.1} us each)", .{ t.holds_split, ms(t.layers, t.holds_split), ms(t.head, t.holds_split), ms(t.selector, t.holds_split), t.launches / t.holds_split, @as(f64, @floatFromInt(t.block)) / 1e3 / @as(f64, @floatFromInt(@max(t.launches, 1))) });
            }
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        errdefer d.stream.synchronize() catch {};
        if (items.len >= 2 and d.unembed_q4 != null and d.trace == null and !d.head_check) {
            var pos: usize = 0;
            while (pos < items.len) {
                const take = @min(state.max_batch, items.len - pos);
                if (take >= 2) {
                    try d.holdBatch(items[pos .. pos + take]);
                    pos += take;
                    continue;
                }
                break;
            }
            if (pos == items.len) return;
            return holdFn(ptr, items[pos..]);
        }
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            const offered: u32 = @min(item.depth, 7);
            const depth: u32 = if (d.full or d.trace != null) 7 else offered;
            const debug = d.trace != null and d.trace_blocks < 3;
            if (debug) {
                for ([_]usize{ 0, 4 }) |i| {
                    const tag: [2]u8 = .{ @intCast(i), 0 };
                    d.traceDevice('k', &tag, at(lane.k[i], 0), state.ring * state.kv * 2);
                    d.traceDevice('v', &tag, at(lane.v[i], 0), state.ring * state.kv * 2);
                }
            }
            const t0 = nowNs();
            try d.encodeBlock(lane, item.pending, anchor, depth, debug);
            try d.stream.synchronize();
            if (d.head_check and !d.head_checked) {
                d.head_checked = true;
                try d.headCompare(lane, depth);
            }
            const t1 = nowNs();
            var previous = item.pending;
            const base_position = std.math.cast(u32, item.position) orelse return error.DraftDepth;
            for (0..depth) |step| {
                const position = std.math.add(u32, base_position, @intCast(step)) catch return error.DraftDepth;
                const drawn = try d.draw(step, previous, item.sampling, position);
                previous = drawn.token;
                if (previous >= state.vocabulary) return error.DraftNonfinite;
                lane.held[step] = previous;
                lane.own_logp[step] = drawn.own_logp;
            }
            if (d.fuzz) |seed| {
                for (0..depth) |step| lane.held[step] = fuzzId(seed, item.position, step);
            }
            lane.anchor = anchor;
            lane.held_len = offered;
            if (d.trace != null) {
                const head = [_]u64{ item.position, item.pending, depth, lane.end, lane.from, offered };
                d.traceRecord('B', &.{ std.mem.sliceAsBytes(&head), std.mem.sliceAsBytes(lane.held[0..depth]) });
                d.trace_blocks += 1;
            }
            if (d.times.on) {
                d.times.holds += 1;
                d.times.block += t1 - t0;
                d.times.chain += nowNs() - t1;
                if (d.times.holds % 50 == 0) {
                    const t = d.times;
                    const ms = struct {
                        fn of(ns: u64, n: u64) f64 {
                            return @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(@max(n, 1)));
                        }
                    }.of;
                    std.log.info("dflash2 times: holds {d} | per hold: block + download {d:.2} ms, host chain {d:.2} ms | absorb {d:.2} ms each ({d})", .{ t.holds, ms(t.block, t.holds), ms(t.chain, t.holds), ms(t.absorb, t.absorbs), t.absorbs });
                    if (t.split and t.holds_split > 0) std.log.info("dflash2 split: holds {d} | per hold: layers {d:.2} ms, head {d:.2} ms, selector and download {d:.2} ms | launches {d} ({d:.1} us each)", .{ t.holds_split, ms(t.layers, t.holds_split), ms(t.head, t.holds_split), ms(t.selector, t.holds_split), t.launches / t.holds_split, @as(f64, @floatFromInt(t.block)) / 1e3 / @as(f64, @floatFromInt(t.launches)) });
                }
            }
        }
    }
};

test "WP-3A: TF_DFLASH2_ROUND_MS takes eight positive floats" {
    const t = std.testing;
    var ms: [8]f32 = @splat(0);
    try t.expect(parseRoundMs("11.4,15.5,17.0,18.5,20.0,21.5,23.0,24.5", &ms));
    try t.expectEqualSlices(f32, &.{ 11.4, 15.5, 17.0, 18.5, 20.0, 21.5, 23.0, 24.5 }, &ms);
    // the built-in costs when the text is not eight positive numbers
    try t.expect(!parseRoundMs("11.4,15.5", &ms));
    try t.expect(!parseRoundMs("11.4,15.5,17,18.5,20,21.5,23,0", &ms));
    try t.expect(!parseRoundMs("11.4,15.5,17,18.5,20,21.5,23,24.5,25", &ms));
    try t.expect(!parseRoundMs("11.4,15.5,17,18.5,20,21.5,23,x", &ms));
    try t.expect(!parseRoundMs("11.4,15.5,17,18.5,20,21.5,23,-1", &ms));
    // a single trailing separator is an empty field, not a value
    try t.expect(!parseRoundMs("1,2,3,4,5,6,7,8,", &ms));
}

test "the block's noise rows and mask id are the checkpoint's" {
    try std.testing.expectEqual(@as(u32, 200056), mask_token);
    try std.testing.expectEqual(@as(usize, 4096), state.lists);
}

test "ownLogp: dominant candidate near 0, equal tie at -ln(2), nonfinite safe" {
    const t = std.testing;
    var dominant: [topk]f32 = @splat(-20.0);
    dominant[3] = 20.0;
    try t.expect(Drafter.ownLogp(dominant, 3) > -1e-6);
    var tie: [topk]f32 = @splat(-30.0);
    tie[0] = 10.0;
    tie[1] = 10.0;
    try t.expectApproxEqAbs(-@log(@as(f64, 2.0)), Drafter.ownLogp(tie, 0), 1e-4);
    try t.expect(Drafter.ownLogp(tie, 2) < -20.0);
}

test "parseCostCurve parses multi-row width:ms pairs and rejects bad syntax" {
    const t = std.testing;
    var pts: [32]lanes.config.Cost = undefined;
    const n = parseCostCurve("1:11.5,4:21.5,8:29.0,16:40.0,32:63.0", &pts);
    try t.expectEqual(@as(usize, 5), n);
    try t.expectEqual(@as(u32, 1), pts[0].width);
    try t.expectApproxEqAbs(@as(f64, 11.5), pts[0].ms, 1e-6);
    try t.expectEqual(@as(u32, 32), pts[4].width);
    try t.expectApproxEqAbs(@as(f64, 63.0), pts[4].ms, 1e-6);
    try t.expectEqual(@as(usize, 0), parseCostCurve("0:10.0", &pts));
    try t.expectEqual(@as(usize, 0), parseCostCurve("8:-1.0", &pts));
    try t.expectEqual(@as(usize, 0), parseCostCurve("bad", &pts));
}
