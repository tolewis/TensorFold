//! One rank's weights on the GPU in the served engine's layouts (weights.py, exl3/linear.py, exl3/experts.py): EXL3
//! linears in strips, each layer's experts in one trellis buffer with pointer, width and scale tables, the rest as the
//! loader keeps it. Every device tensor is listed by the Python engine's name for digests against its weights.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const Config = config.Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const core = @import("core");
const dio = core.direct_io;
const st = core.safetensors;

/// The largest stretch of the rank cache read whole for one layer's experts.
const max_span = 4 << 30;
/// The size of one direct read within such a stretch.
const span_piece = 64 << 20;

/// An EXL3 linear in the strips layout: words int32 [N/128, K/16, 8, 8 * bits], fp16 suh [K] and svh [N].
/// plan_n: the N its decode plan is made for, when not n: a 2D node's column part of a TP2 slice keeps that slice's
/// plan (linear.py pinned plans), so its columns sum in the slice's K order.
pub const Linear = struct { words: u64, suh: u64, svh: u64, k: u32, n: u32, k2: u32, plan_n: u32 = 0 };

/// A layer's routed experts and its shared expert (the last entry), as exl3_experts.prepare lays them out. On a 2D node
/// (exl3/experts2d.py prepare) gate / up hold its intermediate blocks (width of the half's down_k) and down its
/// output columns (down_n of dims) over the half's whole intermediate.
pub const Experts = struct {
    trellis: u64, // gate trellises of every expert, then up, then down (pack_trellises)
    gate_ptr: u64, // int64 [E]
    up_ptr: u64,
    down_ptr: u64,
    gate_k2: u64, // int32 [E]: half-bits a value
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]: down's input signs on the gate / up blocks here
    svh_d: u64, // fp16 [E, down_n]
    count: u32,
    dims: u32,
    width: u32,
    k2_gu: [2]u32,
    k2_d: [2]u32,
    down_k: u32, // down's K: the rank's whole intermediate (width but on a 2D node)
    down_n: u32, // down's output columns here (dims but on a 2D node)
    shared_gate: [2]u64 = .{ 0, 0 }, // the shared expert's gate trellis: its first byte and length (the paced L2 prefetch)
    shared_up: [2]u64 = .{ 0, 0 }, // its up and down trellises the same way (the served "moe" fork reads all three)
    shared_down: [2]u64 = .{ 0, 0 },
    rest: ?Rest = null, // TF_DS_2D_GU=parity: the ninth gate / up block of the experts whose parity is this pair's
};

/// experts2d.Rest2D: a parity split's rest columns (one 128-block of the rank's half, after both pairs' main blocks) of
/// the experts this node computes them for; every table [E] or [E, width] with zeros (no trellis) elsewhere.
pub const Rest = struct {
    gate_ptr: u64, // int64 [E]: trellis [D/16, width/16, *], 0 for an expert another node computes
    up_ptr: u64,
    gate_k2: u64, // int32 [E]
    up_k2: u64,
    svh_g: u64, // fp16 [E, width]
    svh_u: u64,
    suh_d: u64, // fp16 [E, width]: down's input signs on the rest block
    remap: u64, // int32 [E + 1]: e -> e when this node computes e's rest, else E (skipped by the grouping)
    owner: u64, // int32 [E + 1]: the pair computing e's rest (E -> 0)
    width: u32,
    k2_gu: [2]u32,
    mine: u32, // this node's pair
};

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [4]Linear = undefined, // this rank's groups
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    experts: Experts = undefined,
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32
};

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    vocab_lo: usize = 0,
    vocab_hi: usize = 0,
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    draft_overlay_sha: u64 = 0,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io, pf: ?*Prefetch = null },
    shards: *const checkpoint.Shards,

    pub const Entry = struct {
        dtype: rank_cache.DType,
        rank: u8,
        shape: [st.max_rank]usize,
        bytes: usize,
    };

    pub fn entryInfo(s: Source, key: []const u8) !Entry {
        return switch (s) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                var sh: [st.max_rank]usize = @splat(1);
                @memcpy(sh[0..e.rank], e.shape[0..e.rank]);
                break :blk .{ .dtype = e.dtype, .rank = e.rank, .shape = sh, .bytes = @intCast(e.bytes) };
            },
            .shards => |sh| blk: {
                const d = try checkpoint.describe(sh, key);
                break :blk .{ .dtype = d.dtype, .rank = d.rank, .shape = d.shape, .bytes = d.bytes };
            },
        };
    }

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
                if (c.pf) |pf| _ = pf.pos.fetchMax(e.offset + e.bytes, .monotonic);
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

/// Trellis int16 [kt, nt, w16] as int32 words [nt / 8, kt, 8, w16 / 2] (linear.py strips): each 128-column block's
/// tiles in k order. `tile` is one tile's bytes (w16 * 2).
pub fn strips(src: []const u8, out: []u8, kt: usize, nt: usize, tile: usize) void {
    for (0..nt / 8) |j| for (0..kt) |i| {
        const from = (i * nt + j * 8) * tile;
        const to = (j * kt + i) * 8 * tile;
        @memcpy(out[to..][0 .. 8 * tile], src[from..][0 .. 8 * tile]);
    };
}

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn readWhole(f: dio.File, buf: dio.Buffer, base: u64, piece: usize) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = @min(buf.len - done, piece);
        _ = try f.read(@alignCast(buf[done..][0..n]), base + done, n);
        done += n;
    }
}

/// The rank cache read ahead of the loader (TF_DS_LOAD_PREFETCH=0 turns it off; `0046` of the 4-Spark recipe, by
/// shalk3). The loader reads the entries it does not read as a span one at a time, in file order, each read waiting on
/// the disk. A few threads pread those parts of the file in chunks up to `lead` bytes past the loader's furthest read
/// and drop the bytes, so the loader's own reads come from the page cache; the weights are unchanged. A layer's expert
/// entries are skipped: the loader reads them whole with direct reads, which the page cache does not serve. A pread cannot
/// be interrupted, so on a hard-mounted NFS file an outage holds the load's end until the read returns; the recipe reads
/// its weight files from local disk.
const Prefetch = struct {
    io: std.Io,
    fd: std.posix.fd_t,
    chunks: []const [2]u64, // [offset, end) of each chunk to read ahead, in file order
    pos: std.atomic.Value(u64) = .init(0), // the end of the loader's furthest read
    next: std.atomic.Value(usize) = .init(0), // the next chunk to read ahead
    stop: std.atomic.Value(bool) = .init(false),
    lead: u64 = default_lead, // how far past the loader's furthest read the threads may read
    warmed: std.atomic.Value(u64) = .init(0), // the bytes the threads read
    threads: [threads_n]std.Thread = undefined,
    started: usize = 0,

    const threads_n = 8;
    const chunk: u64 = 32 << 20;
    const default_lead: u64 = 4 << 30;

    fn on() bool {
        const v = std.c.getenv("TF_DS_LOAD_PREFETCH") orelse return true;
        return !std.mem.eql(u8, std.mem.span(v), "0");
    }

    /// The chunks of the bytes the loader reads one entry at a time: every entry but a layer's experts, adjacent
    /// entries joined, each run cut into pieces of at most `size` bytes.
    fn plan(gpa: std.mem.Allocator, index: *const rank_cache.Index, size: u64) ![][2]u64 {
        var out: std.ArrayList([2]u64) = .empty;
        errdefer out.deinit(gpa);
        var stretch: ?[2]u64 = null;
        for (index.entries.keys(), index.entries.values()) |key, e| {
            if (e.bytes == 0) continue;
            if (spanned(key)) continue;
            if (stretch) |*r| if (r[1] == e.offset) {
                r[1] = e.offset + e.bytes;
                continue;
            };
            if (stretch) |r| try cut(gpa, &out, r, size);
            stretch = .{ e.offset, e.offset + e.bytes };
        }
        if (stretch) |r| try cut(gpa, &out, r, size);
        return out.toOwnedSlice(gpa);
    }

    fn spanned(key: []const u8) bool {
        return std.mem.indexOf(u8, key, ".ffn.experts.") != null or std.mem.indexOf(u8, key, ".ffn.shared_experts.") != null;
    }

    fn cut(gpa: std.mem.Allocator, out: *std.ArrayList([2]u64), r: [2]u64, size: u64) !void {
        var at = r[0];
        while (at < r[1]) : (at += size) try out.append(gpa, .{ at, @min(at + size, r[1]) });
    }

    fn start(p: *Prefetch) void {
        for (&p.threads) |*th| {
            th.* = std.Thread.spawn(.{}, run, .{p}) catch break;
            p.started += 1;
        }
    }

    fn finish(p: *Prefetch) void {
        p.stop.store(true, .monotonic);
        p.join();
    }

    fn join(p: *Prefetch) void {
        for (p.threads[0..p.started]) |th| th.join();
        p.started = 0;
    }

    fn run(p: *Prefetch) void {
        const buf = std.heap.page_allocator.alloc(u8, chunk) catch return;
        defer std.heap.page_allocator.free(buf);
        while (!p.stop.load(.monotonic)) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.chunks.len) return;
            const c = p.chunks[i];
            while (c[0] > p.pos.load(.monotonic) + p.lead) {
                if (p.stop.load(.monotonic)) return;
                std.Io.sleep(p.io, .fromMilliseconds(2), .awake) catch {};
            }
            const n: usize = @intCast(@min(c[1] - c[0], chunk));
            var done: usize = 0;
            while (done < n) {
                const r = std.c.pread(p.fd, buf.ptr + done, n - done, @intCast(c[0] + done));
                if (r < 0) {
                    if (std.c.errno(r) == .INTR) continue;
                    return; // the loader reads it itself
                }
                if (r == 0) return;
                done += @intCast(r);
                _ = p.warmed.fetchAdd(@intCast(r), .monotonic);
            }
        }
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    src: Source,
    w: *Weights,
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    // A layer's expert entries read whole: experts() visits them out of file order, which defeats kernel readahead.
    span: []u8 = &.{},
    span_lo: u64 = 0,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes read as spans and the time they took, for the load's log line
    span_ns: u64 = 0,

    fn deinit(L: *Loader) void {
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try cuda.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    /// The entry's bytes, valid until the next entry() (a view into the span until endSpan).
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.spanned(key)) |bytes| return bytes;
        try L.host.resize(L.gpa, try L.src.size(key));
        try L.src.read(key, L.host.items);
        return L.host.items;
    }

    /// The entry's bytes in the span, when it lies inside it.
    fn spanned(L: *const Loader, key: []const u8) ?[]u8 {
        if (L.span.len == 0) return null;
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        const e = c.index.get(key) orelse return null;
        if (e.offset < L.span_lo or e.offset + e.bytes > L.span_lo + L.span.len) return null;
        return L.span[@intCast(e.offset - L.span_lo)..][0..@intCast(e.bytes)];
    }

    /// The cache bytes [lo, hi) holding every part experts() reads of a layer; null without a cache or an entry.
    fn expertSpan(L: *const Loader, prefixes: []const [3][]u8, pq: anytype) !?[2]u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        var kb: [256]u8 = undefined;
        var lo: u64 = std.math.maxInt(u64);
        var hi: u64 = 0;
        for (prefixes) |pp| for (0..3) |j| for ([_][]const u8{ "tr", "suh", "svh" }) |part| {
            const e = c.index.get(try plan.partKey(&kb, pp[j], pq.cols(j), pq.rows(j), part)) orelse return null;
            lo = @min(lo, e.offset);
            hi = @max(hi, e.offset + e.bytes);
        };
        return if (hi > lo) .{ lo, hi } else null;
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until endSpan; on failure each is read alone.
    fn beginSpan(L: *Loader, lo: u64, hi: u64) void {
        L.readSpan(lo, hi) catch |err| {
            std.log.warn("rank cache: reading bytes {d}..{d} whole failed ({t}); their entries are read one by one", .{ lo, hi, err });
            L.span = &.{};
        };
    }

    fn readSpan(L: *Loader, lo: u64, hi: u64) !void {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return,
        };
        if (hi <= lo or hi - lo > max_span) return;
        if (L.direct == null) {
            var path: [64]u8 = undefined;
            L.direct = try dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0));
        }
        const base = std.mem.alignBackward(u64, lo, dio.alignment);
        const need = dio.span(lo, @intCast(hi - lo));
        if (L.span_buf == null or L.span_buf.?.len < need) {
            if (L.span_buf) |b| std.heap.page_allocator.free(b);
            L.span_buf = null;
            L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), need);
        }
        const t0 = std.Io.Timestamp.now(c.io, .awake);
        try readWhole(L.direct.?, L.span_buf.?[0..need], base, span_piece);
        L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
        L.span_bytes += need;
        L.span = L.span_buf.?[@intCast(lo - base)..][0..@intCast(hi - lo)];
        L.span_lo = lo;
        if (c.pf) |pf| _ = pf.pos.fetchMax(hi, .monotonic);
    }

    fn endSpan(L: *Loader) void {
        L.span = &.{};
    }

    /// plain(name, dtype).cuda(): the entry as it is.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        return L.upload(tensor, try L.entry(try plan.plainKey(&kb, tensor, dtype)));
    }

    /// linear(prefix, cols, rows): Exl3Linear.from_tensors in strips.
    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const tr = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const t = try L.shape(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const kt = t[0];
        const nt = t[1];
        const w16 = t[2];
        if (w16 % 8 != 0 or nt % 8 != 0) return error.UnexpectedTensor;
        try L.aux.resize(L.gpa, tr.len);
        strips(tr, L.aux.items, kt, nt, w16 * 2);
        const words = try L.upload(try std.fmt.bufPrint(&nb, "{s}.words", .{prefix}), L.aux.items);
        const suh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "suh")));
        const svh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "svh")));
        return .{ .words = words, .suh = suh, .svh = svh, .k = @intCast(kt * 16), .n = @intCast(nt * 16), .k2 = @intCast(w16 / 8) };
    }

    /// A trellis entry's [kt, nt, w16].
    fn shape(L: *Loader, key: []const u8) ![3]usize {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 3) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1], e.shape[2] };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 3) return error.UnexpectedTensor;
                break :blk .{ s.shape[0], s.shape[1], s.shape[2] };
            },
        };
    }

    /// load_block's experts: exl3_parts of w1 / w3 by output columns and w2 by input rows for every expert and the
    /// shared one, packed as pack_trellises packs them, with prepare's tables. `half`: the rank's intermediate; `gu`:
    /// gate / up's columns of it here (the half, or a 2D node's blocks); `dcols`: down's output columns (null: all).
    fn experts(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, d: usize, rest: ?[2]usize, pair: ?u32) !Experts {
        const e_count = n + 1;
        const width = gu[1] - gu[0];
        const down_k = half[1] - half[0];
        const down_n = if (dcols) |dc| dc[1] - dc[0] else d;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const prefixes = try L.gpa.alloc([3][]u8, e_count);
        defer {
            for (prefixes) |pp| for (pp) |x| L.gpa.free(x);
            L.gpa.free(prefixes);
        }
        for (0..e_count) |e| {
            const ep = if (e < n) try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}", .{ p, e }) else try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts", .{p});
            for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| prefixes[e][j] = try std.fmt.allocPrint(L.gpa, "{s}.{s}", .{ ep, proj });
        }
        // exl3_parts' (cols, rows) of projection j: gate / up by output columns, down by input rows (and on a 2D
        // node by its output columns too)
        const Parts = struct {
            gu: [2]usize,
            half: [2]usize,
            dcols: ?[2]usize,
            fn cols(q: @This(), j: usize) ?[2]usize {
                return if (j < 2) q.gu else q.dcols;
            }
            fn rows(q: @This(), j: usize) ?[2]usize {
                return if (j == 2) q.half else null;
            }
        };
        const pq: Parts = .{ .gu = gu, .half = half, .dcols = dcols };
        // the parts below sit together in the cache, expert by expert: read them whole, then visit them in memory
        if (try L.expertSpan(prefixes, pq)) |extent| L.beginSpan(extent[0], extent[1]);
        defer L.endSpan();
        // sizes first: one buffer, gate trellises of every expert, then up, then down
        const sizes = try L.gpa.alloc(usize, 3 * e_count);
        defer L.gpa.free(sizes);
        var total: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            sizes[j * e_count + e] = try L.src.size(key);
            total += sizes[j * e_count + e];
        };
        var buf = try cuda.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 3 * e_count);
        defer L.gpa.free(ptrs);
        const k2s = try L.gpa.alloc(i32, 3 * e_count);
        defer L.gpa.free(k2s);
        var at: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            const tr = try L.entry(key);
            try buf.upload(at, tr);
            const t = try L.shape(key);
            ptrs[j * e_count + e] = buf.ptr + at;
            k2s[j * e_count + e] = @intCast(t[2] / 8);
            at += sizes[j * e_count + e];
        };
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        var x: Experts = undefined;
        x.trellis = buf.ptr;
        x.shared_gate = .{ ptrs[n], sizes[n] }; // j = 0 (gate), e = n (the shared expert)
        x.shared_up = .{ ptrs[e_count + n], sizes[e_count + n] };
        x.shared_down = .{ ptrs[2 * e_count + n], sizes[2 * e_count + n] };
        x.count = @intCast(e_count);
        x.dims = @intCast(d);
        x.width = @intCast(width);
        x.down_k = @intCast(down_k);
        x.down_n = @intCast(down_n);
        const tables = [_]*u64{ &x.gate_ptr, &x.up_ptr, &x.down_ptr };
        const k2t = [_]*u64{ &x.gate_k2, &x.up_k2, &x.down_k2 };
        for (0..3) |j| {
            tables[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.ptr{d}", .{ p, j }), std.mem.sliceAsBytes(ptrs[j * e_count ..][0..e_count]));
            k2t[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.k2{d}", .{ p, j }), std.mem.sliceAsBytes(k2s[j * e_count ..][0..e_count]));
        }
        x.k2_gu = .{ std.math.maxInt(u32), 0 };
        x.k2_d = .{ std.math.maxInt(u32), 0 };
        for (k2s[0 .. 2 * e_count]) |v| x.k2_gu = .{ @min(x.k2_gu[0], @as(u32, @intCast(v))), @max(x.k2_gu[1], @as(u32, @intCast(v))) };
        for (k2s[2 * e_count ..]) |v| x.k2_d = .{ @min(x.k2_d[0], @as(u32, @intCast(v))), @max(x.k2_d[1], @as(u32, @intCast(v))) };
        // stack(mats, j, n): every expert's scale row in order; suh_d is down's input signs on gate / up's blocks
        // (experts2d.prepare: the half's [gu - half), all of it but on a 2D node)
        const off = gu[0] - half[0];
        const stacks = [_]struct { dst: *u64, proj: usize, part: []const u8, len: usize, src_len: usize, off: usize, name: []const u8 }{
            .{ .dst = &x.suh_g, .proj = 0, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_g" },
            .{ .dst = &x.suh_u, .proj = 1, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_u" },
            .{ .dst = &x.svh_g, .proj = 0, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_g" },
            .{ .dst = &x.svh_u, .proj = 1, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_u" },
            .{ .dst = &x.suh_d, .proj = 2, .part = "suh", .len = width, .src_len = down_k, .off = off, .name = "suh_d" },
            .{ .dst = &x.svh_d, .proj = 2, .part = "svh", .len = down_n, .src_len = down_n, .off = 0, .name = "svh_d" },
        };
        for (stacks) |s| {
            try L.aux.resize(L.gpa, e_count * s.len * 2);
            for (0..e_count) |e| {
                const j = s.proj;
                const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), s.part));
                if (row.len != s.src_len * 2) return error.UnexpectedTensor;
                @memcpy(L.aux.items[e * s.len * 2 ..][0 .. s.len * 2], row[s.off * 2 ..][0 .. s.len * 2]);
            }
            s.dst.* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{s}", .{ p, s.name }), L.aux.items);
        }
        x.rest = null;
        if (rest) |rc| x.rest = try L.expertsRest(p, prefixes, n, half, dcols, rc, d, pair.?);
        return x;
    }

    /// experts2d.prepare_rest: the rest block's gate / up parts of the experts whose rest is this pair's (their
    /// trellises in one buffer), the tables over every expert (zeros where another node computes it), the remap and
    /// the owners.
    fn expertsRest(L: *Loader, p: []const u8, prefixes: []const [3][]u8, n: usize, half: [2]usize, dcols: ?[2]usize, rc: [2]usize, d: usize, mine: u32) !Rest {
        const e_count = n + 1;
        const ir = rc[1] - rc[0];
        if (rc[0] % 128 != 0 or ir % 128 != 0 or ir == 0) return error.UnsupportedShape;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        var total: usize = 0;
        for (0..e_count) |e| {
            if (plan.restPair(e, n) != mine) continue;
            for (0..2) |j| total += try L.src.size(try plan.partKey(&kb, prefixes[e][j], rc, null, "tr"));
        }
        if (total == 0) return error.NoRestHere;
        var buf = try cuda.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 2 * e_count);
        defer L.gpa.free(ptrs);
        const k2s = try L.gpa.alloc(i32, 2 * e_count);
        defer L.gpa.free(k2s);
        @memset(ptrs, 0);
        @memset(k2s, 0);
        const svh = try L.gpa.alloc(u8, 2 * e_count * ir * 2);
        defer L.gpa.free(svh);
        const suh_d = try L.gpa.alloc(u8, e_count * ir * 2);
        defer L.gpa.free(suh_d);
        @memset(svh, 0);
        @memset(suh_d, 0);
        const remap = try L.gpa.alloc(i32, e_count + 1);
        defer L.gpa.free(remap);
        const owner = try L.gpa.alloc(i32, e_count + 1);
        defer L.gpa.free(owner);
        var k2_gu: [2]u32 = .{ std.math.maxInt(u32), 0 };
        var at: usize = 0;
        for (0..e_count) |e| {
            const o = plan.restPair(e, n);
            owner[e] = @intCast(o);
            remap[e] = if (o == mine) @intCast(e) else @intCast(e_count);
            if (o != mine) continue;
            for (0..2) |j| {
                const key = try plan.partKey(&kb, prefixes[e][j], rc, null, "tr");
                const t = try L.shape(key);
                if (t[0] * 16 != d or t[1] * 16 != ir) return error.UnexpectedTensor;
                const tr = try L.entry(key);
                try buf.upload(at, tr);
                ptrs[j * e_count + e] = buf.ptr + at;
                const k2: u32 = @intCast(t[2] / 8);
                k2s[j * e_count + e] = @intCast(k2);
                k2_gu = .{ @min(k2_gu[0], k2), @max(k2_gu[1], k2) };
                at += tr.len;
                const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], rc, null, "svh"));
                if (row.len != ir * 2) return error.UnexpectedTensor;
                @memcpy(svh[(j * e_count + e) * ir * 2 ..][0 .. ir * 2], row);
            }
            // down's input signs over the half (its rows), at the rest's columns
            const drow = try L.entry(try plan.partKey(&kb, prefixes[e][2], dcols, half, "suh"));
            if (drow.len != (half[1] - half[0]) * 2) return error.UnexpectedTensor;
            @memcpy(suh_d[e * ir * 2 ..][0 .. ir * 2], drow[(rc[0] - half[0]) * 2 ..][0 .. ir * 2]);
        }
        remap[e_count] = @intCast(e_count);
        owner[e_count] = 0;
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.rest_trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        var r: Rest = undefined;
        r.width = @intCast(ir);
        r.k2_gu = k2_gu;
        r.mine = mine;
        r.gate_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_ptr0", .{p}), std.mem.sliceAsBytes(ptrs[0..e_count]));
        r.up_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_ptr1", .{p}), std.mem.sliceAsBytes(ptrs[e_count..]));
        r.gate_k2 = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_k20", .{p}), std.mem.sliceAsBytes(k2s[0..e_count]));
        r.up_k2 = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_k21", .{p}), std.mem.sliceAsBytes(k2s[e_count..]));
        r.svh_g = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_svh_g", .{p}), svh[0 .. e_count * ir * 2]);
        r.svh_u = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_svh_u", .{p}), svh[e_count * ir * 2 ..]);
        r.suh_d = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_suh_d", .{p}), suh_d);
        r.remap = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_remap", .{p}), std.mem.sliceAsBytes(remap));
        r.owner = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_owner", .{p}), std.mem.sliceAsBytes(owner));
        return r;
    }

    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: usize) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| lay.wo_a[g] = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        lay.groups = @intCast(ga[1]);
        lay.wo_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p}), s.woBCols(c), s.range(gl * c.o_lora));
        if (s.pair != null) {
            // the 2D column parts keep their TP2 slices' decode plans
            lay.wq_b.plan_n = @intCast(s.heads(c) * c.head_dim);
            lay.wo_b.plan_n = @intCast(c.hidden);
        }
        if (c.kv_sources.has(i)) {
            lay.comp_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) lay.comp_wgate = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null);
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                lay.idx_wk = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        lay.gate_b = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p}), .f32);
        const xp = s.expertParts(c);
        lay.experts = try L.experts(p, n_experts, xp.half, xp.gu, xp.dcols, c.hidden, xp.rest, s.pair);
        if (c.engram_layers.has(i)) {
            lay.engram_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)));
            if (s.pair != null) lay.engram_wkv.?.plan_n = @intCast((c.hc + 1) * c.hidden);
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

pub const LoadOptions = struct {
    draft_overlay: ?[]const u8 = null,
    io: ?std.Io = null,
    rank: ?u32 = null,
};

const DraftSpec = struct {
    dtype: ?rank_cache.DType,
    slice_heads: bool = false,
};

/// Allowed plain DSpark drafter tensors (the weights this loader copies whole or by TP2 head span onto `w.dspark`),
/// with the loader's dtype override and head-slice flag. Null rejects any other name.
pub fn draftPlainSpec(c: Config, name: []const u8) ?DraftSpec {
    if (c.draft_layers == 0) return null;
    if (std.mem.eql(u8, name, "mtp.0.main_norm.weight")) return .{ .dtype = null };
    var pbuf: [32]u8 = undefined;
    const last = std.fmt.bufPrint(&pbuf, "mtp.{d}.", .{c.draft_layers - 1}) catch return null;
    if (std.mem.startsWith(u8, name, last)) {
        const tail = name[last.len..];
        for ([_][]const u8{ "norm.weight", "markov_head.embed.weight", "markov_head.head.weight", "confidence_head.proj.weight" }) |want| {
            if (std.mem.eql(u8, tail, want)) return .{ .dtype = null };
        }
    }
    if (!std.mem.startsWith(u8, name, "mtp.")) return null;
    const rest = name["mtp.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const blk = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    if (blk >= c.draft_layers) return null;
    const sub = rest[dot + 1 ..];
    for ([_][]const u8{ "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn.gate.bias" }) |f32s| {
        if (std.mem.eql(u8, sub, f32s)) return .{ .dtype = .f32 };
    }
    if (std.mem.eql(u8, sub, "ffn.gate.weight")) return .{ .dtype = .f16 };
    if (std.mem.eql(u8, sub, "attn.attn_sink")) return .{ .dtype = .f32, .slice_heads = true };
    for ([_][]const u8{ "attn_norm.weight", "ffn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight" }) |same| {
        if (std.mem.eql(u8, sub, same)) return .{ .dtype = null };
    }
    return null;
}

fn dtypeFromSt(d: st.DType) ?rank_cache.DType {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .u8 => .u8,
        .f8_e4m3 => .f8e4m3,
        else => null,
    };
}

fn findNamed(named: []const Named, name: []const u8) ?Named {
    for (named) |n| if (std.mem.eql(u8, n.name, name)) return n;
    return null;
}

pub const OverlayItem = struct {
    name: []const u8,
    dtype: rank_cache.DType,
    file_begin: usize,
    file_end: usize,
    src_off: usize,
    copy_len: usize,
    dst_ptr: u64,
};

/// Validates every tensor in an overlay safetensors header against the allowed plain DSpark names, the source entry's
/// dtype and shape, and the loaded rank buffers in `named`, returning sorted copy items without touching the device.
pub fn planDraftOverlay(gpa: std.mem.Allocator, hdr: *const st.Header, src: Source, c: Config, tp2: plan.Split, named: []const Named, why: *config.Why) ![]OverlayItem {
    var out: std.ArrayList(OverlayItem) = .empty;
    errdefer out.deinit(gpa);
    var kb: [256]u8 = undefined;
    var it = hdr.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const e = kv.value_ptr.*;
        const spec = draftPlainSpec(c, name) orelse {
            why.set("unsupported tensor {s}", .{name});
            return error.BadDraftOverlay;
        };
        const key = try plan.plainKey(&kb, name, spec.dtype);
        const want = src.entryInfo(key) catch |err| {
            why.set("source entry {s} missing ({t})", .{ key, err });
            return error.BadDraftOverlay;
        };
        const got_dt = dtypeFromSt(e.dtype) orelse {
            why.set("tensor {s} has unsupported dtype {t}", .{ name, e.dtype });
            return error.BadDraftOverlay;
        };
        if (got_dt != want.dtype) {
            why.set("tensor {s} dtype mismatch: expected {s}, got {s}", .{ name, want.dtype.name(), got_dt.name() });
            return error.BadDraftOverlay;
        }
        if (e.rank != want.rank or !std.mem.eql(usize, e.shape[0..e.rank], want.shape[0..want.rank]) or e.end - e.begin != want.bytes) {
            why.set("tensor {s} shape mismatch against loaded checkpoint", .{name});
            return error.BadDraftOverlay;
        }
        var src_off: usize = 0;
        var copy_len: usize = want.bytes;
        if (spec.slice_heads) {
            const hs = tp2.headSpan(c);
            const es = want.dtype.size();
            if (want.rank != 1 or hs[0] + hs[1] > want.shape[0]) {
                why.set("tensor {s} head span out of range", .{name});
                return error.BadDraftOverlay;
            }
            src_off = hs[0] * es;
            copy_len = hs[1] * es;
        }
        const target = findNamed(named, name) orelse {
            why.set("loaded tensor {s} not found", .{name});
            return error.BadDraftOverlay;
        };
        if (target.len != copy_len) {
            why.set("tensor {s} device size {d} does not match slice {d}", .{ name, target.len, copy_len });
            return error.BadDraftOverlay;
        }
        try out.append(gpa, .{
            .name = name,
            .dtype = want.dtype,
            .file_begin = e.begin,
            .file_end = e.end,
            .src_off = src_off,
            .copy_len = copy_len,
            .dst_ptr = target.ptr,
        });
    }
    std.mem.sort(OverlayItem, out.items, {}, struct {
        fn lt(_: void, a: OverlayItem, b: OverlayItem) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);
    return out.toOwnedSlice(gpa);
}

fn overlayDigestUpdate(h: *std.crypto.hash.sha2.Sha256, item: OverlayItem, full_bytes: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, item.name.len, .little);
    h.update(&len_buf);
    h.update(item.name);
    h.update(&.{@intFromEnum(item.dtype)});
    std.mem.writeInt(u64, &len_buf, full_bytes.len, .little);
    h.update(&len_buf);
    h.update(full_bytes);
}

fn finalizeOverlayDigest(h: *std.crypto.hash.sha2.Sha256) u64 {
    var dg: [32]u8 = undefined;
    h.final(&dg);
    const raw = std.mem.readInt(u64, dg[0..8], .little);
    return if (raw == 0) 1 else raw;
}

fn applyDraftOverlay(L: *Loader, c: Config, tp2: plan.Split, io: std.Io, path: []const u8, rank: u32) !u64 {
    var f = try st.File.open(L.gpa, io, path);
    defer {
        f.release();
        f.close(io);
    }
    var why: config.Why = .{};
    const items = planDraftOverlay(L.gpa, &f.names, L.src, c, tp2, L.w.named.items, &why) catch |err| {
        if (why.len > 0) std.log.err("TF_DS_DRAFT_OVERLAY {s}: {s}", .{ path, why.text() });
        return err;
    };
    defer L.gpa.free(items);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var cnt_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &cnt_buf, items.len, .little);
    hasher.update(&cnt_buf);
    var total_bytes: usize = 0;
    for (items) |it| {
        const mapped = f.map.memory[f.data + it.file_begin .. f.data + it.file_end];
        // Stage through anonymous host memory once (direct mmap HtoD crawls on GB10) before hashing and HtoD.
        try L.host.resize(L.gpa, mapped.len);
        @memcpy(L.host.items, mapped);
        overlayDigestUpdate(&hasher, it, L.host.items);
        if (it.copy_len > 0) {
            try L.d.check(L.d.api.cuMemcpyHtoD_v2(it.dst_ptr, L.host.items[it.src_off..].ptr, it.copy_len), "cuMemcpyHtoD");
        }
        total_bytes += it.copy_len;
    }
    try L.d.check(L.d.api.cuStreamSynchronize(null), "cuStreamSynchronize");
    std.log.info("TF_DS_DRAFT_OVERLAY {s}: overlaid {d} drafter tensors ({d} bytes) on rank {d}", .{ path, items.len, total_bytes, rank });
    return finalizeOverlayDigest(&hasher);
}

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order).
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool) !Weights {
    return loadWith(gpa, d, src, c, s, dspark, .{});
}

/// load with optional post-load DSpark drafter overlay (`opts.draft_overlay`). Unset keeps load bit-exact.
pub fn loadWith(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, opts: LoadOptions) !Weights {
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w };
    defer L.deinit();
    var pf: Prefetch = undefined;
    var pf_chunks: [][2]u64 = &.{};
    defer gpa.free(pf_chunks);
    var pf_on = false;
    defer if (pf_on) pf.finish();
    if (src == .cache and Prefetch.on()) {
        const rc = src.cache;
        pf_chunks = try Prefetch.plan(gpa, rc.index, Prefetch.chunk);
        pf = .{ .io = rc.io, .fd = rc.file.handle, .chunks = pf_chunks };
        L.src.cache.pf = &pf;
        pf.start();
        pf_on = true;
    }
    w.embed = try L.plain("embed.weight", null);
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    w.head = try L.linear("head", vr, null);
    if (s.pair != null) w.head.plan_n = @intCast(s.vocab(c)); // the vocabulary half's plan
    w.vocab_lo = vr[0];
    w.vocab_hi = vr[1];
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    for (0..c.layers) |i| w.layers[i] = try L.block(c, s, try std.fmt.bufPrint(&nb, "layers.{d}", .{i}), i, c.experts);
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last}), null),
            .conf = try L.plain(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last}), null),
        };
        if (opts.draft_overlay) |path| if (path.len > 0) {
            const io = opts.io orelse switch (src) {
                .cache => |rc| rc.io,
                .shards => return error.MissingIo,
            };
            w.draft_overlay_sha = try applyDraftOverlay(&L, c, tp2, io, path, opts.rank orelse s.rank);
        };
    } else if (opts.draft_overlay) |path| if (path.len > 0) {
        std.log.warn("TF_DS_DRAFT_OVERLAY {s} ignored: drafter is not loaded", .{path});
    };
    if (L.span_bytes > 0) std.log.info("rank cache: {d:.1} GiB of expert entries read whole in {d:.1} s", .{ @as(f64, @floatFromInt(L.span_bytes)) / (1 << 30), @as(f64, @floatFromInt(L.span_ns)) / 1e9 });
    return w;
}

test "strips: each 128-column block's tiles in k order" {
    // kt 2, nt 16 (two blocks of 8 tiles), one byte a tile
    var src: [32]u8 = undefined;
    for (&src, 0..) |*x, i| x.* = @intCast(i);
    var out: [32]u8 = undefined;
    strips(&src, &out, 2, 16, 1);
    // block 0: k row 0 tiles 0..7, k row 1 tiles 16..23; block 1: tiles 8..15, then 24..31
    const want = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(u8, &want, &out);
}

test "rank cache span: entries read whole come back byte for byte, the rest one by one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // every boundary off the 4 KiB grid; "after" keeps the aligned end of [first, last] inside the file
    const name = "rank0of1-span.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "before", .dtype = "uint8", .shape = &.{5000}, .fill = 1 },
        .{ .key = "first", .dtype = "uint8", .shape = &.{3000}, .fill = 2 },
        .{ .key = "middle", .dtype = "uint8", .shape = &.{70001}, .fill = 3 },
        .{ .key = "last", .dtype = "uint8", .shape = &.{4096}, .fill = 4 },
        .{ .key = "after", .dtype = "uint8", .shape = &.{9000}, .fill = 5 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    var L: Loader = .{ .gpa = std.testing.allocator, .d = undefined, .src = .{ .cache = .{ .file = file, .index = &ix, .io = io } }, .w = undefined };
    defer L.deinit();

    const first = ix.get("first").?;
    const last = ix.get("last").?;
    L.beginSpan(first.offset, last.offset + last.bytes);
    try std.testing.expect(L.span.len > 0);
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "first", .len = 3000, .fill = 2 },
        .{ .key = "middle", .len = 70001, .fill = 3 },
        .{ .key = "last", .len = 4096, .fill = 4 },
    }) |want| {
        const got = L.spanned(want.key).?;
        try std.testing.expectEqual(want.len, got.len);
        for (got) |b| try std.testing.expectEqual(want.fill, b);
    }
    try std.testing.expect(L.spanned("before") == null);
    try std.testing.expect(L.spanned("after") == null);
    const before = try L.entry("before");
    try std.testing.expectEqual(@as(usize, 5000), before.len);
    for (before) |b| try std.testing.expectEqual(@as(u8, 1), b);
    L.endSpan();
    try std.testing.expect(L.spanned("first") == null);

    // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
    const pieces = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), 12 * dio.alignment);
    defer std.heap.page_allocator.free(pieces);
    try readWhole(L.direct.?, pieces, 0, dio.alignment);
    var buffered: [12 * dio.alignment]u8 = undefined;
    try std.testing.expectEqual(@as(usize, buffered.len), try file.readPositionalAll(io, &buffered, 0));
    try std.testing.expectEqualSlices(u8, &buffered, pieces);

    // a span that runs past the end of the file is given up, and its entries are still read one by one
    const after = ix.get("after").?;
    L.beginSpan(after.offset, after.offset + after.bytes + (1 << 20));
    try std.testing.expectEqual(@as(usize, 0), L.span.len);
    const tail = try L.entry("after");
    try std.testing.expectEqual(@as(usize, 9000), tail.len);
    for (tail) |b| try std.testing.expectEqual(@as(u8, 5), b);
}

test "load read-ahead: the entries read one at a time in file order, without a layer's experts, in chunks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const name = "rank0of1-prefetch.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "embed.weight|None", .dtype = "uint8", .shape = &.{100}, .fill = 1 },
        .{ .key = "layers.0.attn.wq|None", .dtype = "uint8", .shape = &.{50}, .fill = 2 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{300}, .fill = 3 },
        .{ .key = "layers.0.ffn.shared_experts.w2|None|None|suh", .dtype = "uint8", .shape = &.{20}, .fill = 4 },
        .{ .key = "layers.1.attn.wq|None", .dtype = "uint8", .shape = &.{70}, .fill = 5 },
        .{ .key = "norm.weight|None", .dtype = "uint8", .shape = &.{30}, .fill = 6 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    // [0, 150) before the experts, [470, 570) after them, in chunks of at most 64 bytes
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 64);
    defer std.testing.allocator.free(chunks);
    try std.testing.expectEqualSlices([2]u64, &.{ .{ 0, 64 }, .{ 64, 128 }, .{ 128, 150 }, .{ 470, 534 }, .{ 534, 570 } }, chunks);
}

test "load read-ahead: the loader reads the same bytes with the threads running, and they stop" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const name = "rank0of1-prefetch-read.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "a|None", .dtype = "uint8", .shape = &.{300000}, .fill = 7 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{200000}, .fill = 8 },
        .{ .key = "b|None", .dtype = "uint8", .shape = &.{123457}, .fill = 9 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks };
    const src: Source = .{ .cache = .{ .file = file, .index = &ix, .io = io, .pf = &pf } };
    pf.start();
    defer pf.finish();
    // the threads read every planned byte before the loader starts (the lead allows it all): they did the reading
    try waitWarmed(&pf, planned(chunks));
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "a|None", .len = 300000, .fill = 7 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .len = 200000, .fill = 8 },
        .{ .key = "b|None", .len = 123457, .fill = 9 },
    }) |want| {
        const out = try std.testing.allocator.alloc(u8, want.len);
        defer std.testing.allocator.free(out);
        try src.read(want.key, out);
        for (out) |x| try std.testing.expectEqual(want.fill, x);
    }
    try std.testing.expectEqual(ix.get("b|None").?.offset + 123457, pf.pos.load(.monotonic));
    pf.finish();
    try std.testing.expectEqual(@as(usize, 0), pf.started);
}

fn planned(chunks: []const [2]u64) u64 {
    var n: u64 = 0;
    for (chunks) |c| n += c[1] - c[0];
    return n;
}

/// Waits (up to 10 s) until the threads have read `want` bytes.
fn waitWarmed(pf: *Prefetch, want: u64) !void {
    var waited: usize = 0;
    while (pf.warmed.load(.monotonic) < want) : (waited += 1) {
        if (waited == 10_000) return error.TestTimedOut;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

fn prefetchFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !void {
    try rank_cache.writeFake(a, io, dir, name, &.{.{ .key = "a|None", .dtype = "uint8", .shape = &.{40000}, .fill = 7 }});
}

test "load read-ahead: the lead holds the threads back until the loader's reads move it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-lead.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-lead.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-lead.bin", .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    const base = chunks[0][0];
    // the loader has read nothing past the entry's start: only the chunks that start within the lead are read
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks, .lead = 4096 };
    pf.pos.store(base, .monotonic);
    pf.start();
    defer pf.finish();
    try waitWarmed(&pf, 8192);
    std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    try std.testing.expectEqual(@as(u64, 8192), pf.warmed.load(.monotonic));
    // the loader's read moves past the entry: the rest is read
    _ = pf.pos.fetchMax(chunks[chunks.len - 1][1], .monotonic);
    try waitWarmed(&pf, planned(chunks));
    try std.testing.expectEqual(planned(chunks), pf.warmed.load(.monotonic));
}

test "load read-ahead: finish stops threads held back by the lead" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-park.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-park.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-park.bin", .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks, .lead = 4096 };
    pf.pos.store(chunks[0][0], .monotonic);
    pf.start();
    defer pf.finish(); // a failed check below still stops the threads before chunks and pf go away
    try std.testing.expect(pf.started > 0);
    try waitWarmed(&pf, 8192);
    pf.finish();
    try std.testing.expectEqual(@as(usize, 0), pf.started);
    try std.testing.expect(pf.warmed.load(.monotonic) < planned(chunks));
}

test "load read-ahead: a chunk past the file's end is read as far as the file goes, and an unreadable file is left to the loader" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-short.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-short.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-short.bin", .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    // a short read (the chunk runs 4000 bytes past the end) and a chunk wholly past the end (end of file at once)
    const past = [_][2]u64{ .{ size - 100, size + 4000 }, .{ size + 10, size + 20 } };
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = &past };
    pf.start();
    pf.join();
    try std.testing.expectEqual(@as(u64, 100), pf.warmed.load(.monotonic));
    // a read that fails (here the descriptor is a directory's): the threads stop, and the loader's own read is unchanged
    var bad: Prefetch = .{ .io = io, .fd = tmp.dir.handle, .chunks = &past };
    bad.start();
    bad.join();
    try std.testing.expectEqual(@as(u64, 0), bad.warmed.load(.monotonic));
    const src: Source = .{ .cache = .{ .file = file, .index = &ix, .io = io, .pf = &bad } };
    const out = try std.testing.allocator.alloc(u8, 40000);
    defer std.testing.allocator.free(out);
    try src.read("a|None", out);
    for (out) |x| try std.testing.expectEqual(@as(u8, 7), x);
}

const TestStEntry = struct { name: []const u8, dtype: []const u8, shape: []const usize, fill: u8 };

fn writeTestSt(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, entries: []const TestStEntry) !void {
    var hdr: std.ArrayList(u8) = .empty;
    var body: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    for (entries, 0..) |e, i| {
        const dt = st.DType.parse(e.dtype).?;
        var n: usize = dt.size();
        for (e.shape) |d| n *= d;
        const begin = body.items.len;
        for (0..n) |k| try body.append(a, @truncate(e.fill +% k));
        if (i > 0) try hdr.appendSlice(a, ", ");
        try hdr.print(a, "\"{s}\": {{\"dtype\": \"{s}\", \"shape\": [", .{ e.name, e.dtype });
        for (e.shape, 0..) |d, j| try hdr.print(a, "{s}{d}", .{ if (j > 0) ", " else "", d });
        try hdr.print(a, "], \"data_offsets\": [{d}, {d}]}}", .{ begin, begin + n });
    }
    try hdr.append(a, '}');
    var file: std.ArrayList(u8) = .empty;
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.items.len, .little);
    try file.appendSlice(a, &len_buf);
    try file.appendSlice(a, hdr.items);
    try file.appendSlice(a, body.items);
    try dir.writeFile(io, .{ .sub_path = name, .data = file.items });
}

test "TF_DS_DRAFT_OVERLAY: draftPlainSpec admits only the 44 plain DSpark tensors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(arena.allocator(), @import("config.zig").test_config, &why);
    var n: usize = 0;
    const expected = [_]struct { []const u8, ?rank_cache.DType, bool }{
        .{ "mtp.0.main_norm.weight", null, false },
        .{ "mtp.2.norm.weight", null, false },
        .{ "mtp.2.markov_head.embed.weight", null, false },
        .{ "mtp.2.markov_head.head.weight", null, false },
        .{ "mtp.2.confidence_head.proj.weight", null, false },
    };
    for (expected) |e| {
        const s = draftPlainSpec(c, e[0]).?;
        try std.testing.expectEqual(e[1], s.dtype);
        try std.testing.expectEqual(e[2], s.slice_heads);
        n += 1;
    }
    for (0..3) |j| {
        const pats = [_]struct { []const u8, ?rank_cache.DType, bool }{
            .{ "hc_attn_fn", .f32, false },        .{ "hc_attn_scale", .f32, false },    .{ "hc_attn_base", .f32, false },
            .{ "hc_ffn_fn", .f32, false },         .{ "hc_ffn_scale", .f32, false },     .{ "hc_ffn_base", .f32, false },
            .{ "attn_norm.weight", null, false },  .{ "ffn_norm.weight", null, false },  .{ "attn.q_norm.weight", null, false },
            .{ "attn.kv_norm.weight", null, false }, .{ "attn.attn_sink", .f32, true },  .{ "ffn.gate.weight", .f16, false },
            .{ "ffn.gate.bias", .f32, false },
        };
        for (pats) |p| {
            const nm = try std.fmt.allocPrint(arena.allocator(), "mtp.{d}.{s}", .{ j, p[0] });
            const s = draftPlainSpec(c, nm).?;
            try std.testing.expectEqual(p[1], s.dtype);
            try std.testing.expectEqual(p[2], s.slice_heads);
            n += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 44), n);
    for ([_][]const u8{
        "layers.0.attn_norm.weight",
        "mtp.0.main_proj.weight",
        "mtp.0.norm.weight",
        "mtp.1.markov_head.head.weight",
        "mtp.3.attn_norm.weight",
        "mtp.0.ffn.experts.0.w1",
        "embed.weight",
    }) |bad| try std.testing.expect(draftPlainSpec(c, bad) == null);
}

test "TF_DS_DRAFT_OVERLAY: plans, validates shapes and dtypes, and slices attn_sink by TP2 rank" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(a, @import("config.zig").test_config, &why);

    // Toy source entries matching real DSpark dtypes and attn_sink [64] head count.
    try rank_cache.writeFake(a, io, tmp.dir, "rank0of2-test.bin", &.{
        .{ .key = "mtp.0.main_norm.weight|None", .dtype = "bfloat16", .shape = &.{16}, .fill = 1 },
        .{ .key = "mtp.2.norm.weight|None", .dtype = "bfloat16", .shape = &.{16}, .fill = 2 },
        .{ .key = "mtp.2.markov_head.embed.weight|None", .dtype = "bfloat16", .shape = &.{ 8, 4 }, .fill = 3 },
        .{ .key = "mtp.2.markov_head.head.weight|None", .dtype = "float16", .shape = &.{ 8, 4 }, .fill = 4 },
        .{ .key = "mtp.2.confidence_head.proj.weight|None", .dtype = "float16", .shape = &.{ 1, 12 }, .fill = 5 },
        .{ .key = "mtp.0.attn.attn_sink|torch.float32", .dtype = "float32", .shape = &.{64}, .fill = 6 },
        .{ .key = "mtp.1.ffn.gate.weight|torch.float16", .dtype = "float16", .shape = &.{ 4, 16 }, .fill = 7 },
        .{ .key = "mtp.1.ffn.gate.bias|torch.float32", .dtype = "float32", .shape = &.{4}, .fill = 8 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of2-test.bin");
    defer ix.deinit();
    var cache_f = try tmp.dir.openFile(io, "rank0of2-test.bin", .{});
    defer cache_f.close(io);
    const src: Source = .{ .cache = .{ .file = cache_f, .index = &ix, .io = io } };

    const overlay_entries = [_]TestStEntry{
        .{ .name = "mtp.2.markov_head.head.weight", .dtype = "F16", .shape = &.{ 8, 4 }, .fill = 10 },
        .{ .name = "mtp.2.markov_head.embed.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .fill = 20 },
        .{ .name = "mtp.2.confidence_head.proj.weight", .dtype = "F16", .shape = &.{ 1, 12 }, .fill = 30 },
        .{ .name = "mtp.0.attn.attn_sink", .dtype = "F32", .shape = &.{64}, .fill = 40 },
        .{ .name = "mtp.1.ffn.gate.weight", .dtype = "F16", .shape = &.{ 4, 16 }, .fill = 50 },
        .{ .name = "mtp.1.ffn.gate.bias", .dtype = "F32", .shape = &.{4}, .fill = 60 },
    };
    try writeTestSt(a, io, tmp.dir, "good.safetensors", &overlay_entries);
    // Same tensors in reversed header order must hash to the same overlay digest.
    const rev_entries = [_]TestStEntry{
        overlay_entries[5], overlay_entries[4], overlay_entries[3], overlay_entries[2], overlay_entries[1], overlay_entries[0],
    };
    try writeTestSt(a, io, tmp.dir, "good_rev.safetensors", &rev_entries);

    const good_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "good.safetensors" });
    const rev_path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "good_rev.safetensors" });
    var st_good = try st.File.open(std.testing.allocator, io, good_path);
    defer st_good.close(io);
    var st_rev = try st.File.open(std.testing.allocator, io, rev_path);
    defer st_rev.close(io);

    const named = [_]Named{
        .{ .name = @constCast("mtp.0.main_norm.weight"), .ptr = 0x1000, .len = 32 },
        .{ .name = @constCast("mtp.2.markov_head.embed.weight"), .ptr = 0x2000, .len = 64 },
        .{ .name = @constCast("mtp.2.markov_head.head.weight"), .ptr = 0x3000, .len = 64 },
        .{ .name = @constCast("mtp.2.confidence_head.proj.weight"), .ptr = 0x4000, .len = 24 },
        .{ .name = @constCast("mtp.0.attn.attn_sink"), .ptr = 0x5000, .len = 128 },
        .{ .name = @constCast("mtp.1.ffn.gate.weight"), .ptr = 0x6000, .len = 128 },
        .{ .name = @constCast("mtp.1.ffn.gate.bias"), .ptr = 0x7000, .len = 16 },
    };

    var why_ov: config.Why = .{};
    const p0 = try planDraftOverlay(std.testing.allocator, &st_good.names, src, c, .{ .rank = 0, .world = 2 }, &named, &why_ov);
    defer std.testing.allocator.free(p0);
    const p1 = try planDraftOverlay(std.testing.allocator, &st_good.names, src, c, .{ .rank = 1, .world = 2 }, &named, &why_ov);
    defer std.testing.allocator.free(p1);
    const pr = try planDraftOverlay(std.testing.allocator, &st_rev.names, src, c, .{ .rank = 0, .world = 2 }, &named, &why_ov);
    defer std.testing.allocator.free(pr);

    try std.testing.expectEqual(@as(usize, 6), p0.len);
    // attn_sink is first alphabetically (mtp.0.attn.attn_sink): rank 0 reads [0..128), rank 1 reads [128..256).
    try std.testing.expectEqualStrings("mtp.0.attn.attn_sink", p0[0].name);
    try std.testing.expectEqual(@as(usize, 0), p0[0].src_off);
    try std.testing.expectEqual(@as(usize, 128), p0[0].copy_len);
    try std.testing.expectEqual(@as(usize, 128), p1[0].src_off);
    try std.testing.expectEqual(@as(usize, 128), p1[0].copy_len);
    // confidence_head (24 B) and markov_head.{embed,head} (64 B each) remain replicated [0..len) on both ranks.
    try std.testing.expectEqualStrings("mtp.2.confidence_head.proj.weight", p1[3].name);
    try std.testing.expectEqual(@as(usize, 24), p1[3].copy_len);
    try std.testing.expectEqual(@as(usize, 0), p1[3].src_off);
    try std.testing.expectEqualStrings("mtp.2.markov_head.embed.weight", p1[4].name);
    try std.testing.expectEqual(@as(usize, 64), p1[4].copy_len);
    try std.testing.expectEqual(@as(usize, 0), p1[4].src_off);
    try std.testing.expectEqualStrings("mtp.2.markov_head.head.weight", p1[5].name);
    try std.testing.expectEqual(@as(usize, 64), p1[5].copy_len);
    try std.testing.expectEqual(@as(usize, 0), p1[5].src_off);

    const digest = struct {
        fn run(f: *const st.File, items: []const OverlayItem) u64 {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            var cb: [8]u8 = undefined;
            std.mem.writeInt(u64, &cb, items.len, .little);
            h.update(&cb);
            for (items) |it| overlayDigestUpdate(&h, it, f.map.memory[f.data + it.file_begin .. f.data + it.file_end]);
            return finalizeOverlayDigest(&h);
        }
    }.run;
    const d0 = digest(&st_good, p0);
    try std.testing.expect(d0 != 0);
    try std.testing.expectEqual(d0, digest(&st_good, p1));
    try std.testing.expectEqual(d0, digest(&st_rev, pr));

    // Reject unknown tensor, wrong dtype, and wrong shape (including pre-sliced attn_sink).
    const bad_cases = [_]struct { []const u8, []const u8, []const usize }{
        .{ "layers.0.attn_norm.weight", "BF16", &.{16} },
        .{ "mtp.2.markov_head.head.weight", "F32", &.{ 8, 4 } },
        .{ "mtp.1.ffn.gate.weight", "BF16", &.{ 4, 16 } },
        .{ "mtp.0.attn.attn_sink", "F32", &.{32} },
        .{ "mtp.2.markov_head.embed.weight", "BF16", &.{ 4, 4 } },
    };
    for (bad_cases, 0..) |bc, idx| {
        const fname = try std.fmt.allocPrint(a, "bad-{d}.safetensors", .{idx});
        try writeTestSt(a, io, tmp.dir, fname, &.{.{ .name = bc[0], .dtype = bc[1], .shape = bc[2], .fill = 1 }});
        const fpath = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, fname });
        var sf = try st.File.open(std.testing.allocator, io, fpath);
        defer sf.close(io);
        why_ov = .{};
        try std.testing.expectError(error.BadDraftOverlay, planDraftOverlay(std.testing.allocator, &sf.names, src, c, .{ .rank = 0, .world = 2 }, &named, &why_ov));
        try std.testing.expect(std.mem.indexOf(u8, why_ov.text(), bc[0]) != null);
    }
}
