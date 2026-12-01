//! Inkling 2's attention kernels (inkling2/attention.cu): the launch plan's geometry and the four launches.
const std = @import("std");
const cuda = @import("cuda");

pub const head_dim = 128;
pub const d_rel = 16;
pub const extent = 1024;
/// Keys a tile of tf_ink2_attn reads at once, and (row, head) pairs a block holds.
pub const tile_keys = 64;
pub const tile_pairs = 64;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so a row's bits never depend on its call.
pub const sliding_chunk = 256;
pub const global_chunk = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each in its own block (attention.cu kSub).
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
/// Most rows a call splits its global chunks for (beyond, the tiles fill the GPU without it).
pub const split_rows = 64;
/// A prompt block's (row, head) pairs (8 warps) and its three K/V tile stages.
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prompt_shared = 3 * 2 * tile_keys * head_dim * 2;

/// One stream's rows in a call (attention.cu's Seg): rows row0.. at positions p0.., its caches `off` elements in.
pub const Seg = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
/// A block's (row, head) pairs: segment `seg`, pairs m0..m0+63 of it (attention.cu's int2).
pub const Tile = extern struct { seg: i32, m0: i32 };

/// A layer's cache shape for the kernels: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,

    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }

    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = global_chunk, .tau = true };
    }

    /// Bytes of one stream's K (or V) cache on a rank with `kv` key heads (bf16 rows).
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }

    /// The same as fp8 codes plus their fp32 scale a (key head, slot) (--kv-cache fp8).
    pub fn cacheBytes8(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * (head_dim + 4);
    }
};

/// A layer's caches (addresses): K and V rows; with `ks`/`vs`, fp8 codes and their fp32 scale a (key head, slot),
/// the scale of the row at element offset e at ks[e / 128] (bf16 rows when 0).
pub const Cache = struct {
    k: u64,
    v: u64,
    ks: u64 = 0,
    vs: u64 = 0,

    pub fn fp8(c: Cache) bool {
        return c.ks != 0;
    }
};

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}

/// The tiles of a call's segments, `group` query heads a key head; returns how many were written.
pub fn tiles(segs: []const Seg, group: u32, out: []Tile) error{TooManyTiles}!usize {
    var n: usize = 0;
    for (segs, 0..) |s, i| {
        var m: usize = 0;
        while (m < @as(usize, @intCast(s.n)) * group) : (m += tile_pairs) {
            if (n == out.len) return error.TooManyTiles;
            out[n] = .{ .seg = @intCast(i), .m0 = @intCast(m) };
            n += 1;
        }
    }
    return n;
}

pub fn tileCount(rows: usize, group: u32) usize {
    return std.math.divCeil(usize, rows * group, tile_pairs) catch unreachable;
}

/// Chunks a call addresses: up to its last position's.
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums plus each chunk's max and total).
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}

pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

pub const Kernels = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    rel_table: cuda.Function,
    attn: cuda.Function,
    attn_fold: cuda.Function,
    merge: cuda.Function,
    pmod: cuda.Module,
    attn_prompt: cuda.Function,
    // fp8 caches: the same launches with the scales after their arguments
    prep8: cuda.Function,
    attn8: cuda.Function,
    attn_fold8: cuda.Function,
    attn_prompt8: cuda.Function,
    // sliding prompt rows: attention, sink and gate in one launch (TF_INKLING2_SLIDE_PROMPT)
    attn_slide: cuda.Function,
    attn_slide8: cuda.Function,
    attn_db: cuda.Function, // tf_ink2_attn with the next K/V tile prefetched (bf16 caches, TF_INKLING2_ATTN_DB)
    attn8_db: cuda.Function, // tf_ink2_attn8 with the next tile's codes and scales prefetched (fp8 caches, TF_INKLING2_ATTN8_DB)
    attn8_mw: cuda.Function, // fp8 decode rows (1..8) without a K/V tile in shared memory (TF_INKLING2_ATTN8_FAST)

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_attn);
        errdefer mod.unload();
        var pmod = try cuda.Module.load(d, cuda.kernels.inkling2_pattn);
        errdefer pmod.unload();
        const attn_prompt = try pmod.function("tf_ink2_attn_prompt");
        try attn_prompt.allowDynamicShared(prompt_shared);
        const attn_prompt8 = try pmod.function("tf_ink2_attn_prompt8");
        try attn_prompt8.allowDynamicShared(prompt_shared);
        const attn_slide = try pmod.function("tf_ink2_attn_slide");
        try attn_slide.allowDynamicShared(prompt_shared);
        const attn_slide8 = try pmod.function("tf_ink2_attn_slide8");
        try attn_slide8.allowDynamicShared(prompt_shared);
        const attn_db = try mod.function("tf_ink2_attn_db");
        try attn_db.allowDynamicShared(db_shared);
        const attn8_db = try mod.function("tf_ink2_attn8_db");
        try attn8_db.allowDynamicShared(db8_shared);
        const attn8_mw = try mod.function("tf_ink2_attn8_mw");
        _ = fastMode(); // prints the mode once
        return .{
            .attn8_mw = attn8_mw,
            .attn_db = attn_db,
            .attn8_db = attn8_db,
            .attn_slide = attn_slide,
            .attn_slide8 = attn_slide8,
            .mod = mod,
            .pmod = pmod,
            .attn_prompt = attn_prompt,
            .attn_prompt8 = attn_prompt8,
            .prep8 = try mod.function("tf_ink2_prep8"),
            .attn8 = try mod.function("tf_ink2_attn8"),
            .attn_fold8 = try mod.function("tf_ink2_attn_fold8"),
            .prep = try mod.function("tf_ink2_prep"),
            .rel_table = try mod.function("tf_ink2_rel_table"),
            .attn = try mod.function("tf_ink2_attn"),
            .attn_fold = try mod.function("tf_ink2_attn_fold"),
            .merge = try mod.function("tf_ink2_merge"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.pmod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

/// The constants tf_ink2_prep takes from config.json.
pub const Prep = struct { qk_clip: f32, rel_clip: f32, floor: f32, alpha: f32, eps: f32 };

/// The rows' device inputs and outputs (addresses); row arrays are `rows` long, the caches the layer's.
pub const Rows = struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos: u64,
    seg_of: u64,
    segs: u64,
    tiles: u64,
    n_tiles: u32,
    last_pos: u32, // the call's latest row position (a global layer's chunks run to it)
    streams: u32 = 1, // segments in `segs`: one stream's prompt rows take the prompt kernel
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try goShared(f, s, grid, threads, 0, a);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

/// Whether heads split into whole groups (query head h reads key head h / (heads / kv_heads)): Small 24/4, Mini 24/8.
pub fn headsFit(r: Rows) error{Inkling2Heads}!void {
    if (r.heads == 0 or r.kv_heads == 0 or r.heads % r.kv_heads != 0) return error.Inkling2Heads;
}

/// q, rel (per head) and k, v (per key head, written to the caches at pos % ring) from the projections' rows.
pub fn prep(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    try headsFit(r);
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    if (kv.fp8()) {
        a.add(kv.ks);
        a.add(kv.vs);
    }
    try go(if (kv.fp8()) k.prep8 else k.prep, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][1024].
pub fn relTable(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    try go(k.rel_table, s, .{ .x = r.rows * r.heads }, 128, &a); // 128 threads x 8 columns: the 1,024 offsets
}

/// Attention into chunk partials (`stride` a row and head; a split call's sub-chunks), then the ordered merge.
pub fn attend(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    try headsFit(r);
    if (slotsFor(l, r.last_pos + 1) > stride) return error.Inkling2Partials;
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    var slots_rh = stride; // partials a row and head
    var per: u32 = 1; // partials a chunk: its sub-chunks' when split
    var m_chunk = l.chunk; // the merge's chunk: 64 keys after a fast sliding call
    if (l.window > 0 and r.streams == 1 and r.rows >= slide_rows and slideOn() and S_check.on and std.c.getenv("TF_INKLING2_SLIDE_CHECK") != null) {
        // debug: the old path into `out`, kept aside, then the fused one, compared word for word
        const D = struct {
            var keep: ?cuda.DeviceBuffer = null;
            var res: ?cuda.DeviceBuffer = null;
            var calls: usize = 0;
        };
        const n: usize = @as(usize, r.rows) * r.heads * head_dim;
        const d = k.mod.d;
        if (D.keep == null) {
            D.keep = try cuda.DeviceBuffer.alloc(d, prompt_rows_max * 32 * head_dim * 2);
            D.res = try cuda.DeviceBuffer.alloc(d, 16);
        }
        S_check.on = false;
        try attend(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out);
        S_check.on = true;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(D.keep.?.ptr, out, n * 2, s.handle), "copy");
        try d.check(d.api.cuMemsetD8Async(D.res.?.ptr, 0, 16, s.handle), "memset");
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        if (std.c.getenv("TF_INKLING2_SLIDE_CHECK_PART") != null and !kv.fp8()) {
            const f = try k.pmod.function("tf_ink2_attn_slidep");
            try f.allowDynamicShared(prompt_shared);
            p.add(part_o);
            p.add(part_ml);
            p.add(int(stride));
            try goShared(f, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, prompt_shared, &p);
            var b: cuda.Args = .{};
            for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
            for ([_]u32{ r.heads, l.window, l.chunk, 0, stride, 1 }) |v| b.add(int(v));
            try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
        } else try goShared(if (kv.fp8()) k.attn_slide8 else k.attn_slide, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, prompt_shared, &p);
        var c: cuda.Args = .{};
        c.add(D.keep.?.ptr);
        c.add(out);
        c.add(@as(i64, @intCast(n)));
        c.add(D.res.?.ptr);
        try go(try k.pmod.function("tf_ink2_slide_cmp"), s, .{ .x = 256 }, 256, &c);
        try s.synchronize();
        var res: [4]u32 = undefined;
        try cuda.memory.download(d, D.res.?.ptr, std.mem.sliceAsBytes(&res));
        D.calls += 1;
        if (res[0] != 0 or D.calls % 40 == 0) std.debug.print("[slide-check] call {d} rows {d}: {d} differing of {d}; first at {d} (row {d} head {d} dim {d}) old {x} new {x}\n", .{ D.calls, r.rows, res[0], n, res[1], res[1] / (r.heads * head_dim), (res[1] / head_dim) % r.heads, res[1] % head_dim, res[2], res[3] });
        return;
    }
    if (l.window > 0 and r.streams == 1 and r.rows >= slide_rows and slideOn() and S_check.on) {
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        return goShared(if (kv.fp8()) k.attn_slide8 else k.attn_slide, s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, prompt_shared, &p);
    }
    const fl = fastSliding(l);
    if (l.window > 0 and fastFor(r, kv, false) and @as(usize, r.rows) * r.heads * slotsFor(fl, 1) <= slots) {
        // 64-key chunks, a block each: 18 z blocks a key head; the merge folds a row's 17 slots in order
        m_chunk = fl.chunk;
        slots_rh = slotsFor(fl, 1);
        try fastGo(k, s, r, fl, slots_rh, false, fastSlideZ(r.heads / r.kv_heads, l), scale, q, kv, tab, part_o, part_ml);
    } else if (l.window > 0) {
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(0));
        addScales(&a, kv);
        try attnGo(k, s, kv, .{ .x = r.n_tiles, .y = r.kv_heads, .z = tileChunks(r.heads / r.kv_heads, l) }, &a, false);
    } else if (split(r, stride, slots)) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so graphs replay by stride
        per = subs;
        slots_rh = stride * subs;
        if (fastFor(r, kv, true)) {
            try fastGo(k, s, r, l, slots_rh, true, zBlocks(slots_rh, r.n_tiles * r.kv_heads), scale, q, kv, tab, part_o, part_ml);
        } else {
            for ([_]u32{ r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh }) |v| a.add(int(v));
            a.add(scale);
            a.add(int(1));
            addScales(&a, kv);
            try attnGo(k, s, kv, .{ .x = r.n_tiles, .y = r.kv_heads, .z = zBlocks(slots_rh, r.n_tiles * r.kv_heads) }, &a, true);
        }
    } else if (r.streams == 1) { // one stream's rows: 128 pairs a block share each K/V tile, the fold's bits
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| p.add(int(v));
        p.add(scale);
        addScales(&p, kv);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        try goShared(if (kv.fp8()) k.attn_prompt8 else k.attn_prompt, s, .{ .x = blocks, .y = r.kv_heads, .z = stride }, prompt_threads, prompt_shared, &p);
    } else { // a block a chunk, its sub-chunks folded in order
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        addScales(&a, kv);
        try go(if (kv.fp8()) k.attn_fold8 else k.attn_fold, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = stride }, 128, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
    for ([_]u32{ r.heads, l.window, m_chunk, 0, slots_rh, per }) |v| b.add(int(v));
    try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
}

const S_check = struct {
    var on: bool = true;
};
const prompt_rows_max = 4096;

/// One stream's rows from which a sliding call takes tf_ink2_attn_slide (prompt passes).
pub const slide_rows = 64;

/// TF_INKLING2_SLIDE_PROMPT=0: sliding prompt rows through tf_ink2_attn's chunk partials and tf_ink2_merge, as before
/// (the fused kernel folds the same partial bits in the merge's order).
fn slideOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_SLIDE_PROMPT")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// TF_INKLING2_GLOBAL_ZCAP: z blocks of a split global call. The call has a slot for every sub-chunk of the configured
/// window (256 at 262,144 tokens), most of them past every row; each z block takes every gridDim.z-th slot in turn
/// (attention.cu), so the partials are the same bits whatever the grid. Unset: about two waves of resident blocks
/// (two a GB10 SM) over the call's (tile, key head) pairs; 0 launches a block a slot, as before; N caps at N.
fn zBlocks(slots_rh: u32, pairs: u32) u32 {
    const S = struct {
        var v: ?u32 = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_GLOBAL_ZCAP")) |e| std.fmt.parseInt(u32, std.mem.span(e), 10) catch 0 else std.math.maxInt(u32);
    const cap = S.v.?;
    if (cap == 0) return slots_rh;
    const want = if (cap == std.math.maxInt(u32)) @max(4, std.math.divCeil(u32, 192, @max(1, pairs)) catch unreachable) else cap;
    return @min(slots_rh, want);
}

/// Two stages of a 64-key K and V tile (136-half rows): tf_ink2_attn_db's dynamic shared memory.
const db_shared: u32 = 2 * 2 * tile_keys * (head_dim + 8) * 2;

/// TF_INKLING2_ATTN_DB=0: tf_ink2_attn loads each K/V tile before summing it, as before (the prefetching form: same bits).
fn dbOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_ATTN_DB")) |e| e[0] != '0' else true;
    return S.v.?;
}

/// One 64-key K and V tile (2 x 17,408 bytes), then two stages of codes and scales (2 x 16,896 bytes):
/// tf_ink2_attn8_db's dynamic shared memory (attention.cu stage8 after the tile).
const db8_shared: u32 = 2 * tile_keys * (head_dim + 8) * 2 + 2 * (2 * tile_keys * head_dim + 2 * tile_keys * 4);

/// TF_INKLING2_ATTN8_DB: which fp8 attention calls prefetch their next tile's codes and scales (tf_ink2_attn8_db).
/// Unset or 0: none, as before. 1: every call. 2: sliding calls only. 3: global calls only.
fn db8Mode() u8 {
    const S = struct {
        var v: ?u8 = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_INKLING2_ATTN8_DB")) |e| std.fmt.parseInt(u8, std.mem.span(e), 10) catch 0 else 0;
    return @min(S.v.?, 3);
}

fn attnGo(k: *const Kernels, s: cuda.Stream, kv: Cache, grid: cuda.Dim3, a: *cuda.Args, global: bool) !void {
    if (kv.fp8()) {
        // fp8: TF_INKLING2_ATTN8_DB picks the prefetching form of the same tiles, codes and sums
        const mode = db8Mode();
        if (mode == 1 or (mode == 2 and !global) or (mode == 3 and global))
            return goShared(k.attn8_db, s, grid, 128, db8_shared, a);
        return go(k.attn8, s, grid, 128, a);
    }
    if (dbOn()) return goShared(k.attn_db, s, grid, 128, db_shared, a);
    return go(k.attn, s, grid, 128, a);
}

/// An fp8 cache's scales after a launch's arguments (none for bf16 caches: their kernels take none).
fn addScales(a: *cuda.Args, kv: Cache) void {
    if (!kv.fp8()) return;
    a.add(kv.ks);
    a.add(kv.vs);
}

/// Most rows a call takes tf_ink2_attn8_mw for (DFlash2's verify rows), its pairs a block and its threads (4 warps).
pub const fast_rows = 8;
pub const fast_pairs = 8;
pub const fast_threads = 128;
/// A fast sliding call's chunk: a block reads 64 keys, so the 1,024-key window spreads over 17 blocks a key head.
pub const fast_slide_chunk = 64;
/// tf_ink2_attn8_mw's static shared memory: three warps' parked sums (12,288), their max and total (256), q (2,048).
pub const fast_shared = 3 * 32 * 32 * 4 + 4 * fast_pairs * 8 + 4 * 32 * 16;

/// TF_INKLING2_ATTN8_FAST: which fp8 decode calls (1..8 rows) take tf_ink2_attn8_mw. Unset or 0: none
/// (tf_ink2_attn8 or attn8_db as before). 1: global and sliding. 2: global only. 3: sliding only. Read once; a test
/// sets it directly.
pub var fast_mode: ?u8 = null;

pub fn parseFast(e: ?[*:0]const u8) u8 {
    const v = std.fmt.parseInt(u8, std.mem.span(e orelse return 0), 10) catch return 0;
    return if (v > 3) 0 else v;
}

pub fn fastMode() u8 {
    if (fast_mode == null) {
        const v = parseFast(std.c.getenv("TF_INKLING2_ATTN8_FAST"));
        fast_mode = v;
        const what = [_][]const u8{ "off (tf_ink2_attn8)", "global and sliding", "global only", "sliding only" };
        std.debug.print("inkling2: TF_INKLING2_ATTN8_FAST={d}: tf_ink2_attn8_mw {s}\n", .{ v, what[v] });
    }
    return fast_mode.?;
}

/// Whether an fp8 call of 1..8 rows takes tf_ink2_attn8_mw (a split global call or a sliding call).
pub fn fastFor(r: Rows, kv: Cache, global: bool) bool {
    if (!kv.fp8() or r.rows == 0 or r.rows > fast_rows) return false;
    const m = fastMode();
    return m == 1 or (m == 2 and global) or (m == 3 and !global);
}

/// Blocks a tile's pairs take: 8 pairs each (Mini: 1 row, 1 block; 8 rows, 3 blocks).
pub fn fastPairBlocks(rows: u32, group: u32) u32 {
    return std.math.divCeil(u32, @min(rows * group, tile_pairs), fast_pairs) catch unreachable;
}

/// A sliding layer as a fast call cuts it: 64-key chunks, so `slotsFor` gives its partials a row and head (17).
pub fn fastSliding(l: Layer) Layer {
    var f = l;
    if (l.window > 0) f.chunk = fast_slide_chunk;
    return f;
}

/// z blocks of a fast sliding call: the chunks a block's keys span (8 pairs: rows up to ceil(7 / group) apart, plus
/// the window before them), counted from its first key's chunk. Mini: 18.
pub fn fastSlideZ(group: u32, l: Layer) u32 {
    const span = std.math.divCeil(u32, fast_pairs - 1, group) catch unreachable;
    return (span + l.window - 1) / fast_slide_chunk + 2;
}

/// The partial slot a fast block stores chunk `c` of a pair at `pos` in, as tf_ink2_attn8_mw computes it (sliding:
/// partialSlot over 64-key chunks; split global: chunk c's sub-chunk `sub`); null when it stores nothing.
pub fn fastSlot(l: Layer, c: usize, sub: usize, pos: usize) ?usize {
    if (l.window > 0) return partialSlot(fastSliding(l), c, pos);
    if (c > pos / l.chunk or c * l.chunk + sub * global_sub > pos) return null;
    return c * subs + sub;
}

fn fastGo(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, slots_rh: u32, global: bool, z: u32, scale: f32, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64) !void {
    const pgs = fastPairBlocks(r.rows, r.heads / r.kv_heads);
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, slots_rh }) |v| a.add(int(v));
    a.add(scale);
    a.add(int(@intFromBool(global)));
    a.add(int(pgs));
    addScales(&a, kv);
    try go(k.attn8_mw, s, .{ .x = r.n_tiles * pgs, .y = r.kv_heads, .z = z }, fast_threads, &a);
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for every row, head and sub-chunk.
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}

/// Chunks a sliding tile's keys span at most: its rows (64 pairs over `group` heads) plus the window before them.
pub fn tileChunks(group: u32, l: Layer) u32 {
    return (63 / group + l.window) / l.chunk + 2;
}

/// Partials a (row, head) needs on a layer for positions below `context`: a sliding row's window, every global chunk.
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    return chunks(context - 1, l.chunk);
}

/// The key chunk block `z` of a tile reads (attention.cu): a sliding tile counts from its first row's first key.
pub fn tileChunk(l: Layer, first_pos: usize, z: usize) usize {
    return if (l.window > 0) ((first_pos + 1) -| l.window) / l.chunk + z else z;
}

/// The partial slot tf_ink2_attn stores chunk `c` of a row at `pos` in; null outside the row's keys (stores nothing).
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}

test {
    _ = @import("kernels_test.zig");
}

test "inkling2 kernels: the fp8 prefetching kernel's dynamic shared memory is 68,608 bytes" {
    try std.testing.expectEqual(@as(u32, 68608), db8_shared);
    try std.testing.expectEqual(@as(u32, 34816), 2 * tile_keys * (head_dim + 8) * 2); // one K and V tile
    try std.testing.expectEqual(@as(u32, 33792), 2 * (2 * tile_keys * head_dim + 2 * tile_keys * 4)); // two stages
}
