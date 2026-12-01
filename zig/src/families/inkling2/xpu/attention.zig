//! Level Zero kernels and launches for Inkling 2 Mini attention: the same entry points and argument meaning as the
//! Metal host (`../metal/attention.zig`), with device addresses in place of Metal buffers.
const std = @import("std");
const xpu = @import("xpu");
pub const planning = @import("attention_plan.zig");

/// A device address and a byte offset into the allocation it lies in.
pub const Ref = struct {
    ptr: ?*anyopaque,
    off: usize = 0,
    pub fn at(r: Ref) ?*anyopaque {
        return if (r.ptr) |p| @ptrFromInt(@intFromPtr(p) + r.off) else null;
    }
};
pub const Cache = struct {
    k: Ref,
    v: Ref,
    /// An int8 cache keeps one fp32 scale a position and K/V head next to its codes: the prep and decode entries read these.
    int8: bool = false,
    kscale: Ref = .{ .ptr = null },
    vscale: Ref = .{ .ptr = null },
};
pub const RowMeta = struct { pos: Ref, seg_of: Ref, segs: Ref };

pub const Error = planning.Error || xpu.Error || error{ OutOfMemory, Inkling2Int8Prompt };

/// The merge over eight sub-groups of chunk ranges. It regroups the fold, so it is bit-identical only where the row
/// count is one; every other row count keeps the serial fold. Off by default: at long context a one-row decode regroups
/// while a verify window keeps the serial fold, so drafted output parts from plain. `INK2_MERGE_SPLIT=1` selects it.
pub var merge_split: bool = false;

pub fn mergeSplit() bool {
    if (merge_split) return true;
    if (std.c.getenv("INK2_MERGE_SPLIT")) |p| {
        const s = std.mem.span(p);
        return s.len > 0 and s[0] == '1';
    }
    return false;
}

/// `XPU_SLIDE_FUSE`: 0 is the five-launch sliding chain (conv_kv, prep8, rel_table, decode8, merge); 2 runs
/// `tf_ink2_conv_prep8_slide` and `tf_ink2_slide_attn8_24wg`; 3 runs `tf_ink2_conv_prep8_slide`, `tf_ink2_slide_decode8_rel`
/// (the K/V head shared by its three query heads, the bias from `rel_prep`) and the stock merge. Mode 1 (the one-launch
/// `tf_ink2_slide_fused8`) is dropped: any value but 2 and 3 is mode 0. Only a one-row visit on an int8 cache with a window
/// and a static K and V convolution takes a mode. `XPU_ATTN_FAST=1` runs `tf_ink2_attn_decode8_fast` for the global visits'
/// decode. Both default to the shipped kernels.
pub var slide_fuse: ?u8 = null;
pub var attn_fast: ?bool = null;

pub fn slideFuse() u8 {
    if (slide_fuse) |v| return v;
    var v: u8 = 0;
    if (std.c.getenv("XPU_SLIDE_FUSE")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0 and (s[0] == '2' or s[0] == '3')) v = s[0] - '0';
    }
    slide_fuse = v;
    return v;
}

pub fn attnFast() bool {
    if (attn_fast) |v| return v;
    var v = false;
    if (std.c.getenv("XPU_ATTN_FAST")) |p| {
        const s = std.mem.span(p);
        v = s.len > 0 and s[0] == '1';
    }
    attn_fast = v;
    return v;
}

/// Kernel names, with the work-group size each is made at.
const Entry = struct { name: [:0]const u8, threads: u32 };
const names = struct {
    const prep: Entry = .{ .name = "tf_ink2_prep", .threads = 16 };
    const prep8: Entry = .{ .name = "tf_ink2_prep8", .threads = 16 };
    const prep8q: Entry = .{ .name = "tf_ink2_prep8q", .threads = 16 };
    const dequant8: Entry = .{ .name = "tf_ink2_kv_dequant8", .threads = 16 };
    const rel_table: Entry = .{ .name = "tf_ink2_rel_table", .threads = 256 };
    const decode: Entry = .{ .name = "tf_ink2_attn_decode", .threads = planning.decode_threads };
    const decode8: Entry = .{ .name = "tf_ink2_attn_decode8", .threads = planning.decode_threads };
    const merge: Entry = .{ .name = "tf_ink2_merge", .threads = planning.merge_threads };
    const merge_split: Entry = .{ .name = "tf_ink2_merge_split", .threads = planning.merge_threads };
    const prompt: Entry = .{ .name = "tf_ink2_attn_prompt", .threads = planning.prompt_threads };
    const slide_fused8: Entry = .{ .name = "tf_ink2_slide_fused8", .threads = 256 };
    const conv_prep8: Entry = .{ .name = "tf_ink2_conv_prep8_slide", .threads = 16 };
    const slide_attn8: Entry = .{ .name = "tf_ink2_slide_attn8_24wg", .threads = 256 };
    const decode8_fast: Entry = .{ .name = "tf_ink2_attn_decode8_fast", .threads = planning.decode_threads };
    const slide_decode8_rel: Entry = .{ .name = "tf_ink2_slide_decode8_rel", .threads = planning.decode_threads };
    const decode8_shared4: Entry = .{ .name = "tf_ink2_attn_decode8_shared4", .threads = 64 };
    const decode8_shared8: Entry = .{ .name = "tf_ink2_attn_decode8_shared8", .threads = 64 };
};

/// The kernels of `attention_fast` (256 GRF, FMA on): the fused sliding visits and the fast global decode. The engine loads
/// this image always and launches from it only with `XPU_SLIDE_FUSE` or `XPU_ATTN_FAST`.
pub const FastKernels = struct {
    slide_fused8: xpu.Kernel,
    conv_prep8: xpu.Kernel,
    slide_attn8: xpu.Kernel,
    decode8_fast: xpu.Kernel,
    slide_decode8_rel: xpu.Kernel,
    /// WP-3A (XPU_VERIFY_SHARED_KV=1): the multi-row int8 decode, four sub-groups, 2 to 4 rows and 5 to 8 rows.
    decode8_shared4: xpu.Kernel,
    decode8_shared8: xpu.Kernel,

    pub fn init(fast: xpu.Module) xpu.Error!FastKernels {
        var k: FastKernels = undefined;
        k.slide_fused8 = try fast.kernel(names.slide_fused8.name, .{ names.slide_fused8.threads, 1, 1 });
        errdefer k.slide_fused8.deinit();
        k.conv_prep8 = try fast.kernel(names.conv_prep8.name, .{ names.conv_prep8.threads, 1, 1 });
        errdefer k.conv_prep8.deinit();
        k.slide_attn8 = try fast.kernel(names.slide_attn8.name, .{ names.slide_attn8.threads, 1, 1 });
        errdefer k.slide_attn8.deinit();
        k.decode8_fast = try fast.kernel(names.decode8_fast.name, .{ names.decode8_fast.threads, 1, 1 });
        errdefer k.decode8_fast.deinit();
        k.slide_decode8_rel = try fast.kernel(names.slide_decode8_rel.name, .{ names.slide_decode8_rel.threads, 1, 1 });
        errdefer k.slide_decode8_rel.deinit();
        k.decode8_shared4 = try fast.kernel(names.decode8_shared4.name, .{ names.decode8_shared4.threads, 1, 1 });
        errdefer k.decode8_shared4.deinit();
        k.decode8_shared8 = try fast.kernel(names.decode8_shared8.name, .{ names.decode8_shared8.threads, 1, 1 });
        return k;
    }
    pub fn deinit(k: *FastKernels) void {
        k.decode8_shared8.deinit();
        k.decode8_shared4.deinit();
        k.slide_decode8_rel.deinit();
        k.decode8_fast.deinit();
        k.slide_attn8.deinit();
        k.conv_prep8.deinit();
        k.slide_fused8.deinit();
        k.* = undefined;
    }
};

/// The kernels of two loaded images: `attention` holds prep, relative table, decode and merge (bf16 and int8 entries);
/// `prompt` the prompt kernel and its int8 read.
pub const Kernels = struct {
    prep: xpu.Kernel,
    prep8: xpu.Kernel,
    prep8q: xpu.Kernel,
    dequant8: xpu.Kernel,
    rel_table: xpu.Kernel,
    decode: xpu.Kernel,
    decode8: xpu.Kernel,
    merge: xpu.Kernel,
    merge_split: xpu.Kernel,
    prompt: xpu.Kernel,
    /// The `attention_fast` image's kernels; null when the caller loaded no such image.
    fast: ?FastKernels = null,

    pub fn init(attention: xpu.Module, prompt: xpu.Module) xpu.Error!Kernels {
        var k: Kernels = undefined;
        k.prep = try attention.kernel(names.prep.name, .{ names.prep.threads, 1, 1 });
        errdefer k.prep.deinit();
        k.prep8 = try attention.kernel(names.prep8.name, .{ names.prep8.threads, 1, 1 });
        errdefer k.prep8.deinit();
        k.prep8q = try attention.kernel(names.prep8q.name, .{ names.prep8q.threads, 1, 1 });
        errdefer k.prep8q.deinit();
        k.dequant8 = try attention.kernel(names.dequant8.name, .{ names.dequant8.threads, 1, 1 });
        errdefer k.dequant8.deinit();
        k.rel_table = try attention.kernel(names.rel_table.name, .{ names.rel_table.threads, 1, 1 });
        errdefer k.rel_table.deinit();
        k.decode = try attention.kernel(names.decode.name, .{ names.decode.threads, 1, 1 });
        errdefer k.decode.deinit();
        k.decode8 = try attention.kernel(names.decode8.name, .{ names.decode8.threads, 1, 1 });
        errdefer k.decode8.deinit();
        k.merge = try attention.kernel(names.merge.name, .{ names.merge.threads, 1, 1 });
        errdefer k.merge.deinit();
        k.merge_split = try attention.kernel(names.merge_split.name, .{ names.merge_split.threads, 1, 1 });
        errdefer k.merge_split.deinit();
        k.prompt = try prompt.kernel(names.prompt.name, .{ names.prompt.threads, 1, 1 });
        return k;
    }
    pub fn deinit(k: *Kernels) void {
        if (k.fast) |*f| f.deinit();
        k.prompt.deinit();
        k.merge_split.deinit();
        k.merge.deinit();
        k.decode8.deinit();
        k.decode.deinit();
        k.rel_table.deinit();
        k.dequant8.deinit();
        k.prep8q.deinit();
        k.prep8.deinit();
        k.prep.deinit();
        k.* = undefined;
    }
};

/// The prompt path's sliding stage of an int8 cache: tf_ink2_prep8's codes and scales, written as bf16(code * scale) to the
/// bf16 staging ring `stage` (`l.ring` is its length). The queries and the relative taps go out as in `prep`.
pub fn prepStage8(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, stage: Cache, ring: Cache, cache_ring: u32, ring_from: u32) xpu.Error!void {
    std.debug.assert(!stage.int8 and ring.int8);
    try xpu.launch.dispatch(k.prep8q, s, .{ r.rows, r.heads + 2 * r.kv_heads, 1 }, .{
        raw[0].at(),     raw[1].at(),  raw[2].at(), raw[3].at(),
        scales[0].at(),  scales[1].at(), meta.pos.at(), meta.seg_of.at(),
        meta.segs.at(),  q.at(),       rel.at(),    stage.k.at(),
        stage.v.at(),    ring.k.at(),  ring.kscale.at(), ring.v.at(),
        ring.vscale.at(), r.heads,     r.kv_heads,  l.ring,
        @intFromBool(l.tau), c.qk_clip, c.rel_clip, c.floor,
        c.alpha,         c.eps,        cache_ring,  ring_from,
    });
}

/// Positions `from` .. `from + n - 1` of the int8 ring `src` (`src_ring` positions) to the bf16 ring `dst` (`dst_ring`
/// positions), one bf16(code * scale) a value: the value `prepStage8` writes for the same position.
pub fn dequant8(k: *const Kernels, s: xpu.Stream, src: Cache, dst: Cache, from: u32, src_ring: u32, dst_ring: u32, n: u32, kv_heads: u32) xpu.Error!void {
    std.debug.assert(src.int8 and !dst.int8);
    if (n == 0) return;
    try xpu.launch.dispatch(k.dequant8, s, .{ n, kv_heads, 1 }, .{ src.k.at(), src.kscale.at(), src.v.at(), src.vscale.at(), dst.k.at(), dst.v.at(), from, src_ring, dst_ring, n, kv_heads });
}

/// raw holds independent q/k/v rows followed by q-side relative rows; gated sliding visits never infer K or V from Q.
pub fn prep(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, kv: Cache) xpu.Error!void {
    if (kv.int8) {
        try xpu.launch.dispatch(k.prep8, s, .{ r.rows, r.heads + 2 * r.kv_heads, 1 }, .{
            raw[0].at(),     raw[1].at(),     raw[2].at(), raw[3].at(),
            scales[0].at(),  scales[1].at(),  meta.pos.at(), meta.seg_of.at(),
            meta.segs.at(),  q.at(),          rel.at(),    kv.k.at(),
            kv.kscale.at(),  kv.v.at(),       kv.vscale.at(), r.heads,
            r.kv_heads,      l.ring,          @intFromBool(l.tau), c.qk_clip,
            c.rel_clip,      c.floor,         c.alpha,     c.eps,
        });
        return;
    }
    try xpu.launch.dispatch(k.prep, s, .{ r.rows, r.heads + 2 * r.kv_heads, 1 }, .{
        raw[0].at(),     raw[1].at(),  raw[2].at(), raw[3].at(),
        scales[0].at(),  scales[1].at(), meta.pos.at(), meta.seg_of.at(),
        meta.segs.at(),  q.at(),       rel.at(),    kv.k.at(),
        kv.v.at(),       r.heads,      r.kv_heads,  l.ring,
        @intFromBool(l.tau), c.qk_clip, c.rel_clip, c.floor,
        c.alpha,         c.eps,
    });
}

pub fn relTable(k: *const Kernels, s: xpu.Stream, r: planning.Rows, rel: Ref, proj: Ref, tab: Ref) xpu.Error!void {
    try xpu.launch.dispatch(k.rel_table, s, .{ r.rows * r.heads, 1, 1 }, .{ rel.at(), proj.at(), tab.at() });
}

/// The static convolution's arguments of a visit: the K and the V history, the projected row (the convolution's current),
/// the staged taps and the tap weights.
pub const Conv = struct { hk: Ref, ck: Ref, tk: Ref, wk: Ref, hv: Ref, cv: Ref, tv: Ref, wv: Ref };

fn fastScale() f32 {
    return 1.0 / @sqrt(@as(f32, planning.head_dim));
}

/// `XPU_SLIDE_FUSE=1`: one launch a K/V head for a one-row sliding visit. The convolution, the int8 codes and scales, the
/// three query heads of the group with their relative taps, the bias table, the window scan and the sink and gate merge all
/// run in that work-group, so the five launches of `prep`, `relTable` and `attend` become one. The codes and scales it
/// writes are `tf_ink2_prep8`'s, and `commit1` commits the convolution history in the kernel as `tf_ink2_conv_kv` does.
pub fn slideFused8(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta,
                   q_raw: Ref, rel_raw: Ref, scales: [2]Ref, conv: Conv, proj: Ref, kv: Cache, sink: Ref, gate: Ref,
                   out: Ref, commit1: u32) Error!void {
    std.debug.assert(r.rows == 1 and kv.int8 and l.window > 0);
    std.debug.assert(k.fast != null);
    try xpu.launch.dispatch(k.fast.?.slide_fused8, s, .{ r.kv_heads, 1, 1 }, .{
        conv.hk.at(), conv.ck.at(),     conv.tk.at(),       conv.wk.at(),
        conv.hv.at(), conv.cv.at(),     conv.tv.at(),       conv.wv.at(),
        q_raw.at(),   scales[0].at(),   rel_raw.at(),       scales[1].at(),
        proj.at(),    meta.pos.at(),
        kv.k.at(),    kv.kscale.at(),   kv.v.at(),          kv.vscale.at(),
        sink.at(),    gate.at(),        out.at(),
        r.heads,      r.kv_heads,       l.ring,             l.window,
        c.qk_clip,    c.rel_clip,       c.eps,              fastScale(), commit1,
    });
}

/// `XPU_SLIDE_FUSE=2`, first launch: the static convolution folded into `tf_ink2_prep8`, one sub-group a unit (a query head
/// with its relative taps, then the K heads, then the V heads). It writes `q_out`, `rel_out` and the int8 ring.
pub fn convPrep8Slide(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta,
                      q_raw: Ref, rel_raw: Ref, scales: [2]Ref, q: Ref, rel: Ref, conv: Conv, kv: Cache, commit1: u32) Error!void {
    std.debug.assert(r.rows == 1 and kv.int8 and l.window > 0);
    std.debug.assert(k.fast != null);
    try xpu.launch.dispatch(k.fast.?.conv_prep8, s, .{ r.heads + 2 * r.kv_heads, 1, 1 }, .{
        conv.hk.at(),   conv.ck.at(),     conv.tk.at(),     conv.wk.at(),
        conv.hv.at(),   conv.cv.at(),     conv.tv.at(),     conv.wv.at(),
        q_raw.at(),     rel_raw.at(),     scales[0].at(),   scales[1].at(),
        meta.pos.at(),  q.at(),           rel.at(),
        kv.k.at(),      kv.kscale.at(),   kv.v.at(),        kv.vscale.at(),
        r.heads,        r.kv_heads,       l.ring,
        c.qk_clip,      c.rel_clip,       c.eps,            commit1,
    });
}

/// The key chunk of `XPU_SLIDE_FUSE=3`: a 1,024-key window spans 8 or 9 chunks of 128 (the stock sliding chunk, 64, spans 16 or 17).
pub const slide_chunk: u32 = 128;

/// `XPU_SLIDE_FUSE=3`, second and third launch. `tf_ink2_slide_decode8_rel` runs one sub-group a (K/V head, chunk of 128 keys),
/// shares each K tile and V row across the three query heads and computes each key's bias from `rel` and `proj`; then the stock
/// `tf_ink2_merge` folds the chunks with the sink and the gate. The grid's second axis is the slots a window takes whatever the
/// position, so the launch is the same at every position; a work-group past the last chunk of its row returns. `stride` is the
/// partial slots a head holds, as in `attend`.
pub fn slideDecode8Rel(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, stride: u32, meta: RowMeta, q: Ref, rel: Ref,
                       proj: Ref, kv: Cache, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) Error!void {
    std.debug.assert(r.rows == 1 and kv.int8 and l.window > 0);
    std.debug.assert(k.fast != null);
    if (r.heads != r.kv_heads * planning.group) return error.Inkling2Heads;
    var wide = l;
    wide.chunk = slide_chunk;
    const slots = planning.slotsFor(wide, @as(usize, r.last_pos) + 1);
    if (slots > stride) return error.Inkling2Partials;
    try xpu.launch.dispatch(k.fast.?.slide_decode8_rel, s, .{ r.kv_heads, slots, 1 }, .{
        q.at(),         rel.at(),        proj.at(),
        kv.k.at(),      kv.kscale.at(),  kv.v.at(),       kv.vscale.at(),
        part_o.at(),    part_ml.at(),    meta.pos.at(),
        r.heads,        r.kv_heads,      l.ring,          l.window,
        slide_chunk,    stride,          fastScale(),
    });
    const m = if (mergeSplit()) k.merge_split else k.merge;
    try xpu.launch.dispatch(m, s, .{ r.rows * r.heads, 1, 1 }, .{
        part_o.at(), part_ml.at(), sink.at(), gate.at(), meta.pos.at(), out.at(),
        r.heads,     l.window,     slide_chunk, @as(u32, 0), stride, @as(u32, 1),
    });
}

/// `XPU_SLIDE_FUSE=2`, second launch: one query head a work-group. It builds that head's bias table from `rel`, scans the
/// window over its 16 sub-groups and writes the sink and gate output.
pub fn slideAttn24wg(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, meta: RowMeta, q: Ref, rel: Ref,
                     proj: Ref, kv: Cache, sink: Ref, gate: Ref, out: Ref) Error!void {
    std.debug.assert(r.rows == 1 and kv.int8 and l.window > 0);
    std.debug.assert(k.fast != null);
    try xpu.launch.dispatch(k.fast.?.slide_attn8, s, .{ r.heads, 1, 1 }, .{
        q.at(),        rel.at(),        proj.at(),
        kv.k.at(),     kv.kscale.at(),  kv.v.at(),        kv.vscale.at(),
        sink.at(),     gate.at(),       out.at(),         meta.pos.at(),
        r.heads,       r.kv_heads,      l.ring,           l.window,
        fastScale(),
    });
}

/// Attention over the cache for `r.rows` rows: the prompt kernel or the chunked decode kernel by the plan, then the merge.
/// `stride` is the partial slots a row and head hold in `part_o` and `part_ml`.
pub fn attend(k: *const Kernels, s: xpu.Stream, r: planning.Rows, l: planning.Layer, stride: u32, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) Error!void {
    return attendAs(k, s, if (planning.usePrompt(r, l)) .prompt else .decode, r, l, stride, meta, q, kv, tab, part_o, part_ml, sink, gate, out);
}

/// `XPU_VERIFY_SHARED_KV=1` (WP-3A): a verify window of 2 to 8 int8 rows runs `tf_ink2_attn_decode8_shared4` (2 to 4) or
/// `_shared8` (5 to 8), one work-group of four sub-groups, so each 16-key K/V tile is read once for every row. Its
/// partials are `tf_ink2_attn_decode8`'s, so the merge is the stock one. Off by default.
pub fn verifySharedKv() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) {
        S.v = envFlag("XPU_VERIFY_SHARED_KV");
        std.log.info("inkling2: verify shared kv {s}", .{if (S.v.?) "on" else "off"});
    }
    return S.v.?;
}

fn envFlag(name: [*:0]const u8) bool {
    const p = std.c.getenv(name) orelse return false;
    const s = std.mem.span(p);
    return s.len > 0 and s[0] == '1';
}

var attn_logged = false;

/// `attend` on a path the caller names (the contract runs the prompt kernel at a few rows too).
pub fn attendAs(k: *const Kernels, s: xpu.Stream, path: planning.Path, r: planning.Rows, l: planning.Layer, stride: u32, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) Error!void {
    const launch = try planning.attendAs(r, l, stride, path);
    if (!attn_logged) {
        attn_logged = true;
        std.log.info("inkling2: attn {s} heads {d} kv {d} splits {d} grid {d},{d}", .{ @tagName(launch.path), r.heads, r.kv_heads, planning.flash_splits, launch.grid[0], launch.grid[1] });
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    if (launch.path == .decode) {
        if (kv.int8) {
            // WP-3A: a verify window of 2 to 8 rows shares each K/V tile across its rows in one work-group; the merge
            // below is unchanged because the partials are decode8's slots.
            const shared = verifySharedKv() and k.fast != null and r.rows >= 2 and r.rows <= 8;
            if (shared) {
                const grid = try planning.sharedGrid(r, l, launch.chunk);
                const sh = if (r.rows <= 4) k.fast.?.decode8_shared4 else k.fast.?.decode8_shared8;
                try xpu.launch.dispatch(sh, s, .{ r.kv_heads, grid.grid_y, 1 }, .{
                    q.at(),          kv.k.at(),        kv.kscale.at(),    kv.v.at(),         kv.vscale.at(),
                    tab.at(),        meta.segs.at(),   part_o.at(),       part_ml.at(),      meta.pos.at(),
                    meta.seg_of.at(), r.heads,         r.kv_heads,        l.ring,            l.window,
                    launch.chunk,    @as(u32, 0),      launch.partials_rh, r.rows,           grid.c_first_min, scale,
                });
            } else {
                const d8 = if (attnFast() and k.fast != null) k.fast.?.decode8_fast else k.decode8;
                try xpu.launch.dispatch(d8, s, launch.grid, .{
                    q.at(),          kv.k.at(),        kv.kscale.at(),    kv.v.at(),         kv.vscale.at(),
                    tab.at(),        meta.segs.at(),   part_o.at(),       part_ml.at(),      meta.pos.at(),
                    meta.seg_of.at(), r.heads,         r.kv_heads,        l.ring,            l.window,
                    launch.chunk,    @as(u32, 0),      launch.partials_rh, scale,
                });
            }
        } else {
            try xpu.launch.dispatch(k.decode, s, launch.grid, .{
                q.at(),          kv.k.at(),       kv.v.at(),         tab.at(),      meta.segs.at(), part_o.at(), part_ml.at(), meta.pos.at(), meta.seg_of.at(),
                r.heads,         r.kv_heads,      l.ring,            l.window,      launch.chunk,   @as(u32, 0), launch.partials_rh, scale,
            });
        }
    } else if (kv.int8) {
        // the prompt kernel reads bf16 only: an int8 cache enters it as a bf16 copy (`dequant8`, the prefill's global visit)
        return error.Inkling2Int8Prompt;
    } else {
        try xpu.launch.dispatch(k.prompt, s, launch.grid, .{
            q.at(),     kv.k.at(),   kv.v.at(),       tab.at(),     meta.segs.at(),
            part_o.at(), part_ml.at(), r.heads,        r.kv_heads,   l.ring,
            launch.chunk, @as(u32, 0), launch.partials_rh, scale,
        });
    }
    // Every row count takes the same fold: the split regroups it, so plain and verify must not mix the two.
    const m = if (mergeSplit()) k.merge_split else k.merge;
    try xpu.launch.dispatch(m, s, launch.merge_grid, .{
        part_o.at(), part_ml.at(), sink.at(), gate.at(), meta.pos.at(), out.at(),
        r.heads,     l.window,     launch.chunk, @as(u32, 0), launch.partials_rh, launch.subs,
    });
}

test {
    _ = @import("attention_plan.zig");
}
