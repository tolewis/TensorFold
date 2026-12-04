//! Flash Next prompt states for the shared prompt cache: one stream's caches after `at` tokens, copied on the device.

const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const wt = @import("cuda_prompt_wt.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const pages = @import("cuda_pages.zig");
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;

const index_row = wt.index_dim * 2;
const tail_bytes = wt.ple_tail_n * wt.wide * 2;
/// The MTP head's cache: its own layer, whole on every rank.
const head_heads: Heads = .full;

/// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
pub const ladder = .{ .tokens = 8192, .most = 4 };

/// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

/// One attention cache's first `at` key, value and indexer-key rows at heads `h`, and the pooled blocks they complete.
fn attnBytes(at: usize, h: Heads) usize {
    return attnBytesMode(at, h, false);
}

/// One attention cache's first `at` rows at heads `h`, `kv8` the FP8 layout.
pub fn attnBytesMode(at: usize, h: Heads, kv8: bool) usize {
    const kv = if (kv8) h.kv * 256 + 16 else h.kvRow();
    return at * (2 * kv + index_row) + at / wt.index_ratio * index_row;
}

/// Device bytes a state at the model's heads `h` after `at` tokens takes: fixed DeltaNet pieces, attention by token.
pub fn bytes(at: usize, head: bool, h: Heads) usize {
    return bytesMode(at, head, h, false);
}

/// Device bytes a state at the model's heads `h` after `at` tokens takes, `kv8` the FP8 layout.
pub fn bytesMode(at: usize, head: bool, h: Heads, kv8: bool) usize {
    const own = wt.linear_n * (sizes.convBytes(h) + sizes.stateBytes(h)) + wt.attn_n * attnBytesMode(at, h, kv8) + tail_bytes;
    return own + if (head) attnBytesMode(at, head_heads, kv8) else 0;
}

/// One kept state; `head`: it holds the MTP head's cache over the same rows, which a drafting stream needs.
/// When `host` is non-null, the snapshot lives in pinned host memory instead of `buf`.
pub const Snap = struct {
    rank_id: u64 = 0,
    buf: cuda.DeviceBuffer,
    host: ?cuda.HostBuffer = null,
    at: usize,
    history: [2]i64,
    head: bool,
    /// The model's heads its pieces hold (the saved sequence's): a sequence of other heads cannot take it.
    heads: Heads = .full,
    /// The FP8 layout its pieces hold (the saved sequence's).
    kv8: bool = false,
};

/// Where a kept state's pieces sit in its buffer (move's order) for a pass's marks (Hooks.marks): whole heads only.
pub const layout = struct {
    const conv_bytes = sizes.convBytes(.full);
    const state_bytes = sizes.stateBytes(.full);
    /// A linear layer's conv window and the n-gram tail, in bytes.
    pub const conv_size = conv_bytes;
    pub const tail_size = tail_bytes;
    /// Linear layer li's conv window.
    pub fn conv(li: usize) u64 {
        return li * conv_bytes;
    }
    /// Linear layer li's DeltaNet state.
    pub fn state(li: usize) u64 {
        return wt.linear_n * conv_bytes + li * state_bytes;
    }
    /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
    pub fn tail(n: usize) u64 {
        return tailMode(n, false);
    }
    /// The n-gram tail of a state after `n` tokens, `kv8` the FP8 KV layout.
    pub fn tailMode(n: usize, kv8: bool) u64 {
        return wt.linear_n * (conv_bytes + state_bytes) + wt.attn_n * attnBytesMode(n, .full, kv8);
    }
};

const Way = enum { save, restore, rows };

/// A piece `move` copies: `layers` buffers of `n` bytes, rows of `row` bytes (0: whole) a `per`-position block each.
pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };

/// `move`'s pieces in order at `at` and the model's heads `h` (the disk image's at full): DeltaNet, attention, tail.
pub const Order = struct { p: [11]Piece, len: usize };

pub fn order(at: usize, head: bool, h: Heads) Order {
    return orderMode(at, head, h, false);
}

/// `move`'s pieces in order at `at` and the model's heads `h`, `kv8` the FP8 layout.
pub fn orderMode(at: usize, head: bool, h: Heads, kv8: bool) Order {
    var o: [11]Piece = undefined;
    o[0] = .{ .layers = wt.linear_n, .n = sizes.convBytes(h) };
    o[1] = .{ .layers = wt.linear_n, .n = sizes.stateBytes(h) };
    o[2..6].* = attnOrderMode(wt.attn_n, at, h, kv8);
    o[6] = .{ .layers = 1, .n = tail_bytes };
    if (head) o[7..11].* = attnOrderMode(1, at, head_heads, kv8);
    return .{ .p = o, .len = if (head) 11 else 7 };
}

/// An attention cache's pieces for `at` rows: complete pooled blocks only (the rest pool again as later rows land).
fn attnOrder(layers: usize, at: usize, h: Heads) [4]Piece {
    return attnOrderMode(layers, at, h, false);
}

/// An attention cache's pieces for `at` rows, `kv8` the FP8 layout.
fn attnOrderMode(layers: usize, at: usize, h: Heads, kv8: bool) [4]Piece {
    const kv = if (kv8) h.kv * 256 + 16 else h.kvRow();
    return .{
        .{ .layers = layers, .n = at * kv, .row = kv },
        .{ .layers = layers, .n = at * kv, .row = kv },
        .{ .layers = layers, .n = at * index_row, .row = index_row },
        .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
    };
}

const W = @import("core").state_walk.Device;

/// A state's parts at most: every layer of the 11 pieces `order` names.
const max_parts = 2 * wt.linear_n + 4 * wt.attn_n + 1 + 4;

/// The sequence's pieces (the head's too, with `d`) as walk parts in `order`'s order, `of[k]` part k's piece.
fn parts(seq: *prompt.Seq, d: ?*Draft, at: usize, out: *[max_parts]W.Part, of: *[max_parts]u8) ![]const W.Part {
    const o = orderMode(at, d != null, seq.heads, seq.kv8);
    var bufs: [11][]cuda.DeviceBuffer = undefined;
    bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
    if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
    var n: usize = 0;
    for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
        if (layers.len != p.layers) return error.SnapShape;
        for (layers, 0..) |b, layer| {
            if (p.n == 0) continue;
            of[n] = @intCast(pi);
            // the model's caches on the stream's pages; the head's too in a pool lane (the layer after the model's)
            const head = pi >= 7 and d != null and d.?.pg.pt != 0;
            if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                const row = pages.rowBytesMode(part, seq.kv8);
                if (row != p.row) return error.SnapShape;
                const span = pages.rows(part, pg.tokens) * row;
                const live = pg.at(if (head) wt.attn_n else layer, part);
                out[n] = .{ .live = live, .len = p.n, .span = span, .page = pages.pageBytesOfMode(pg.tokens, pg.layers, seq.kv8) };
                n += 1;
                continue;
            };
            out[n] = .{ .live = b.ptr, .len = p.n };
            n += 1;
        }
    }
    return out[0..n];
}

/// Whether `.rows` passes over piece `pi`: the DeltaNet conv windows and states and the n-gram tail.
fn notRows(pi: u8) bool {
    return pi < 2 or pi == 6;
}

/// The parts to (`save`, `rows`) or from the buffer at `base` on `stream`; `.rows`: the ones it takes, at kept offsets.
fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, base: u64, at: usize, way: Way, host: bool) !void {
    var store: [max_parts]W.Part = undefined;
    var of: [max_parts]u8 = undefined;
    const ps = try parts(seq, d, at, &store, &of);
    std.debug.assert(W.total(ps) == bytesMode(at, d != null, seq.heads, seq.kv8));
    const ids: []const u32 = if (seq.paged) |*pg| pg.ids else &.{};
    const c: Copy = .{ .s = stream, .out = way != .restore, .host = host };
    if (way != .rows) return W.each(ps, ids, .{ .base = base }, c, Copy.run);
    var off: u64 = 0;
    for (ps, of[0..ps.len]) |p, pi| {
        if (!notRows(pi)) try W.each((&p)[0..1], ids, .{ .base = base + off }, c, Copy.run);
        off += p.len;
    }
}

/// The walk's hook: `out` copies live to kept (save, rows), else kept to live (restore); `host` uses DtoH/HtoD DMA.
const Copy = struct {
    s: cuda.Stream,
    out: bool,
    host: bool = false,
    fn run(c: Copy, live: u64, kept: u64, n: usize) anyerror!void {
        if (c.host) {
            if (c.out) return c.s.d.check(c.s.d.api.cuMemcpyDtoHAsync_v2(@ptrFromInt(kept), live, n, c.s.handle), "cuMemcpyDtoHAsync");
            return c.s.d.check(c.s.d.api.cuMemcpyHtoDAsync_v2(live, @ptrFromInt(kept), n, c.s.handle), "cuMemcpyHtoDAsync");
        }
        const dst, const src = if (c.out) .{ kept, live } else .{ live, kept };
        try c.s.d.check(c.s.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, c.s.handle), "cuMemcpyDtoDAsync");
    }
};

/// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
    const at = seq.fed;
    if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesMode(at, d != null, seq.heads, seq.kv8)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .kv8 = seq.kv8 };
    errdefer snap.buf.free();
    errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
    try move(stream, seq, d, snap.buf.ptr, at, .save, false);
    try stream.synchronize();
    return snap;
}

/// A pinned host-RAM copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
pub fn saveHost(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
    const at = seq.fed;
    if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    const hbuf = try cuda.HostBuffer.alloc(driver, bytesMode(at, d != null, seq.heads, seq.kv8));
    snap.* = .{ .buf = .{ .d = driver, .ptr = 0, .len = 0, .borrowed = true }, .host = hbuf, .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .kv8 = seq.kv8 };
    errdefer snap.host.?.free();
    errdefer cuda.completion.drain(driver, stream, "a failed host snapshot save did not drain");
    try move(stream, seq, d, @intFromPtr(snap.host.?.bytes.ptr), at, .save, true);
    try stream.synchronize();
    return snap;
}

/// A kept state for position `at` that a pass running past it fills (Hooks.marks); `finish` adds the attention rows.
pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads, kv8: bool) !*Snap {
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesMode(at, head, heads, kv8)), .at = at, .history = history, .head = head, .heads = heads, .kv8 = kv8 };
    return snap;
}

/// After the pass ran past `snap.at`: the attention caches' first rows (and the head's) into `snap`, queued.
pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
    if (seq.fed < snap.at) return error.NotAtMark;
    if (d) |h| if (!snap.head or h.len < snap.at) return error.NotAtMark;
    try move(stream, seq, d, snap.buf.ptr, snap.at, .rows, false);
}

/// `seq` (and the head's cache, with `d`) becomes `snap`'s state; refused before any copy when it cannot hold it.
pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
    if (snap.at > seq.cap) return error.SequenceTooShort;
    if (!snap.heads.eql(seq.heads)) return error.SnapShape;
    if (snap.kv8 != seq.kv8) return error.SnapShape;
    if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
    // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
    if (snap.host) |h| {
        try move(stream, seq, d, @intFromPtr(h.bytes.ptr), snap.at, .restore, true);
    } else {
        try move(stream, seq, d, snap.buf.ptr, snap.at, .restore, false);
    }
    try stream.synchronize();
    seq.history = snap.history;
    seq.fed = snap.at;
    if (d) |h| {
        h.reset();
        h.len = snap.at;
    }
}

pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
    cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
    if (snap.host) |*h| h.free() else snap.buf.free();
    gpa.destroy(snap);
}

test "a state's bytes: about 110 MiB of DeltaNet states and the n-gram tail, then 27 KiB a token" {
    try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
    // a complete block of 4 adds its pooled row
    try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
    // the head's cache is one more attention layer's rows
    try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
    try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
}

test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
    const h = Heads.half;
    try std.testing.expectEqual(@as(usize, 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4) + 9 * 4 * 2560 * 2), bytes(0, false, h));
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2)), bytes(1, false, h) - bytes(0, false, h));
    // the head's cache keeps its two KV heads beside the model's one
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2) + (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, h) - bytes(0, true, h));
    const o = order(8, true, h);
    try std.testing.expectEqual(@as(usize, 3 * 5120 * 2), o.p[0].n);
    try std.testing.expectEqual(@as(usize, 24 * 128 * 128 * 4), o.p[1].n);
    for (o.p[2..4]) |p| try std.testing.expectEqual(@as(usize, 512), p.row);
    for (o.p[7..9]) |p| try std.testing.expectEqual(@as(usize, 1024), p.row);
    var sum: usize = 0;
    for (o.p[0..o.len]) |p| sum += p.layers * p.n;
    try std.testing.expectEqual(bytes(8, true, h), sum);
}

test "a state of the whole layer restores into no sequence of half the heads, and the reverse" {
    var driver: cuda.Driver = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    for ([_][2]Heads{ .{ .full, .half }, .{ .half, .full } }) |pair| {
        const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = pair[0] };
        var seq: prompt.Seq = .{ .heads = pair[1], .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
        // refused before any copy: no driver call is made
        try std.testing.expectError(error.SnapShape, restore(stream, &seq, null, &kept));
        try std.testing.expectEqual(@as(usize, 0), seq.fed);
    }
}

test {
    _ = @import("cuda_paging_snap_test.zig");
}

test "fp8 state: the buffer holds the 528-byte rows, and orderMode sums to bytesMode" {
    const h = Heads.full;
    try std.testing.expectEqual(@as(usize, attn_n_snap * (2 * 528 + 128 * 2)), bytesMode(1, false, h, true) - bytesMode(0, false, h, true));
    const o = orderMode(8, true, h, true);
    try std.testing.expectEqual(@as(usize, 528), o.p[2].row);
    try std.testing.expectEqual(@as(usize, 528), o.p[7].row);
    var sum: usize = 0;
    for (o.p[0..o.len]) |p| sum += p.layers * p.n;
    try std.testing.expectEqual(bytesMode(8, true, h, true), sum);
    // half heads: 272-byte rows
    const oh = orderMode(8, false, Heads.half, true);
    try std.testing.expectEqual(@as(usize, 272), oh.p[2].row);
}

test "host snapshot: saveHost, restore and drop use pinned host DMA with zero device allocation" {
    const Fake = struct {
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var dtoh_bytes: usize = 0;
        var htod_bytes: usize = 0;
        var syncs: usize = 0;
        var dev_allocs: usize = 0;
        var backing: [128]u8 align(16) = @splat(0);
        fn cuMemAlloc_v2(_: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
            dev_allocs += 1;
            return 1;
        }
        fn cuMemHostAlloc(ptr: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            host_allocs += 1;
            _ = len;
            ptr.* = &backing;
            return cuda.abi.success;
        }
        fn cuMemFreeHost(ptr: ?*anyopaque) callconv(.c) cuda.abi.Result {
            host_frees += 1;
            _ = ptr;
            return cuda.abi.success;
        }
        fn cuMemcpyDtoHAsync_v2(_: ?*anyopaque, _: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            dtoh_bytes += n;
            return cuda.abi.success;
        }
        fn cuMemcpyHtoDAsync_v2(_: cuda.abi.DevicePtr, _: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            htod_bytes += n;
            return cuda.abi.success;
        }
        fn cuStreamSynchronize(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.success;
        }
    };
    Fake.host_allocs = 0;
    Fake.host_frees = 0;
    Fake.dtoh_bytes = 0;
    Fake.htod_bytes = 0;
    Fake.syncs = 0;
    Fake.dev_allocs = 0;
    _ = &Fake.backing;

    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.cuMemAlloc_v2;
    d.api.cuMemHostAlloc = Fake.cuMemHostAlloc;
    d.api.cuMemFreeHost = Fake.cuMemFreeHost;
    d.api.cuMemcpyDtoHAsync_v2 = Fake.cuMemcpyDtoHAsync_v2;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.cuMemcpyHtoDAsync_v2;
    d.api.cuStreamSynchronize = Fake.cuStreamSynchronize;

    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const zero: cuda.DeviceBuffer = .{ .d = &d, .ptr = 0x1000, .len = 1, .borrowed = true };
    var conv: [wt.linear_n]cuda.DeviceBuffer = @splat(zero);
    var state: [wt.linear_n]cuda.DeviceBuffer = @splat(zero);
    var kc: [wt.attn_n]cuda.DeviceBuffer = @splat(zero);
    var vc: [wt.attn_n]cuda.DeviceBuffer = @splat(zero);
    var ikc: [wt.attn_n]cuda.DeviceBuffer = @splat(zero);
    var pooled: [wt.attn_n]cuda.DeviceBuffer = @splat(zero);
    var seq: prompt.Seq = .{
        .heads = .full,
        .kv8 = true,
        .conv = &conv,
        .state = &state,
        .kc = &kc,
        .vc = &vc,
        .ikc = &ikc,
        .pooled = &pooled,
        .tail = zero,
        .history = .{ 11, 22 },
        .fed = 4,
        .logits = &.{},
        .cap = 16,
    };

    const kept = try saveHost(std.testing.allocator, &d, stream, &seq, null);

    const expected = bytesMode(4, false, .full, true);
    try std.testing.expectEqual(@as(usize, 0), Fake.dev_allocs);
    try std.testing.expectEqual(@as(usize, 1), Fake.host_allocs);
    try std.testing.expectEqual(expected, Fake.dtoh_bytes);
    try std.testing.expect(kept.host != null);
    try std.testing.expect(kept.buf.borrowed);

    seq.fed = 0;
    seq.history = .{ 0, 0 };
    try restore(stream, &seq, null, kept);
    try std.testing.expectEqual(expected, Fake.htod_bytes);
    try std.testing.expectEqual(@as(usize, 4), seq.fed);
    try std.testing.expectEqual([2]i64{ 11, 22 }, seq.history);

    drop(std.testing.allocator, stream, kept);
    try std.testing.expectEqual(@as(usize, 1), Fake.host_frees);
    try std.testing.expectEqual(@as(usize, 0), Fake.dev_allocs);
}

const attn_n_snap = wt.attn_n;
