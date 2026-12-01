//! Compact retained snapshots of every live KV ring prefix and all convolution states, in device memory.
const std = @import("std");
const xpu = @import("xpu");
const state = @import("state.zig");
const ap = @import("attention_plan.zig");

const rt = xpu.rt;

/// Bytes one slot's K and V take for `live` positions. An int8 K code piece sits in whole 16-position tiles, so the last
/// tile is counted whole: the snapshot carries its padding, and restore writes stale bytes only at or past `at`.
fn slotBytes(live: usize, kv: state.KvDtype) u64 {
    return slotBytesFor(live, kv, kv_heads);
}

/// `slotBytes` for a cache of `heads_n` K/V heads (4 on a TP=2 rank).
fn slotBytesFor(live: usize, kv: state.KvDtype, heads_n: usize) u64 {
    const heads: u64 = @intCast(heads_n);
    const d: u64 = ap.head_dim;
    const n: u64 = @intCast(live);
    return switch (kv) {
        .bf16 => n * heads * d * 2 * 2,
        .int8 => heads * (@as(u64, @intCast(ap.kCodeBytes(live))) + n * d + n * 4 * 2),
    };
}

/// Eight global layers retain [0,at); forty sliding layers retain ring prefixes, with independent K/V pieces per visit.
/// An int8 snapshot carries each retained position's fp32 scales next to its values.
pub fn bytes(at: usize, kv: state.KvDtype) u64 {
    return bytesFor(at, kv, kv_heads);
}

/// `bytes` for a cache of `heads` K/V heads: the layout `encode` writes for `cache.kv_heads`.
pub fn bytesFor(at: usize, kv: state.KvDtype, heads: usize) u64 {
    const sliding = @min(at, state.sliding_ring);
    return 8 * slotBytesFor(at, kv, heads) + 40 * slotBytesFor(sliding, kv, heads) + state.conv_bytes;
}

pub const Snap = struct {
    buf: rt.Buffer,
    at: usize,
    bytes: u64,
    kv: state.KvDtype,
    /// K/V heads the snapshot holds: the cache's `kv_heads`.
    kv_heads: u32 = kv_heads,
    /// The leader's snapshot id, so the follower saves, restores and drops the same snapshot on its own half.
    id: u32 = 0,
    freed: bool = false,

    pub fn free(s: *Snap) void {
        if (!s.freed) {
            s.buf.free();
            s.freed = true;
        }
    }

    pub fn deinit(s: *Snap) void {
        s.free();
    }
};

const Direction = enum { save, restore };

/// Key-value heads of a visit; the XPU attention kernels keep each head's ring contiguous, [head][ring position][value].
const kv_heads = 8;

/// One queued pass over every slot, K then V, values then scales: the layout `bytes` counts. Inside a piece the live
/// positions of head 0 come first, then head 1, and so on, so the device's head-major rings are copied head by head.
fn encode(cache: *const state.Cache, snap_buf: rt.Buffer, rows: usize, comptime dir: Direction) !void {
    const r = cache.r;
    const heads = cache.kv_heads;
    var at: usize = 0;
    for (0..state.visit_slots) |i| {
        const s = &cache.slots[i];
        const live = if (s.global) rows else @min(rows, s.ring);
        const pieces = [_]struct { off: usize, per: usize }{
            .{ .off = s.key_at, .per = cache.kv.rowBytesFor(heads) },
            .{ .off = s.key_scale_at, .per = cache.kv.scaleBytesFor(heads) },
            .{ .off = s.value_at, .per = cache.kv.rowBytesFor(heads) },
            .{ .off = s.value_scale_at, .per = cache.kv.scaleBytesFor(heads) },
        };
        for (pieces, 0..) |p, pi| {
            const per_head = p.per / heads;
            // the K codes of an int8 cache are copied in whole tiles: `live` rounded up to 16 positions a head
            const n = if (cache.kv == .int8 and pi == 0) ap.kCodeBytes(live) else live * per_head;
            if (n == 0) continue;
            for (0..heads) |h| {
                const device = state.view(s.buf, p.off + h * @as(usize, s.ring) * per_head, n);
                const packed_ = state.view(snap_buf, at, n);
                if (dir == .save) try r.copy(packed_, device, n) else try r.copy(device, packed_, n);
                at += n;
            }
        }
    }
    std.debug.assert(at + state.conv_bytes == bytesFor(rows, cache.kv, heads));
    const conv = state.view(snap_buf, at, state.conv_bytes);
    if (dir == .save) try r.copy(conv, cache.conv, state.conv_bytes) else try r.copy(cache.conv, conv, state.conv_bytes);
    try r.sync();
}

/// Device snapshots retain only live global and sliding prefixes, never full-capacity allocations.
pub fn save(r: *rt.Runtime, cache: *const state.Cache) !Snap {
    if (cache.pending != null) return error.Inkling2CacheTransaction;
    const size = bytesFor(cache.len, cache.kv, cache.kv_heads);
    var buf = try r.alloc(@intCast(size));
    errdefer buf.free();
    try encode(cache, buf, cache.len, .save);
    return .{ .buf = buf, .at = cache.len, .bytes = size, .kv = cache.kv, .kv_heads = @intCast(cache.kv_heads) };
}

/// The geometry a restore needs, and the follower's own rows it drops first.
pub fn accept(cache: *state.Cache, snap: *const Snap) !void {
    if (snap.freed or cache.pending != null or snap.at > cache.capacity or snap.kv != cache.kv or snap.kv_heads != cache.kv_heads or snap.bytes < bytesFor(snap.at, snap.kv, cache.kv_heads)) return error.Inkling2SnapshotGeometry;
    // A slot reused after a failed prompt keeps rows the snapshot does not cover: the snapshot rewrites [0, at).
    cache.len = 0;
}

/// Restore into an empty, large-enough cache; global capacity may grow while sliding positions stay unchanged.
pub fn restore(cache: *state.Cache, snap: *const Snap) !void {
    try accept(cache, snap);
    try encode(cache, snap.buf, snap.at, .restore);
    cache.len = snap.at;
}

test "snapshot bytes: bf16 matches the Metal layout, int8 adds its scales and the K tile padding, sliding prefixes stop at the ring" {
    const t = std.testing;
    try t.expectEqual(@as(u64, state.conv_bytes), bytes(0, .bf16));
    try t.expectEqual(@as(u64, (8 * 100 + 40 * 100) * 1024 * 4 + state.conv_bytes), bytes(100, .bf16));
    // 100 positions a slot take 112 in whole K tiles a head, so 48 slots * 8 heads * 12 positions * 128 bytes more
    const pad: u64 = 48 * 8 * (112 - 100) * ap.head_dim;
    try t.expectEqual(@as(u64, (8 * 100 + 40 * 100) * 2 * (1024 + 32) + state.conv_bytes + pad), bytes(100, .int8));
    const far = state.sliding_ring * 10;
    try t.expectEqual(@as(u64, (8 * far + 40 * state.sliding_ring) * 1024 * 4 + state.conv_bytes), bytes(far, .bf16));
    // a ring that is already a whole number of tiles takes no padding
    try t.expectEqual(@as(u64, (8 * 128 + 40 * 128) * 2 * (1024 + 32) + state.conv_bytes), bytes(128, .int8));
}

test "a TP=2 rank's snapshot holds 4 K/V heads in half the KV bytes" {
    const t = std.testing;
    const at: usize = 125795;
    for ([_]state.KvDtype{ .bf16, .int8 }) |kv| {
        const four = bytesFor(at, kv, 4);
        const eight = bytesFor(at, kv, 8);
        try t.expectEqual(bytes(at, kv), eight);
        try t.expectEqual(eight - state.conv_bytes, 2 * (four - state.conv_bytes));
    }
    // int8: 125,795 positions take 125,808 in whole K tiles; 8 global + 40 sliding (1,088) slots, 4 heads
    const k_codes: u64 = 125808 * ap.head_dim;
    const slot_g: u64 = 4 * (k_codes + 125795 * ap.head_dim + 125795 * 8);
    const slot_s: u64 = 4 * (1088 * ap.head_dim + 1088 * ap.head_dim + 1088 * 8);
    try t.expectEqual(8 * slot_g + 40 * slot_s + state.conv_bytes, bytesFor(at, .int8, 4));
}

test "accept rejects a snapshot of another K/V head count" {
    const t = std.testing;
    var cache: state.Cache = .{ .slots = undefined, .conv = undefined, .taps = undefined, .backup = undefined, .logits = undefined, .kv = .int8, .kv_heads = 4, .capacity = 4096, .r = undefined };
    var snap: Snap = .{ .buf = undefined, .at = 100, .bytes = bytesFor(100, .int8, 4), .kv = .int8, .kv_heads = 4 };
    try accept(&cache, &snap);
    snap.kv_heads = 8;
    snap.bytes = bytesFor(100, .int8, 8);
    try t.expectError(error.Inkling2SnapshotGeometry, accept(&cache, &snap));
    // a 4-head cache's snapshot is too small for an 8-head cache
    cache.kv_heads = 8;
    snap.kv_heads = 4;
    snap.bytes = bytesFor(100, .int8, 4);
    try t.expectError(error.Inkling2SnapshotGeometry, accept(&cache, &snap));
    snap.kv_heads = 8;
    try t.expectError(error.Inkling2SnapshotGeometry, accept(&cache, &snap));
    snap.bytes = bytesFor(100, .int8, 8);
    try accept(&cache, &snap);
}
