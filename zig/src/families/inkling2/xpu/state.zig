//! Forty-eight independent visit caches and the device buffers used by one whole-loop forward, on the XPU backend.
//! Same geometry as `metal/state.zig`; K/V rows are bf16 or int8 with one fp32 scale per position and K/V head.
const std = @import("std");
const xpu = @import("xpu");
const plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const head_lazy = @import("head_lazy.zig");

const rt = xpu.rt;

pub const window_rows = 16;
pub const batch_rows = 32;
/// Rows of one prompt chunk (prefill.zig); the scratch is sized for them.
pub const prompt_rows = 2048;
pub const max_rows = 64;
/// The most rows a prompt chunk takes: the scratch rows beyond `max_rows` serve only the prompt path of prefill.zig.
pub const max_prefill_rows = 2048;
pub const max_segments = batch_rows;
/// Segment slots of a prompt chunk: its global-layer slices of at least `max_rows` rows, then its sliding-layer slices.
pub const prefill_segments = max_segments + 8;
/// Positions of the staging ring of a sliding layer in a chunk of `rows` rows: the window before the chunk and the chunk.
pub fn stageRows(rows: usize) usize {
    // 16 positions of slack: a ring of exactly window + chunk positions made the prep launch fault at 1,020 rows and more
    return std.mem.alignForward(usize, 1023 + rows, 16) + 16;
}
pub const hidden = 2304;
pub const feature_taps = 4;
pub const feature_row_bytes = feature_taps * hidden * 2;

pub fn captureBytes(rows: usize) usize {
    return rows * feature_row_bytes;
}
pub const query_width = 3072;
pub const kv_width = 1024;
pub const kv_heads = 8;
pub const rel_width = 384;
pub const experts_per_token = 8;
pub const intermediate = 1152;
pub const vocabulary = 200058;
pub const message_entries = 48;
pub const block_slots = 4;
pub const conv_states = 4;
pub const visit_slots = 48;
pub const max_capacity = 1048576;
pub const sliding_ring = ap.ringFor(1024, max_rows);
pub const conv_widths = [conv_states]usize{ 1024, 1024, 2304, 2304 };
pub const conv_row_values = 1024 + 1024 + 2304 + 2304;
pub const conv_bytes = visit_slots * 3 * conv_row_values * 2;
pub const taps_bytes = visit_slots * (3 + max_rows) * conv_row_values * 2;

/// How K and V rows are stored. `int8` keeps one signed byte per value and one fp32 scale per position and K/V head
/// (as the Qwen XPU path's XPU_KV_INT8 does); `bf16` keeps the value as computed.
pub const KvDtype = enum {
    bf16,
    int8,

    /// Bytes of one position's row of values (all 8 K/V heads).
    pub fn rowBytes(kv: KvDtype) usize {
        return switch (kv) {
            .bf16 => kv_width * 2,
            .int8 => kv_width,
        };
    }

    /// Bytes of one position's scales (one fp32 a K/V head); none for bf16.
    pub fn scaleBytes(kv: KvDtype) usize {
        return switch (kv) {
            .bf16 => 0,
            .int8 => kv_heads * 4,
        };
    }

    /// Bytes a position holds in one of K or V.
    pub fn positionBytes(kv: KvDtype) usize {
        return kv.rowBytes() + kv.scaleBytes();
    }

    /// Bytes of one position's row of values for `heads` K/V heads (4 on a TP=2 rank, 8 on one card).
    pub fn rowBytesFor(kv: KvDtype, heads: usize) usize {
        return heads * ap.head_dim * @as(usize, switch (kv) {
            .bf16 => 2,
            .int8 => 1,
        });
    }

    /// Bytes of one position's scales for `heads` K/V heads; none for bf16.
    pub fn scaleBytesFor(kv: KvDtype, heads: usize) usize {
        return switch (kv) {
            .bf16 => 0,
            .int8 => heads * 4,
        };
    }

    pub fn positionBytesFor(kv: KvDtype, heads: usize) usize {
        return kv.rowBytesFor(heads) + kv.scaleBytesFor(heads);
    }
};

/// The K/V format a run asks for: `XPU_KV_INT8=1` selects int8. Unset or any other value keeps bf16, so the binary does
/// what it did before the switch.
pub fn kvFromEnv() KvDtype {
    if (std.c.getenv("XPU_KV_INT8")) |p| {
        const s = std.mem.span(p);
        if (std.mem.eql(u8, s, "1")) return .int8;
    }
    return .bf16;
}

/// Byte offsets of a slot's four pieces: [K values][K scales][V values][V scales]. Scales are empty for bf16.
pub fn slotOffsets(positions: usize, kv: KvDtype) [4]usize {
    return slotOffsetsFor(positions, kv, kv_heads);
}

/// `slotOffsets` for a cache of `heads` K/V heads.
pub fn slotOffsetsFor(positions: usize, kv: KvDtype, heads: usize) [4]usize {
    const val_bytes = positions * kv.rowBytesFor(heads);
    const scale_bytes = positions * kv.scaleBytesFor(heads);
    return .{ 0, val_bytes, val_bytes + scale_bytes, 2 * val_bytes + scale_bytes };
}

pub fn globalSlots(capacity: usize) usize {
    return std.mem.alignForward(usize, capacity, ap.tile_keys);
}

/// Partial slots a row and head hold in `part_o` and `part_ml`: the most any visit of a stream with a global capacity of
/// `capacity` positions needs, at the chunk each layer kind uses (the global chunk is 256, the sliding chunk 64).
pub fn partialStride(capacity: usize) usize {
    const sliding = ap.slotsFor(ap.Layer.sliding(1024, max_rows), 1024 + max_rows);
    const global = ap.slotsFor(ap.Layer.global(@intCast(capacity)), capacity);
    // 128 leaves room for a 64-split decode of a 1,024 window (chunk 16 needs 65 slots) without growing a long context.
    return @max(@max(sliding, global), 128);
}

/// Bytes of every visit's K and V (values and scales) for a global capacity of `capacity` positions.
pub fn kvBytes(capacity: usize, kv: KvDtype) usize {
    return kvBytesFor(capacity, kv, kv_heads);
}

/// `kvBytes` for a cache of `heads` K/V heads: a TP=2 rank holds 4.
pub fn kvBytesFor(capacity: usize, kv: KvDtype, heads: usize) usize {
    return (40 * sliding_ring + 8 * globalSlots(capacity)) * 2 * kv.positionBytesFor(heads);
}

pub fn cacheBytes(capacity: usize, kv: KvDtype) usize {
    return cacheBytesFor(capacity, kv, kv_heads);
}

pub fn cacheBytesFor(capacity: usize, kv: KvDtype, heads: usize) usize {
    return kvBytesFor(capacity, kv, heads) + conv_bytes + taps_bytes + conv_bytes + vocabulary * 4;
}

/// Bytes one row takes in the scratch buffers the down epilogue reads a segment at. They are the `sizes` entries that grow
/// one row at a time, so a segment's rows start at its own offset.
pub const row_p = hidden * 2;
pub const row_partial = hidden * 4;
pub const row_route_ids = experts_per_token * 4;
pub const row_route_weights = experts_per_token * 4;
pub const row_down = experts_per_token * hidden * 2;
pub const row_mlp_out = hidden * 2;
pub const row_mlp_conv = hidden * 2;

// The row bytes are the `sizes` entries at one row, checked by the host test below.
test "the down epilogue's row bytes are the scratch's row bytes at one row" {
    const t = std.testing;
    var one = sizes(1, 1);
    _ = &one;
    try t.expectEqual(row_p, one[4]);
    try t.expectEqual(row_partial, one[10]);
    try t.expectEqual(row_route_ids, one[35]);
    try t.expectEqual(row_route_weights, one[36]);
    try t.expectEqual(row_down, one[38]);
    try t.expectEqual(row_mlp_out, one[39]);
    try t.expectEqual(row_mlp_conv, one[40]);
}

/// The largest global capacity (at most `max_capacity`) whose cache fits `budget` bytes; zero when none does.
pub fn largestCapacity(budget: u64, kv: KvDtype) usize {
    if (cacheBytes(1, kv) > budget) return 0;
    var lo: usize = 1;
    var hi: usize = max_capacity;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (cacheBytes(mid, kv) <= budget) lo = mid else hi = mid - 1;
    }
    return lo;
}

pub fn convWidth(state: usize) usize {
    std.debug.assert(state < conv_states);
    return conv_widths[state];
}

/// Values before a convolution state's rows in one slot's tightly sized layout.
pub fn convBase(state: usize, tap_rows: usize) usize {
    var out: usize = 0;
    for (0..state) |s| out += tap_rows * conv_widths[s];
    return out;
}

pub fn convByteOffset(slot: usize, state: usize, rows_before: usize, tap_rows: usize) usize {
    std.debug.assert(slot < visit_slots and rows_before <= tap_rows);
    return (slot * tap_rows * conv_row_values + convBase(state, tap_rows) + rows_before * convWidth(state)) * 2;
}

/// Where a partial accept's KV taps start in the staging ring: `accepted` rows at the tap width `channels`. The taps are
/// packed at the rank width (512 on a split rank), so this is `accepted * channels * 2` bytes into the slot's ring.
pub fn commitFrom(slot: usize, cs: usize, accepted: usize, channels: usize) usize {
    return convByteOffset(slot, cs, 0, 3 + max_rows) + accepted * channels * 2;
}

/// A byte offset into a device buffer; the buffer value is borrowed, never freed through a Ref.
pub const Ref = struct {
    buf: rt.Buffer,
    off: usize = 0,

    pub fn ptr(r: Ref) ?*anyopaque {
        return if (r.buf.ptr) |p| @ptrFromInt(@intFromPtr(p) + r.off) else null;
    }
};

/// A borrowed window of `len` bytes into `b` at `off`, for the runtime's offset-free copies.
pub fn view(b: rt.Buffer, off: usize, len: usize) rt.Buffer {
    std.debug.assert(off <= b.len and len <= b.len - off);
    return .{ .rt = b.rt, .ptr = @ptrFromInt(@intFromPtr(b.ptr.?) + off), .len = len, .host = b.host };
}

/// Tap rows cover [start,start+rows); scratch rows carry a generation, unlike the prompt's stable last row.
pub const Tap = struct { buf: ?rt.Buffer = null, off: usize = 0, start: u64 = 0, rows: usize = 0, gen: ?u64 = null };

/// Byte offset of a requested held feature range, rejecting stale and rejected rows.
pub fn featureOffset(t: Tap, start: u64, count: u32, generation: u64) !usize {
    if (t.gen) |g| if (g != generation) return error.StaleInkling2Taps;
    if (count == 0 or start < t.start) return error.Inkling2TapsNotHeld;
    const delta = start - t.start;
    const held: u64 = @intCast(t.rows);
    if (delta >= held or count > held - delta) return error.Inkling2TapsNotHeld;
    return t.off + @as(usize, @intCast(delta)) * feature_row_bytes;
}

/// Queues a fill of the first `bytes` of `b` with zero bytes.
pub fn zero(r: *rt.Runtime, b: rt.Buffer, bytes: usize) !void {
    if (bytes == 0) return;
    const v: u8 = 0;
    try r.drv.check(r.drv.x.zeCommandListAppendMemoryFill(r.list, b.ptr, &v, 1, bytes, null, 0, null), "inkling2 fill");
}

/// One visit slot's K and V in one allocation: [K values][K scales][V values][V scales] (scales only for int8).
pub const Slot = struct {
    buf: rt.Buffer,
    ring: u32,
    global: bool,
    key_at: usize,
    key_scale_at: usize,
    value_at: usize,
    value_scale_at: usize,
};

pub const Cache = struct {
    slots: [visit_slots]Slot,
    conv: rt.Buffer,
    taps: rt.Buffer,
    backup: rt.Buffer,
    logits: rt.Buffer,
    kv: KvDtype,
    /// Key and value convolution taps are written at this width. One card uses 1024. A split rank uses 512.
    kv_channels: usize = kv_width,
    /// K/V heads the slots hold: 8 on one card, 4 on a TP=2 rank.
    kv_heads: usize = kv_heads,
    tap: Tap = .{},
    last_tap: ?rt.Buffer = null,
    capacity: usize,
    /// The leader's stream slot this cache serves: 0 to `--parallel` - 1, and `--parallel` for the warm-up cache.
    slot: u32 = 0,
    len: usize = 0,
    pending: ?usize = null,
    r: *rt.Runtime,

    pub fn init(r: *rt.Runtime, capacity: usize, schedule: *const plan.Plan, kv: KvDtype) !Cache {
        return initFor(r, capacity, schedule, kv, kv_heads);
    }

    /// A cache whose slots hold `heads` K/V heads (`place.kvHeads()`). The kernels index each slot's
    /// [head][ring][128] layout with the rank's K/V head count, so a TP=2 rank needs only its 4 heads.
    pub fn initFor(r: *rt.Runtime, capacity: usize, schedule: *const plan.Plan, kv: KvDtype, heads: usize) !Cache {
        if (capacity == 0 or capacity > max_capacity or schedule.n_visits != visit_slots) return error.Inkling2CacheShape;
        if (heads == 0 or heads > kv_heads) return error.Inkling2CacheShape;
        var out: Cache = .{ .slots = undefined, .conv = undefined, .taps = undefined, .backup = undefined, .logits = undefined, .kv = kv, .kv_heads = heads, .kv_channels = heads * ap.head_dim, .capacity = capacity, .r = r };
        var made: usize = 0;
        errdefer for (out.slots[0..made]) |*s| s.buf.free();
        var total: usize = 0;
        for (0..visit_slots) |i| {
            const global = schedule.at(schedule.visit(@intCast(i)).layer).kind == .global;
            const positions: usize = if (global) globalSlots(capacity) else sliding_ring;
            const val_bytes = positions * kv.rowBytesFor(heads);
            const scale_bytes = positions * kv.scaleBytesFor(heads);
            const s = &out.slots[i];
            const o = slotOffsetsFor(positions, kv, heads);
            s.* = .{ .buf = try r.alloc(@max(2 * (val_bytes + scale_bytes), 16)), .ring = @intCast(positions), .global = global, .key_at = o[0], .key_scale_at = o[1], .value_at = o[2], .value_scale_at = o[3] };
            made += 1;
            total += 2 * (val_bytes + scale_bytes);
        }
        std.debug.assert(total == kvBytesFor(capacity, kv, heads));
        out.conv = try r.alloc(conv_bytes);
        errdefer out.conv.free();
        out.taps = try r.alloc(taps_bytes);
        errdefer out.taps.free();
        out.backup = try r.alloc(conv_bytes);
        errdefer out.backup.free();
        out.logits = try r.alloc(vocabulary * 4);
        errdefer out.logits.free();
        try zero(r, out.conv, conv_bytes);
        try r.sync();
        return out;
    }

    pub fn ring(c: *const Cache, slot: usize) usize {
        return c.slots[slot].ring;
    }

    pub fn keys(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.slots[slot].buf, .off = c.slots[slot].key_at };
    }

    pub fn values(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.slots[slot].buf, .off = c.slots[slot].value_at };
    }

    /// Per-position, per-K/V-head fp32 scales of the slot's keys; meaningful for int8 only.
    pub fn keyScales(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.slots[slot].buf, .off = c.slots[slot].key_scale_at };
    }

    pub fn valueScales(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.slots[slot].buf, .off = c.slots[slot].value_scale_at };
    }

    pub fn history(c: *const Cache, slot: usize, state: usize) Ref {
        return .{ .buf = c.conv, .off = convByteOffset(slot, state, 0, 3) };
    }

    pub fn staged(c: *const Cache, slot: usize, state: usize, rows_before: usize) Ref {
        return .{ .buf = c.taps, .off = convByteOffset(slot, state, rows_before, 3 + max_rows) };
    }

    pub fn attentionLayer(c: *const Cache, schedule: *const plan.Plan, slot: usize, rows: usize) ap.Layer {
        std.debug.assert(rows <= max_rows);
        var layer = if (schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global) ap.Layer.global(@intCast(c.capacity)) else ap.Layer.sliding(1024, @intCast(rows));
        layer.ring = @intCast(c.ring(slot));
        return layer;
    }

    /// Save all four pre-window three-tap histories before KV/conv speculation.
    pub fn begin(c: *Cache, rows: usize) !void {
        if (c.pending != null or rows == 0 or rows > window_rows or c.len + rows > c.capacity) return error.Inkling2CacheTransaction;
        try c.r.copy(c.backup, c.conv, conv_bytes);
        try c.r.sync();
        c.pending = rows;
    }

    /// The follower's save position: the leader's `at`. The follower's own length stops at the last chunk base, because
    /// its prefill does not add rows as the leader's `feed` does, so a snapshot taken at that base is short.
    pub fn saveAt(c: *Cache, at: usize) !void {
        if (c.pending != null) return error.Inkling2CacheTransaction;
        if (at > c.capacity or at < c.len) return error.Inkling2SnapshotGeometry;
        c.len = at;
    }

    /// Commit accepted rows: staged taps select the new state; rejected KV positions are overwritten on replay.
    pub fn commit(c: *Cache, accepted: usize) !void {
        const rows = c.pending orelse return error.Inkling2NoTransaction;
        if (accepted > rows) return error.Inkling2CacheTransaction;
        if (accepted < rows) {
            try c.r.copy(c.conv, c.backup, conv_bytes);
            for (0..visit_slots) |slot| for (0..conv_states) |cs| {
                // KV taps are packed at the rank width. The slot stride is the full width, so a full-width
                // offset reads the wrong rows after the first accepted prefix.
                const kv = cs < 2;
                const channels: usize = if (kv) c.kv_channels else convWidth(cs);
                const bytes = 3 * channels * 2;
                const from = if (kv) commitFrom(slot, cs, accepted, channels) else convByteOffset(slot, cs, accepted, 3 + max_rows);
                const to = convByteOffset(slot, cs, 0, 3);
                try c.r.copy(view(c.conv, to, bytes), view(c.taps, from, bytes), bytes);
            };
            try c.r.sync();
        }
        const start = c.len;
        c.len += accepted;
        if (c.tap.buf != null and c.tap.start == start) {
            c.tap.rows = accepted;
        } else c.tap = .{};
        c.pending = null;
    }

    pub fn rollback(c: *Cache) !void {
        _ = c.pending orelse return error.Inkling2NoTransaction;
        try c.r.copy(c.conv, c.backup, conv_bytes);
        try c.r.sync();
        c.pending = null;
        c.tap = .{};
    }

    /// The last `logits` the forward wrote, read back to the host.
    pub fn readLogits(c: *Cache, out: []f32) !void {
        if (out.len > vocabulary) return error.Inkling2CacheShape;
        try c.r.download(std.mem.sliceAsBytes(out), c.logits);
        try c.r.sync();
    }

    pub fn deinit(c: *Cache) void {
        c.logits.free();
        if (c.last_tap) |*b| b.free();
        c.backup.free();
        c.taps.free();
        c.conv.free();
        for (&c.slots) |*s| s.buf.free();
        c.* = undefined;
    }
};

pub const fields = [_][]const u8{
    "ids",      "pos",        "seg_of",     "segs",      "p",          "prelude",   "blocks",        "bank0",    "bank1",   "messages",
    "partial",  "ar",         "gated",      "mlp_ar",    "mlp_gated",  "q_norm",    "k_norm",        "v_norm",   "q_raw",   "k_raw",
    "v_raw",    "rel_raw",    "sink",       "gate",      "k_conv",     "v_conv",    "q_prep",        "rel_prep", "rel_tab", "part_o",
    "part_ml",  "att",        "attn_dense", "attn_conv", "mlp_normed", "route_ids", "route_weights", "gu",       "down",    "mlp_out",
    "mlp_conv", "logits_all", "members",    "items",     "count",     "zeta",          "staging",
    "inv",      "xs",        "xp",        "kstage",    "vstage",    "lazy",
};

/// XPU_HEAD_LAZY=1's scratch (`head_lazy.scratch_bytes`): 128 KiB holds up to 32 multi-stream rows plus `[32]RowRace`.
pub const lazy_bytes: usize = head_lazy.scratch_bytes;

fn sizes(rows: usize, capacity: usize) [fields.len]usize {
    const r = rows;
    // the decode-style attention partials and the all-rows logits serve at most `max_rows` rows a launch
    const a: usize = @min(rows, max_rows);
    const h = hidden;
    const q = query_width;
    const kv = kv_width;
    const bf = 2;
    const fp = 4;
    const stride = partialStride(capacity);
    const items = @min(r * experts_per_token, 128 + r * experts_per_token / 32);
    return .{
        r * 4,                     r * 4,                              r * 4,                                     prefill_segments * @sizeOf(ap.Seg), r * h * bf,     r * h * bf,     r * block_slots * h * bf,
        r * h * bf,                r * h * bf,                         r * message_entries * h * fp,              r * h * fp,                     3 * r * h * fp, 3 * r * h * fp, r * h * fp,
        r * h * fp,                r * h * bf,                         r * h * bf,                                r * h * bf,                     r * q * bf,     r * kv * bf,    r * kv * bf,
        r * rel_width * bf,        r * 24 * bf,                        r * q * bf,                                r * kv * bf,                    r * kv * bf,    r * q * bf,     r * rel_width * bf,
        r * 24 * ap.extent * bf,   @max(a * stride, r) * 24 * ap.head_dim * fp, @max(a * stride, r) * 24 * 2 * fp,                  r * q * bf,                     r * h * bf,     r * h * bf,     r * h * bf,
        r * experts_per_token * 4, r * experts_per_token * fp,         r * experts_per_token * intermediate * bf, r * experts_per_token * h * bf, r * h * bf,     r * h * bf,     a * vocabulary * fp,
        r * experts_per_token * 4, items * 3 * 4,                      4,                                         r * 4 * 64 * fp,                (3 + r) * hidden * bf,
        r * experts_per_token * 4, r * experts_per_token * h * bf, r * 2 * h * bf,
        8 * stageRows(r) * ap.head_dim * bf, 8 * stageRows(r) * ap.head_dim * bf,
        // XPU_HEAD_LAZY=1: the proxy head's candidate ids, rescored values, race keys, token and WP-2A's two 16-byte
        // winners (head_lazy.scratch_bytes); WP-3A's multi-row layout needs 32 KiB for eight rows
        lazy_bytes,
    };
}

pub fn scratchBytes(rows: usize, capacity: usize) usize {
    var out: usize = 0;
    for (sizes(rows, capacity)) |n| out += @max(n, 16);
    return out;
}

/// Positions of the bf16 copy that an int8 cache's global visits read on the prompt path (`Scratch.prepareInt8Global`):
/// the global ring of the largest cache a scratch of `capacity` serves, the warm-up cache (`prompt_rows + window_rows`)
/// included.
pub fn int8GlobalRing(capacity: usize) usize {
    return globalSlots(@max(capacity, prompt_rows + window_rows));
}

/// Bytes of that copy: K and V of `heads` heads over `int8GlobalRing(capacity)` positions.
pub fn int8GlobalBytes(capacity: usize, heads: usize) usize {
    return 2 * int8GlobalRing(capacity) * heads * ap.head_dim * 2;
}

pub const Scratch = struct {
    ids: rt.Buffer,
    pos: rt.Buffer,
    seg_of: rt.Buffer,
    segs: rt.Buffer,
    p: rt.Buffer,
    prelude: rt.Buffer,
    blocks: rt.Buffer,
    bank0: rt.Buffer,
    bank1: rt.Buffer,
    messages: rt.Buffer,
    partial: rt.Buffer,
    ar: rt.Buffer,
    gated: rt.Buffer,
    mlp_ar: rt.Buffer,
    mlp_gated: rt.Buffer,
    q_norm: rt.Buffer,
    k_norm: rt.Buffer,
    v_norm: rt.Buffer,
    q_raw: rt.Buffer,
    k_raw: rt.Buffer,
    v_raw: rt.Buffer,
    rel_raw: rt.Buffer,
    sink: rt.Buffer,
    gate: rt.Buffer,
    k_conv: rt.Buffer,
    v_conv: rt.Buffer,
    q_prep: rt.Buffer,
    rel_prep: rt.Buffer,
    rel_tab: rt.Buffer,
    part_o: rt.Buffer,
    part_ml: rt.Buffer,
    att: rt.Buffer,
    attn_dense: rt.Buffer,
    attn_conv: rt.Buffer,
    mlp_normed: rt.Buffer,
    route_ids: rt.Buffer,
    route_weights: rt.Buffer,
    gu: rt.Buffer,
    down: rt.Buffer,
    mlp_out: rt.Buffer,
    mlp_conv: rt.Buffer,
    logits_all: rt.Buffer,
    /// The prompt experts' grouping of the routes: members by expert, items (expert, first member, count), item count.
    members: rt.Buffer,
    items: rt.Buffer,
    count: rt.Buffer,
    /// The message gates' D projection [row][64] binary32, written by one launch and read by the next.
    zeta: rt.Buffer,
    /// The prompt path's convolution window [3 + row][channel] bf16, in place of the cache's staged taps.
    staging: rt.Buffer,
    /// The prompt experts' sorted routes: the sorted row of each route, and the activation rows in sorted order.
    inv: rt.Buffer,
    xs: rt.Buffer,
    /// The dense projections' reordered input rows [row][k] bf16 (k at most `2 * hidden`).
    xp: rt.Buffer,
    /// The sliding layers' K and V of the window before a chunk and of the chunk, in a ring of `stageRows(rows)` positions.
    kstage: rt.Buffer,
    vstage: rt.Buffer,
    /// XPU_HEAD_LAZY=1: head_lazy.zig's scratch (candidate ids, rescored values, race keys, the token, and WP-2A's two
    /// 16-byte winners); WP-3A's multi-row layout of eight rows takes 32 KiB.
    lazy: rt.Buffer,
    /// Opt-in DSpark features [row][tap][H], allocated by prepare_features.
    taps: ?rt.Buffer = null,
    /// An int8 cache's global ring as bf16(code * scale), K then V, for the prompt path (`prepareInt8Global`): each
    /// global visit of a prompt chunk writes every position before it reads, so the copy holds nothing between visits
    /// and any number of caches share it. `global_ring` positions of `global_heads` heads each.
    kglobal: ?rt.Buffer = null,
    vglobal: ?rt.Buffer = null,
    global_ring: usize = 0,
    global_heads: usize = 0,
    /// Pinned host memory for the greedy token of the device pick (V7), made on the first pick. A copy into pageable
    /// memory waits at its append, so the token comes here and the host reads it after the forward's one wait.
    pick: ?rt.Buffer = null,
    /// XPU_TP_HEAD_KEEP=1 (p3-read-fix P3 item 11): the split head's tight and peer pair, made on the first split head.
    head_keep: ?[2]rt.Buffer = null,
    rows: usize,
    /// The largest global capacity the scratch was sized for, and the partial slots a row and head hold from it.
    capacity: usize,
    stride: u32,

    /// `capacity` is the largest global capacity of any cache the scratch serves; it sizes the attention partials.
    pub fn init(r: *rt.Runtime, rows: usize, capacity: usize) !Scratch {
        @setEvalBranchQuota(10_000);
        if (rows == 0 or rows > max_prefill_rows or capacity == 0 or capacity > max_capacity) return error.Inkling2ScratchRows;
        const ns = sizes(rows, capacity);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (fields, 0..) |f, i| if (i < made) @field(s, f).free();
        inline for (fields, 0..) |f, i| {
            @field(s, f) = try r.alloc(@max(ns[i], 16));
            made += 1;
        }
        s.taps = null;
        s.pick = null;
        s.head_keep = null;
        s.kglobal = null;
        s.vglobal = null;
        s.global_ring = 0;
        s.global_heads = 0;
        s.rows = rows;
        s.capacity = capacity;
        s.stride = @intCast(partialStride(capacity));
        // a fresh allocation holds whatever the driver last left there; the forward reads only what it wrote, but zero is the safe start
        inline for (fields) |f| try zero(r, @field(s, f), @field(s, f).len);
        try r.sync();
        return s;
    }

    /// The bf16 copy of the global ring for an int8 cache of up to the scratch capacity or the warm-up cache, `heads`
    /// K/V heads (a rank's heads on TP 2). One a card: every cache this scratch serves reads it in turn.
    pub fn prepareInt8Global(s: *Scratch, r: *rt.Runtime, heads: usize) !void {
        if (s.kglobal != null) return;
        const n = int8GlobalBytes(s.capacity, heads) / 2;
        var k = try r.alloc(n);
        errdefer k.free();
        var v = try r.alloc(n);
        errdefer v.free();
        // the prompt kernel reads whole key tiles: keys past the last row must hold finite values, and zero is one
        try zero(r, k, n);
        try zero(r, v, n);
        try r.sync();
        s.kglobal = k;
        s.vglobal = v;
        s.global_ring = int8GlobalRing(s.capacity);
        s.global_heads = heads;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (fields) |f| @field(s, f).free();
        if (s.taps) |*b| b.free();
        if (s.pick) |*b| b.free();
        if (s.head_keep) |*k| for (k) |*b| b.free();
        if (s.kglobal) |*b| b.free();
        if (s.vglobal) |*b| b.free();
        s.* = undefined;
    }
};

comptime {
    if (sliding_ring != 1088 or conv_bytes != 1916928) @compileError("Inkling cache geometry drift");
}

test "capacity math: bytes a context costs and the largest one a budget holds" {
    const t = std.testing;
    // 8 global visits cost 32 KiB a position in bf16 and 16.25 KiB in int8 (scales included)
    try t.expectEqual(@as(usize, 64 * 8 * 2 * 2048), kvBytes(64, .bf16) - kvBytes(0, .bf16));
    try t.expectEqual(@as(usize, 64 * 8 * 2 * (1024 + 32)), kvBytes(64, .int8) - kvBytes(0, .int8));
    // 40 sliding rings do not grow with the context
    try t.expectEqual(kvBytes(64, .int8), kvBytes(1, .int8));
    try t.expect(cacheBytes(1000, .int8) < cacheBytes(1000, .bf16));
    for ([_]KvDtype{ .bf16, .int8 }) |kv| {
        const budget: u64 = 6 << 30;
        const best = largestCapacity(budget, kv);
        try t.expect(best > 0 and best < max_capacity);
        try t.expect(cacheBytes(best, kv) <= budget);
        try t.expect(cacheBytes(best + 64, kv) > budget);
        try t.expectEqual(@as(usize, 0), largestCapacity(1 << 20, kv));
        try t.expectEqual(@as(usize, max_capacity), largestCapacity(1 << 40, kv));
    }
}

test "int8 slot offsets: codes, then scales, then the V pieces" {
    const t = std.testing;
    const ring = sliding_ring;
    const o = slotOffsets(ring, .int8);
    try t.expectEqual(@as(usize, 0), o[0]);
    try t.expectEqual(ring * 1024, o[1]);
    try t.expectEqual(ring * 1024 + ring * 32, o[2]);
    try t.expectEqual(2 * ring * 1024 + ring * 32, o[3]);
    try t.expectEqual(2 * (ring * 1024 + ring * 32), o[3] + ring * 32);
    // the K codes and the K scales hold every head: 8 * ring * 128 codes and 8 * ring * 4 scale bytes
    try t.expectEqual(@as(usize, 8 * ring * ap.head_dim), o[1] - o[0]);
    try t.expectEqual(@as(usize, 8 * ring * 4), o[2] - o[1]);
    // bf16 keeps the same value region and no scales
    const b = slotOffsets(ring, .bf16);
    try t.expectEqual(@as(usize, 0), b[0]);
    try t.expectEqual(@as(usize, 8 * ring * ap.head_dim * 2), b[1]);
    try t.expectEqual(b[1], b[2]);
    try t.expectEqual(@as(usize, 2 * ring * 2048), b[3]);
}

test "conv offsets tile one slot exactly" {
    try std.testing.expectEqual(conv_bytes, convByteOffset(visit_slots - 1, conv_states - 1, 3, 3) + 0 + 0);
}

test "a rank-width commit reads the accepted rows' taps at that width" {
    const t = std.testing;
    // a split rank holds 4 of the 8 K/V heads: 4 * 128 channels
    const rank_width = 4 * ap.head_dim;
    const slot: usize = 5;
    const base = convByteOffset(slot, 0, 0, 3 + max_rows);
    try t.expectEqual(base + rank_width * 2, commitFrom(slot, 0, 1, rank_width));
    try t.expectEqual(base + 3 * rank_width * 2, commitFrom(slot, 0, 3, rank_width));
    // the full width would read twice as far into the ring
    try t.expectEqual(base + kv_width * 2, commitFrom(slot, 0, 1, kv_width));
    try t.expect(commitFrom(slot, 0, 1, kv_width) - base == 2 * (commitFrom(slot, 0, 1, rank_width) - base));
}

test "a TP=2 rank's cache holds half the K/V heads in half the bytes" {
    const t = std.testing;
    for ([_]KvDtype{ .bf16, .int8 }) |kv| {
        try t.expectEqual(kvBytesFor(131072, kv, 8), 2 * kvBytesFor(131072, kv, 4));
        try t.expectEqual(kvBytes(131072, kv), kvBytesFor(131072, kv, 8));
        try t.expectEqual(cacheBytes(131072, kv), cacheBytesFor(131072, kv, 8));
        try t.expectEqual(kv.rowBytes(), kv.rowBytesFor(8));
        try t.expectEqual(kv.scaleBytes(), kv.scaleBytesFor(8));
        try t.expectEqual(kv.positionBytes(), 2 * kv.positionBytesFor(4));
    }
    // int8 at 131,072: 40 * 1088 + 8 * 131072 positions, K and V, (512 + 16) bytes a position on a rank
    try t.expectEqual(@as(usize, (40 * 1088 + 8 * 131072) * 2 * (512 + 16)), kvBytesFor(131072, .int8, 4));
    try t.expectEqual(@as(usize, 1153253376), kvBytesFor(131072, .int8, 4));
    try t.expectEqual(@as(usize, 2306506752), kvBytesFor(131072, .int8, 8));
}

test "4-head slot offsets: non-overlapping, 64-byte aligned, exact total" {
    const t = std.testing;
    for ([_]usize{ sliding_ring, globalSlots(131072), globalSlots(4096) }) |ring| {
        for ([_]KvDtype{ .bf16, .int8 }) |kv| {
            const o = slotOffsetsFor(ring, kv, 4);
            const val = ring * kv.rowBytesFor(4);
            const sc = ring * kv.scaleBytesFor(4);
            try t.expectEqual(@as(usize, 0), o[0]);
            try t.expectEqual(val, o[1] - o[0]);
            try t.expectEqual(sc, o[2] - o[1]);
            try t.expectEqual(val, o[3] - o[2]);
            try t.expectEqual(2 * (val + sc), o[3] + sc);
            for (o) |x| try t.expectEqual(@as(usize, 0), x % 64);
            // the 8-head wrapper equals the 8-head form, and each 4-head piece is half of it
            const e = slotOffsets(ring, kv);
            try t.expectEqual(e, slotOffsetsFor(ring, kv, 8));
            for (o, e) |a, b| try t.expectEqual(b, 2 * a);
        }
    }
}

test "lazy scratch allocation holds full multi-stream batch layout and row_cfg" {
    const t = std.testing;
    try t.expectEqual(head_lazy.scratch_bytes, lazy_bytes);
    try t.expect(lazy_bytes >= head_lazy.row_cfg_offset + head_lazy.max_cfg_rows * @sizeOf(head_lazy.RowRace));
}
