//! Inkling 2 Mini behind the lane engine on the XPU backend: independent visit state and exact copy-window rollback.
//! The adapter of `metal/backend.zig` on `forward.zig`'s public API: one stream of the device runs every forward, which
//! returns when the stream has finished it, so a draw reads the logits straight after.
const std = @import("std");
const xpu = @import("xpu");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const head_lazy = @import("head_lazy.zig");
const prefill = @import("prefill.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const group = @import("group.zig");
const sampler = @import("sampler.zig");
const cfg = @import("../config.zig");
const be = lanes.backend;

fn verifyNow() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const Options = struct { capacity: usize, streams: u32 = 4, budget: u64 };
const ring = 4096;
const kv_switch = @import("kv_switch.zig");
const place = @import("place.zig");

/// P3 (p3-read-fix): the rank whose device holds the full logits row after a forward. One card holds it, and on a split
/// placement rank 0 holds it (the head places both slices in its row). Rank 1 holds only its own slice.
fn fullRow(p: place.Place) bool {
    return !p.split() or p.rank == 0;
}

test "the full logits row is on one card and on rank 0 of a split, not on rank 1" {
    try std.testing.expect(fullRow(try place.Place.parse(1, 0)));
    try std.testing.expect(fullRow(try place.Place.parse(2, 0)));
    try std.testing.expect(!fullRow(try place.Place.parse(2, 1)));
}

/// The prompt cache gets the bytes left by live streams and never evicts the state being restored.
pub const Room = struct { ctx: *anyopaque, fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void };

/// Mini's DSpark ABI is fixed: four visit taps in checkpoint order.
pub fn validateTaps(c: *const cfg.Config, taps: []const u32) !void {
    const mtp = c.mtp orelse return error.UnsupportedInkling2Taps;
    const expected = [_]u32{ 5, 23, 41, 48 };
    if (mtp.taps_n != expected.len or !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &expected) or !std.mem.eql(u32, taps, &expected))
        return error.UnsupportedInkling2Taps;
}

/// Device bytes of one stream's state for `positions` tokens (prompt plus reply).
pub fn streamBytes(positions: usize) u64 {
    return streamBytesFor(positions, st.kv_heads);
}

/// `streamBytes` for a cache of `heads` K/V heads (`place.kvHeads()`: 4 on a TP=2 rank).
pub fn streamBytesFor(positions: usize, heads: usize) u64 {
    return st.cacheBytesFor(positions, kv_switch.get(), heads);
}

/// Device bytes the backend's scratch holds for good, for a context of `capacity` positions. With an int8 cache that
/// includes the bf16 copy of the global ring at all 8 K/V heads (a TP 2 rank allocates its 4: the budget counts the most).
pub fn scratchBytes(capacity: usize) u64 {
    return scratchBytesFor(capacity, st.kv_heads);
}

/// `scratchBytes` for a rank of `heads` K/V heads: `prepareInt8Global` allocates the bf16 copy at that head count.
pub fn scratchBytesFor(capacity: usize, heads: usize) u64 {
    const global: usize = if (kv_switch.get() == .int8) st.int8GlobalBytes(capacity, heads) else 0;
    // Review H4 (p3-read-fix P3): XPU_TP_HEAD_KEEP=1 keeps the split head's pair in the scratch, at most the larger
    // slice of a rank (unused on one card, counted as at TP 2).
    const keep: usize = if (fwd.headKeep()) fwd.headKeepBytes((place.unpadded + 1) / 2) else 0;
    return st.scratchBytes(st.prompt_rows, capacity) + global + keep;
}

pub const Xpu = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    held: u64 = 0,
    room: ?Room = null,
    tokens: []u32,
    next: u64 = 0,
    /// Host copies of device logits: one row for a draw, the rows of a window for a verify, and the masked row.
    values: []f32,
    row: []f32,
    window: []f32,
    /// Selects a sampled row's candidates on the device, so a draw copies back the candidates and not the row.
    sampler: sampler.Sampler,
    prepared: bool = false,
    sink: ?be.FeatureSink = null,
    tap_gen: u64 = 0,
    /// One bit a stream slot the leader has given out: slot 0 to `options.streams` - 1.
    slot_used: u32 = 0,
    /// The next prompt cache snapshot id, so the follower names the same snapshots.
    snap_next: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Xpu {
        _ = kv_switch.get(); // reads the switch and logs it at start
        const out = try gpa.create(Xpu);
        errdefer gpa.destroy(out);
        var scratch = try st.Scratch.init(model.r, st.prompt_rows, options.capacity);
        errdefer scratch.deinit();
        if (kv_switch.get() == .int8) try scratch.prepareInt8Global(model.r, model.options.place.kvHeads());
        const tokens = try gpa.alloc(u32, ring);
        errdefer gpa.free(tokens);
        const vocab_size = model.config.text.unpadded_vocab;
        const values = try gpa.alloc(f32, vocab_size);
        errdefer gpa.free(values);
        const row = try gpa.alloc(f32, vocab_size);
        errdefer gpa.free(row);
        const window = try gpa.alloc(f32, st.batch_rows * vocab_size);
        errdefer gpa.free(window);
        const ctx = model.ctx orelse return error.Inkling2NoKernels;
        var select = try sampler.Sampler.init(gpa, model.r, ctx, st.batch_rows);
        errdefer select.deinit();
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = scratch, .tokens = tokens, .values = values, .row = row, .window = window, .sampler = select };
        return out;
    }

    pub fn deinit(self: *Xpu) void {
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.sampler.deinit();
        self.scratch.deinit();
        self.gpa.free(self.tokens);
        self.gpa.free(self.values);
        self.gpa.free(self.row);
        self.gpa.free(self.window);
        self.gpa.destroy(self);
    }

    /// K/V heads this rank's caches hold: 8 on one card, 4 on a TP=2 rank.
    fn kvHeads(self: *const Xpu) usize {
        return self.model.options.place.kvHeads();
    }

    pub fn createCache(self: *Xpu, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.initFor(self.model.r, capacity, &self.model.weight_plan, kv_switch.get(), self.kvHeads());
        std.debug.assert(cache.kv_channels == self.model.options.place.kvWidth());
        return cache;
    }

    fn batchRows() u32 {
        if (std.c.getenv("TF_XPU_BATCH_ROWS")) |v| {
            const n = std.fmt.parseInt(u32, std.mem.span(v), 10) catch fwd.decode_rows;
            return std.math.clamp(n, 8, st.batch_rows);
        }
        return fwd.decode_rows;
    }

    pub fn facts(self: *const Xpu) lanes.Model {
        return .{ .exact_width = st.window_rows, .gpu_tokens = false, .hidden_rows = true, .batch_rows = batchRows(), .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = self.options.streams, .streams_exact = true };
    }

    fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (self.prepared) return;
        if (self.scratch.taps == null) self.scratch.taps = try self.model.r.alloc(st.captureBytes(st.prompt_rows));
        self.prepared = true;
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        const tp = (try self.cacheOf(stream)).tap;
        const buf = tp.buf orelse return error.Inkling2TapsNotHeld;
        const off = try st.featureOffset(tp, start, count, self.tap_gen);
        return .{ .buffer = @intFromPtr(buf.ptr.?), .offset = off, .rows = count, .row_bytes = @intCast(st.feature_row_bytes), .space = .device, .dtype = .bf16 };
    }

    fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        self.sink = sink;
        defer self.sink = null;
        return prefillFn(ptr, stream);
    }

    fn nextTapGeneration(self: *Xpu) u64 {
        self.tap_gen +%= 1;
        return self.tap_gen;
    }

    pub fn backend(self: *Xpu) be.Backend {
        return .{ .keep_full_lone = true, .ptr = self, .vtable = &.{ .prefill = prefillFn, .prepare_features = prepareFn, .features = featuresFn, .prefill_features = prefillFeaturesFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    fn cast(ptr: *anyopaque) *Xpu {
        return @ptrCast(@alignCast(ptr));
    }

    fn cacheOf(self: *Xpu, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownInklingStream;
    }

    fn vocab(self: *const Xpu) usize {
        return self.model.config.text.unpadded_vocab;
    }

    /// The last row the forward wrote for `cache`, read back to the host.
    fn logits(self: *Xpu, cache: *st.Cache) ![]const f32 {
        try cache.readLogits(self.row);
        xpu.profile.tokMark(.dl);
        return self.row;
    }

    fn draw(self: *Xpu, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const t = sampled(sampling) orelse {
            var best: ?usize = null;
            for (l, 0..) |w, id| {
                if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
                if (best == null or w > l[best.?]) best = id;
            }
            return @intCast(best orelse return error.InklingEmptyTokenMask);
        };
        const values = if (mask.len == 0) l else blk: {
            for (l, self.values, 0..) |w, *v, id| v.* = if (lanes.grammar.allows(mask, id)) w else -std.math.inf(f32);
            break :blk self.values;
        };
        return lanes.gpu_full.draw(self.gpa, values, t, @intCast(position), null);
    }

    /// The next token of `cache`'s last row. A sampled row's candidates are selected on the device and only they come back,
    /// with the whole row too where the draw sums every token (top_k off); greedy and masked rows are drawn from the row.
    fn drawLast(self: *Xpu, cache: *st.Cache, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        defer xpu.profile.tokMark(.draw);
        const t = sampled(sampling) orelse return self.draw(try self.logits(cache), sampling, position, mask);
        if (mask.len > 0 or !sampler.Row.supported(t)) return self.draw(try self.logits(cache), sampling, position, mask);
        const row = sampler.Row.of(t);
        const set = try self.sampler.select(cache.logits.ptr, @intCast(self.vocab()), &.{row});
        var buf: [sampler.top_max]lanes.gpu_rule.Cand = undefined;
        const top = set.list(0, row.n, &buf);
        // top_k off: the kernel summed the normalizer, so the row comes back only when the draw reads past the candidates
        if (row.norm) if (lanes.gpu_full.drawTopNorm(top, set.z[0], t, @intCast(position))) |token| return token;
        const whole: ?[]const f32 = if (lanes.gpu_full.needsRow(t)) try self.logits(cache) else null;
        return lanes.gpu_full.drawTop(whole, top, t, @intCast(position));
    }

    fn sampled(sampling: ?lanes.Sampling) ?lanes.Sampling {
        const t = sampling orelse return null;
        return if (t.temperature > 0) t else null;
    }

    /// True when every window of the round samples with the seed, temperature and filters of the first one, so that
    /// `raceRows` can take those settings from `windows[0]` for every row. A window with other settings must run
    /// `select`, which reads each row's own picks (B16: C3).
    pub fn oneSampling(windows: []const be.Window) bool {
        if (windows.len == 0) return false;
        const first = windows[0].stream.sampling orelse return false;
        if (sampled(first) == null) return false;
        for (windows[1..]) |w| {
            const t = w.stream.sampling orelse return false;
            if (sampled(t) == null) return false;
            if (t.seed != first.seed or t.temperature != first.temperature or t.top_k != first.top_k or t.top_p != first.top_p or t.min_p != first.min_p) return false;
        }
        return true;
    }

    fn take(self: *Xpu) u64 {
        const h = self.next;
        self.next += 1;
        return h;
    }

    /// The lowest free stream slot. Rank 1 keys its caches by it, so a stream's state stays apart.
    fn takeSlot(self: *Xpu) !u32 {
        var s: u32 = 0;
        while (s < @min(self.options.streams, 32)) : (s += 1) {
            const bit = @as(u32, 1) << @intCast(s);
            if (self.slot_used & bit == 0) {
                self.slot_used |= bit;
                return s;
            }
        }
        return error.InklingStateFull;
    }

    fn freeSlot(self: *Xpu, slot: u32) void {
        if (slot < 32) self.slot_used &= ~(@as(u32, 1) << @intCast(slot));
    }

    /// One record to rank 1 for a cache control (a keep, a release, a save, a restore or a drop); rank 0 only.
    fn tell(self: *Xpu, op: group.Op, snap: u32, segs: []const group.Seg) !void {
        if (self.model.options.place.rank != 0) return;
        if (group.live) |gp| try gp.note(op, &.{}, 0, segs, snap, .{});
    }

    fn put(self: *Xpu, token: u32) u64 {
        const h = self.take();
        self.tokens[h % ring] = token;
        return h;
    }

    fn tapPtr(self: *Xpu) ?fwd.Ptr {
        return if (self.prepared) self.scratch.taps.?.ptr else null;
    }

    fn feed(self: *Xpu, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream) !void {
        const r = self.model.r;
        const base = cache.len;
        // A request that starts at position 0 must not read the previous request's convolution history. The cache is
        // zeroed once at creation, so clear the history here.
        if (base == 0) {
            try st.zero(r, cache.conv, st.conv_bytes);
            try r.sync();
        }
        var at: usize = 0;
        while (at < ids.len) {
            var end = @min(ids.len, at + st.prompt_rows);
            if (stream) |sm| {
                if (sm.isCancelled()) return error.Cancelled;
                for (sm.chunks) |x| if (x > base + at and x < base + end) {
                    end = x - base;
                };
                for (sm.reuse.marks) |x| if (x > base + at and x < base + end) {
                    end = x - base;
                };
            }
            const capture = self.prepared and stream != null;
            if (capture) _ = self.nextTapGeneration();
            try prefill.run(self.model, &self.scratch, cache, ids[at..end], .{ .taps = if (capture) self.scratch.taps.?.ptr else null });
            if (capture) {
                const rows = end - at;
                const taps = self.scratch.taps.?;
                if (self.sink) |k| try k.take(k.ptr, stream.?, .{
                    .buffer = @intFromPtr(taps.ptr.?),
                    .offset = 0,
                    .rows = @intCast(rows),
                    .row_bytes = @intCast(st.feature_row_bytes),
                    .space = .device,
                    .dtype = .bf16,
                }, @intCast(cache.len));
                if (base + end == stream.?.prompt().len) {
                    if (cache.last_tap == null) cache.last_tap = try r.alloc(st.feature_row_bytes);
                    try r.copy(cache.last_tap.?, st.view(taps, (rows - 1) * st.feature_row_bytes, st.feature_row_bytes), st.feature_row_bytes);
                    try r.sync();
                    cache.tap = .{ .buf = cache.last_tap, .start = @intCast(cache.len + rows - 1), .rows = 1 };
                }
            }
            cache.len += end - at;
            if (stream) |sm| lanes.prefill_widths.completed(self.gpa, sm, end - at);
            at = end;
            if (stream) |sm| if (std.mem.indexOfScalar(u32, sm.reuse.marks, @intCast(cache.len)) != null) if (sm.reuse.hook) |k| k.at(k.ptr, sm, @intCast(cache.len));
        }
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        xpu.profile.tokBreak();
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidInklingPrompt;
        if (stream.images.len > 0) return error.InklingHasNoImageTower;
        const need = streamBytesFor(ids.len + stream.max_new, self.kvHeads());
        if (self.held + need > self.options.budget) {
            std.log.warn("inkling2_loop: a stream needs {d:.1} GiB of state; {d:.1} of {d:.1} GiB are held", .{ gib(need), gib(self.held), gib(self.options.budget) });
            return error.InklingStateFull;
        }
        self.held += need;
        errdefer self.held -= need;
        if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, stream.reuse.saved, ids);
        const slot = try self.takeSlot();
        errdefer self.freeSlot(slot);
        const cache = try self.createCache(ids.len + stream.max_new);
        cache.slot = slot;
        errdefer self.gpa.destroy(cache);
        errdefer cache.deinit();
        try self.caches.put(self.gpa, stream, cache);
        errdefer _ = self.caches.remove(stream);
        stream.cached = 0;
        if (stream.reuse.saved) |saved| {
            const snap: *const snapshot.Snap = @ptrCast(@alignCast(saved));
            if (snap.at < ids.len) {
                if (snapshot.restore(cache, snap)) {
                    stream.cached = @intCast(snap.at);
                    // Rank 1 keeps its own copy of a snapshot: this record restores that copy into the slot's cache
                    // before the first prompt chunk, so the follower attends to the same K/V and history.
                    try self.tell(.restore, snap.id, &[_]group.Seg{.{ .slot = slot, .rows = 0, .base = 0, .capacity = @intCast(cache.capacity), .accepted = 0 }});
                } else |_| stream.reuse_failed = true;
            } else stream.reuse_failed = true;
        }
        try self.feed(cache, ids[cache.len..], stream);
    }

    /// One prompt chunk and one window through every kernel, so the first request pays for neither.
    pub fn warm(self: *Xpu) !void {
        var cache = try st.Cache.initFor(self.model.r, st.prompt_rows + st.window_rows, &self.model.weight_plan, kv_switch.get(), self.kvHeads());
        std.debug.assert(cache.kv_channels == self.model.options.place.kvWidth());
        // The warm-up cache uses the slot after the streams and frees it at the end, so the follower drops that cache too.
        cache.slot = self.options.streams;
        defer {
            self.tell(.release, 0, &[_]group.Seg{.{ .slot = cache.slot, .rows = 0, .base = @intCast(cache.len), .capacity = @intCast(cache.capacity), .accepted = 0 }}) catch |err| std.log.err("inkling2_loop warm release: {s}", .{@errorName(err)});
            cache.deinit();
        }
        var ids: [st.prompt_rows]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast(1000 + i * 37 % 20000);
        try self.feed(&cache, &ids, null);
        try fwd.run(self.model, &self.scratch, &cache, ids[0..st.window_rows], .{ .all = true });
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return cast(ptr).firstSlot(stream, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        return cast(ptr).firstSlot(stream, position, mask);
    }

    fn firstSlot(self: *Xpu, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const cache = try self.cacheOf(stream);
        if (position != cache.len or cache.pending != null) return error.InvalidInklingPosition;
        return self.put(try self.drawLast(cache, stream.sampling, position, mask));
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, what: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        xpu.profile.tokEntry(1);
        defer xpu.profile.tokRet();
        const cache = try self.cacheOf(stream);
        if (position != cache.len + 1 or cache.pending != null) return error.InvalidInklingPosition;
        const token = switch (what) {
            .handle => |h| try self.read(h),
            .value => |v| v,
        };
        if (token >= self.vocab()) return error.InvalidInklingToken;
        const generation = if (self.prepared) self.nextTapGeneration() else 0;
        // A greedy token is drawn on the device and comes back with the forward's one wait (V7).
        var pick: u32 = std.math.maxInt(u32);
        // Review H1 (p3-read-fix P3): on a split placement the pick of a queued token needs XPU_SERVE_PICK=1, so with no
        // switch set rank 0 draws on the host there, as at cf5e3a3f1. One card: unchanged.
        const greedy = sampled(stream.sampling) == null and @import("fuse.zig").greedyDevice() and (!self.model.options.place.split() or servePick());
        try fwd.run(self.model, &self.scratch, cache, &.{token}, .{ .taps = self.tapPtr(), .pick = if (greedy) &pick else null });
        xpu.profile.tokMark(.fret);
        if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
        cache.len += 1;
        if (greedy and pick < self.vocab()) return self.put(pick);
        return self.put(try self.drawLast(cache, stream.sampling, position, &.{}));
    }

    fn read(self: *Xpu, handle: u64) !u32 {
        if (handle >= self.next) return error.InvalidInklingTokenHandle;
        const token = self.tokens[handle % ring];
        if (token >= self.vocab()) return error.InvalidInklingToken;
        return token;
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        return cast(ptr).read(handle);
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const self = cast(ptr);
        const l = try self.logits(try self.cacheOf(stream));
        return firstLogprobRow(l, self.tokens, self.next, stream.logprobs orelse 0);
    }

    var pick_checks: u64 = 0;
    var pick_diffs: u64 = 0;
    var race_checks: u64 = 0;
    var race_diffs: u64 = 0;
    var lazy_race_checks: u64 = 0;
    var lazy_race_diffs: u64 = 0;
    var race_missed = std.atomic.Value(bool).init(false);

    /// R3: one log line a process when the split race is on and a window keeps the base race.
    fn raceSplitMissed(reason: []const u8) void {
        if (race_missed.swap(true, .monotonic)) return;
        std.log.info("race split not taken: {s}; the base race draws the token", .{reason});
    }

    fn envOn(name: [*:0]const u8) bool {
        const p = std.c.getenv(name) orelse return false;
        const v = std.mem.span(p);
        return v.len > 0 and v[0] == '1';
    }

    /// Task B: the served T 0 token pick on the device, off by default (XPU_SERVE_PICK=1 turns it on).
    fn servePick() bool {
        const S = struct {
            var v: ?bool = null;
        };
        if (S.v == null) {
            S.v = envOn("XPU_SERVE_PICK");
            std.log.info("serve pick: XPU_SERVE_PICK {s}, check {s}", .{ if (S.v.?) "on" else "off", if (envOn("XPU_SERVE_PICK_CHECK")) "on" else "off" });
        }
        return S.v.?;
    }

    fn servePickCheck() bool {
        const S = struct {
            var v: ?bool = null;
        };
        if (S.v == null) S.v = envOn("XPU_SERVE_PICK_CHECK");
        return S.v.?;
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        const r = self.model.r;
        const words = (self.vocab() + 31) / 32;
        if (windows.len != out.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
        // V11 (TF_TOKLOG): a one-row window of one stream is one served decode token
        const tok = windows.len == 1 and windows[0].rows() == 1;
        if (tok) xpu.profile.tokEntry(2);
        defer if (tok) xpu.profile.tokRet();
        var segments: [st.batch_rows]fwd.Segment = undefined;
        var ids: [st.batch_rows]u32 = undefined;
        var total: usize = 0;
        var begun: usize = 0;
        errdefer for (segments[0..begun]) |seg| seg.cache.rollback() catch {};
        for (windows, out, 0..) |w, o, i| {
            const rows = w.rows();
            if (rows == 0 or rows > st.window_rows or total + rows > st.batch_rows or w.parents != null or w.held != 0 or o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.UnsupportedInklingWindow;
            const cache = try self.cacheOf(w.stream);
            if (cache.pending != null) return error.InklingWindowAlreadyOpen;
            for (w.positions, 0..) |p, k| if (p != cache.len + k + 1) return error.InvalidInklingPosition;
            segments[i] = .{ .cache = cache, .rows = rows };
            ids[total] = w.pending;
            @memcpy(ids[total + 1 ..][0..w.tokens.len], w.tokens);
            total += rows;
        }
        for (segments[0..windows.len]) |seg| {
            try seg.cache.begin(seg.rows);
            begun += 1;
        }
        const generation = if (self.prepared) self.nextTapGeneration() else 0;
        // Task B (XPU_SERVE_PICK=1, off by default): the greedy token of a one-row window is drawn on the device inside
        // the forward (the V7 pick kernels of queueFn, text unchanged): no 800,232-byte row download and no host argmax.
        // The host path stays for: T above 0 (sampled), a grammar or tool mask (masks), logprobs (out rows), a draft or
        // tree round (tok: one window of one row; parents are refused above). The server refuses penalties for this
        // backend (no .penalties) and reads no logit_bias. XPU_SERVE_PICK_CHECK=1 also takes the host argmax of each
        // picked token and counts the differences. One known difference (review F1, the V7 pick has it too): the kernel
        // maps a NaN to -inf, the host scan keeps index 0 when the row's first logit is NaN (each compare is false). So a
        // row with a NaN at index 0 gives token 0 on the host and the largest finite logit on the device. A NaN at another
        // index, a row of all NaN and a row of all -inf give the same token. Ties give the lowest index on both.
        const greedy = tok and sampled(windows[0].stream.sampling) == null and windows[0].masks.len < words and out[0].rows.len != 1 and servePick();
        var pick: u32 = std.math.maxInt(u32);
        // XPU_HEAD_LAZY=1 (Task C): a one-row unmasked decode with top_k off, top_p 1 and min_p 0 has its Gumbel race drawn
        // inside the forward by the lazy head's exact bf16 rescore, with the base race's seed, position and inverse
        // temperature. The base race below draws the token when the forward keeps it (a gate of the lazy path fails).
        var race_tok: u32 = std.math.maxInt(u32);
        var race_on = false;
        var race_seed: u64 = 0;
        var race_pos: u32 = 0;
        var race_inv: f32 = 1;
        if (tok and head_lazy.on() and windows[0].masks.len < words and out[0].rows.len != 1) {
            if (sampled(windows[0].stream.sampling)) |t0r| {
                if (oneSampling(windows) and t0r.top_k == 0 and t0r.top_p >= 1.0 and t0r.min_p == 0.0) {
                    const it: f32 = @floatCast(1.0 / @max(t0r.temperature, 1e-6));
                    if (it > 0) {
                        race_on = true;
                        race_seed = t0r.seed;
                        race_pos = @intCast(windows[0].positions[0]);
                        race_inv = it;
                    }
                }
            }
        }
        const t_fwd = verifyNow();
        // WP-3A + multi-stream (XPU_HEAD_LAZY_MR=1): any batch of 2 to 32 unmasked rows with no logprobs, where every
        // stream is either greedy or base Gumbel race (top_k=0, top_p>=1, min_p=0), draws every row's token on the device
        // with the 4-bit lazy proxy head in <=8-row chunks (no 800 KB row download, no full BF16 head).
        var lazy_toks: [st.batch_rows]u32 = @splat(std.math.maxInt(u32));
        var lazy_row_cfg: [st.batch_rows]head_lazy.RowRace = undefined;
        var lazy_mr = false;
        var lazy_pick_rows: ?[]u32 = null;
        var lazy_race_rows: ?fwd.RaceRows = null;
        var lazy_row_race: ?fwd.RowRaceRows = null;
        if (head_lazy.mr() and head_lazy.on() and total >= 2 and total <= st.batch_rows) {
            if (windows.len == 1 and total <= 8 and windows[0].masks.len < words and out[0].rows.len == 0) {
                if (sampled(windows[0].stream.sampling)) |t0m| {
                    if (t0m.top_k == 0 and t0m.top_p >= 1.0 and t0m.min_p == 0.0) {
                        const itm: f32 = @floatCast(1.0 / @max(t0m.temperature, 1e-6));
                        if (itm > 0) {
                            lazy_mr = true;
                            lazy_race_rows = .{ .seed = t0m.seed, .pos0 = @intCast(windows[0].positions[0]), .inv_t = itm, .out = lazy_toks[0..total] };
                        }
                    }
                } else {
                    lazy_mr = true;
                    lazy_pick_rows = lazy_toks[0..total];
                }
            } else {
                var ok_all = true;
                var ri: usize = 0;
                for (windows, out) |w, o| {
                    if (w.masks.len >= words or o.rows.len > 0) {
                        ok_all = false;
                        break;
                    }
                    if (sampled(w.stream.sampling)) |tm| {
                        if (tm.top_k != 0 or tm.top_p < 1.0 or tm.min_p != 0.0) {
                            ok_all = false;
                            break;
                        }
                        const itm: f32 = @floatCast(1.0 / @max(tm.temperature, 1e-6));
                        if (!(itm > 0)) {
                            ok_all = false;
                            break;
                        }
                        for (w.positions) |pos_row| {
                            lazy_row_cfg[ri] = head_lazy.rowRace(tm.seed, @intCast(pos_row), itm);
                            ri += 1;
                        }
                    } else {
                        for (0..w.rows()) |_| {
                            lazy_row_cfg[ri] = head_lazy.rowGreedy();
                            ri += 1;
                        }
                    }
                }
                if (ok_all and ri == total) {
                    lazy_mr = true;
                    lazy_row_race = .{ .rows = lazy_row_cfg[0..total], .out = lazy_toks[0..total] };
                }
            }
        }
        try fwd.runShared(self.model, &self.scratch, segments[0..windows.len], ids[0..total], .{ .all = true, .taps = self.tapPtr(), .txn = true, .pick = if (greedy) &pick else null, .race = if (race_on) fwd.Race{ .seed = race_seed, .pos = race_pos, .inv_t = race_inv, .out = &race_tok } else null, .pick_rows = lazy_pick_rows, .race_rows = lazy_race_rows, .row_race = lazy_row_race });
        var lazy_drawn = lazy_mr;
        if (lazy_drawn) {
            for (lazy_toks[0..total]) |t| {
                if (t >= self.vocab()) {
                    lazy_drawn = false;
                    break;
                }
            }
        }
        const picked = greedy and pick < self.vocab();
        xpu.profile.tokMark(.fret);
        const t_sel = verifyNow();
        const v = self.vocab();
        const all = self.window[0 .. total * v];
        // A sampled row without a mask or logprobs is selected on the device; the rest of the window is drawn from the host rows.
        var picks: [st.batch_rows]sampler.Row = undefined;
        var device: [st.batch_rows]bool = undefined;
        var whole = false;
        var any = false;
        var at: usize = 0;
        for (windows, out) |w, o| {
            const t = sampled(w.stream.sampling);
            for (0..w.rows()) |k| {
                const masked = w.masks.len >= (k + 1) * words;
                const ok = t != null and !masked and o.rows.len != w.rows() and sampler.Row.supported(t.?);
                device[at + k] = ok;
                any = any or ok;
                picks[at + k] = if (ok) sampler.Row.of(t.?) else .{ .inv_t = 1.0, .n = 1 };
                if (!ok) whole = true;
            }
            at += w.rows();
        }
        if (picked) whole = false;
        if (lazy_drawn) whole = false;
        var raced: ?[]const u32 = null;
        var race_one: [1]u32 = undefined;
        if (lazy_drawn) {
            // Every row's token came directly from the lazy proxy head; logits_all was not written, so skip sampler.
        } else if (race_on and race_tok < v) {
            // The forward drew the race with the lazy head. XPU_HEAD_LAZY_CHECK=1 also draws it with the base race over the
            // row the forward wrote (head_lazy.keepRow), and counts the differences.
            race_one[0] = race_tok;
            raced = &race_one;
            if (head_lazy.check()) {
                const t0c = sampled(windows[0].stream.sampling).?;
                const itc: f32 = @floatCast(1.0 / @max(t0c.temperature, 1e-6));
                const base = try self.sampler.raceRows(self.scratch.logits_all.ptr, @intCast(v), &[_]u32{race_pos}, t0c.seed, itc);
                lazy_race_checks += 1;
                if (base[0] != race_tok) {
                    lazy_race_diffs += 1;
                    std.log.warn("lazy race check: position {d} lazy {d} base {d}", .{ race_pos, race_tok, base[0] });
                }
                if (lazy_race_checks % 256 == 0 or base[0] != race_tok) std.log.info("lazy race check: {d}/{d} diffs", .{ lazy_race_diffs, lazy_race_checks });
            }
        } else if (any and !whole and total > 0 and oneSampling(windows)) {
            const t0 = sampled(windows[0].stream.sampling).?;
            if (t0.top_k == 0 and t0.top_p >= 1.0 and t0.min_p == 0.0) {
                var pos: [st.batch_rows]u32 = undefined;
                var npos: usize = 0;
                for (windows) |w| {
                    for (w.positions) |p| {
                        pos[npos] = @intCast(p);
                        npos += 1;
                    }
                }
                const inv_t: f32 = @floatCast(1.0 / @max(t0.temperature, 1e-6));
                // R3 (XPU_RACE_SPLIT=1, off by default, p3-small-fix section 13): the same race over the 108 groups of
                // argmax_part, for one row only. The gate above (top-k 0, top-p 1, min-p 0, one seed and temperature)
                // is the base race's gate, and R3 takes the same seed, position and inv_t. A window of more than one
                // row, rank 1 of a split placement (no full row; it never draws) or a scratch that does not fit keeps the base
                // race, with one log line. Rank 0 of a split holds the full row (P3, p3-read-fix).
                // inv_t is at most 1e6 and never NaN (the clamp above), but it is 0 for a finite temperature above
                // about 1.4e45 (the f32 cast; the server bounds the temperature only to a finite number,
                // fields.zig parseNumbers). With inv_t 0 and a +inf logit the base race's fmax drops the NaN of
                // inf * 0 and R3's lo is NaN (review G1), so inv_t 0 keeps the base race.
                const split_base = std.mem.alignForward(usize, v * 4, 256);
                const split_on = self.sampler.race_part != null;
                const split_fits = split_base + sampler.race_split_bytes <= self.scratch.logits_all.len;
                if (split_on and npos == 1 and fullRow(self.model.options.place) and split_fits and inv_t > 0) {
                    const scratch: ?*anyopaque = @ptrFromInt(@intFromPtr(self.scratch.logits_all.ptr.?) + split_base);
                    const check = sampler.raceSplitCheck();
                    const got = try self.sampler.raceSplit(&self.model.pipelines.?.fuse, self.scratch.logits_all.ptr, @intCast(v), scratch, pos[0], t0.seed, inv_t, check);
                    if (check) {
                        race_checks += 1;
                        if (got[0] != got[1]) {
                            race_diffs += 1;
                            std.log.warn("race split check: position {d} split {d} base {d}", .{ pos[0], got[0], got[1] });
                        }
                        if (race_checks % 256 == 0 or got[0] != got[1]) std.log.info("race split check: {d} tokens, {d} differ", .{ race_checks, race_diffs });
                    }
                    raced = got[0..1];
                } else {
                    if (split_on) raceSplitMissed(if (npos != 1) "more than one row" else if (!fullRow(self.model.options.place)) "split placement on a rank without the full row" else if (!split_fits) "the race scratch does not fit after the row in logits_all" else "inv_t is 0 (temperature above the f32 range of 1 / T)");
                    raced = try self.sampler.raceRows(self.scratch.logits_all.ptr, @intCast(v), pos[0..npos], t0.seed, inv_t);
                }
            }
        }
        const set = if (!lazy_drawn and raced == null and any) try self.sampler.select(self.scratch.logits_all.ptr, @intCast(v), picks[0..total]) else undefined;
        var fetched = whole;
        if (whole) {
            try r.download(std.mem.sliceAsBytes(all), self.scratch.logits_all);
            try r.sync();
            xpu.profile.tokMark(.dl);
        }
        var base: usize = 0;
        for (windows, out, segments[0..windows.len]) |w, o, seg| {
            if (self.prepared) seg.cache.tap = .{ .buf = self.scratch.taps, .off = base * st.feature_row_bytes, .start = @intCast(seg.cache.len), .rows = seg.rows, .gen = generation };
            @memcpy(o.drafts, w.tokens);
            for (0..seg.rows) |k| {
                const l = all[(base + k) * v ..][0..v];
                const mask = if (w.masks.len >= (k + 1) * words) w.masks[k * words ..][0..words] else &.{};
                if (picked) {
                    o.sampled[k] = pick;
                    if (servePickCheck()) {
                        try r.download(std.mem.sliceAsBytes(all[0..v]), self.scratch.logits_all);
                        try r.sync();
                        const host = try self.draw(l, w.stream.sampling, w.positions[k], mask);
                        pick_checks += 1;
                        if (host != pick) {
                            pick_diffs += 1;
                            std.log.warn("serve pick check: position {d} device {d} host {d}", .{ w.positions[k], pick, host });
                        }
                        if (pick_checks % 256 == 0 or host != pick) std.log.info("serve pick check: {d} tokens, {d} differ", .{ pick_checks, pick_diffs });
                    }
                } else if (lazy_drawn) {
                    o.sampled[k] = lazy_toks[base + k];
                } else if (raced) |toks| {
                    o.sampled[k] = toks[base + k];
                } else if (device[base + k]) {
                    const t = sampled(w.stream.sampling).?;
                    var buf: [sampler.top_max]lanes.gpu_rule.Cand = undefined;
                    const top = set.list(base + k, picks[base + k].n, &buf);
                    // top_k off: the kernel summed the row's normalizer, so the window's rows are fetched only when a draw reads past the candidates
                    const quick = if (picks[base + k].norm) lanes.gpu_full.drawTopNorm(top, set.z[base + k], t, @intCast(w.positions[k])) else null;
                    if (quick) |token| {
                        o.sampled[k] = token;
                    } else {
                        if (lanes.gpu_full.needsRow(t) and !fetched) {
                            try r.download(std.mem.sliceAsBytes(all), self.scratch.logits_all);
                            try r.sync();
                            fetched = true;
                        }
                        o.sampled[k] = lanes.gpu_full.drawTop(if (lanes.gpu_full.needsRow(t)) l else null, top, t, @intCast(w.positions[k]));
                    }
                } else {
                    o.sampled[k] = try self.draw(l, w.stream.sampling, w.positions[k], mask);
                }
                if (o.rows.len == seg.rows) o.rows[k] = logprobRow(l, o.sampled[k], w.stream.logprobs orelse 0);
            }
            xpu.profile.tokMark(.draw);
            if (fwd.logits_written) try r.copy(seg.cache.logits, st.view(self.scratch.logits_all, (base + seg.rows - 1) * v * 4, v * 4), v * 4);
            base += seg.rows;
        }
        const t_draw = verifyNow();
        try r.sync();
        xpu.profile.tokMark(.cp);
        if (std.c.getenv("TF_VERIFY_TIMES") != null and total >= 8) {
            const ms = struct {
                fn of(a: u64, b: u64) f64 {
                    return @as(f64, @floatFromInt(b - a)) / 1e6;
                }
            }.of;
            std.log.info("verify times: rows {d} forward {d:.2} ms, select+draw {d:.2} ms, fetched {}", .{ total, ms(t_fwd, t_sel), ms(t_sel, t_draw), fetched });
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        if (windows.len != paths.len) return error.InvalidInklingWindows;
        for (windows, paths) |w, path| {
            const cache = try self.cacheOf(w.stream);
            for (path, 0..) |r, i| if (r != i) return error.UnsupportedInklingTree;
            if (path.len == 0 or path.len > w.rows() or cache.pending == null or cache.pending.? != w.rows()) return error.UnsupportedInklingWindow;
            const base = cache.len;
            try cache.commit(path.len);
            // The follower commits from this record, not from the next base: the rows it accepts belong to this slot.
            try self.tell(.keep, 0, &[_]group.Seg{.{ .slot = cache.slot, .rows = @intCast(w.rows()), .base = @intCast(base), .capacity = @intCast(cache.capacity), .accepted = @intCast(path.len) }});
        }
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        _ = ptr;
        for (requests) |r| if (r.depth != 0 or r.lanes != null or r.plan != null) return error.InklingHasNoDraftHead;
    }

    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.InklingDraftsNotHeld;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        if (self.caches.fetchRemove(stream)) |entry| {
            const cache = entry.value;
            // The follower frees the slot's cache when it hears this, so the slot can serve the next stream.
            self.tell(.release, 0, &[_]group.Seg{.{ .slot = cache.slot, .rows = 0, .base = @intCast(cache.len), .capacity = @intCast(cache.capacity), .accepted = 0 }}) catch |err| std.log.err("inkling2_loop release record: {s}", .{@errorName(err)});
            self.freeSlot(cache.slot);
            fwd.foldReport(0);
            if (cache.pending != null) cache.rollback() catch |err| std.log.err("inkling2_loop rollback at release: {s}", .{@errorName(err)});
            self.held -= streamBytesFor(cache.capacity, cache.kv_heads);
            cache.deinit();
            self.gpa.destroy(cache);
            if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
        }
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const self = cast(ptr);
        return snapshot.bytesFor(at, kv_switch.get(), self.kvHeads());
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = cast(ptr);
        const cache = try self.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        if (cache.len != at or cache.pending != null) return error.SnapshotOutOfStep;
        const snap = try self.gpa.create(snapshot.Snap);
        errdefer self.gpa.destroy(snap);
        snap.* = try snapshot.save(self.model.r, cache);
        errdefer snap.free();
        snap.id = self.snap_next;
        self.snap_next +%= 1;
        // The follower saves its own half of the cache under the same id, so a restore on either rank rebuilds that rank's
        // half of the K/V and the convolution states.
        try self.tell(.save, snap.id, &[_]group.Seg{.{ .slot = cache.slot, .rows = 0, .base = at, .capacity = @intCast(cache.capacity), .accepted = 0 }});
        return snap;
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores;
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        // The follower frees its copy of the same snapshot.
        cast(ptr).tell(.drop, snap.id, &.{}) catch |err| std.log.err("inkling2_loop drop record: {s}", .{@errorName(err)});
        snap.free();
        cast(ptr).gpa.destroy(snap);
    }
};

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn firstLogprobRow(l: []const f32, tokens: []const u32, next: usize, count: u8) lanes.LogprobRow {
    std.debug.assert(tokens.len == ring and next > 0);
    return logprobRow(l, tokens[(next - 1) % ring], count);
}

fn logprobRow(l: []const f32, pick: u32, count: u8) lanes.LogprobRow {
    const top = lanes.logprob.max_top;
    var most: f64 = -std.math.inf(f64);
    for (l) |w| most = @max(most, w);
    var sum: f64 = 0;
    for (l) |w| sum += @exp(@as(f64, w) - most);
    const lse: f32 = @floatCast(most + @log(sum));
    var r: lanes.LogprobRow = .{ .token = pick, .logprob = l[pick] - lse, .count = 0 };
    var filled: usize = 0;
    for (l, 0..) |w, id| {
        if (filled == top and w <= r.logprobs[top - 1] + lse) continue;
        var at = @min(filled, top - 1);
        while (at > 0 and w > r.logprobs[at - 1] + lse) : (at -= 1) {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
        }
        r.ids[at] = @intCast(id);
        r.logprobs[at] = w - lse;
        filled = @min(filled + 1, top);
    }
    r.count = @min(count, top);
    return r;
}

test "the sampler race runs only when every window shares the first one's sampling" {
    const t = std.testing;
    var a: lanes.Stream = undefined;
    var b: lanes.Stream = undefined;
    a.sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 1.0 };
    b.sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 1.0 };
    var windows = [_]be.Window{
        .{ .stream = &a, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{ 1, 2 } },
        .{ .stream = &b, .pending = 3, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{ 5, 6 } },
    };
    try t.expect(Xpu.oneSampling(&windows));
    // Another seed samples differently: the round must read each row's own picks.
    windows[1].stream.sampling.?.seed = 99;
    try t.expect(!Xpu.oneSampling(&windows));
    windows[1].stream.sampling.?.seed = 11;
    // Another temperature samples differently too.
    windows[1].stream.sampling.?.temperature = 0.3;
    try t.expect(!Xpu.oneSampling(&windows));
    // A greedy window is drawn on the host, so it never races.
    windows[1].stream.sampling.?.temperature = 0;
    try t.expect(!Xpu.oneSampling(&windows));
}

test "sampled first-token logprob uses the last written handle, not argmax" {
    const logits = [_]f32{ 0, -1, -2, -3 };
    var tokens: [ring]u32 = @splat(0);
    tokens[2] = 3;
    const row = firstLogprobRow(&logits, &tokens, 3, 0);
    try std.testing.expectEqual(@as(u32, 3), row.token);
    try std.testing.expect(std.math.isFinite(row.logprob));
    const lse = @log(@as(f64, 1) + @exp(-@as(f64, 1)) + @exp(-@as(f64, 2)) + @exp(-@as(f64, 3)));
    try std.testing.expectApproxEqAbs(@as(f32, -3) - @as(f32, @floatCast(lse)), row.logprob, 1e-6);
}
