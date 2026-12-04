//! Qwen4-35B-A3B DFlash2: validated load, target-tap absorption and held eight-row blocks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("cuda_dflash2_config.zig");
const weights = @import("cuda_dflash2_weights.zig");
const ops = @import("cuda_dflash2_ops.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Cost = lanes.config.Cost;
const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };
// Modeled RTX 5090 target verify curve (ms by verified rows) so depth.zig unlocks full block-8
// instead of falling into the empty-costs 1..3 cap; observed round times refine this live.
const default_window_costs = [_]Cost{
    .{ .width = 1, .ms = 7.4 },
    .{ .width = 2, .ms = 7.7 },
    .{ .width = 3, .ms = 7.9 },
    .{ .width = 4, .ms = 8.1 },
    .{ .width = 5, .ms = 8.3 },
    .{ .width = 6, .ms = 8.5 },
    .{ .width = 7, .ms = 8.7 },
    .{ .width = 8, .ms = 8.9 },
};
const default_lane_costs = [_]Cost{
    .{ .width = 1, .ms = 7.4 },
    .{ .width = 2, .ms = 7.7 },
    .{ .width = 4, .ms = 8.1 },
    .{ .width = 8, .ms = 8.9 },
    .{ .width = 16, .ms = 10.5 },
    .{ .width = 24, .ms = 12.0 },
    .{ .width = 32, .ms = 13.5 },
    .{ .width = 48, .ms = 16.5 },
    .{ .width = 64, .ms = 19.5 },
};
const default_step_ms: f64 = 2.4 / @as(f64, @floatFromInt(cfg.block_size - 1));

pub const scratchBytes = cfg.scratchBytes;
pub const streamBytes = cfg.streamBytes;
pub const ring_size = cfg.ring_size;
pub const max_slots = 16;

const absorb_rows = 256;

/// What the drafter needs from the target; the integration pass wires this in ~15 lines.
pub const TargetView = struct {
    driver: *const cuda.Driver,
    stream: cuda.Stream,
    /// BF16 GEMM helper: out[row, j] = x[row] · w[j] over c; w is [j, c] BF16.
    gemm: *const fn (ctx: *anyopaque, weight: u64, x: u64, out: u64, rows: usize, j: usize, c: usize) anyerror!void,
    gemm_ctx: *anyopaque,
    embed_table: u64,
    /// BF16 lm_head over the tiled `head_q`: out[row, j] = x[row] . w[j] over c.
    lm_head: *const fn (ctx: *anyopaque, x: u64, out: u64, rows: usize) anyerror!void,
    lm_head_ctx: *anyopaque,
    tap_buf: u64,
    tap_rows: *usize,
    /// Optional cleanup the caller registered for the target (null: the caller owns everything).
    target_cleanup: ?*const fn (*anyopaque) void = null,
};

const Scratch = struct {
    ids: cuda.DeviceBuffer,
    resid: cuda.DeviceBuffer,
    x: cuda.DeviceBuffer,
    xc: cuda.DeviceBuffer,
    dyn: cuda.DeviceBuffer,
    q_raw: cuda.DeviceBuffer,
    k_raw: cuda.DeviceBuffer,
    v_raw: cuda.DeviceBuffer,
    q: cuda.DeviceBuffer,
    kb: cuda.DeviceBuffer,
    vb: cuda.DeviceBuffer,
    part: cuda.DeviceBuffer,
    attn: cuda.DeviceBuffer,
    y: cuda.DeviceBuffer,
    yc: cuda.DeviceBuffer,
    gate: cuda.DeviceBuffer,
    up: cuda.DeviceBuffer,
    act: cuda.DeviceBuffer,
    logits: cuda.DeviceBuffer,
    hid: cuda.DeviceBuffer,
    tval: cuda.DeviceBuffer,
    tid: cuda.DeviceBuffer,
    seq: cuda.DeviceBuffer,
    fcx: cuda.DeviceBuffer,
    hctx: cuda.DeviceBuffer,
    ck: cuda.DeviceBuffer,
    cv: cuda.DeviceBuffer,
    tpv: cuda.DeviceBuffer,
    tpi: cuda.DeviceBuffer,

    fn init(d: *const cuda.Driver) !Scratch {
        @setEvalBranchQuota(10_000);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| if (i < made) @field(s, name).free();
        inline for (@typeInfo(Scratch).@"struct".field_names, cfg.scratchSizes()) |name, size| {
            @field(s, name) = try cuda.DeviceBuffer.alloc(d, size);
            made += 1;
        }
        return s;
    }

    fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(s, name).free();
        s.* = undefined;
    }
};

pub const Lane = struct {
    k: [cfg.layers_n]cuda.DeviceBuffer,
    v: [cfg.layers_n]cuda.DeviceBuffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.block_size - 1]u32 = @splat(0),
    held_len: u32 = 0,

    fn init(d: *const cuda.Driver) !Lane {
        var l: Lane = undefined;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].free();
            l.v[i].free();
        };
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
        for (0..cfg.layers_n) |i| {
            l.k[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.k[i].free();
            l.v[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.v[i].free();
            made += 1;
        }
        return l;
    }

    fn deinit(l: *Lane) void {
        for (0..cfg.layers_n) |i| {
            l.k[i].free();
            l.v[i].free();
        }
        l.* = undefined;
    }

    pub fn reset(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
    }

    /// Rewinds the ring cursor on rejection or prompt cache restore; never forwards.
    pub fn rewind(l: *Lane, new_end: u64) void {
        l.end = @min(new_end, l.end);
        l.from = @min(l.from, l.end);
        l.held_len = 0;
    }
};

/// Updates a lane's ring cursor after absorbing `rows` rows at `pos0`. Never moves `from`
/// forward past `pos0` when `pos0 == lane.end` (tokens 0..pos0-1 must stay retained).
fn cursorUpdate(lane: *Lane, pos0: u64, rows: u64) void {
    if (pos0 > lane.end) lane.from = pos0;
    lane.end = pos0 + rows;
    const keep = if (lane.end > cfg.window_size) lane.end - cfg.window_size else 0;
    if (lane.from < keep) lane.from = keep;
    lane.held_len = 0;
}

pub const Opened = struct {
    drafter: dr.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: TargetView,
    config: cfg.Config,
    loaded: weights.Weights,
    kernels: ops.Kernels,
    scratch: Scratch,
    contexts: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,
    lanes: [max_slots]?Lane = @splat(null),
    used: [max_slots]bool = @splat(false),
    reserved: usize = 0,
    step_ms: f64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: TargetView, dir: []const u8) !*Drafter {
        const text = try readConfigText(gpa, io, dir);
        defer gpa.free(text);
        const c = try cfg.Config.parse(gpa, text);
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        defer ck.release();
        var loaded = try weights.Weights.load(target.driver, &ck);
        errdefer loaded.deinit();
        var kernels = try ops.Kernels.load(target.driver);
        errdefer kernels.unload();
        var scratch = try Scratch.init(target.driver);
        errdefer scratch.deinit();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .target = target, .config = c, .loaded = loaded, .kernels = kernels, .scratch = scratch };
        errdefer if (d.target.target_cleanup) |cleanup| cleanup(d.target.lm_head_ctx);
        errdefer d.contexts.deinit(gpa);
        try d.reserve(1);
        errdefer for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.target.stream.synchronize() catch {};
        for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        d.contexts.deinit(d.gpa);
        d.scratch.deinit();
        d.kernels.unload();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn reserve(d: *Drafter, streams: u32) !void {
        if (streams > max_slots) return error.DraftStreamCapacity;
        while (d.reserved < streams) {
            const i = d.reserved;
            d.lanes[i] = try Lane.init(d.target.driver);
            d.reserved += 1;
        }
    }

    pub fn laneFor(d: *Drafter, index: usize) !*Lane {
        if (index >= d.reserved) return error.DraftStreamUnknown;
        return &d.lanes[index].?;
    }

    /// Marks a lane's ring cursor at `pos0` and writes `rows` tap rows into it, in <= 256-row chunks.
    pub fn absorb(d: *Drafter, lane: *Lane, taps_ptr: u64, pos0: u64, rows: usize) !void {
        const s = &d.scratch;
        const s_target = d.target;
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        const total = rows;
        var done: usize = 0;
        while (done < total) {
            const chunk: usize = @min(absorb_rows, total - done);
            const offset = @as(u64, done) * row_bytes;
            const chunk_ptr = taps_ptr + offset;
            const chunk_pos = pos0 + done;
            try s_target.gemm(s_target.gemm_ctx, d.loaded.fc, chunk_ptr, s.fcx.ptr, chunk, cfg.hidden, cfg.taps_n * cfg.hidden);
            try ops.norm16(&d.kernels, s_target.stream, s.fcx.ptr, d.loaded.hidden_norm, s.hctx.ptr, chunk, &d.config);
            for (d.loaded.layers, 0..) |layer, i| {
                try s_target.gemm(s_target.gemm_ctx, layer.k_proj, s.hctx.ptr, s.ck.ptr, chunk, cfg.kv_width, cfg.hidden);
                try s_target.gemm(s_target.gemm_ctx, layer.v_proj, s.hctx.ptr, s.cv.ptr, chunk, cfg.kv_width, cfg.hidden);
                try ops.ctxKv(&d.kernels, s_target.stream, s.ck.ptr, s.cv.ptr, layer.k_norm, lane.k[i].ptr, lane.v[i].ptr, chunk, chunk_pos, &d.config);
            }
            done += chunk;
        }
        cursorUpdate(lane, pos0, rows);
    }

    /// One block-8 forward pass; writes up to `max_drafts` draft tokens into `out`.
    pub fn propose(d: *Drafter, lane: *Lane, anchor_token: u32, anchor_pos: u64, max_drafts: usize, out: []u32) !usize {
        const s = &d.scratch;
        const s_target = d.target;
        const n = cfg.block_size;
        if (anchor_pos > std.math.maxInt(u32) - n) return error.DraftContextGap;
        if (lane.from > anchor_pos) return error.DraftContextGap;
        var ids: [n]u32 = @splat(d.config.mask);
        ids[0] = anchor_token;
        try s.ids.uploadAsync(0, std.mem.sliceAsBytes(&ids), s_target.stream.handle);
        try s.seq.uploadAsync(0, std.mem.asBytes(&anchor_token), s_target.stream.handle);
        try ops.embed(&d.kernels, s_target.stream, s.ids.ptr, s_target.embed_table, s.resid.ptr, n, &d.config);
        const lo = @max(lane.from, (anchor_pos + 1) -| cfg.window_size);
        const retained: u32 = @intCast(anchor_pos - lo);
        const keys = retained + n;
        const a: ops.AttendArgs = .{
            .rows = n,
            .anchor = @intCast(anchor_pos),
            .from = @intCast(lane.from),
            .lo = @intCast(lo),
            .retained = retained,
            .keys = keys,
            .window = cfg.window_size,
            .ring = cfg.ring_size,
            .chunks = try ops.chunks(keys),
            .block = n,
            .is_causal = @intFromBool(d.config.is_causal),
            .scale = 1.0 / @sqrt(128.0),
        };
        for (d.loaded.layers, 0..) |layer, i| {
            try ops.norm(&d.kernels, s_target.stream, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, n, i > 0, &d.config);
            try s_target.gemm(s_target.gemm_ctx, layer.attn_conv.proj, s.x.ptr, s.dyn.ptr, n, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, s_target.stream, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, n, 0);
            try s_target.gemm(s_target.gemm_ctx, layer.q_proj, s.xc.ptr, s.q_raw.ptr, n, cfg.query_width, cfg.hidden);
            try s_target.gemm(s_target.gemm_ctx, layer.k_proj, s.xc.ptr, s.k_raw.ptr, n, cfg.kv_width, cfg.hidden);
            try s_target.gemm(s_target.gemm_ctx, layer.v_proj, s.xc.ptr, s.v_raw.ptr, n, cfg.kv_width, cfg.hidden);
            try ops.blockQkv(&d.kernels, s_target.stream, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.q.ptr, s.kb.ptr, s.vb.ptr, anchor_pos, &d.config);
            try ops.attend(&d.kernels, s_target.stream, s.q.ptr, s.kb.ptr, s.vb.ptr, lane.k[i].ptr, lane.v[i].ptr, s.part.ptr, s.attn.ptr, a);
            try s_target.gemm(s_target.gemm_ctx, layer.o_proj, s.attn.ptr, s.y.ptr, n, cfg.hidden, cfg.query_width);
            try ops.conv(&d.kernels, s_target.stream, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, n, 1);
            try ops.norm(&d.kernels, s_target.stream, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, n, true, &d.config);
            try s_target.gemm(s_target.gemm_ctx, layer.mlp_conv.proj, s.x.ptr, s.dyn.ptr, n, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, s_target.stream, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, n, 0);
            try s_target.gemm(s_target.gemm_ctx, layer.gate_proj, s.xc.ptr, s.gate.ptr, n, cfg.intermediate, cfg.hidden);
            try s_target.gemm(s_target.gemm_ctx, layer.up_proj, s.xc.ptr, s.up.ptr, n, cfg.intermediate, cfg.hidden);
            try ops.silu(&d.kernels, s_target.stream, s.gate.ptr, s.up.ptr, s.act.ptr, n * cfg.intermediate);
            try s_target.gemm(s_target.gemm_ctx, layer.down_proj, s.act.ptr, s.y.ptr, n, cfg.hidden, cfg.intermediate);
            try ops.conv(&d.kernels, s_target.stream, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, n, 1);
        }
        try ops.norm(&d.kernels, s_target.stream, s.resid.ptr, s.yc.ptr, d.loaded.norm, s.x.ptr, n, true, &d.config);
        const draft_rows = cfg.block_size - 1;
        const x_draft = s.x.ptr + cfg.hidden * 2;
        try s_target.lm_head(s_target.lm_head_ctx, x_draft, s.logits.ptr, draft_rows);
        try s_target.gemm(s_target.gemm_ctx, d.loaded.hidden_proj, x_draft, s.hid.ptr, draft_rows, cfg.rank, cfg.hidden);
        try ops.topk(&d.kernels, s_target.stream, s.logits.ptr, s.tpv.ptr, s.tpi.ptr, s.tval.ptr, s.tid.ptr, draft_rows);
        try ops.walk(&d.kernels, s_target.stream, s.tval.ptr, s.tid.ptr, s.hid.ptr, d.loaded.pred_cb, d.loaded.succ_cb, s.seq.ptr, &d.config);
        var seq: [n]u32 = undefined;
        try s.seq.downloadAsync(0, std.mem.sliceAsBytes(&seq), s_target.stream.handle);
        try s_target.stream.synchronize();
        const count = @min(max_drafts, draft_rows);
        for (0..count) |i| {
            const token = seq[1 + i];
            if (token >= cfg.vocab) return error.DraftNonfinite;
            out[i] = token;
        }
        @memcpy(lane.held[0..count], out[0..count]);
        lane.held_len = @intCast(count);
        return count;
    }

    /// Rewinds a stream's ring cursor on rejection or prompt cache restore.
    pub fn rewind(d: *Drafter, lane: *Lane, new_end: u64) void {
        _ = d;
        lane.rewind(new_end);
    }

    pub fn reset(d: *Drafter, lane: *Lane) void {
        _ = d;
        lane.reset();
    }

    // ---- lanes.drafter.Drafter vtable adapter ----

    pub fn opened(d: *Drafter) Opened {
        return .{ .drafter = d.drafter(), .ctx = d, .close = closeOpened, .reserve = reserveOpened };
    }

    fn closeOpened(ptr: *anyopaque) void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        d.deinit();
    }

    fn reserveOpened(ptr: *anyopaque, streams: u32) !void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        try d.reserve(streams);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &cfg.Config.capture_layers;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const step = if (d.step_ms > 0.0) d.step_ms else default_step_ms;
        return .{
            .fixed_block = true,
            .depth = cfg.block_size - 1,
            .step_ms = step,
            .prior = &draft_prior,
            .plain_guard = false,
            .stream_bytes = @intCast(streamBytes()),
            .window_costs = &default_window_costs,
            .lane_costs = &default_lane_costs,
            .shared_costs = &default_lane_costs,
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.contains(stream)) return error.DraftStreamOpen;
        for (d.used[0..d.reserved], 0..) |used, i| if (!used) {
            d.lanes[i].?.reset();
            d.used[i] = true;
            d.contexts.put(d.gpa, stream, i) catch |err| {
                d.used[i] = false;
                return err;
            };
            return;
        };
        return error.DraftStreamCapacity;
    }

    fn laneForStream(d: *Drafter, stream: *Stream) !*Lane {
        const i = d.contexts.get(stream) orelse return error.DraftStreamUnknown;
        if (i >= d.reserved or !d.used[i]) return error.DraftStreamUnknown;
        return &d.lanes[i].?;
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        for (items) |item| {
            const lane = try d.laneForStream(item.stream);
            const f = item.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (f.rows == 0 or f.rows > 1_048_576) return error.DraftFeaturesUnsupported;
            if (item.start < lane.end) return error.DraftContextGap;
            const end = std.math.add(u64, item.start, f.rows) catch return error.DraftFeaturesUnsupported;
            if (item.start > lane.end) lane.from = item.start;
            const keep_window: u64 = cfg.window_size + cfg.block_size;
            const keep_from = if (item.prompt) @max(item.start, item.stream.prompt_len -| keep_window) else item.start;
            if (keep_from > lane.from and keep_from > lane.end) lane.from = keep_from;
            var position = keep_from;
            while (position < end) {
                const rows: usize = @intCast(@min(absorb_rows, end - position));
                const offset = f.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                if (offset > std.math.maxInt(u64) - f.buffer) return error.DraftFeaturesUnsupported;
                try d.absorb(lane, f.buffer + offset, position, rows);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |item| {
            const lane = try d.laneForStream(item.stream);
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            if (item.pending >= cfg.vocab) return error.DraftToken;
            const depth: usize = @min(item.depth, cfg.block_size - 1);
            var out: [cfg.block_size - 1]u32 = undefined;
            const count = try d.propose(lane, item.pending, anchor, depth, &out);
            _ = count;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = try d.laneForStream(stream);
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        d.target.stream.synchronize() catch {};
        if (d.contexts.fetchRemove(stream)) |entry| {
            d.lanes[entry.value].?.reset();
            d.used[entry.value] = false;
        }
    }
};

fn readConfigText(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
}

/// Entry point used by cuda_lanes.openDrafter after the real target model and stream exist.
pub fn open(gpa: std.mem.Allocator, io: std.Io, target: TargetView, dir: []const u8) !*Drafter {
    return Drafter.init(gpa, io, target, dir);
}

test "DFlash2 stream and scratch accounting cover every fixed ring" {
    try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
    try std.testing.expectEqual(@as(u64, cfg.layers_n * 2 * 2176 * cfg.kv_width * 2), streamBytes());
    var expected: u64 = 0;
    for (cfg.scratchSizes()) |size| expected += size;
    try std.testing.expectEqual(expected, scratchBytes());
}

test "multi-chunk absorb cursor update keeps tokens 0..pos0-1" {
    var lane: Lane = undefined;
    lane.from = 0;
    lane.end = 0;
    lane.held_len = 0;
    cursorUpdate(&lane, 0, 300);
    try std.testing.expectEqual(@as(u64, 0), lane.from);
    try std.testing.expectEqual(@as(u64, 300), lane.end);
    cursorUpdate(&lane, 300, 5);
    try std.testing.expectEqual(@as(u64, 0), lane.from);
    try std.testing.expectEqual(@as(u64, 305), lane.end);
    // a fresh range past the window: from jumps to the new range start
    cursorUpdate(&lane, 3000, 1);
    try std.testing.expectEqual(@as(u64, 3000), lane.from);
    try std.testing.expectEqual(@as(u64, 3001), lane.end);
    // a range inside the window keeps from at the window edge
    var lane2: Lane = undefined;
    lane2.from = 0;
    lane2.end = 0;
    lane2.held_len = 0;
    cursorUpdate(&lane2, 3000, 1);
    try std.testing.expectEqual(@as(u64, 3000), lane2.from);
    cursorUpdate(&lane2, 3001, 5);
    try std.testing.expectEqual(@as(u64, 3000), lane2.from);
    try std.testing.expectEqual(@as(u64, 3006), lane2.end);
}
