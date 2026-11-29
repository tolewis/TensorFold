//! Sampling's candidate selection on the XPU: `tf_ink2_sample_top` takes rows of logits that stay on the device and
//! returns each row's best tokens in the host sampler's order (see kernels/xpu/inkling2/sample.cl). The host copies back
//! the candidates, not the row, and finishes the draw with `lanes.gpu_full.drawTop`.
const std = @import("std");
const xpu = @import("xpu");
const lanes = @import("lanes");
const images = @import("inkling2_xpu_images");
const rt = xpu.rt;
const fuse = @import("fuse.zig");
const rule = lanes.gpu_rule;

pub const top_max: u32 = lanes.gpu_full.top_max;
/// Bit 31 of a row's n in the kernel's cfg: the normalizer is wanted.
const want_z_bit: u32 = 0x8000_0000;

/// One row's request: the sampling rule and how many candidates it needs.
pub const Row = struct {
    inv_t: f32,
    n: u32,
    /// Also return the row's normalizer (the draw with top_k off sums every token's exp).
    norm: bool = false,

    /// The row of `s`: top_k candidates, or all 1,024 with top_k off.
    pub fn of(s: lanes.Sampling) Row {
        const r = rule.rule(s);
        return .{ .inv_t = r.inv_t, .n = if (s.top_k == 0) top_max else s.top_k, .norm = s.top_k == 0 };
    }

    /// Whether the device can select this row's candidates: top_k beyond 1,024 needs a deeper sort than the kernel makes.
    pub fn supported(s: lanes.Sampling) bool {
        return s.top_k <= top_max;
    }
};

pub const Sampler = struct {
    gpa: std.mem.Allocator,
    r: *rt.Runtime,
    ctx: *const xpu.Context,
    module: xpu.Module,
    kernel: xpu.Kernel,
    race: xpu.Kernel,
    /// R3 (XPU_RACE_SPLIT=1): the race over the groups of `argmax_part` and its reduce; loaded only with the switch on.
    race_part: ?xpu.Kernel = null,
    race_final: ?xpu.Kernel = null,
    cfg: rt.Buffer,
    out: rt.Buffer,
    zbuf: rt.Buffer,
    host_cfg: []u32,
    host_out: []u32,
    host_z: []f32,
    rows_max: usize,

    pub fn init(gpa: std.mem.Allocator, r: *rt.Runtime, ctx: *const xpu.Context, rows_max: usize) !Sampler {
        var module = try xpu.Module.loadNative(ctx, &images.sample);
        errdefer module.unload();
        var kernel = try module.kernel("tf_ink2_sample_top", .{ 256, 1, 1 });
        errdefer kernel.deinit();
        var race = try module.kernel("tf_ink2_sample_race", .{ 256, 1, 1 });
        errdefer race.deinit();
        if (raceSplitOn()) std.log.info("race split: XPU_RACE_SPLIT on, check {s}", .{if (raceSplitCheck()) "on" else "off"});
        var race_part: ?xpu.Kernel = if (raceSplitOn()) try module.kernel("tf_ink2_sample_race_part", .{ 256, 1, 1 }) else null;
        errdefer if (race_part) |*k| k.deinit();
        var race_final: ?xpu.Kernel = if (raceSplitOn()) try module.kernel("tf_ink2_sample_race_final", .{ 256, 1, 1 }) else null;
        errdefer if (race_final) |*k| k.deinit();
        var cfg = try r.alloc(rows_max * 8);
        errdefer cfg.free();
        var out = try r.alloc(rows_max * top_max * 8);
        errdefer out.free();
        var zbuf = try r.alloc(rows_max * 4);
        errdefer zbuf.free();
        const host_cfg = try gpa.alloc(u32, rows_max * 2);
        errdefer gpa.free(host_cfg);
        const host_out = try gpa.alloc(u32, rows_max * top_max * 2);
        errdefer gpa.free(host_out);
        const host_z = try gpa.alloc(f32, rows_max);
        return .{ .gpa = gpa, .r = r, .ctx = ctx, .module = module, .kernel = kernel, .race = race, .race_part = race_part, .race_final = race_final, .cfg = cfg, .out = out, .zbuf = zbuf, .host_cfg = host_cfg, .host_out = host_out, .host_z = host_z, .rows_max = rows_max };
    }

    pub fn deinit(s: *Sampler) void {
        s.gpa.free(s.host_z);
        s.gpa.free(s.host_out);
        s.zbuf.free();
        s.gpa.free(s.host_cfg);
        s.out.free();
        s.cfg.free();
        if (s.race_part) |*k| k.deinit();
        if (s.race_final) |*k| k.deinit();
        s.race.deinit();
        s.kernel.deinit();
        s.module.unload();
        s.* = undefined;
    }

    /// The candidates of `rows.len` consecutive rows of `vocab` logits at device address `logits`, waiting for the stream
    /// first. Row r's list is `list(r)` of the returned set, valid until the next call.
    pub fn select(s: *Sampler, logits: ?*anyopaque, vocab: u32, rows: []const Row) !Set {
        if (rows.len == 0 or rows.len > s.rows_max) return error.Inkling2SampleRows;
        var stride: u32 = 1;
        var want_z = false;
        for (rows, 0..) |row, i| {
            if (row.n == 0 or row.n > top_max) return error.Inkling2SampleTop;
            s.host_cfg[2 * i] = @bitCast(row.inv_t);
            s.host_cfg[2 * i + 1] = row.n | if (row.norm) want_z_bit else 0;
            stride = @max(stride, row.n);
            want_z = want_z or row.norm;
        }
        try s.r.upload(s.cfg, std.mem.sliceAsBytes(s.host_cfg[0 .. rows.len * 2]));
        // TF_TOKLOG_ROWS=1 with TF_TOKLOG_EV=1: a KER line of the draw (the TOK line keeps the forward's totals)
        const ev = xpu.profile.tok_live and xpu.profile.tokRowsOn() and try xpu.profile.tokEvBegin(s.ctx);
        errdefer if (ev) xpu.profile.tokEvEndKer() catch {};
        try xpu.launch.tokStamp(s.r.stream(s.ctx), .sstart);
        try xpu.launch.dispatch(s.kernel, s.r.stream(s.ctx), .{ @intCast(rows.len), 1, 1 }, .{ logits, s.cfg.ptr, s.out.ptr, s.zbuf.ptr, vocab, stride });
        try xpu.launch.tokStamp(s.r.stream(s.ctx), .send);
        const words = rows.len * stride * 2;
        try s.r.download(std.mem.sliceAsBytes(s.host_out[0..words]), s.out);
        if (want_z) try s.r.download(std.mem.sliceAsBytes(s.host_z[0..rows.len]), s.zbuf);
        xpu.profile.tokMark(.sel_app);
        try s.r.sync();
        xpu.profile.tokMark(.sel_sync);
        if (ev) try xpu.profile.tokEvEndKer();
        return .{ .words = s.host_out[0..words], .stride = stride, .z = s.host_z[0..rows.len] };
    }

    /// One token a row for top_k off and top_p 1. The host does not read the vocabulary.
    pub fn raceRows(s: *Sampler, logits: ?*anyopaque, vocab: u32, positions: []const u32, seed: u64, inv_t: f32) ![]const u32 {
        if (positions.len == 0 or positions.len > s.rows_max) return error.Inkling2SampleRows;
        try s.r.upload(s.cfg, std.mem.sliceAsBytes(positions));
        // TF_TOKLOG_ROWS=1 with TF_TOKLOG_EV=1: a KER line of the draw (the TOK line keeps the forward's totals)
        const ev = xpu.profile.tok_live and xpu.profile.tokRowsOn() and try xpu.profile.tokEvBegin(s.ctx);
        errdefer if (ev) xpu.profile.tokEvEndKer() catch {};
        try xpu.launch.tokStamp(s.r.stream(s.ctx), .sstart);
        try xpu.launch.dispatch(s.race, s.r.stream(s.ctx), .{ @intCast(positions.len), 1, 1 }, .{ logits, s.cfg.ptr, s.out.ptr, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), inv_t });
        try xpu.launch.tokStamp(s.r.stream(s.ctx), .send);
        try s.r.download(std.mem.sliceAsBytes(s.host_out[0..positions.len]), s.out);
        xpu.profile.tokMark(.sel_app);
        try s.r.sync();
        xpu.profile.tokMark(.sel_sync);
        if (ev) try xpu.profile.tokEvEndKer();
        return s.host_out[0..positions.len];
    }

    /// R3: the token of one row by the race over the 108 groups of `argmax_part`, with the base race's result.
    /// Three launches: argmax_part (the parts' maxes), tf_ink2_sample_race_part (a best a part), tf_ink2_sample_race_final.
    /// `scratch` holds `race_split_bytes` on the device. With `check`, the base race also runs into the second word: the
    /// result's [1] is the base token.
    pub fn raceSplit(s: *Sampler, fp: *const fuse.Pipelines, logits: ?*anyopaque, vocab: u32, scratch: ?*anyopaque, position: u32, seed: u64, inv_t: f32, check: bool) ![]const u32 {
        const parts = fuse.argmax_parts;
        const chunk = (vocab + parts - 1) / parts;
        const sb = @intFromPtr(scratch.?);
        const out_s: ?*anyopaque = @ptrFromInt(sb + 2 * parts * 4);
        const out_k: ?*anyopaque = @ptrFromInt(sb + 3 * parts * 4);
        const out_i: ?*anyopaque = @ptrFromInt(sb + 4 * parts * 4);
        const lo: u32 = @truncate(seed);
        const hi: u32 = @truncate(seed >> 32);
        const pos = [1]u32{position};
        try s.r.upload(s.cfg, std.mem.sliceAsBytes(&pos));
        const stream = s.r.stream(s.ctx);
        // TF_TOKLOG_EV=1 (a tool, off by default): a KER line of the draw's launches, after the forward's KER line. The
        // TOK line's event totals of that token are then the draw's, not the forward's. With the check on, the line also
        // holds the base race (tf_ink2_sample_race). A failed append removes the profile (review G6).
        const ev = try xpu.profile.tokEvBegin(s.ctx);
        errdefer if (ev) xpu.profile.tokEvEndSplit() catch {};
        try xpu.launch.tokStamp(stream, .sstart);
        try fuse.argmaxParts(fp, stream, logits, scratch, vocab);
        // 12 arguments: tf_ink2_sample_race_part(logits, part_v, pos, out_s, out_k, out_i, vocab, chunk, parts, seed_lo, seed_hi, inv_t)
        try xpu.launch.dispatch(s.race_part.?, stream, .{ parts, 1, 1 }, .{ logits, scratch, s.cfg.ptr, out_s, out_k, out_i, vocab, chunk, parts, lo, hi, inv_t });
        // 5 arguments: tf_ink2_sample_race_final(in_s, in_k, in_i, tok, parts)
        try xpu.launch.dispatch(s.race_final.?, stream, .{ 1, 1, 1 }, .{ out_s, out_k, out_i, s.out.ptr, parts });
        try xpu.launch.tokStamp(stream, .send);
        if (check) {
            const second: ?*anyopaque = @ptrFromInt(@intFromPtr(s.out.ptr.?) + 4);
            // 7 arguments: tf_ink2_sample_race(logits, pos, tok, vocab, seed_lo, seed_hi, inv_t), as raceRows
            try xpu.launch.dispatch(s.race, stream, .{ 1, 1, 1 }, .{ logits, s.cfg.ptr, second, vocab, lo, hi, inv_t });
        }
        const n: usize = if (check) 2 else 1;
        try s.r.download(std.mem.sliceAsBytes(s.host_out[0..n]), s.out);
        xpu.profile.tokMark(.sel_app);
        try s.r.sync();
        xpu.profile.tokMark(.sel_sync);
        if (ev) try xpu.profile.tokEvEndSplit();
        return s.host_out[0..n];
    }
};

/// R3 of the race (p3-small-fix section 13): `XPU_RACE_SPLIT=1` draws a one-row race over the 108 groups of
/// `argmax_part`. Off by default. `XPU_RACE_SPLIT_CHECK=1` also runs the base race and counts the differences.
pub fn raceSplitOn() bool {
    return envFlag("XPU_RACE_SPLIT");
}

/// Read once a process (review G4: the draw calls it every token).
pub fn raceSplitCheck() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = envFlag("XPU_RACE_SPLIT_CHECK");
    return S.v.?;
}

fn envFlag(name: [*:0]const u8) bool {
    const p = std.c.getenv(name) orelse return false;
    const v = std.mem.span(p);
    return v.len > 0 and v[0] == '1';
}

/// Bytes of the R3 scratch: the 2 * 108 words of `argmax_part`, then 3 * 108 words of the race parts.
pub const race_split_bytes: usize = 5 * fuse.argmax_parts * 4;

/// The candidate lists of one `select`.
pub const Set = struct {
    words: []const u32,
    stride: u32,
    /// Each row's normalizer, set for the rows asked with `norm`.
    z: []const f32,

    /// Row `r`'s first `n` candidates into `into` (at least `n` long), in the host sampler's order.
    pub fn list(set: Set, r: usize, n: u32, into: []rule.Cand) []const rule.Cand {
        const base = r * set.stride * 2;
        for (into[0..n], 0..) |*c, j| c.* = .{ .v = @bitCast(set.words[base + 2 * j]), .i = set.words[base + 2 * j + 1] };
        return into[0..n];
    }
};
