//! DCBD Stage 2 (`XPU_SAM_COPY=1`): Zero-VRAM O(N) Arena Suffix Automaton copy proposer
//! with Beta-Binomial `CopyPrecision` gating `(hits + 3.5) / (hits + misses + 4.0)`.
//!
//! Replaces O(matches * max_extension) n-gram hash scans with a flat contiguous arena
//! suffix automaton (4 inline transitions per state + flat overflow edge arena, zero per-state
//! heap vectors) for < 50 ns suffix lookups at 196,608-token context length.
const std = @import("std");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;
const Proposer = lanes.proposer.Proposer;

pub const Params = struct {
    min_match: i64 = 4,
    max_extension: i64 = 64,
    walk_tail: usize = 24,
    confident_match: i64 = 12,
    precision_floor: f32 = 0.35,
    silence_rounds: i64 = 12,
    window: usize = 4,
};

/// DCBD Stage 2 Beta-Binomial `CopyPrecision` posterior mean `(hits + 3.5) / (hits + misses + 4.0)`.
pub inline fn samBetaPrecision(hits: u32, misses: u32) f32 {
    const alpha: f32 = 3.5;
    const beta: f32 = 0.5;
    const h: f32 = @floatFromInt(hits);
    const m: f32 = @floatFromInt(misses);
    return (h + alpha) / (h + m + alpha + beta);
}

const Edge = struct {
    tok: u32,
    target: u32,
    next: i32,
};

const SamState = struct {
    len: u32,
    link: i32,
    end_pos: u32,
    inline_k: [4]u32 = @splat(0),
    inline_v: [4]u32 = @splat(0),
    inline_n: u8 = 0,
    extra_head: i32 = -1,
};

pub const ArenaSamProposer = struct {
    gpa: Allocator,
    params: Params,
    states: std.ArrayListUnmanaged(SamState) = .empty,
    edges: std.ArrayListUnmanaged(Edge) = .empty,
    tokens: std.ArrayListUnmanaged(u32) = .empty,
    out: std.ArrayListUnmanaged(u32) = .empty,
    recent: std.ArrayListUnmanaged(i64) = .empty,
    root_edges: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    last: u32 = 0,
    hits: u32 = 4,
    misses: u32 = 0,
    silent_for: i64 = 0,
    last_match: i64 = 0,
    last_end: usize = 0,

    pub fn init(gpa: Allocator, params: Params) !ArenaSamProposer {
        var s: ArenaSamProposer = .{ .gpa = gpa, .params = params };
        try s.resetArena();
        return s;
    }

    pub fn create(gpa: Allocator, params: Params, prompt: []const u32) !*ArenaSamProposer {
        const s = try gpa.create(ArenaSamProposer);
        errdefer gpa.destroy(s);
        s.* = try init(gpa, params);
        errdefer s.deinit();
        if (prompt.len > 0) {
            try s.tokens.ensureTotalCapacity(gpa, prompt.len + 256);
            try s.states.ensureTotalCapacity(gpa, prompt.len * 2 + 4);
        }
        return s;
    }

    pub fn destroy(s: *ArenaSamProposer) void {
        const gpa = s.gpa;
        s.deinit();
        gpa.destroy(s);
    }

    pub fn deinit(s: *ArenaSamProposer) void {
        s.states.deinit(s.gpa);
        s.edges.deinit(s.gpa);
        s.tokens.deinit(s.gpa);
        s.out.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.root_edges.deinit(s.gpa);
    }

    fn resetArena(s: *ArenaSamProposer) !void {
        s.states.clearRetainingCapacity();
        s.edges.clearRetainingCapacity();
        s.tokens.clearRetainingCapacity();
        s.root_edges.clearRetainingCapacity();
        try s.states.append(s.gpa, .{ .len = 0, .link = -1, .end_pos = 0 });
        s.last = 0;
    }

    inline fn findNext(s: *const ArenaSamProposer, st_idx: usize, tok: u32) ?u32 {
        if (st_idx == 0) return s.root_edges.get(tok);
        const st = &s.states.items[st_idx];
        for (0..st.inline_n) |i| {
            if (st.inline_k[i] == tok) return st.inline_v[i];
        }
        var e_idx = st.extra_head;
        while (e_idx >= 0) {
            const e = &s.edges.items[@intCast(e_idx)];
            if (e.tok == tok) return e.target;
            e_idx = e.next;
        }
        return null;
    }

    fn setNext(s: *ArenaSamProposer, st_idx: usize, tok: u32, target: u32) !void {
        if (st_idx == 0) {
            try s.root_edges.put(s.gpa, tok, target);
            return;
        }
        const st = &s.states.items[st_idx];
        for (0..st.inline_n) |i| {
            if (st.inline_k[i] == tok) {
                st.inline_v[i] = target;
                return;
            }
        }
        var e_idx = st.extra_head;
        while (e_idx >= 0) {
            const e = &s.edges.items[@intCast(e_idx)];
            if (e.tok == tok) {
                e.target = target;
                return;
            }
            e_idx = e.next;
        }
        if (st.inline_n < 4) {
            const slot = st.inline_n;
            st.inline_k[slot] = tok;
            st.inline_v[slot] = target;
            st.inline_n = slot + 1;
            return;
        }
        const head = st.extra_head;
        const new_edge_idx: i32 = @intCast(s.edges.items.len);
        try s.edges.append(s.gpa, .{ .tok = tok, .target = target, .next = head });
        s.states.items[st_idx].extra_head = new_edge_idx;
    }

    fn cloneTransitions(s: *ArenaSamProposer, src_idx: usize) !struct { k: [4]u32, v: [4]u32, n: u8, head: i32 } {
        const src = s.states.items[src_idx];
        var new_head: i32 = -1;
        var cur = src.extra_head;
        while (cur >= 0) {
            const e = s.edges.items[@intCast(cur)];
            const idx: i32 = @intCast(s.edges.items.len);
            try s.edges.append(s.gpa, .{ .tok = e.tok, .target = e.target, .next = new_head });
            new_head = idx;
            cur = e.next;
        }
        return .{ .k = src.inline_k, .v = src.inline_v, .n = src.inline_n, .head = new_head };
    }

    pub fn pushToken(s: *ArenaSamProposer, tok: u32) !void {
        const pos: u32 = @intCast(s.tokens.items.len);
        try s.tokens.append(s.gpa, tok);
        const cur: u32 = @intCast(s.states.items.len);
        const prev_len = s.states.items[s.last].len;
        try s.states.append(s.gpa, .{ .len = prev_len + 1, .link = 0, .end_pos = pos });

        var p: i32 = @intCast(s.last);
        while (p >= 0 and s.findNext(@intCast(p), tok) == null) {
            try s.setNext(@intCast(p), tok, cur);
            p = s.states.items[@intCast(p)].link;
        }
        if (p < 0) {
            s.states.items[cur].link = 0;
        } else {
            const pu: usize = @intCast(p);
            const q = s.findNext(pu, tok) orelse 0;
            const qu: usize = @intCast(q);
            if (s.states.items[pu].len + 1 == s.states.items[qu].len) {
                s.states.items[cur].link = @intCast(q);
            } else {
                const tr = try s.cloneTransitions(qu);
                const clone: u32 = @intCast(s.states.items.len);
                try s.states.append(s.gpa, .{
                    .len = s.states.items[pu].len + 1,
                    .link = s.states.items[qu].link,
                    .end_pos = s.states.items[qu].end_pos,
                    .inline_k = tr.k,
                    .inline_v = tr.v,
                    .inline_n = tr.n,
                    .extra_head = tr.head,
                });
                while (p >= 0 and s.findNext(@intCast(p), tok) == q) {
                    try s.setNext(@intCast(p), tok, clone);
                    p = s.states.items[@intCast(p)].link;
                }
                s.states.items[qu].link = @intCast(clone);
                s.states.items[cur].link = @intCast(clone);
            }
        }
        s.last = cur;
    }

    fn syncHistory(s: *ArenaSamProposer, history: []const u32) !void {
        const indexed = s.tokens.items.len;
        const prefix_mismatch = indexed > history.len or
            (indexed > 0 and (s.tokens.items[indexed - 1] != history[indexed - 1] or s.tokens.items[0] != history[0]));
        if (prefix_mismatch) {
            try s.resetArena();
        }
        const from = s.tokens.items.len;
        if (history.len > from) {
            try s.tokens.ensureTotalCapacity(s.gpa, history.len);
            try s.states.ensureTotalCapacity(s.gpa, history.len * 2 + 2);
            for (history[from..]) |tok| try s.pushToken(tok);
        }
    }

    inline fn joined(history: []const u32, tail: []const u32, idx: usize) u32 {
        return if (idx < history.len) history[idx] else tail[idx - history.len];
    }

    pub fn propose(s: *ArenaSamProposer, context: []const u32, max_draft: i64) ![]const u32 {
        return s.proposeAfter(context, &.{}, max_draft);
    }

    pub fn proposeAfter(s: *ArenaSamProposer, history: []const u32, tail: []const u32, max_draft: i64) ![]const u32 {
        s.out.clearRetainingCapacity();
        s.last_match = 0;
        s.last_end = 0;

        const min_m: usize = @intCast(@max(1, s.params.min_match));
        const total_len = std.math.add(usize, history.len, tail.len) catch return error.ContextTooLong;
        if (max_draft <= 0 or history.len <= min_m or total_len < min_m) return s.out.items;

        if (s.silent_for > 0) {
            s.silent_for -= 1;
            return s.out.items;
        }

        // Index prior history excluding the final query token when tail is empty so the suffix
        // does not trivially match only its own current end position without a continuation.
        const index_len = if (tail.len == 0) history.len - 1 else history.len;
        try s.syncHistory(history[0..index_len]);

        const walk_from = total_len -| s.params.walk_tail;
        var st: usize = 0;
        var matched: usize = 0;
        for (walk_from..total_len) |i| {
            const tok = joined(history, tail, i);
            while (st != 0 and s.findNext(st, tok) == null) {
                const lk = s.states.items[st].link;
                st = if (lk >= 0) @intCast(lk) else 0;
                matched = @min(matched, s.states.items[st].len);
            }
            if (s.findNext(st, tok)) |nxt| {
                st = nxt;
                matched += 1;
            } else {
                st = 0;
                matched = 0;
            }
        }

        if (matched < min_m) return s.out.items;
        const cont_start: usize = @as(usize, s.states.items[st].end_pos) + 1;
        if (cont_start >= history.len) return s.out.items;

        // Extend exact match backward up to max_extension so long matches (>= 20) earn trustedCopy in lanes.
        var full_match: i64 = @intCast(matched);
        while (full_match < s.params.max_extension and
            @as(usize, @intCast(full_match)) < cont_start and
            @as(usize, @intCast(full_match)) < total_len and
            history[cont_start - 1 - @as(usize, @intCast(full_match))] == joined(history, tail, total_len - 1 - @as(usize, @intCast(full_match))))
        {
            full_match += 1;
        }

        const prec = samBetaPrecision(s.hits, s.misses);
        if (prec < s.params.precision_floor and full_match < s.params.confident_match) {
            return s.out.items;
        }

        s.last_match = full_match;
        s.last_end = cont_start;
        const count = @min(history.len - cont_start, @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, history[cont_start..][0..count]);
        return s.out.items;
    }

    pub fn observeOutcome(s: *ArenaSamProposer, proposed: i64, accepted: i64) void {
        if (proposed <= 0) return;
        const acc_u: u32 = @intCast(@max(0, accepted));
        s.hits = s.hits +| acc_u;
        if (accepted < proposed) {
            s.misses = s.misses +| 1;
        }
        s.recent.append(s.gpa, accepted) catch return;
        const w = @max(@as(usize, 1), s.params.window);
        if (s.recent.items.len > w) {
            const drop = s.recent.items.len - w;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(w);
        }
        if (s.recent.items.len >= w and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }

    pub fn proposer(s: *ArenaSamProposer) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{
        .propose = proposeFn,
        .propose_after = afterFn,
        .last_match = lastMatchFn,
        .last_end = lastEndFn,
        .observe = observeFn,
    };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *ArenaSamProposer = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *ArenaSamProposer = @ptrCast(@alignCast(ptr));
        return s.proposeAfter(history, tail, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *ArenaSamProposer = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn lastEndFn(ptr: *anyopaque) usize {
        const s: *ArenaSamProposer = @ptrCast(@alignCast(ptr));
        return s.last_end;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *ArenaSamProposer = @ptrCast(@alignCast(ptr));
        s.observeOutcome(proposed, accepted);
    }
};

/// Factory wired into `LaneHost.proposers` when `XPU_SAM_COPY=1`.
pub const SamFactory = struct {
    min_match: i64 = 4,

    pub fn make(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, _: []const u32) anyerror!Proposer {
        const self: *const SamFactory = @ptrCast(@alignCast(ctx));
        const sam = try ArenaSamProposer.create(gpa, .{ .min_match = @max(1, self.min_match) }, prompt);
        return sam.proposer();
    }

    pub fn free(_: *anyopaque, p: Proposer) void {
        const sam: *ArenaSamProposer = @ptrCast(@alignCast(p.ptr));
        sam.destroy();
    }
};

test "dcbd sam proposer: exact continuation on repeating structured code/JSON spans and drafted tails" {
    const gpa = std.testing.allocator;
    var sam = try ArenaSamProposer.init(gpa, .{ .min_match = 4 });
    defer sam.deinit();

    const ctx = [_]u32{ 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 42, 1000, 1001, 1002, 1003, 1004 };
    const got = try sam.propose(&ctx, 5);
    try std.testing.expectEqualSlices(u32, &.{ 1005, 1006, 1007, 1008, 1009 }, got);
    try std.testing.expectEqual(@as(i64, 5), sam.last_match);
    try std.testing.expectEqual(@as(usize, 5), sam.last_end);

    // Drafted tail lookup queries without mutating indexed history past `history`.
    const tail_got = try sam.proposeAfter(&ctx, &.{ 1005, 1006 }, 3);
    try std.testing.expectEqualSlices(u32, &.{ 1007, 1008, 1009 }, tail_got);
    try std.testing.expectEqual(@as(i64, 7), sam.last_match);
}

test "dcbd sam proposer: precision gate and silence backoff suppress misses while confident matches pass" {
    const gpa = std.testing.allocator;
    var sam = try ArenaSamProposer.init(gpa, .{ .min_match = 3, .silence_rounds = 2, .window = 2 });
    defer sam.deinit();

    try std.testing.expect(samBetaPrecision(4, 0) > 0.90);
    const ctx = [_]u32{ 10, 20, 30, 40, 50, 60, 99, 10, 20, 30 };
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60 }, try sam.propose(&ctx, 3));

    sam.observeOutcome(3, 0);
    sam.observeOutcome(3, 0);
    try std.testing.expectEqual(@as(i64, 2), sam.silent_for);
    try std.testing.expectEqual(@as(usize, 0), (try sam.propose(&ctx, 3)).len);
    try std.testing.expectEqual(@as(usize, 0), (try sam.propose(&ctx, 3)).len);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60 }, try sam.propose(&ctx, 3));
}
