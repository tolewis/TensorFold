//! Host checks of the XPU_HOST_CACHE_FAST=1 pipelines (WP-K15d): the rank plans against the stock slab layout,
//! and save and restore round trips through a mock copy queue. No device.
const std = @import("std");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const store = @import("xpu_store.zig");
const dma = @import("xpu_host_cache_dma.zig");

const t = std.testing;
const pages = std.heap.page_allocator;

// Plans against the stock layout

fn fake(rk: usize, kind: usize, i: usize) *anyopaque {
    return @ptrFromInt(((rk + 1) << 40) | (kind << 32) | ((i + 1) << 24));
}

fn fakeRank(rk: usize) st.RankSeq {
    var rs: st.RankSeq = .{};
    for (0..ld.linear_n) |i| {
        rs.conv[i] = fake(rk, 1, i);
        rs.state[i] = fake(rk, 2, i);
    }
    for (0..ld.attn_n) |i| {
        rs.kc[i] = fake(rk, 3, i);
        rs.vc[i] = fake(rk, 4, i);
        rs.ikc[i] = fake(rk, 5, i);
        rs.pooled[i] = fake(rk, 6, i);
        rs.kc_s[i] = fake(rk, 7, i);
        rs.vc_s[i] = fake(rk, 8, i);
        rs.pooled_s[i] = fake(rk, 9, i);
    }
    rs.ple_tail = fake(rk, 10, 0);
    rs.last_streams = fake(rk, 11, 0);
    rs.mtp_kc = fake(rk, 12, 0);
    rs.mtp_vc = fake(rk, 13, 0);
    rs.mtp_ikc = fake(rk, 14, 0);
    rs.mtp_pooled = fake(rk, 15, 0);
    rs.mtp_kc_s = fake(rk, 16, 0);
    rs.mtp_vc_s = fake(rk, 17, 0);
    rs.mtp_pooled_s = fake(rk, 18, 0);
    return rs;
}

/// How often each stock tag has appeared in one rank, which is the layer index of its next tensor.
const Seen = struct {
    conv: usize = 0,
    state: usize = 0,
    kc: usize = 0,
    vc: usize = 0,
    ikc: usize = 0,
    pooled: usize = 0,
    kc_s: usize = 0,
    vc_s: usize = 0,
    pooled_s: usize = 0,

    fn next(n: *usize) usize {
        defer n.* += 1;
        return n.*;
    }
};

/// The live device pointer the stock save copies for a tag.
fn livePtr(rs: *const st.RankSeq, tag: []const u8, seen: *Seen, ik_at: usize) *anyopaque {
    const eql = std.mem.eql;
    if (eql(u8, tag, "conv")) return rs.conv[Seen.next(&seen.conv)];
    if (eql(u8, tag, "state")) return rs.state[Seen.next(&seen.state)];
    if (eql(u8, tag, "kc")) return rs.kc[Seen.next(&seen.kc)];
    if (eql(u8, tag, "vc")) return rs.vc[Seen.next(&seen.vc)];
    if (eql(u8, tag, "ikc")) return ld.off(rs.ikc[Seen.next(&seen.ikc)], ik_at);
    if (eql(u8, tag, "pooled")) return rs.pooled[Seen.next(&seen.pooled)];
    if (eql(u8, tag, "kc_s")) return rs.kc_s[Seen.next(&seen.kc_s)].?;
    if (eql(u8, tag, "vc_s")) return rs.vc_s[Seen.next(&seen.vc_s)].?;
    if (eql(u8, tag, "pooled_s")) return rs.pooled_s[Seen.next(&seen.pooled_s)].?;
    if (eql(u8, tag, "ple_tail")) return rs.ple_tail;
    if (eql(u8, tag, "last_streams")) return rs.last_streams;
    if (eql(u8, tag, "mtp_kc")) return rs.mtp_kc.?;
    if (eql(u8, tag, "mtp_vc")) return rs.mtp_vc.?;
    if (eql(u8, tag, "mtp_ikc")) return ld.off(rs.mtp_ikc.?, ik_at);
    if (eql(u8, tag, "mtp_pooled")) return rs.mtp_pooled.?;
    if (eql(u8, tag, "mtp_kc_s")) return rs.mtp_kc_s.?;
    if (eql(u8, tag, "mtp_vc_s")) return rs.mtp_vc_s.?;
    if (eql(u8, tag, "mtp_pooled_s")) return rs.mtp_pooled_s.?;
    unreachable;
}

/// The pointer a snapshot holds for a tag.
fn keptPtr(sn: *const st.Snap, rk: usize, tag: []const u8, seen: *Seen) *anyopaque {
    const eql = std.mem.eql;
    if (eql(u8, tag, "conv")) return sn.conv[rk][Seen.next(&seen.conv)];
    if (eql(u8, tag, "state")) return sn.state[rk][Seen.next(&seen.state)];
    if (eql(u8, tag, "kc")) return sn.kc[rk][Seen.next(&seen.kc)];
    if (eql(u8, tag, "vc")) return sn.vc[rk][Seen.next(&seen.vc)];
    if (eql(u8, tag, "ikc")) return sn.ikc[rk][Seen.next(&seen.ikc)];
    if (eql(u8, tag, "pooled")) return sn.pooled[rk][Seen.next(&seen.pooled)];
    if (eql(u8, tag, "kc_s")) return sn.kc_s[rk][Seen.next(&seen.kc_s)].?;
    if (eql(u8, tag, "vc_s")) return sn.vc_s[rk][Seen.next(&seen.vc_s)].?;
    if (eql(u8, tag, "pooled_s")) return sn.pooled_s[rk][Seen.next(&seen.pooled_s)].?;
    if (eql(u8, tag, "ple_tail")) return sn.ple_tail[rk];
    if (eql(u8, tag, "last_streams")) return sn.last_streams[rk];
    if (eql(u8, tag, "mtp_kc")) return sn.mtp_kc[rk].?;
    if (eql(u8, tag, "mtp_vc")) return sn.mtp_vc[rk].?;
    if (eql(u8, tag, "mtp_ikc")) return sn.mtp_ikc[rk].?;
    if (eql(u8, tag, "mtp_pooled")) return sn.mtp_pooled[rk].?;
    if (eql(u8, tag, "mtp_kc_s")) return sn.mtp_kc_s[rk].?;
    if (eql(u8, tag, "mtp_vc_s")) return sn.mtp_vc_s[rk].?;
    if (eql(u8, tag, "mtp_pooled_s")) return sn.mtp_pooled_s[rk].?;
    unreachable;
}

fn checkPlans(shp: ld.TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32, df_bytes: usize) !void {
    var ranks: [ld.max_tp]st.RankSeq = undefined;
    for (0..tp) |rk| ranks[rk] = fakeRank(rk);
    const ring = fake(0, 19, 0);
    const df_ring: ?*anyopaque = if (df_bytes > 0) ring else null;
    var plans: [ld.max_tp]dma.RankPlan = undefined;
    const total = dma.buildRankPlans(shp, has_mtp, kv_int8, at, ranks[0..tp], df_ring, df_bytes, plans[0..tp]);
    try t.expectEqual(st.hostSlabLayout(shp, tp, has_mtp, kv_int8, at, df_bytes), total);

    var parts: [1024]st.SlabPart = undefined;
    const n = st.hostSlabParts(shp, tp, has_mtp, kv_int8, at, df_bytes, &parts);
    const df_parts: usize = @intFromBool(df_bytes > 0);
    const per_rank = (n - df_parts) / tp;
    const ik_at: usize = if (kv_int8) st.ringBlockRow(at) * ld.index_dim * 2 else 0;
    for (0..tp) |rk| {
        try t.expectEqual(per_rank + if (rk == 0) df_parts else 0, plans[rk].n);
        var seen: Seen = .{};
        for (plans[rk].slice()[0..per_rank], parts[rk * per_rank ..][0..per_rank]) |op, part| {
            try t.expectEqual(part.offset, op.slab_off);
            try t.expectEqual(part.len, op.len);
            try t.expectEqual(livePtr(&ranks[rk], part.tag, &seen, ik_at), op.dev_ptr);
        }
    }
    if (df_bytes > 0) {
        const op = plans[0].slice()[per_rank];
        try t.expectEqual(parts[n - 1].offset, op.slab_off);
        try t.expectEqual(df_bytes, op.len);
        try t.expectEqual(ring, op.dev_ptr);
    }

    // every op 64-byte aligned, inside the slab, and no two (of any rank) overlap
    var all: [1024]dma.TransferOp = undefined;
    var m: usize = 0;
    for (0..tp) |rk| for (plans[rk].slice()) |op| {
        try t.expectEqual(@as(usize, 0), op.slab_off % 64);
        try t.expect(op.slab_off + op.len <= total);
        if (op.len == 0) continue;
        all[m] = op;
        m += 1;
    };
    std.mem.sort(dma.TransferOp, all[0..m], {}, struct {
        fn less(_: void, a: dma.TransferOp, b: dma.TransferOp) bool {
            return a.slab_off < b.slab_off;
        }
    }.less);
    for (1..m) |i| try t.expect(all[i - 1].slab_off + all[i - 1].len <= all[i].slab_off);

    // the bound snapshot points where the stock save would point it
    const slab = @as([*]align(4096) u8, @ptrFromInt(1 << 46))[0..total];
    var sn: st.Snap = .{ .at = at, .history = .{ 0, 0 } };
    dma.bindSnap(&sn, shp, has_mtp, kv_int8, slab, plans[0..tp], df_bytes > 0);
    for (0..tp) |rk| {
        var seen: Seen = .{};
        for (parts[rk * per_rank ..][0..per_rank]) |part|
            try t.expectEqual(st.slabPtr(slab, part.offset), keptPtr(&sn, rk, part.tag, &seen));
        const scales = st.AttnBytes.snap(shp.nkv, at, kv_int8).kv_s > 0;
        if (!scales) try t.expectEqual(@as(?*anyopaque, null), sn.kc_s[rk][0]);
        if (!has_mtp) try t.expectEqual(@as(?*anyopaque, null), sn.mtp_kc[rk]);
    }
    if (df_bytes > 0) {
        try t.expectEqual(st.slabPtr(slab, parts[n - 1].offset), sn.df_ring.?);
    } else try t.expectEqual(@as(?*anyopaque, null), sn.df_ring);
}

test "host cache dma: rank plans match the stock slab layout, byte for byte" {
    for ([_]ld.ModelShape{ .qwen4_35b, .fn125b }) |ms| {
        for ([_]usize{ 1, 2 }) |tp| {
            const shp = try ld.TpShape.forTpShape(tp, ms);
            for ([_]bool{ false, true }) |kv_int8| {
                for ([_]bool{ false, true }) |has_mtp| {
                    for ([_]usize{ 0, 10 << 20 }) |df_bytes| {
                        for ([_]u32{ 0, 1, 4096, 125000 }) |at| try checkPlans(shp, tp, has_mtp, kv_int8, at, df_bytes);
                    }
                }
            }
        }
    }
}

test "host cache dma: a null DFlash2 ring keeps its slot and moves nothing" {
    const shp = try ld.TpShape.forTpShape(2, .fn125b);
    var ranks = [_]st.RankSeq{ fakeRank(0), fakeRank(1) };
    var plans: [2]dma.RankPlan = undefined;
    const with = dma.buildRankPlans(shp, false, true, 4096, &ranks, fake(0, 19, 0), 1 << 20, &plans);
    const n = plans[0].n;
    const without = dma.buildRankPlans(shp, false, true, 4096, &ranks, null, 1 << 20, &plans);
    try t.expectEqual(with, without);
    try t.expectEqual(n - 1, plans[0].n);
}

// Pipelines against a mock copy queue

/// An in-order queue that runs nothing until the host waits for it: a staging buffer reused before its event, or
/// read before it, gives wrong bytes.
const Mock = struct {
    const Cmd = union(enum) { copy: struct { dst: [*]u8, src: [*]const u8, len: usize }, signal: u1 };
    const Kind = enum { copy, signal, wait };

    stg: [2][]u8,
    cmds: []Cmd,
    head: usize = 0,
    tail: usize = 0,
    queued: [2]bool = .{ false, false },
    signalled: [2]bool = .{ false, false },
    signals: usize = 0,
    retired: usize = 0,
    both_in_flight: bool = false,
    calls: [3]usize = .{ 0, 0, 0 },
    fail: ?struct { kind: Kind, at: usize } = null,

    fn init(cap: usize) !Mock {
        const a = try pages.alloc(u8, cap);
        const b = try pages.alloc(u8, cap);
        return .{ .stg = .{ a, b }, .cmds = try pages.alloc(Cmd, 4096) };
    }

    fn deinit(m: *Mock) void {
        pages.free(m.stg[0]);
        pages.free(m.stg[1]);
        pages.free(m.cmds);
    }

    fn call(m: *Mock, kind: Kind) !void {
        const i = m.calls[@backingInt(kind)];
        m.calls[@backingInt(kind)] += 1;
        if (m.fail) |f| if (f.kind == kind and f.at == i) return error.Planted;
    }

    fn push(m: *Mock, c: Cmd) !void {
        if (m.tail - m.head == m.cmds.len) return error.MockQueueFull;
        m.cmds[m.tail % m.cmds.len] = c;
        m.tail += 1;
    }

    fn step(m: *Mock) void {
        switch (m.cmds[m.head % m.cmds.len]) {
            .copy => |c| @memcpy(c.dst[0..c.len], c.src[0..c.len]),
            .signal => |s| {
                m.queued[s] = false;
                m.signalled[s] = true;
            },
        }
        m.head += 1;
    }

    pub fn staging(m: *Mock, slot: u1) []u8 {
        return m.stg[slot];
    }

    pub fn copy(m: *Mock, dst: *anyopaque, src: *const anyopaque, len: usize) !void {
        try m.call(.copy);
        try m.push(.{ .copy = .{ .dst = @ptrCast(dst), .src = @ptrCast(src), .len = len } });
    }

    pub fn signal(m: *Mock, slot: u1) !void {
        try m.call(.signal);
        if (m.queued[slot] or m.signalled[slot]) return error.EventReusedBeforeReset;
        if (m.queued[slot ^ 1]) m.both_in_flight = true;
        try m.push(.{ .signal = slot });
        m.queued[slot] = true;
        m.signals += 1;
    }

    pub fn wait(m: *Mock, slot: u1) !void {
        try m.call(.wait);
        if (!m.queued[slot] and !m.signalled[slot]) return error.WaitWouldHang;
        while (!m.signalled[slot]) m.step();
    }

    pub fn reset(m: *Mock, slot: u1) !void {
        if (m.queued[slot]) return error.ResetInFlight;
        if (m.signalled[slot]) m.retired += 1;
        m.signalled[slot] = false;
    }

    pub fn drain(m: *Mock) !void {
        while (m.head < m.tail) m.step();
    }

    /// Nothing queued, no event signalled, every signal waited for and re-armed.
    fn expectIdle(m: *const Mock) !void {
        try t.expectEqual(m.tail, m.head);
        try t.expectEqual([2]bool{ false, false }, m.queued);
        try t.expectEqual([2]bool{ false, false }, m.signalled);
    }
};

fn pattern(buf: []u8, seed: u64) void {
    var x = seed *% 0x9e3779b97f4a7c15 +% 1;
    const words = buf.len / 8;
    for (0..words) |i| {
        x +%= 0x9e3779b97f4a7c15;
        std.mem.writeInt(u64, buf[i * 8 ..][0..8], x ^ (x >> 29), .little);
    }
    for (buf[words * 8 ..], 0..) |*b, i| b.* = @truncate(seed +% i);
}

/// Two "device" arenas per rank (the source, and the restore target) and one slab, tensors of `sizes[rk]`.
const Rig = struct {
    tp: usize,
    src: [2][]u8 = .{ &.{}, &.{} },
    dst: [2][]u8 = .{ &.{}, &.{} },
    slab: []u8 = &.{},
    save: [2]dma.RankPlan = .{ .{}, .{} },
    restore: [2]dma.RankPlan = .{ .{}, .{} },
    ports: [2]Mock = undefined,

    const gap = 64; // untouched bytes after each tensor in the arenas

    fn init(sizes: []const []const usize, cap: usize) !Rig {
        var r: Rig = .{ .tp = sizes.len };
        var cur = st.SlabCursor{};
        for (sizes, 0..) |list, rk| {
            var bytes: usize = gap;
            for (list) |len| bytes += std.mem.alignForward(usize, len, 64) + gap;
            r.src[rk] = try pages.alloc(u8, bytes);
            r.dst[rk] = try pages.alloc(u8, bytes);
            pattern(r.src[rk], rk + 1);
            @memcpy(r.dst[rk], r.src[rk]);
            var at: usize = 0;
            for (list, 0..) |len, i| {
                const slab_off = cur.take(len);
                r.save[rk].ops[i] = .{ .dev_ptr = &r.src[rk][at], .slab_off = slab_off, .len = len };
                r.restore[rk].ops[i] = .{ .dev_ptr = &r.dst[rk][at], .slab_off = slab_off, .len = len };
                @memset(r.dst[rk][at..][0..len], 0);
                at += std.mem.alignForward(usize, len, 64) + gap;
            }
            r.save[rk].n = list.len;
            r.restore[rk].n = list.len;
            r.ports[rk] = try Mock.init(cap);
        }
        r.slab = try pages.alloc(u8, cur.total());
        @memset(r.slab, 0x5a);
        return r;
    }

    fn deinit(r: *Rig) void {
        for (0..r.tp) |rk| {
            pages.free(r.src[rk]);
            pages.free(r.dst[rk]);
            r.ports[rk].deinit();
        }
        pages.free(r.slab);
    }

    fn run(r: *Rig, dir: dma.Direction) !void {
        const plans = if (dir == .save) &r.save else &r.restore;
        return dma.transfer(Mock, dir, r.ports[0..r.tp], plans[0..r.tp], r.slab);
    }

    fn roundTrip(r: *Rig) !void {
        try r.run(.save);
        var end: usize = 0;
        for (0..r.tp) |rk| {
            try r.ports[rk].expectIdle();
            for (r.save[rk].slice()) |op| {
                for (r.slab[end..op.slab_off]) |b| try t.expectEqual(@as(u8, 0x5a), b);
                const dev: [*]const u8 = @ptrCast(op.dev_ptr);
                try t.expect(std.mem.eql(u8, dev[0..op.len], r.slab[op.slab_off..][0..op.len]));
                end = op.slab_off + op.len;
            }
        }
        try r.run(.restore);
        for (0..r.tp) |rk| {
            try r.ports[rk].expectIdle();
            try t.expectEqual(r.ports[rk].signals, r.ports[rk].retired);
            try t.expect(std.mem.eql(u8, r.src[rk], r.dst[rk]));
        }
    }
};

test "host cache dma: round trip at staging boundaries, one and two ranks" {
    const a = [_]usize{ 0, 1, 63, 64, 65, 255, 256, 257, 512, 1000, 0, 4096, 7 };
    const b = [_]usize{ 300, 0, 192, 64, 5000, 1 };
    for ([_][]const []const usize{ &.{&a}, &.{ &a, &b }, &.{ &b, &.{} } }) |sizes| {
        var r = try Rig.init(sizes, 256);
        defer r.deinit();
        try r.roundTrip();
        try t.expect(r.ports[0].both_in_flight);
    }
}

test "host cache dma: more tensors than one save batch holds" {
    var sizes: [dma.max_rank_ops]usize = @splat(8);
    // 64 KiB takes 1024 aligned 8-byte tensors, so a plan of them stays one batch; 4 KiB makes several
    for ([_]usize{ 64 << 10, 4096 }) |cap| {
        var r = try Rig.init(&.{ &sizes, &sizes }, cap);
        defer r.deinit();
        try r.roundTrip();
    }
    comptime std.debug.assert(dma.max_rank_ops <= dma.max_pending);
}

test "host cache dma: round trip on 32 MiB staging with tensors under, at and over it, two ranks" {
    const m = 1 << 20;
    const a = [_]usize{ 1000, 5 * m + 3, 32 * m, 101 * m + 12345, 64, 0, 32 * m - 64, 4 * m };
    const b = [_]usize{ 101 * m + 1, 17, 32 * m, 9 * m };
    var r = try Rig.init(&.{ &a, &b }, 32 * m);
    defer r.deinit();
    try r.roundTrip();
    for (r.ports[0..2]) |p| try t.expect(p.both_in_flight);
}

test "host cache dma: a failed rank is joined, drained and leaves no event signalled" {
    const a = [_]usize{ 100, 900, 64, 2000, 1, 700 };
    for ([_]dma.Direction{ .save, .restore }) |dir| {
        for ([_]Mock.Kind{ .copy, .signal, .wait }) |kind| {
            for ([_]usize{ 0, 1, 2, 5 }) |at| {
                for (0..2) |bad| {
                    var r = try Rig.init(&.{ &a, &a }, 256);
                    defer r.deinit();
                    r.ports[bad].fail = .{ .kind = kind, .at = at };
                    try t.expectError(error.Planted, r.run(dir));
                    for (r.ports[0..2]) |*p| try p.expectIdle();
                    // the other rank ran to its end, and the same ports serve the next snapshot
                    r.ports[bad].fail = null;
                    try r.roundTrip();
                }
            }
        }
    }
}

test "host cache dma: split host copy" {
    for ([_]usize{ 0, 1, dma.split_min - 1, dma.split_min, dma.split_min + 4097, 3 * dma.split_min + 11 }) |len| {
        const src = try pages.alloc(u8, len + 1);
        defer pages.free(src);
        const dst = try pages.alloc(u8, len + 1);
        defer pages.free(dst);
        pattern(src, len);
        @memset(dst, 0);
        dma.hostCopy(dst[0..len], src[0..len]);
        try t.expect(std.mem.eql(u8, src[0..len], dst[0..len]));
        try t.expectEqual(@as(u8, 0), dst[len]);
    }
}

test "host cache dma: pipeChunkCap adapts chunk granularity to per-rank snapshot size" {
    const cap: usize = 32 << 20;
    try t.expectEqual(@as(usize, 8 << 20), dma.pipeChunkCap(46 << 20, cap));
    try t.expectEqual(@as(usize, 8 << 20), dma.pipeChunkCap(128 << 20, cap));
    try t.expectEqual(@as(usize, 16 << 20), dma.pipeChunkCap(208 << 20, cap));
    try t.expectEqual(@as(usize, 16 << 20), dma.pipeChunkCap(384 << 20, cap));
    try t.expectEqual(@as(usize, 32 << 20), dma.pipeChunkCap(711 << 20, cap));
    try t.expectEqual(@as(usize, 4 << 20), dma.pipeChunkCap(711 << 20, 4 << 20));
}

test "host cache dma: the Level Zero paths compile" {
    _ = &dma.saveFast;
    _ = &dma.restoreFast;
    _ = &st.snapSave;
    _ = &st.snapRestore;
    _ = &store.snapPipeline;
    _ = &store.Dev.deinit;
}
