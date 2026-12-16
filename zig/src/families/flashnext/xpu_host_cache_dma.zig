//! WP-K15d, XPU_HOST_CACHE_FAST=1: double-buffered async DMA for host-RAM prompt-cache snapshots. Each TP rank
//! runs its own pipeline (its own immediate list, two pinned staging buffers, two events) on its own thread, so
//! the card copies one buffer while the host copies the other. The slab layout is the stock one (xpu_state.zig
//! `hostSlabLayout`): a snapshot saved by either path restores through either path.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const store = @import("xpu_store.zig");
const st = @import("xpu_state.zig");
const fwd = @import("xpu_forward.zig");

const max_tp = ld.max_tp;
const off = ld.off;

/// Tensors one rank moves at most: conv and state per linear layer, 7 cache parts per attention layer (the MTP
/// layer included), ple_tail, last_streams and (rank 0) the DFlash2 ring.
pub const max_rank_ops: usize = 2 * ld.linear_n + 7 * (ld.attn_n + 1) + 3;
/// Copies one staging buffer holds at most on a save (each is memcpy'd out after the buffer's event).
pub const max_pending: usize = 256;
/// Host copies of at least this many bytes are split over `copy_threads` threads.
pub const split_min: usize = 8 << 20;
pub const copy_threads: usize = 4;

/// Picks the double-buffered staging chunk size for a rank's share (`per_rank` bytes): 8 MiB on small snapshots
/// (<= 128 MiB/rank) so host/GPU overlap starts early, 16 MiB on medium (<= 384 MiB/rank), and up to `max_cap`
/// (32 MiB) on large snapshots to minimize event waits and host-copy splits.
pub fn pipeChunkCap(per_rank: usize, max_cap: usize) usize {
    const want: usize = if (per_rank <= 128 << 20)
        8 << 20
    else if (per_rank <= 384 << 20)
        16 << 20
    else
        32 << 20;
    return @min(want, max_cap);
}

/// One tensor: `len` bytes between the device allocation at `dev_ptr` and the host slab at `slab_off`.
pub const TransferOp = struct { dev_ptr: *anyopaque, slab_off: usize, len: usize };

/// One rank's tensors in slab order.
pub const RankPlan = struct {
    ops: [max_rank_ops]TransferOp = undefined,
    n: usize = 0,

    pub fn slice(p: *const RankPlan) []const TransferOp {
        return p.ops[0..p.n];
    }

    fn put(p: *RankPlan, dev_ptr: *anyopaque, slab_off: usize, len: usize) void {
        p.ops[p.n] = .{ .dev_ptr = dev_ptr, .slab_off = slab_off, .len = len };
        p.n += 1;
    }

    fn add(p: *RankPlan, cur: *st.SlabCursor, dev_ptr: *anyopaque, len: usize) void {
        p.put(dev_ptr, cur.take(len), len);
    }

    fn addKv(p: *RankPlan, cur: *st.SlabCursor, live: st.KvRefs, ab: st.AttnBytes, ik_at: usize) void {
        p.add(cur, live.kc, ab.kv);
        p.add(cur, live.vc, ab.kv);
        p.add(cur, off(live.ikc, ik_at), ab.ik);
        p.add(cur, live.pooled, ab.pl);
        if (ab.kv_s > 0) {
            p.add(cur, live.kc_s.?, ab.kv_s);
            p.add(cur, live.vc_s.?, ab.kv_s);
            p.add(cur, live.pooled_s.?, ab.pl_s);
        }
    }
};

/// Fills one plan per rank (`plans.len` == `ranks.len` == TP) for a snapshot at position `at` and returns the slab
/// size. Zero-length tensors stay in the plan (the transfer skips them). The DFlash2 ring's slot follows every
/// rank's tensors and moves with rank 0; `df_ring` null reserves the slot and moves nothing.
pub fn buildRankPlans(shp: ld.TpShape, has_mtp: bool, kv_int8: bool, at: u32, ranks: []const st.RankSeq, df_ring: ?*anyopaque, df_ring_bytes: usize, plans: []RankPlan) usize {
    std.debug.assert(plans.len == ranks.len and ranks.len > 0);
    const conv_b: usize = (ld.gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const ab = st.AttnBytes.snap(shp.nkv, at, kv_int8);
    const ik_at: usize = if (kv_int8) st.ringBlockRow(at) * ld.index_dim * 2 else 0;
    var cur = st.SlabCursor{};
    for (ranks, plans) |*rs, *p| {
        p.n = 0;
        for (0..shp.ms.linear_n) |li| {
            p.add(&cur, rs.conv[li], conv_b);
            p.add(&cur, rs.state[li], st_b);
        }
        for (0..shp.ms.attn_n) |ai| p.addKv(&cur, rs.layerKv(ai), ab, ik_at);
        p.add(&cur, rs.ple_tail, ld.ple_tail_n * shp.ms.wide * 2);
        p.add(&cur, rs.last_streams, shp.ms.wide * 2);
        if (has_mtp) p.addKv(&cur, rs.mtpKv(), ab, ik_at);
    }
    if (df_ring_bytes > 0) {
        const df_off = cur.take(df_ring_bytes);
        if (df_ring) |ring| plans[0].put(ring, df_off, df_ring_bytes);
    }
    return cur.total();
}

/// Points a new snapshot's tensors into its slab, walking the plans in the order `buildRankPlans` made them.
pub fn bindSnap(sn: *st.Snap, shp: ld.TpShape, has_mtp: bool, kv_int8: bool, slab: []align(4096) u8, plans: []const RankPlan, has_df: bool) void {
    const scales = st.AttnBytes.snap(shp.nkv, sn.at, kv_int8).kv_s > 0;
    const Walk = struct {
        slab: []align(4096) u8,
        ops: []const TransferOp,
        i: usize = 0,

        fn next(w: *@This()) *anyopaque {
            defer w.i += 1;
            return st.slabPtr(w.slab, w.ops[w.i].slab_off);
        }

        fn kv(w: *@This(), with_scales: bool) st.KvRefs {
            var kept: st.KvRefs = .{ .kc = w.next(), .vc = w.next(), .ikc = w.next(), .pooled = w.next() };
            if (with_scales) {
                kept.kc_s = w.next();
                kept.vc_s = w.next();
                kept.pooled_s = w.next();
            }
            return kept;
        }
    };
    for (plans, 0..) |*p, rk| {
        var w: Walk = .{ .slab = slab, .ops = p.slice() };
        for (0..shp.ms.linear_n) |li| {
            sn.conv[rk][li] = w.next();
            sn.state[rk][li] = w.next();
        }
        for (0..shp.ms.attn_n) |ai| sn.setLayer(rk, ai, w.kv(scales));
        sn.ple_tail[rk] = w.next();
        sn.last_streams[rk] = w.next();
        if (has_mtp) sn.setMtp(rk, w.kv(scales));
        if (rk == 0 and has_df) sn.df_ring = w.next();
        std.debug.assert(w.i == p.n);
    }
}

fn copyPart(dst: []u8, src: []const u8) void {
    @memcpy(dst, src);
}

/// A host copy; `split_min` bytes and more run on `copy_threads` threads (a thread that does not start is not
/// missed: its part is copied here).
pub fn hostCopy(dst: []u8, src: []const u8) void {
    std.debug.assert(dst.len == src.len);
    if (dst.len < split_min) return copyPart(dst, src);
    const part = std.mem.alignForward(usize, dst.len / copy_threads, 4096);
    var threads: [copy_threads - 1]?std.Thread = @splat(null);
    var done: usize = 0;
    for (&threads) |*th| {
        const n = @min(part, dst.len - done);
        th.* = std.Thread.spawn(.{}, copyPart, .{ dst[done..][0..n], src[done..][0..n] }) catch null;
        if (th.* == null) copyPart(dst[done..][0..n], src[done..][0..n]);
        done += n;
    }
    copyPart(dst[done..], src[done..]);
    for (threads) |th| if (th) |t| t.join();
}

// A `port` is one rank's copy queue (in order) with two staging buffers and one event each:
//   staging(slot) []u8, copy(dst, src, len), signal(slot) (after the copies queued so far),
//   wait(slot), reset(slot), drain() (every queued command done).

/// Waits for a slot's copies and re-arms its event.
fn retire(port: anytype, slot: u1) !void {
    try port.wait(slot);
    try port.reset(slot);
}

/// After a failure: nothing left running in the staging buffers, no event left signalled.
fn abandon(port: anytype) void {
    port.drain() catch {};
    port.reset(0) catch {};
    port.reset(1) catch {};
}

/// Host slab -> device. Fills one staging buffer while the card reads the other; returns with every copy done.
pub fn restoreRank(port: anytype, ops: []const TransferOp, slab: []const u8) !void {
    errdefer abandon(port);
    const cap = port.staging(0).len;
    std.debug.assert(cap > 0 and cap % 64 == 0 and port.staging(1).len == cap);
    var in_flight: [2]bool = .{ false, false };
    var slot: u1 = 0;
    var used: usize = 0;
    for (ops) |op| {
        var done: usize = 0;
        while (done < op.len) {
            if (used == 0 and in_flight[slot]) {
                try retire(port, slot);
                in_flight[slot] = false;
            }
            const n = @min(cap - used, op.len - done);
            const staged = port.staging(slot)[used..][0..n];
            hostCopy(staged, slab[op.slab_off + done ..][0..n]);
            try port.copy(off(op.dev_ptr, done), staged.ptr, n);
            done += n;
            used = std.mem.alignForward(usize, used + n, 64);
            if (used >= cap) {
                try port.signal(slot);
                in_flight[slot] = true;
                slot ^= 1;
                used = 0;
            }
        }
    }
    if (used > 0) {
        try port.signal(slot);
        in_flight[slot] = true;
        slot ^= 1;
    }
    for (0..2) |_| { // the older batch first
        if (in_flight[slot]) try retire(port, slot);
        slot ^= 1;
    }
}

/// The copies queued into one staging buffer on a save, and where each goes afterwards.
const Batch = struct {
    const Part = struct { slab_off: usize, staged_off: usize, len: usize };
    parts: [max_pending]Part = undefined,
    n: usize = 0,
};

/// The next byte a save has not queued yet.
const Next = struct { op: usize = 0, done: usize = 0 };

/// Queues device -> staging[slot] copies until the buffer or the batch is full, then the slot's event.
fn queueSave(port: anytype, ops: []const TransferOp, next: *Next, batch: *Batch, slot: u1) !void {
    const staging = port.staging(slot);
    var used: usize = 0;
    batch.n = 0;
    while (next.op < ops.len and batch.n < max_pending and used < staging.len) {
        const op = ops[next.op];
        if (next.done >= op.len) {
            next.* = .{ .op = next.op + 1 };
            continue;
        }
        const n = @min(staging.len - used, op.len - next.done);
        try port.copy(staging.ptr + used, off(op.dev_ptr, next.done), n);
        batch.parts[batch.n] = .{ .slab_off = op.slab_off + next.done, .staged_off = used, .len = n };
        batch.n += 1;
        used = std.mem.alignForward(usize, used + n, 64);
        next.done += n;
    }
    if (batch.n > 0) try port.signal(slot);
}

/// Device -> host slab. The card fills one staging buffer while the host copies the other one out.
pub fn saveRank(port: anytype, ops: []const TransferOp, slab: []u8) !void {
    errdefer abandon(port);
    const cap = port.staging(0).len;
    std.debug.assert(cap > 0 and cap % 64 == 0 and port.staging(1).len == cap);
    var batches: [2]Batch = .{ .{}, .{} };
    var next: Next = .{};
    try queueSave(port, ops, &next, &batches[0], 0);
    try queueSave(port, ops, &next, &batches[1], 1);
    var slot: u1 = 0;
    while (batches[slot].n > 0) {
        try retire(port, slot);
        const staging = port.staging(slot);
        for (batches[slot].parts[0..batches[slot].n]) |p| hostCopy(slab[p.slab_off..][0..p.len], staging[p.staged_off..][0..p.len]);
        try queueSave(port, ops, &next, &batches[slot], slot);
        slot ^= 1;
    }
}

pub const Direction = enum { save, restore };

/// Runs every rank's pipeline at once (rank 0 on the caller) and joins them all; the lowest failed rank's error.
/// The plans' slab ranges are disjoint and each port is one thread's alone.
pub fn transfer(comptime Port: type, dir: Direction, ports: []Port, plans: []const RankPlan, slab: []u8) !void {
    std.debug.assert(ports.len == plans.len and ports.len > 0 and ports.len <= max_tp);
    const Rank = struct {
        fn run(d: Direction, port: *Port, plan: *const RankPlan, host: []u8, failed: *?anyerror) void {
            const res = switch (d) {
                .save => saveRank(port, plan.slice(), host),
                .restore => restoreRank(port, plan.slice(), host),
            };
            res catch |err| {
                failed.* = err;
            };
        }
    };
    var failed: [max_tp]?anyerror = @splat(null);
    var threads: [max_tp]?std.Thread = @splat(null);
    for (1..ports.len) |rk| {
        threads[rk] = std.Thread.spawn(.{}, Rank.run, .{ dir, &ports[rk], &plans[rk], slab, &failed[rk] }) catch null;
    }
    Rank.run(dir, &ports[0], &plans[0], slab, &failed[0]);
    for (1..ports.len) |rk| {
        if (threads[rk]) |t| t.join() else Rank.run(dir, &ports[rk], &plans[rk], slab, &failed[rk]);
    }
    for (failed) |f| if (f) |err| return err;
}

/// A rank's immediate list. It touches only this rank's `Dev`, and writes nothing in it.
const ZePort = struct {
    d: *store.Dev,
    chunk_cap: usize,

    pub fn staging(p: *ZePort, slot: u1) []u8 {
        const raw = if (slot == 0) p.d.snap_staging else p.d.snap_staging_b;
        return raw[0..@min(raw.len, p.chunk_cap)];
    }

    pub fn copy(p: *ZePort, dst: *anyopaque, src: *const anyopaque, len: usize) !void {
        try ze.check(p.d.g.api.zeCommandListAppendMemoryCopy(p.d.list, dst, src, len, null, 0, null));
    }

    pub fn signal(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeCommandListAppendSignalEvent(p.d.list, p.d.snap_evs[slot]));
    }

    pub fn wait(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeEventHostSynchronize(p.d.snap_evs[slot], std.math.maxInt(u64)));
    }

    pub fn reset(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeEventHostReset(p.d.snap_evs[slot]));
    }

    pub fn drain(p: *ZePort) !void {
        try ze.check(p.d.g.api.zeCommandListHostSynchronize(p.d.list, std.math.maxInt(u64)));
    }
};

/// Makes every rank's staging buffers and events on the calling thread, before any rank thread starts.
fn openPorts(r: *fwd.Runner, total: usize, out: *[max_tp]ZePort) ![]ZePort {
    const per_rank = total / @max(r.tp, 1);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        defer r.gpus[rk] = d.g; // what d.g now owns, also when an allocation fails
        try store.snapPipeline(d);
        out[rk] = .{ .d = d, .chunk_cap = pipeChunkCap(per_rank, d.snap_staging.len) };
    }
    return out[0..r.tp];
}

/// `transfer` on the ranks' immediate lists. Every rank's pipeline retires its last in-flight slot before
/// returning, so the lists are already drained on success; on error they stay marked dirty for the next sync.
fn run(dir: Direction, ports: []ZePort, plans: []const RankPlan, slab: []u8) !void {
    for (ports) |p| p.d.imm_dirty = true;
    try transfer(ZePort, dir, ports, plans, slab);
    for (ports) |p| p.d.imm_dirty = false;
}

/// `snapSaveHost` through the pipelines.
pub fn saveFast(r: *fwd.Runner, sn: *st.Snap, s: *st.Seq) !*st.Snap {
    const df_ring_bytes: usize = if (r.df) |df| df.ringBytes() else 0;
    const df_ring: ?*anyopaque = if (r.df != null) s.df.ring.? else null;
    var plans: [max_tp]RankPlan = undefined;
    const total = buildRankPlans(r.shp, r.has_mtp, r.kv_int8, sn.at, s.ranks[0..r.tp], df_ring, df_ring_bytes, plans[0..r.tp]);
    var port_buf: [max_tp]ZePort = undefined;
    const ports = try openPorts(r, total, &port_buf);
    const slab = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(4096), total);
    errdefer std.heap.page_allocator.free(slab);
    if (comptime @import("builtin").os.tag == .linux) {
        if (slab.len >= 2 << 20) _ = std.os.linux.madvise(slab.ptr, slab.len, std.os.linux.MADV.HUGEPAGE);
    }
    sn.host_slab = slab;
    bindSnap(sn, r.shp, r.has_mtp, r.kv_int8, slab, plans[0..r.tp], r.df != null);
    if (r.df != null) sn.df_cur = s.df.cur;
    try run(.save, ports, plans[0..r.tp], slab);
    return sn;
}

/// `snapRestoreHost` through the pipelines.
pub fn restoreFast(r: *fwd.Runner, sn: *const st.Snap, s: *st.Seq) !void {
    const slab = sn.host_slab.?;
    const df_ring_bytes: usize = if (r.df) |df| df.ringBytes() else 0;
    const df_ring: ?*anyopaque = if (r.df != null and sn.df_ring != null) s.df.ring.? else null;
    var plans: [max_tp]RankPlan = undefined;
    const total = buildRankPlans(r.shp, r.has_mtp, r.kv_int8, sn.at, s.ranks[0..r.tp], df_ring, df_ring_bytes, plans[0..r.tp]);
    if (total != slab.len) return error.SnapshotShapeMismatch;
    var port_buf: [max_tp]ZePort = undefined;
    const ports = try openPorts(r, total, &port_buf);
    try run(.restore, ports, plans[0..r.tp], slab);
    if (r.df) |df| {
        if (sn.df_ring != null) {
            s.df.cur = sn.df_cur;
        } else {
            try df.resetSeq(&r.devs[0], &s.df);
            r.gpus[0] = r.devs[0].g;
            try r.devs[0].sync();
        }
    }
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_is_tree = false;
    s.win_rows = 0;
}
