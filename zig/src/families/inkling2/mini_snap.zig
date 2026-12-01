//! A stream's state at a prompt position (the prompt cache's copy): the 48 visits' K and V, the full ones through
//! `at` and the sliding rings' last 1,023 positions, and every visit's four conv states. Nothing else carries over
//! between forwards: blocks, bank and messages are each forward's own.
//!
//! TF_INKLING2_HOST_CACHE=1 (the default): the prompt cache's states live in two tiers, device memory while the
//! device has room past the server's reserve, else pinned host pages (--prompt-cache-gib of them, allocated at
//! snap_ready). The store's LRU decides what is kept; a state stays in the tier it was saved to until dropped.
const std = @import("std");
const cuda = @import("cuda");
const mm = @import("mini_model.zig");

/// A kept state: the copied rows and conv states in `buf` (device tier) or in `pages` (host tier), in `each`'s order.
pub const Saved = struct {
    at: u32,
    visits: u32, // the plan's visit count it was made under (a state never crosses plans)
    buf: ?cuda.DeviceBuffer = null,
    pages: []u32 = &.{}, // host tier: page ids in the cache's pool, `page` bytes each, in order
    bytes: u64 = 0, // the state's bytes (`bytes(m, at)`)
};

/// A host page: the pool's unit. A state takes ceil(bytes / page) of them.
pub const page: u64 = 2 << 20;
/// Pages a pinned chunk holds (1 GiB a cuMemHostAlloc).
pub const chunk_pages: u32 = 512;

/// Whole pages for `n` bytes.
pub fn pagesFor(n: u64) u64 {
    return (n + page - 1) / page;
}

/// The host tier's pages: chunks of `chunk_pages` at device-visible addresses, a free list of page ids.
pub const Pages = struct {
    gpa: std.mem.Allocator,
    bases: std.ArrayList(u64) = .empty, // a chunk's first page's device address
    free: std.ArrayList(u32) = .empty,
    total: u32 = 0,

    pub fn deinit(p: *Pages) void {
        p.bases.deinit(p.gpa);
        p.free.deinit(p.gpa);
    }

    /// A chunk of `chunk_pages` pages at `base` joins the pool.
    pub fn addChunk(p: *Pages, base: u64) !void {
        try p.bases.append(p.gpa, base);
        errdefer _ = p.bases.pop();
        // the free list is a stack, lowest id on top: a new chunk's pages go under the others, highest first
        var ids: [chunk_pages]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = p.total + chunk_pages - 1 - @as(u32, @intCast(i));
        try p.free.insertSlice(p.gpa, 0, &ids);
        p.total += chunk_pages;
    }

    /// `n` pages, or error.HostCacheFull with nothing taken.
    pub fn lease(p: *Pages, n: u64) ![]u32 {
        if (n > p.free.items.len) return error.HostCacheFull;
        const ids = try p.gpa.alloc(u32, @intCast(n));
        for (ids) |*id| id.* = p.free.pop().?;
        return ids;
    }

    /// Pages back to the pool (the lease's slice freed).
    pub fn give(p: *Pages, ids: []u32) void {
        var i = ids.len;
        while (i > 0) {
            i -= 1;
            p.free.appendAssumeCapacity(ids[i]); // never past `total`: every id came from this pool
        }
        p.gpa.free(ids);
    }

    pub fn addr(p: *const Pages, id: u32) u64 {
        return p.bases.items[id / chunk_pages] + @as(u64, id % chunk_pages) * page;
    }

    pub fn spare(p: *const Pages) u64 {
        return @as(u64, p.free.items.len) * page;
    }
};

/// The device tier's budget: the free bytes past the server's reserve (cuda_memory.zig reserveBytes on a discrete
/// card: TENSORFOLD_MEMORY_RESERVE_GIB, else the larger of 1 GiB and a 32nd of the card), none when that is not positive.
pub fn deviceRoom(free: u64, total: u64, reserve_gib: ?[]const u8) u64 {
    const dflt = @max(@as(u64, 1 << 30), total / 32);
    const reserve = if (reserve_gib) |t| blk: {
        const g = std.fmt.parseFloat(f64, std.mem.trim(u8, t, " ")) catch break :blk dflt;
        break :blk if (g >= 0.5 and g * (1 << 30) < @as(f64, @floatFromInt(total))) std.math.lossyCast(u64, g * (1 << 30)) else dflt;
    } else dflt;
    return free -| reserve;
}

/// The pinned pages the host tier may take: the budget, but at most MemAvailable less 12 GiB (the OS, the server's
/// own heap and the page cache stay unpinned), in whole chunks.
pub fn hostChunks(budget: u64, mem_available: ?u64) u64 {
    const unit = @as(u64, chunk_pages) * page;
    const cap = if (mem_available) |a| a -| (12 << 30) else budget;
    return @min(budget, cap) / unit;
}

/// The two tiers. `used`: device bytes the device tier holds now.
pub const Cache = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    chunks: std.ArrayList(cuda.HostBuffer) = .empty,
    pages: Pages,
    device_room: u64 = 0,
    used: u64 = 0,
    device_states: u64 = 0,
    host_states: u64 = 0,

    /// Pinned chunks for `budget` bytes (fewer when host memory is short) and a device tier of `device_room`.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, budget: u64, device_room: u64) !Cache {
        var c: Cache = .{ .gpa = gpa, .d = d, .pages = .{ .gpa = gpa }, .device_room = device_room };
        errdefer c.deinit();
        const n = hostChunks(budget, memAvailable());
        for (0..n) |_| {
            var hb = cuda.HostBuffer.allocMapped(d, @as(usize, chunk_pages) * page) catch break; // fewer chunks: the shortfall is reported
            const base = hb.device() catch |e| {
                hb.free();
                return e;
            };
            c.chunks.append(gpa, hb) catch |e| {
                hb.free();
                return e;
            };
            try c.pages.addChunk(base); // the chunk is c.chunks' now: c.deinit alone frees it
        }
        return c;
    }

    pub fn deinit(c: *Cache) void {
        for (c.chunks.items) |*hb| hb.free();
        c.chunks.deinit(c.gpa);
        c.pages.deinit();
    }

    pub fn hostBytes(c: *const Cache) u64 {
        return @as(u64, c.pages.total) * page;
    }
};

/// /proc/meminfo's MemAvailable in bytes, null when unreadable.
fn memAvailable() ?u64 {
    var buf: [8192]u8 = undefined;
    const fd = std.c.open("/proc/meminfo", .{}, @as(c_uint, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n <= 0) break;
        len += @intCast(n);
    }
    return parseAvailable(buf[0..len]);
}

pub fn parseAvailable(text: []const u8) ?u64 {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
        const kb = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
        return kb * 1024;
    }
    return null;
}

/// Positions a sliding ring keeps at `at`: a later row reads keys from its position - window + 1 on.
pub fn tail(window: usize, at: usize) usize {
    return @min(at, window - 1);
}

/// A cached position's bytes a key head: bf16 rows, or fp8 codes (their scale copied beside them).
fn rowBytes(m: *const mm.Model) usize {
    return @as(usize, m.c.local.dim) * @as(usize, if (m.kv8) 1 else 2);
}

fn convWidth(m: *const mm.Model, site: mm.Site) usize {
    return if (site == .k or site == .v) @as(usize, m.c.local.kv) * m.c.local.dim else m.c.hidden;
}

/// Each copy of `slot`'s state at `at`, in order: per visit K then V, each head's kept positions in runs of
/// consecutive ring rows (fp8 caches: each run's codes, then its scales); then the visit's four conv states.
pub fn each(m: *const mm.Model, slot: usize, at: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), dev: u64, off: usize, len: usize) anyerror!void) !void {
    const rb = rowBytes(m);
    const kvh: usize = m.c.local.kv;
    var off: usize = 0;
    for (m.w.plan.visits.slice(), 0..) |step, v| {
        const full = step.of(.full) != null;
        const len: usize = if (full) m.full.ring else m.sliding.ring;
        const from = if (full) 0 else at - tail(m.c.window, at);
        for (0..2) |side| for (0..kvh) |h| {
            const base = m.kv[side][v] + ((slot * kvh + h) * len) * rb;
            var p = from;
            while (p < at) {
                const row = p % len;
                const run = @min(at - p, len - row);
                try f(ctx, base + row * rb, off, run * rb);
                off += run * rb;
                if (m.kv8) { // the run's scales: an fp32 a position, [slots][kv][len] as the codes
                    const sb = m.kvs[side][v] + ((slot * kvh + h) * len + row) * 4;
                    try f(ctx, sb, off, run * 4);
                    off += run * 4;
                }
                p += run;
            }
        };
        for (std.enums.values(mm.Site)) |site| {
            const n = 3 * convWidth(m, site) * 4;
            try f(ctx, m.conv[v][@intFromEnum(site)] + slot * n, off, n);
            off += n;
        }
    }
}

const Count = struct {
    n: *usize,
    fn add(c: Count, _: u64, _: usize, len: usize) anyerror!void {
        c.n.* += len;
    }
};

/// Bytes a state at `at` takes.
pub fn bytes(m: *const mm.Model, at: usize) u64 {
    var n: usize = 0;
    each(m, 0, at, Count{ .n = &n }, Count.add) catch unreachable;
    return n;
}

/// Where a state's byte `off` lives: one device buffer, or host pages (a copy split at page ends).
const Where = struct {
    buf: u64 = 0,
    pages: ?*const Pages = null,
    ids: []const u32 = &.{},
};

/// Each piece of [off, off + len) of a state as (address, length) runs: whole in a buffer, else page by page.
fn pieces(w: Where, off: usize, len: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), at: u64, from: usize, n: usize) anyerror!void) !void {
    const pool = w.pages orelse return f(ctx, w.buf + off, 0, len);
    var done: usize = 0;
    while (done < len) {
        const o = off + done;
        const pg: usize = @intCast(o / page);
        const in: usize = @intCast(o % page);
        const n = @min(len - done, @as(usize, @intCast(page)) - in);
        try f(ctx, pool.addr(w.ids[pg]) + in, done, n);
        done += n;
    }
}

const Copy = struct {
    m: *const mm.Model,
    s: cuda.Stream,
    w: Where,
    out: bool, // slot -> state (save), else state -> slot (restore)
    fn copy(c: Copy, dev: u64, off: usize, len: usize) anyerror!void {
        try pieces(c.w, off, len, Piece{ .c = &c, .dev = dev }, Piece.one);
    }
};

const Piece = struct {
    c: *const Copy,
    dev: u64,
    fn one(p: Piece, at: u64, from: usize, n: usize) anyerror!void {
        const src = if (p.c.out) p.dev + from else at;
        const dst = if (p.c.out) at else p.dev + from;
        try p.c.m.d.check(p.c.m.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, p.c.s.handle), "cuMemcpyDtoDAsync");
    }
};

fn where(cache: ?*const Cache, k: *const Saved) Where {
    if (k.buf) |b| return .{ .buf = b.ptr };
    return .{ .pages = &cache.?.pages, .ids = k.pages };
}

/// The bytes the store charges a state: whole host pages when the host tier keeps the cache (a device-tier state
/// is charged the same, so every kept state always has host pages to fit).
pub fn charged(host_tier: bool, n: u64) u64 {
    return if (host_tier) pagesFor(n) * page else n;
}

/// Copy `slot`'s state at `at` into new storage, queued on `s` behind the chunk that ends there: the device tier
/// while it has room, else the host pages (`cache` null: device memory, as before the host tier).
pub fn saveIn(gpa: std.mem.Allocator, cache: ?*Cache, m: *const mm.Model, s: cuda.Stream, slot: usize, at: u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    const n = bytes(m, at);
    const k = try gpa.create(Saved);
    errdefer gpa.destroy(k);
    k.* = .{ .at = at, .visits = @intCast(m.w.plan.visits.len), .bytes = n };
    if (cache) |c| {
        const dev = @max(n, 256);
        if (c.used + dev <= c.device_room) k.buf = cuda.DeviceBuffer.alloc(m.d, dev) catch null;
        if (k.buf == null) k.pages = try c.pages.lease(pagesFor(n));
    } else k.buf = try cuda.DeviceBuffer.alloc(m.d, @max(n, 256));
    errdefer release(cache, k);
    try each(m, slot, at, Copy{ .m = m, .s = s, .w = where(cache, k), .out = true }, Copy.copy);
    if (cache) |c| if (k.buf) |b| {
        c.used += b.len;
        c.device_states += 1;
    } else {
        c.host_states += 1;
    };
    return k;
}

/// Make `slot` hold `k`'s state, queued on `s` before the next chunk; a state of another plan is refused.
pub fn restoreIn(cache: ?*const Cache, m: *const mm.Model, s: cuda.Stream, slot: usize, k: *const Saved) !void {
    if (k.visits != m.w.plan.visits.len) return error.Inkling2StateOfAnotherPlan;
    if (k.at > m.context) return error.PastContext;
    if (k.buf == null and cache == null) return error.NoHostCache;
    try each(m, slot, k.at, Copy{ .m = m, .s = s, .w = where(cache, k), .out = false }, Copy.copy);
}

/// saveIn, restoreIn and dropIn without the host tier: every state in its own device buffer.
pub fn save(gpa: std.mem.Allocator, m: *const mm.Model, s: cuda.Stream, slot: usize, at: u32) !*Saved {
    return saveIn(gpa, null, m, s, slot, at);
}
pub fn restore(m: *const mm.Model, s: cuda.Stream, slot: usize, k: *const Saved) !void {
    return restoreIn(null, m, s, slot, k);
}
pub fn drop(gpa: std.mem.Allocator, s: cuda.Stream, k: *Saved) void {
    dropIn(gpa, null, s, k);
}

fn release(cache: ?*Cache, k: *Saved) void {
    if (k.buf) |*b| b.free();
    k.buf = null;
    if (k.pages.len > 0) cache.?.pages.give(k.pages);
    k.pages = &.{};
}

/// Free a state once the stream's queued copies of it are done.
pub fn dropIn(gpa: std.mem.Allocator, cache: ?*Cache, s: cuda.Stream, k: *Saved) void {
    s.synchronize() catch {};
    if (cache) |c| if (k.buf) |b| {
        c.used -= b.len;
        c.device_states -= 1;
    } else {
        c.host_states -= 1;
    };
    release(cache, k);
    gpa.destroy(k);
}

test "a sliding ring keeps the window less one before the next row; short prompts all of theirs" {
    try std.testing.expectEqual(@as(usize, 1023), tail(1024, 5000));
    try std.testing.expectEqual(@as(usize, 300), tail(1024, 300));
    try std.testing.expectEqual(@as(usize, 1023), tail(1024, 1023));
}

test "host pages: leases in address order, give back, never past the pool; addresses by chunk" {
    var p: Pages = .{ .gpa = std.testing.allocator };
    defer p.deinit();
    try p.addChunk(0x1000_0000_0000);
    try p.addChunk(0x2000_0000_0000);
    try std.testing.expectEqual(@as(u64, 2 * chunk_pages) * page, p.spare());
    const a = try p.lease(3);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, a);
    try std.testing.expectEqual(@as(u64, 0x1000_0000_0000 + 2 * page), p.addr(a[2]));
    try std.testing.expectEqual(@as(u64, 0x2000_0000_0000 + page), p.addr(chunk_pages + 1));
    const b = try p.lease(2 * chunk_pages - 3);
    try std.testing.expectError(error.HostCacheFull, p.lease(1));
    p.give(a);
    try std.testing.expectEqual(@as(u64, 3) * page, p.spare());
    p.give(b);
    try std.testing.expectEqual(@as(usize, 2 * chunk_pages), p.free.items.len);
}

const Spans = struct {
    got: *std.ArrayList([2]u64),
    fn add(x: Spans, at: u64, _: usize, n: usize) anyerror!void {
        try x.got.append(std.testing.allocator, .{ at, n });
    }
};

test "a copy across host pages splits at each page's end, in order" {
    var p: Pages = .{ .gpa = std.testing.allocator };
    defer p.deinit();
    try p.addChunk(0);
    const ids = [_]u32{ 7, 3, 9 };
    var got: std.ArrayList([2]u64) = .empty;
    defer got.deinit(std.testing.allocator);
    try pieces(.{ .pages = &p, .ids = &ids }, @intCast(page - 10), @intCast(page + 20), Spans{ .got = &got }, Spans.add);
    try std.testing.expectEqual(@as(usize, 3), got.items.len);
    try std.testing.expectEqual([2]u64{ 7 * page + page - 10, 10 }, got.items[0]);
    try std.testing.expectEqual([2]u64{ 3 * page, page }, got.items[1]);
    try std.testing.expectEqual([2]u64{ 9 * page, 10 }, got.items[2]);
}

test "the host tier's budget: whole chunks, MemAvailable less 12 GiB at most; the device tier past the reserve" {
    const g: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 24), hostChunks(24 * g, 59 * g));
    try std.testing.expectEqual(@as(u64, 20), hostChunks(24 * g, 32 * g + 5));
    try std.testing.expectEqual(@as(u64, 0), hostChunks(24 * g, 8 * g));
    try std.testing.expectEqual(@as(u64, 24), hostChunks(24 * g + page, null));
    try std.testing.expectEqual(@as(u64, 4 * g - 3 * g), deviceRoom(4 * g, 96 * g, null)); // 96 / 32 = 3 GiB reserve
    try std.testing.expectEqual(@as(u64, 3 * g), deviceRoom(4 * g, 24 * g, null)); // 1 GiB floor
    try std.testing.expectEqual(@as(u64, 2 * g), deviceRoom(4 * g, 96 * g, "2"));
    try std.testing.expectEqual(@as(u64, 0), deviceRoom(g / 2, 24 * g, null));
    try std.testing.expectEqual(@as(?u64, 61_234_567 * 1024), parseAvailable("MemTotal:  65000000 kB\nMemFree: 1 kB\nMemAvailable:   61234567 kB\n"));
    try std.testing.expectEqual(@as(?u64, null), parseAvailable("MemTotal: 1 kB\n"));
    try std.testing.expectEqual(@as(u64, 2 * page), charged(true, page + 1));
    try std.testing.expectEqual(@as(u64, page), charged(true, page));
    try std.testing.expectEqual(@as(u64, page + 1), charged(false, page + 1));
}
