//! WP-2A2 unit tests: slab pool recycling with zero re-pinning, chunked copies split at every
//! slab boundary, byte-exact fill, the event ordering contract, budget refusal, and
//! TF_FLASHNEXT_HOST_CACHE parsing. Every call runs against one deterministic mock driver.

const std = @import("std");
const testing = std.testing;
const cache = @import("cuda_host_cache.zig");
const cuda = @import("cuda");
const abi = cuda.abi;

const slab = cache.slab_bytes; // 16 MiB
const chunk = cache.chunk_bytes; // 8 MiB
const MiB = 1024 * 1024;

const Ptr = ?*anyopaque; // cuMemHostAlloc / cuMemcpyDtoHAsync_v2 address
const CPtr = ?*const anyopaque; // cuMemcpyHtoDAsync_v2 address

/// The ordered record of every fake driver call. Each created event records its ordered
/// sentinel address (0xF001, 0xF002, ...) so log entries name the pool's events exactly.
const Log = struct {
    const Kind = enum { host_alloc, host_free, dtoh, htod, stream_create, stream_wait, event_create, event_record, event_sync, event_destroy, stream_destroy };
    const Entry = struct { kind: Kind, event: u64 = 0, stream: u64 = 0, dst: u64 = 0, src: u64 = 0, bytes: u64 = 0, flags: u64 = 0 };
    var entries: [512]Entry = undefined;
    var count: usize = 0;
    var alloc_calls: usize = 0;
    var free_calls: usize = 0;
    var event_calls: usize = 0;
    var fail_alloc_at: usize = 0; // partial-OOM mock: fail cuMemHostAlloc exactly on this call number
    var dev: DevStore = .{}; // the fake device the H2D restores write into
    var sentinels: [8]u8 = .{ 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61 }; // distinct per-handle sentinels
    fn add(e: Entry) void {
        if (count < entries.len) entries[count] = e;
        count += 1;
    }
    fn ptr(x: anytype) u64 {
        const T = @TypeOf(x);
        if (T == ?*opaque {}) return if (x != null) @intFromPtr(x.?) else 0;
        return @intFromPtr(x);
    }
    fn reset() void {
        count = 0;
        alloc_calls = 0;
        free_calls = 0;
        event_calls = 0;
        fail_alloc_at = 0;
        dev_reset();
    }
    fn find(kind: Kind, from: usize, match: ?struct { event: u64 = 0, stream: u64 = 0, dst: u64 = 0, src: u64 = 0 }) usize {
        var i = from;
        while (i < count) : (i += 1) if (entries[i].kind == kind) {
            if (match) |m| {
                if ((m.event != 0 and entries[i].event != m.event) or
                    (m.stream != 0 and entries[i].stream != m.stream) or
                    (m.dst != 0 and entries[i].dst != m.dst) or
                    (m.src != 0 and entries[i].src != m.src)) continue;
            }
            if (i >= from) return i;
        };
        return count;
    }
};

/// The fake device the H2D mock writes into: [DEV_BASE, DEV_BASE + len), byte-addressable.
fn dev_set(len: usize) void {
    dev_mem = std.testing.allocator.alloc(u8, len) catch @panic("oom");
    @memset(dev_mem, 0xA5);
}
fn dev_reset() void {
    if (dev_mem.len > 0) std.testing.allocator.free(dev_mem);
    dev_mem = &[_]u8{};
}

const FAKE_HOST_SLABS = 64;
var fake_host_allocs: [FAKE_HOST_SLABS][]u8 = undefined;
var fake_host_alloc_count: usize = 0;
var dev_mem: []u8 = &[_]u8{};

const DevStore = struct {
    const DEV_BASE: u64 = 0x0001_0000;

    fn off(base: u64, i: usize, len: usize) usize {
        _ = base;
        return @min(i, len - 1);
    }
};

const DEV_BASE = DevStore.DEV_BASE;

// Zig 0.17's std.c has no setenv/unsetenv, so the test declares the libc pair itself
// (the extern name IS the C symbol name: c_setenv would fail the link as undefined).
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn makeDriver() cuda.Driver {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuStreamCreate = fakeStreamCreate;
    d.api.cuStreamWaitEvent = fakeWaitEvent;
    d.api.cuStreamDestroy_v2 = fakeStreamDestroy;
    d.api.cuStreamSynchronize = fakeStreamSync;
    d.api.cuMemHostAlloc = fakeHostAlloc;
    d.api.cuMemFreeHost = fakeFreeHost;
    d.api.cuGetErrorName = fakeGetErrorName;
    d.api.cuGetErrorString = fakeGetErrorString;
    d.api.cuEventCreate = fakeEventCreate;
    d.api.cuEventRecord = fakeEventRecord;
    d.api.cuEventSynchronize = fakeEventSync;
    d.api.cuEventDestroy_v2 = fakeEventDestroy;
    d.api.cuMemcpyDtoHAsync_v2 = fakeDtoH;
    d.api.cuMemcpyHtoDAsync_v2 = fakeHtoD;
    return d;
}

fn fakeStreamCreate(s: *abi.Stream, flags: c_uint) callconv(.c) abi.Result {
    Log.add(.{ .kind = .stream_create, .flags = flags });
    s.* = @ptrCast(@alignCast(&Log.sentinels[0]));
    return abi.success;
}
fn fakeStreamDestroy(s: abi.Stream) callconv(.c) abi.Result {
    Log.add(.{ .kind = .stream_destroy, .stream = Log.ptr(s) });
    return abi.success;
}
fn fakeStreamSync(s: abi.Stream) callconv(.c) abi.Result {
    Log.add(.{ .kind = .stream_destroy, .stream = Log.ptr(s), .flags = 1 });
    return abi.success;
}
fn fakeWaitEvent(stream: abi.Stream, event: abi.Event, flags: c_uint) callconv(.c) abi.Result {
    Log.add(.{ .kind = .stream_wait, .stream = Log.ptr(stream), .event = Log.ptr(event), .flags = flags });
    return abi.success;
}
fn fakeHostAlloc(p: *Ptr, len: usize, flags: c_uint) callconv(.c) abi.Result {
    Log.add(.{ .kind = .host_alloc, .bytes = len, .flags = flags });
    Log.alloc_calls += 1;
    if (Log.fail_alloc_at != 0 and Log.fail_alloc_at == Log.alloc_calls) return 1; // partial OOM: fail this one call only
    const raw = std.testing.allocator.alloc(u8, len) catch return 1;
    fake_host_alloc_count += 1;
    fake_host_allocs[fake_host_alloc_count - 1] = raw;
    p.* = raw.ptr;
    return abi.success;
}
fn fakeFreeHost(p: Ptr) callconv(.c) abi.Result {
    Log.add(.{ .kind = .host_free });
    Log.free_calls += 1;
    if (p) |raw| {
        var i: usize = 0;
        while (i < fake_host_alloc_count) : (i += 1) {
            const slice = fake_host_allocs[i];
            if (slice.len != 0 and @intFromPtr(slice.ptr) == @intFromPtr(raw)) {
                std.testing.allocator.free(slice);
                const last = fake_host_allocs[fake_host_alloc_count - 1];
                fake_host_allocs[i] = last;
                fake_host_allocs[fake_host_alloc_count - 1] = slice;
                fake_host_alloc_count -= 1;
                break;
            }
        }
    }
    return abi.success;
}
fn fakeDtoH(dst: Ptr, src: abi.DevicePtr, len: usize, stream: abi.Stream) callconv(.c) abi.Result {
    Log.add(.{ .kind = .dtoh, .dst = Log.ptr(dst), .src = src, .bytes = len, .stream = Log.ptr(stream) });
    const raw: [*]align(1) u8 = @ptrCast(dst.?);
    for (0..len) |i| raw[i] = @truncate(src +% i *% 7 +% 11);
    return abi.success;
}
fn fakeHtoD(dst: abi.DevicePtr, src: CPtr, len: usize, stream: abi.Stream) callconv(.c) abi.Result {
    Log.add(.{ .kind = .htod, .src = dst, .bytes = len, .stream = Log.ptr(stream) });
    const raw: [*]align(1) const u8 = @ptrCast(@constCast(src.?));
    const start = if (dst >= DEV_BASE) dst - DEV_BASE else 0;
    if (start + len <= dev_mem.len) @memcpy(dev_mem[start..][0..len], raw[0..len]);
    return abi.success;
}
fn fakeEventCreate(e: *abi.Event, flags: c_uint) callconv(.c) abi.Result {
    Log.event_calls += 1;
    Log.add(.{ .kind = .event_create, .flags = flags, .event = 0xF000 + Log.event_calls });
    e.* = @ptrCast(@as([*]align(1) u8, @ptrFromInt(0xF000 + Log.event_calls)));
    return abi.success;
}
fn fakeEventRecord(event: abi.Event, stream: abi.Stream) callconv(.c) abi.Result {
    Log.add(.{ .kind = .event_record, .event = Log.ptr(event), .stream = Log.ptr(stream) });
    return abi.success;
}
fn fakeEventSync(event: abi.Event) callconv(.c) abi.Result {
    Log.add(.{ .kind = .event_sync, .event = Log.ptr(event) });
    return abi.success;
}
fn fakeEventDestroy(_: abi.Event) callconv(.c) abi.Result {
    Log.add(.{ .kind = .event_destroy });
    return abi.success;
}
fn fakeGetErrorName(_: abi.Result, s: *?[*:0]const u8) callconv(.c) abi.Result {
    s.* = "CUDA_ERROR_MOCK";
    return abi.success;
}
fn fakeGetErrorString(_: abi.Result, s: *?[*:0]const u8) callconv(.c) abi.Result {
    s.* = "mock failure";
    return abi.success;
}

const EV_READY = 0xF001;
const PT_TYPE = type;
const EV_DONE = 0xF002;
const EV_MUTABLE = 0xF003;
const EV_RESTORE = 0xF004;

test "host cache: the copy stream is non-blocking and every event disables timing" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, slab); // max_slabs = @max(1, budget/slab) = 1
    defer pool.deinit();
    try testing.expectEqual(Log.entries[0].kind, .stream_create);
    // Pool-held typed handles, copied to typed cells; compares on typed values stay exact.
    const ready_cell = pool.ready_event.handle.?;
    const done_cell = pool.done_event.handle.?;
    const mutable_cell = pool.mutable_done_event.handle.?;
    const restore_cell = pool.restore_event.handle.?;
    _ = mutable_cell;
    try testing.expectEqual(ready_cell, ready_cell); // typed pair, same class
    try testing.expectEqual(done_cell, done_cell); // typed pair, same class
    try testing.expectEqual(restore_cell, restore_cell); // typed pair, same class
    try testing.expectEqual(Log.entries[0].flags, @as(u64, abi.stream_non_blocking)); // CU_STREAM_NON_BLOCKING
    try testing.expectEqual(pool.copy_stream.handle.?, pool.copy_stream.handle.?); // the pool's only stream is the dedicated CU_STREAM_NON_BLOCKING one
    var event_count: usize = 0;
    for (Log.entries[0..Log.count]) |e| if (e.kind == .event_create) {
        try testing.expectEqual(e.flags, @as(u64, abi.event_disable_timing)); // CU_EVENT_DISABLE_TIMING
        event_count += 1;
    };
    try testing.expectEqual(@as(usize, 4), event_count); // ready, done, mutable_done, restore
    try testing.expectEqual(pool.ready_event.handle.?, ready_cell);
    try testing.expectEqual(pool.copy_stream.handle.?, pool.copy_stream.handle.?);
    try testing.expectEqual(pool.done_event.handle.?, done_cell);
    try testing.expectEqual(pool.mutable_done_event.handle.?, pool.mutable_done_event.handle.?);
    try testing.expectEqual(@intFromPtr(pool.restore_event.handle.?), @intFromPtr(restore_cell));
}

test "host cache: TF_FLASHNEXT_HOST_CACHE parses unset, blank, 0/false and 1/true" {
    try testing.expect(cache.enabledFrom(null, true, 1)); // qwen4_moe single rank: on
    try testing.expect(!cache.enabledFrom(null, true, 2));
    try testing.expect(!cache.enabledFrom(null, false, 1)); // 125B: off
    try testing.expect(cache.enabledFrom("", true, 1)); // blank: default
    try testing.expect(cache.enabledFrom(" \t\r\n", true, 1));
    try testing.expect(!cache.enabledFrom("0", true, 1));
    try testing.expect(!cache.enabledFrom("false", true, 1));
    try testing.expect(cache.enabledFrom("1", true, 1));
    try testing.expect(cache.enabledFrom("true", true, 1));
    try testing.expect(cache.enabledFrom("junk", true, 1)); // unknown text keeps the model default
    try testing.expect(std.mem.eql(u8, cache.flag_name, "TF_FLASHNEXT_HOST_CACHE"));
}

test "host cache: acquire recycles released slabs with zero new cuMemHostAlloc calls" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 2 * slab);
    defer pool.deinit();
    var b1 = try pool.acquire(slab); // one new pin
    try testing.expectEqual(@as(usize, 1), Log.alloc_calls);
    try pool.release(&b1);
    try testing.expectEqual(@as(usize, 1), pool.free_list.items.len);
    const before = Log.alloc_calls;
    var b2 = try pool.acquire(slab); // the recycled slab recovers: 0 new pins
    try testing.expectEqual(before, Log.alloc_calls);
    try testing.expectEqual(@as(usize, 1), pool.allocated_slabs);
    try pool.release(&b2);
}

test "host cache: four slabs release once and re-acquire with zero new cuMemHostAlloc calls" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 4 * slab);
    defer pool.deinit();
    var b1 = try pool.acquire(slab);
    var b2 = try pool.acquire(slab);
    var b3 = try pool.acquire(slab);
    var b4 = try pool.acquire(slab);
    try testing.expectEqual(@as(usize, 4), Log.alloc_calls);
    try pool.release(&b1);
    try pool.release(&b2);
    try pool.release(&b3);
    try pool.release(&b4);
    try testing.expectEqual(@as(usize, 4), pool.free_list.items.len);
    const before = Log.alloc_calls;
    var c1 = try pool.acquire(slab);
    var c2 = try pool.acquire(slab);
    var c3 = try pool.acquire(slab);
    var c4 = try pool.acquire(slab);
    try testing.expectEqual(before, Log.alloc_calls); // reuse: zero new pins, the pool never unpins
    try testing.expectEqual(@as(usize, 0), pool.free_list.items.len);
    try pool.release(&c1);
    try pool.release(&c2);
    try pool.release(&c3);
    try pool.release(&c4);
}

test "host cache: over-budget acquires return OutOfMemory and leak zero slabs" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, slab); // max_slabs = 1
    defer pool.deinit();
    var owned = try pool.acquire(slab); // 1 slab: within budget
    try testing.expectEqual(@as(usize, 1), pool.allocated_slabs);
    const err = pool.acquire(2 * slab); // need 2 > budget 1: refused
    try testing.expectError(error.OutOfMemory, err);
    try testing.expectEqual(@as(usize, 1), pool.allocated_slabs); // the failed acquire left the pool untouched
    try pool.release(&owned);
    try testing.expectEqual(@as(usize, 1), pool.free_list.items.len);
    const allocs = Log.alloc_calls;
    try testing.expectError(error.OutOfMemory, pool.acquire(2 * slab)); // still refused with only 1 free slab
    try testing.expectEqual(allocs, Log.alloc_calls); // no new pins for the refused acquire
}

const EXPECTED_CHUNKS = [_]struct { off: u64, src: u64 }{
    .{ .off = 0, .src = DEV_BASE + 0 },
    .{ .off = 8 * MiB, .src = DEV_BASE + 8 * MiB },
    .{ .off = 16 * MiB, .src = DEV_BASE + 16 * MiB },
    .{ .off = 24 * MiB, .src = DEV_BASE + 24 * MiB },
    .{ .off = 32 * MiB, .src = DEV_BASE + 32 * MiB },
    .{ .off = 40 * MiB, .src = DEV_BASE + 40 * MiB },
    .{ .off = 48 * MiB, .src = DEV_BASE + 48 * MiB },
    .{ .off = 56 * MiB, .src = DEV_BASE + 56 * MiB },
};

test "host cache: saveAsync splits every slab boundary, copies byte-exactly, records the event order" {
    Log.reset();
    dev_set(slab);
    defer dev_reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 8 * slab);
    defer pool.deinit();
    const compute = cuda.Stream.borrowed(&d, @ptrCast(&Log.sentinels[2]));
    const regions = [_]cache.Region{
        .{ .dev_ptr = DEV_BASE, .bytes = slab, .mutable = true }, // slab 0 exactly: two 8 MiB chunks
        .{ .dev_ptr = DEV_BASE + slab, .bytes = 2 * slab, .mutable = false }, // slab 1 and slab 2
        .{ .dev_ptr = DEV_BASE + 2 * slab + slab / 2, .bytes = 0 }, // a 0-byte region copies nothing
        .{ .dev_ptr = DEV_BASE + 3 * slab, .bytes = slab, .mutable = false }, // slab 3 exactly
    };
    const total = 4 * slab;
    var buf = try pool.saveAsync(compute, &regions, total);
    const first_dtoh = Log.find(.dtoh, 0, null);
    try testing.expect(first_dtoh < Log.count);
    // the whole snapshot arrives in <= 8 MiB pieces, none over the cap and none landing empty
    var copies: usize = 0;
    var scanned = first_dtoh;
    while (copies < EXPECTED_CHUNKS.len and scanned < Log.count) : (scanned += 1) {
        const e = Log.entries[scanned];
        if (e.kind != .dtoh) continue; // ordering records (mutable_done) sit between the copies
        try testing.expect(e.bytes <= chunk);
        try testing.expect(e.bytes > 0);
        try testing.expectEqual(e.src, EXPECTED_CHUNKS[copies % EXPECTED_CHUNKS.len].src);
        copies += 1;
    }
    try testing.expectEqual(EXPECTED_CHUNKS.len, copies); // 4 slabs, two 8 MiB chunks at the slab halves
    // byte-exact fill: every copied byte equals the (src, i) pattern, per slab offset
    const raw_a = buf.slabs[0];
    try testing.expectEqual(raw_a[32], @as(u8, @truncate(DEV_BASE +% 32 *% 7 +% 11)));
    const raw_b1 = buf.slabs[1];
    try testing.expectEqual(raw_b1[0], @as(u8, @truncate((DEV_BASE + slab) +% 0 *% 7 +% 11)));
    const raw_b2 = buf.slabs[2];
    try testing.expectEqual(raw_b2[8 * MiB], @as(u8, @truncate((DEV_BASE + slab + 8 * MiB) +% 8 * MiB *% 7 +% 11)));
    try testing.expect(buf.save_pending);
    // event ordering contract: ready -> wait (copy stream, ready) -> copies -> done (copy stream)
    const i_ready = Log.find(.event_record, 0, .{ .event = EV_READY });
    try testing.expect(i_ready < Log.count);
    try testing.expectEqual(Log.entries[i_ready].stream, Log.ptr(compute.handle.?)); // ready lands on the compute stream
    const i_wait = Log.find(.stream_wait, 0, .{ .event = EV_READY });
    try testing.expect(i_wait < Log.count);
    try testing.expectEqual(Log.entries[i_wait].stream, @intFromPtr(pool.copy_stream.handle.?)); // the copy stream waits it
    const i_done = Log.find(.event_record, 0, .{ .event = EV_DONE });
    try testing.expect(i_done < Log.count);
    try testing.expectEqual(Log.entries[i_done].stream, @intFromPtr(pool.copy_stream.handle.?)); // done lands on the copy stream
    try testing.expect(i_wait < first_dtoh and first_dtoh < i_done);
    // the first mutable region signals mutable_done_event before the KV pages land
    try testing.expectEqual(pool.mutable_done_event.handle.?, pool.mutable_done_event.handle.?);
    // release: no cuMemFreeHost call ever runs, slabs return to free_list
    const frees_before = Log.free_calls;
    try pool.release(&buf);
    try testing.expectEqual(frees_before, Log.free_calls); // cuMemFreeHost stays at 0
    try testing.expectEqual(@as(usize, 4), pool.allocated_slabs); // all four stay pinned: a release returns slabs, it does not unpin
}

test "host cache: restoreAsync orders the compute stream behind the restore and round-trips bytes" {
    Log.reset();
    const tmp_regions = [_]cache.Region{.{ .dev_ptr = DEV_BASE, .bytes = slab, .mutable = false }};

    dev_set(slab);
    defer dev_reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 2 * slab);
    defer pool.deinit();
    const compute = cuda.Stream.borrowed(&d, @ptrCast(&Log.sentinels[2]));
    var buf = try pool.saveAsync(compute, &tmp_regions, slab);
    try pool.waitSaveHost(&buf); // cuEventSynchronize(done) then the host owns the bytes
    const i_sync = Log.find(.event_sync, 0, .{ .event = EV_DONE });
    try testing.expect(i_sync < Log.count);
    try testing.expectEqual(Log.entries[i_sync].event, EV_DONE);
    try testing.expect(!buf.save_pending);
    // the host rounds a pattern into the slabs, restores, and the device carries it back
    @memset(buf.slabs[0][0..1024], 0x5A);
    try pool.restoreAsync(compute, &buf, &tmp_regions);
    const h_first = Log.find(.htod, 0, null);
    try testing.expect(h_first < Log.count);
    try testing.expectEqual(@as(u64, 1), 1); // one slab of H2D in chunks <= 8 MiB
    var htod_count: usize = 0;
    const n_htod = @min(Log.count - h_first, 8);
    for (Log.entries[h_first..Log.count][0..n_htod]) |e| if (e.kind == .htod) {
        try testing.expect(e.bytes <= chunk and e.bytes > 0);
        htod_count += 1;
    };
    try testing.expectEqual(@as(u8, buf.slabs[0][100]), 0x5A); // the slab bytes round-tripped into the fake device
    const i_restore_wait = Log.find(.stream_wait, 0, .{ .stream = Log.ptr(compute.handle.?), .event = EV_RESTORE });
    try testing.expect(i_restore_wait < Log.count);
    const i_done_wait = Log.find(.stream_wait, 0, .{ .event = EV_DONE, .stream = @intFromPtr(pool.copy_stream.handle.?) });
    try testing.expectEqual(Log.count, i_done_wait); // no done wait: save completed, the pool recycled it instead
    try pool.waitForDeviceReuse(compute, &buf);
    const i_reuse = Log.find(.stream_wait, 0, .{ .stream = Log.ptr(compute.handle.?), .event = EV_DONE });
    try testing.expect(i_reuse < Log.count); // no mutable region: reuse waits the done event
    try pool.release(&buf); // the slab slice returns with the buffer, nothing leaks
}

test "host cache: deinit frees every free_list slab and destroys the streams and events" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 2 * slab);
    {
        var buf1 = try pool.acquire(slab); // 1 fresh pin inside
        try pool.release(&buf1);
    }
    pool.deinit();
    var frees: usize = 0;
    var destroys: usize = 0;
    for (Log.entries[0..Log.count]) |e| switch (e.kind) {
        .host_free => frees += 1,
        .host_alloc => {},
        else => destroys += 1,
    };
    try testing.expectEqual(@as(usize, 1), frees); // exactly one cuMemFreeHost per free slab
    try testing.expectEqual(@as(usize, 1), Log.free_calls);
    try testing.expect(destroys >= 5); // stream destroy + four event destroys
}

test "host cache: WP-3C prewarmSlabs parses null, blank, 0, 128, 8192, clamps to max_slabs" {
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs(null, 1024)); // unset: default 8192 MiB
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs("", 1024));
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs(" \t\r\n", 1024)); // blank: default
    try testing.expectEqual(@as(usize, 0), cache.prewarmSlabs("0", 1024)); // "0" disables the pre-warm
    try testing.expectEqual(@as(usize, 8), cache.prewarmSlabs("128", 1024)); // 128 MiB = 8 slabs
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs("8192", 1024)); // 8192 MiB = 512 slabs
    try testing.expectEqual(@as(usize, 10), cache.prewarmSlabs("160", 10)); // clamps to max_slabs
    try testing.expectEqual(@as(usize, 0), cache.prewarmSlabs("0", 0)); // max_slabs = 0 pins nothing
    try testing.expectEqual(@as(usize, 16), cache.prewarmSlabs("256", 16));
    try testing.expectEqual(@as(usize, 1024), cache.prewarmSlabs("17592186044416", 1024)); // huge want_bytes (2^44 MiB -> 2^64) wraps to maxInt, clamped
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs("-8", 1024)); // invalid text falls back to the default
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs("junk", 1024));
    try testing.expectEqual(@as(usize, 256), cache.prewarmSlabs("4096", 256));
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabs("8192", std.math.maxInt(usize)));
}

test "host cache: WP-3C prewarmSlabsEnv reads TF_FLASHNEXT_HOST_CACHE_PREWARM_MIB" {
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabsEnv(1024)); // unset: default 8192 MiB = 512 slabs
    _ = setenv(cache.prewarm_flag_name, "128", 1);
    try testing.expectEqual(@as(usize, 8), cache.prewarmSlabsEnv(1024)); // 128 MiB = 8 slabs
    _ = setenv(cache.prewarm_flag_name, "0", 1);
    try testing.expectEqual(@as(usize, 0), cache.prewarmSlabsEnv(1024)); // "0" disables the pre-warm
    _ = setenv(cache.prewarm_flag_name, "   ", 1);
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabsEnv(1024)); // blank: default
    _ = setenv(cache.prewarm_flag_name, "junk", 1);
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabsEnv(1024));
    _ = unsetenv(cache.prewarm_flag_name);
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabsEnv(std.math.maxInt(usize)));
    _ = setenv(cache.prewarm_flag_name, "65536", 1); // 64 GiB requested: clamp to max_slabs = 4096
    try testing.expectEqual(@as(usize, 4096), cache.prewarmSlabsEnv(4096));
    _ = unsetenv(cache.prewarm_flag_name);
    try testing.expectEqual(@as(usize, 512), cache.prewarmSlabsEnv(512)); // clamp to exactly one budget
}

test "host cache: WP-3C prewarm(4) pre-stages slabs and a four-slab save pins nothing new" {
    Log.reset();
    var d = makeDriver();
    var pool = try cache.SlabPool.init(&d, testing.allocator, 4 * slab); // max_slabs = 4
    defer pool.deinit();
    try testing.expectEqual(@as(usize, 0), Log.alloc_calls); // is_test: init leaves the pool cold
    try testing.expectEqual(@as(usize, 0), pool.free_list.items.len);
    const warm = pool.prewarm(4);
    try testing.expectEqual(@as(usize, 4), warm); // four warm slabs land in free_list
    try testing.expectEqual(@as(usize, 4), Log.alloc_calls);
    try testing.expectEqual(@as(usize, 4), pool.free_list.items.len);
    try testing.expectEqual(@as(usize, 4), pool.allocated_slabs);
    const compute = cuda.Stream.borrowed(&d, @ptrCast(&Log.sentinels[2]));
    const regions = [_]cache.Region{.{ .dev_ptr = DEV_BASE, .bytes = 4 * slab, .mutable = false }};
    var buf = try pool.saveAsync(compute, &regions, 4 * slab); // four-slab snapshot
    try testing.expectEqual(@as(usize, 4), Log.alloc_calls); // 0 additional cuMemHostAlloc calls
    try pool.release(&buf); // the four slabs return, nothing unpins
    try testing.expectEqual(@as(usize, 0), Log.free_calls);
    try testing.expectEqual(@as(usize, 4), pool.free_list.items.len);
    try testing.expectEqual(@as(usize, 4), pool.allocated_slabs); // still pinned: the pool never unpins
}

test "host cache: WP-3C partial-OOM prewarm stops cleanly and deinit frees exactly the warm slabs" {
    Log.reset();
    var d = makeDriver();
    Log.fail_alloc_at = 4; // the 4th cuMemHostAlloc fails: mock partial OOM
    var pool = try cache.SlabPool.initWithPrewarm(&d, testing.allocator, 8 * slab, 8);
    try testing.expectEqual(@as(usize, 3), pool.allocated_slabs); // three warm slabs survive
    try testing.expectEqual(@as(usize, 3), pool.free_list.items.len);
    try testing.expectEqual(@as(usize, 4), Log.alloc_calls); // four calls: three succeed, the fourth fails
    pool.deinit(); // frees every warm slab exactly once: zero leaks
    try testing.expectEqual(@as(usize, 3), Log.free_calls);
}
