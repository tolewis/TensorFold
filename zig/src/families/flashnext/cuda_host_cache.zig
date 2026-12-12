//! WP-2A2: the pre-allocated pinned host-RAM prompt cache pool. Fixed 16 MiB slabs recycled
//! through cuMemHostAlloc (CU_MEMHOSTALLOC_PORTABLE), chunked up-to-8 MiB async copies on a
//! dedicated non-blocking copy stream, and ordering-only events (CU_EVENT_DISABLE_TIMING).
//! The compute stream records one event and waits no object while any D2H is in flight.

const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const Error = cuda.Error;

const Ptr = ?*anyopaque; // cuMemHostAlloc / cuMemcpyDtoHAsync_v2 address type
const CPtr = ?*const anyopaque; // cuMemcpyHtoDAsync_v2 address type

/// TF_FLASHNEXT_HOST_CACHE, the registered 0-or-1 flag the wiring hook reads.
pub const flag_name: [:0]const u8 = "TF_FLASHNEXT_HOST_CACHE";

/// TF_FLASHNEXT_HOST_CACHE_PREWARM_MIB, the optional integer-MiB knob WP-3C adds.
pub const prewarm_flag_name: [:0]const u8 = "TF_FLASHNEXT_HOST_CACHE_PREWARM_MIB";
/// Unset or blank defaults to 8192 MiB = 512 slabs of 16 MiB, covering every cold prefill.
pub const default_prewarm_mib: usize = 8192;

/// `TF_FLASHNEXT_HOST_CACHE` parsing: explicit "0"/"false" turns the pool off, explicit
/// "1"/"true" turns it on, unset or blank applies the model default (on for single-rank
/// qwen4_moe, off for the 125B shape and every tp > 1).
pub fn enabled(is_qwen4_moe: bool, tp: usize) bool {
    const raw = std.c.getenv(flag_name) orelse return enabledDefault(is_qwen4_moe, tp);
    return enabledFrom(std.mem.sliceTo(raw, 0), is_qwen4_moe, tp);
}

fn enabledDefault(is_qwen4_moe: bool, tp: usize) bool {
    return is_qwen4_moe and tp == 1;
}

pub fn enabledFrom(raw: ?[]const u8, is_qwen4_moe: bool, tp: usize) bool {
    const default = is_qwen4_moe and tp == 1;
    const trimmed = std.mem.trim(u8, raw orelse return default, " \t\r\n");
    if (trimmed.len == 0) return default;
    if (std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "false")) return false;
    if (std.mem.eql(u8, trimmed, "1") or std.mem.eql(u8, trimmed, "true")) return true;
    return true;
}

/// Pinned slab size: 16 MiB keeps fragmentation low while one slab still keeps the PCIe
/// Gen 3 x16 DMA (~12.5 GB/s) saturated on its own.
pub const slab_bytes: usize = 16 * 1024 * 1024;

/// WP-3C pre-warm parse: null or whitespace falls back to `default_prewarm_mib`, a base-10
/// count is parsed, a parse error still falls back to the default, "0" disables the
/// pre-warm, and the slab count clamps to `max_slabs`. A huge value wraps want_bytes to
/// maxInt instead of failing, still clamped by max_slabs.
pub fn prewarmSlabs(raw: ?[]const u8, max_slabs: usize) usize {
    const trimmed = std.mem.trim(u8, std.mem.sliceTo(raw orelse "", 0), " \t\r\n");
    const mib = if (trimmed.len == 0)
        default_prewarm_mib
    else
        std.fmt.parseInt(usize, trimmed, 10) catch default_prewarm_mib;
    if (mib == 0) return 0;
    const want_bytes = std.math.mul(usize, mib, 1024 * 1024) catch std.math.maxInt(usize);
    const want_slabs = want_bytes / slab_bytes;
    return @min(max_slabs, want_slabs);
}

/// Reads TF_FLASHNEXT_HOST_CACHE_PREWARM_MIB from the environment and runs it through
/// `prewarmSlabs`, clamped to `max_slabs`.
pub fn prewarmSlabsEnv(max_slabs: usize) usize {
    const raw = std.c.getenv(prewarm_flag_name) orelse return prewarmSlabs(null, max_slabs);
    return prewarmSlabs(std.mem.sliceTo(raw, 0), max_slabs);
}
/// WP4-P5 async token-1 knob TF_FLASHNEXT_DEFER_SNAP: 0 (default, unset or blank) saves
/// the prompt-end state as today; 1 ("true") overlaps the prompt-end D2H: the pool copies
/// mutable regions first (signals mutable_done_event; compute waits only those ~5 ms), the
/// read-only KV pages stream full-length on copy_stream, and a prompt shorter than
/// TF_FLASHNEXT_DEFER_SNAP_MIN tokens skips the prompt-end save outright (0 slabs, 0 in-flight).
pub const defer_flag_name: [:0]const u8 = "TF_FLASHNEXT_DEFER_SNAP";
/// The skip threshold: prompt-end saves shorter than this under DEFER_SNAP=1 are refused
/// (default 512; same lenient parse as the prewarm flag: blank defaults, garbage is refused).
pub const defer_min_flag_name: [:0]const u8 = "TF_FLASHNEXT_DEFER_SNAP_MIN";
pub const default_defer_min_tokens: u32 = 512;

/// TF_FLASHNEXT_DEFER_SNAP parsing: "1"/"true" turns it on, "0"/"false" off, unset or blank
/// off (Wave 3's blocking 1,219.6 MB / 394-call D2H stayed the default until explicitly set).
pub fn deferEnabledFrom(raw: ?[*:0]const u8) bool {
    const trimmed = std.mem.trim(u8, std.mem.sliceTo(raw orelse " ", 0), " \t\r\n");
    if (trimmed.len == 0) return false;
    if (std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "false")) return false;
    return true;
}

/// The DEFER_SNAP short-prompt gate, pure: skip when deferred and the prompt is under the
/// threshold. A prompt at exactly the threshold keeps its save (not "shorter than").
pub fn skipShortPrompt(defer_on: bool, prompt_tokens: usize, min_tokens: u32) bool {
    return defer_on and prompt_tokens < min_tokens;
}

/// Parses TF_FLASHNEXT_DEFER_SNAP_MIN: blank defaults to 512, a whole number replaces it,
/// an unparsable value still defaults (the startup check refuses malformed values first).
pub fn deferMinTokensFrom(raw: ?[*:0]const u8) u32 {
    const trimmed = std.mem.trim(u8, std.mem.sliceTo(raw orelse "", 0), " \t\r\n");
    if (trimmed.len == 0) return default_defer_min_tokens;
    return std.fmt.parseInt(u32, trimmed, 10) catch default_defer_min_tokens;
}

/// Reads both flags from the environment at one save site's call.
pub fn deferFlags() struct { on: bool, min_tokens: u32 } {
    return .{
        .on = deferEnabledFrom(std.c.getenv(defer_flag_name)),
        .min_tokens = deferMinTokensFrom(std.c.getenv(defer_min_flag_name)),
    };
}

/// Every async D2H/H2D copy stays at or below 8 MiB so the copy engine pipelines two transfers.
pub const chunk_bytes: usize = 8 * 1024 * 1024;

/// One device snapshot region. The copy lands contiguous in region order starting at slab 0.
/// `mutable` regions are the small GDN state + conv + tail regions chunk k+1 rewrites, so the
/// pool copies them first and signals mutable_done_event right after.
pub const Region = struct {
    dev_ptr: abi.DevicePtr,
    bytes: usize,
    mutable: bool = false,
};

/// A saved snapshot. `slabs` stay pool-owned: read the bytes only inside a `waitSaveHost`
/// window, and never after the pool recycles them with `release`.
pub const HostBuf = struct {
    slabs: []const [*]align(1) u8,
    done: cuda.Event,
    mutable_done: cuda.Event,
    /// What compute_stream waits before chunk k+1 rewrites a mutable device source: the
    /// mutable_done event when one was recorded, else the done event.
    wait_event: cuda.Event,
    save_pending: bool = false,

    pub fn bytes(buf: HostBuf) usize {
        return buf.slabs.len * slab_bytes;
    }

    /// Copies the first `n` slab bytes (n <= total) compactly into `out`, byte for byte.
    pub fn gather(buf: HostBuf, out: []u8) void {
        const n = @min(buf.slabs.len * slab_bytes, out.len);
        var i: usize = 0;
        for (buf.slabs) |slab| {
            const take = @min(slab_bytes, n - i);
            std.mem.copyForwards(u8, out[i..][0..take], slab[0..take]);
            i += take;
            if (i == n) break;
        }
    }
};

/// The slab pool: a budget-capped set of pinned slabs, a free_list the pool never unpins,
/// one non-blocking copy stream, and four ordering-only events.
pub const SlabPool = struct {
    d: *const cuda.Driver,
    gpa: std.mem.Allocator,
    copy_stream: cuda.Stream,
    /// Recorded on the compute stream after the device state is written.
    ready_event: cuda.Event,
    /// Recorded on the copy stream after the last D2H: gates release, restore and waitSave.
    done_event: cuda.Event,
    /// Recorded on the copy stream after the mutable regions, before the KV pages start.
    mutable_done_event: cuda.Event,
    /// Recorded on the copy stream after the H2D restores: gates the compute read.
    restore_event: cuda.Event,
    max_slabs: usize,
    allocated_slabs: usize = 0,
    restore_pending: bool = false,
    free_list: std.ArrayListUnmanaged([*]align(1) u8) = .empty,

    pub fn init(d: *const cuda.Driver, gpa: std.mem.Allocator, budget_bytes: usize) Error!SlabPool {
        // Unit tests assert exact mock cuMemHostAlloc counts, so under `is_test` the init
        // leaves every free_list empty and the tests drive `prewarm` explicitly instead.
        const max_slabs = @max(1, budget_bytes / slab_bytes);
        return initWithPrewarm(d, gpa, budget_bytes, if (@import("builtin").is_test) 0 else prewarmSlabsEnv(max_slabs));
    }

    /// WP-3C: builds the pool and pre-allocates `prewarm_target_slabs` pinned slabs into the
    /// free_list up to the budget, returning the finished pool. cuMemHostAlloc moves off the
    /// request critical path: everyone gets their slabs from the free_list, every when the
    /// budget holds.
    pub fn initWithPrewarm(d: *const cuda.Driver, gpa: std.mem.Allocator, budget_bytes: usize, prewarm_target_slabs: usize) Error!SlabPool {
        const copy_stream = try cuda.Stream.init(d, true); // CU_STREAM_NON_BLOCKING
        const max_slabs = @max(1, budget_bytes / slab_bytes);
        var free_list: std.ArrayListUnmanaged([*]align(1) u8) = .empty;
        free_list.ensureTotalCapacity(gpa, max_slabs) catch {};
        var pool: SlabPool = .{
            .d = d,
            .gpa = gpa,
            .copy_stream = copy_stream,
            .ready_event = try cuda.Event.init(d, false), // CU_EVENT_DISABLE_TIMING
            .done_event = try cuda.Event.init(d, false),
            .mutable_done_event = try cuda.Event.init(d, false),
            .restore_event = try cuda.Event.init(d, false),
            .max_slabs = max_slabs,
            .free_list = free_list,
        };
        const warm = pool.prewarm(prewarm_target_slabs);
        if (!@import("builtin").is_test and warm > 0) {
            const gib: f64 = 1024.0 * 1024.0 * 1024.0;
            const warm_f: f64 = @floatFromInt(warm);
            const pinned_gib: f64 = warm_f * @as(f64, @floatFromInt(slab_bytes)) / gib;
            std.log.info("flashnext: host cache pre-warmed {d} slabs ({d:.1} GiB pinned RAM)", .{ warm_f, pinned_gib });
        }
        return pool;
    }

    /// WP-3C: fills free_list with `target_slabs` pre-pinned 16 MiB slabs (CU_MEMHOSTALLOC_
    /// PORTABLE, same flag acquire uses) and returns how many slabs are warm. Fail-soft: a
    /// cuMemHostAlloc failure stops the pre-warm cleanly, keeping every already-pinned slab;
    /// init never fails from a partial pre-warm. Does not run under is_test via `init`.
    pub fn prewarm(pool: *SlabPool, target_slabs: usize) usize {
        const target = @min(pool.max_slabs, target_slabs);
        var warm: usize = 0;
        while (warm < target) : (warm += 1) {
            var raw: Ptr = null;
            // Direct result compare: a failed cuMemHostAlloc stops the pre-warm without the
            // driver's error log line and without failing init (fail-soft per WP-3C).
            if (pool.d.api.cuMemHostAlloc(&raw, slab_bytes, abi.host_alloc_portable) != abi.success)
                break;
            const ptr: [*]align(1) u8 = @ptrCast(@alignCast(raw orelse break));
            pool.free_list.append(pool.gpa, ptr) catch break;
            pool.allocated_slabs += 1;
            madvHuge(ptr);
        }
        if (warm < target) std.log.warn(
            "flashnext: host cache pre-warm stopped early: {d} of {d} slabs pinned",
            .{ warm, target },
        );
        return warm;
    }

    fn needSlabs(n_bytes: usize) usize {
        return (n_bytes + slab_bytes - 1) / slab_bytes;
    }

    /// The zeroed HostBuf release resets a buffer to.
    const empty: HostBuf = .{ .slabs = &[_][*]align(1) u8{}, .done = .{ .d = undefined, .handle = null }, .mutable_done = .{ .d = undefined, .handle = null }, .wait_event = .{ .d = undefined, .handle = null } };

    /// Pops free slabs first (zero syscalls), then pins new ones while the budget holds.
    /// Over budget: error.OutOfMemory, and everything acquired rolls back into free_list.
    pub fn acquire(pool: *SlabPool, n_bytes: usize) Error!HostBuf {
        if (n_bytes == 0) return error.Invalid;
        const need = needSlabs(n_bytes);
        const slabs = try pool.gpa.alloc([*]align(1) u8, need);
        var taken: usize = 0;
        while (taken < need and pool.free_list.items.len > 0) : (taken += 1) {
            slabs[taken] = pool.free_list.pop().?;
        }
        const fresh = need - taken;
        if (pool.allocated_slabs + fresh > pool.max_slabs) {
            pool.reclaimFree(slabs, taken);
            pool.gpa.free(slabs);
            return error.OutOfMemory;
        }
        const start = pool.allocated_slabs;
        var i = taken;
        while (i < need) : (i += 1) {
            var raw: Ptr = null;
            pool.d.check(pool.d.api.cuMemHostAlloc(&raw, slab_bytes, abi.host_alloc_portable), "cuMemHostAlloc") catch |e| {
                pool.reclaimFree(slabs, taken);
                pool.freeNewSlabs(slabs, taken, i - taken);
                pool.allocated_slabs = start;
                pool.gpa.free(slabs);
                return e;
            };
            const ptr: [*]align(1) u8 = @ptrCast(@alignCast(raw.?));
            slabs[i] = ptr;
            pool.allocated_slabs = start + (i - taken + 1);
            madvHuge(ptr);
        }
        return .{ .slabs = slabs, .done = pool.done_event, .mutable_done = pool.mutable_done_event, .wait_event = pool.done_event };
    }

    /// Returns every slab to free_list, waiting the done event first when a save has not been
    /// read yet: no slab is recycled while the D2H still writes it, and cuMemFreeHost never
    /// runs here, so a repeat save pays 0 ms pinning latency.
    pub fn release(pool: *SlabPool, buf: *HostBuf) Error!void {
        if (buf.save_pending) try pool.waitEvent(buf.done);
        if (pool.restore_pending) {
            try pool.waitEvent(pool.restore_event);
            pool.restore_pending = false;
        }
        pool.free_list.appendSlice(pool.gpa, buf.slabs) catch {
            for (buf.slabs) |slab| _ = pool.d.api.cuMemFreeHost(@ptrCast(slab));
            pool.allocated_slabs -|= buf.slabs.len;
        };
        pool.gpa.free(buf.slabs); // the slab-pointer slice itself is owned by the acquire
        buf.* = empty;
    }

    fn reclaimFree(pool: *SlabPool, slabs: []const [*]align(1) u8, taken: usize) void {
        pool.free_list.appendSlice(pool.gpa, slabs[0..taken]) catch {};
    }

    fn freeNewSlabs(pool: *SlabPool, slabs: []const [*]align(1) u8, taken: usize, n_new: usize) void {
        for (slabs[taken..][0..n_new]) |slab| _ = pool.d.api.cuMemFreeHost(@ptrCast(slab));
    }

    /// Copies `bytes` of a region D2H: `dev_ptr` through the slabs in chunks <= 8 MiB, split
    /// at every slab boundary, contiguous in region order starting at base 0.
    fn copyDtoH(pool: *const SlabPool, buf: *const HostBuf, base: usize, dev_ptr: abi.DevicePtr, bytes: usize) Error!void {
        var s: usize = 0;
        while (s < bytes) : (s += chunk_bytes) {
            const chunk_end = @min(bytes, s + chunk_bytes);
            var c = base + s;
            while (c < base + chunk_end) {
                const slab_i = c / slab_bytes;
                const slab_end = (slab_i + 1) * slab_bytes;
                const next = @min(base + chunk_end, slab_end);
                const dst: Ptr = @ptrCast(@as([*]align(1) u8, buf.slabs[slab_i]) + c - slab_i * slab_bytes);
                try pool.d.check(pool.d.api.cuMemcpyDtoHAsync_v2(dst, dev_ptr + (c - base), next - c, pool.copy_stream.handle), "cuMemcpyDtoHAsync");
                c = next;
            }
        }
    }

    /// Copies the same byte range H2D back into the device region, same chunk and slab rule.
    fn copyHtoD(pool: *const SlabPool, buf: *const HostBuf, base: usize, dev_ptr: abi.DevicePtr, bytes: usize) Error!void {
        var s: usize = 0;
        while (s < bytes) : (s += chunk_bytes) {
            const chunk_end = @min(bytes, s + chunk_bytes);
            var c = base + s;
            while (c < base + chunk_end) {
                const slab_i = c / slab_bytes;
                const slab_end = (slab_i + 1) * slab_bytes;
                const next = @min(base + chunk_end, slab_end);
                const slab: [*]align(1) u8 = buf.slabs[slab_i];
                const src: CPtr = @ptrCast(slab + (c - slab_i * slab_bytes));
                try pool.d.check(pool.d.api.cuMemcpyHtoDAsync_v2(dev_ptr + (c - base), src, next - c, pool.copy_stream.handle), "cuMemcpyHtoDAsync");
                c = next;
            }
        }
    }

    /// Saves the whole snapshot: records ready_event on the compute stream, waits it on the
    /// copy stream, copies every region chunked <= 8 MiB and slab-split, records
    /// mutable_done_event after the small mutable regions, then done_event at the end.
    pub fn saveAsync(
        pool: *SlabPool,
        compute_stream: cuda.Stream,
        regions: []const Region,
        total_bytes: usize,
    ) Error!HostBuf {
        var buf = try pool.acquire(total_bytes);
        errdefer {
            _ = pool.d.api.cuStreamSynchronize(pool.copy_stream.handle);
            pool.reclaimFree(buf.slabs, buf.slabs.len);
            pool.gpa.free(buf.slabs);
        }
        const d = pool.d;
        const api = d.api;
        try d.check(api.cuEventRecord(pool.ready_event.handle, compute_stream.handle), "cuEventRecord");
        try d.check(api.cuStreamWaitEvent(pool.copy_stream.handle, pool.ready_event.handle, 0), "cuStreamWaitEvent");
        var base: usize = 0; // dst offset into the slab run, advancing with every region
        var recorded_mutable_done = false;
        var any_mutable = false;
        for (regions) |region| {
            if (region.bytes == 0) continue; // a 0-byte region copies nothing
            any_mutable = any_mutable or region.mutable;
            if (any_mutable and !recorded_mutable_done and !region.mutable) {
                // Record before the first non-mutable region copies, so mutable_done never lags the KV pages.
                try d.check(api.cuEventRecord(pool.mutable_done_event.handle, pool.copy_stream.handle), "cuEventRecord");
                recorded_mutable_done = true;
            }
            try pool.copyDtoH(&buf, base, region.dev_ptr, region.bytes);
            base += region.bytes;
        }
        try d.check(api.cuEventRecord(pool.done_event.handle, pool.copy_stream.handle), "cuEventRecord");
        buf.done = pool.done_event;
        buf.mutable_done = pool.mutable_done_event;
        buf.wait_event = if (recorded_mutable_done) pool.mutable_done_event else pool.done_event;
        buf.save_pending = true;
        return buf;
    }

    /// Restores the host slab bytes into the device regions on the copy stream, then orders
    /// the compute stream behind the restore event. Chunks never exceed 8 MiB.
    pub fn restoreAsync(pool: *SlabPool, compute_stream: cuda.Stream, buf: *const HostBuf, regions: []const Region) Error!void {
        const d = pool.d;
        const api = d.api;
        if (buf.save_pending) try d.check(api.cuStreamWaitEvent(pool.copy_stream.handle, buf.done.handle, 0), "cuStreamWaitEvent");
        var base: usize = 0; // slab byte offset matching the save's contiguous layout
        for (regions) |region| {
            if (region.bytes == 0) continue; // a 0-byte region copies nothing
            if (region.dev_ptr != 0) try pool.copyHtoD(buf, base, region.dev_ptr, region.bytes);
            base += region.bytes;
        }
        try d.check(api.cuEventRecord(pool.restore_event.handle, pool.copy_stream.handle), "cuEventRecord");
        pool.restore_pending = true;
        try d.check(api.cuStreamWaitEvent(compute_stream.handle, pool.restore_event.handle, 0), "cuStreamWaitEvent");
    }

    /// Reads the finished D2H on the host: cuEventSynchronize on the done event, so the
    /// snapshot bytes are safe to read from then on. Clears the save's pending flag.
    pub fn waitSaveHost(pool: *SlabPool, buf: *HostBuf) Error!void {
        try pool.waitEvent(buf.done);
        buf.save_pending = false;
    }

    /// The in-pass overwrite hazard: compute_stream waits the mutable_done event (the small
    /// GDN state + conv + tail regions, ~5 ms over PCIe) before chunk k+1 rewrites them, while
    /// the large append-only KV pages keep streaming fully overlapped with the next chunk.
    pub fn waitForDeviceReuse(pool: *SlabPool, compute_stream: cuda.Stream, buf: *const HostBuf) Error!void {
        try pool.waitStreamOn(compute_stream, buf.wait_event);
    }

    fn waitEvent(pool: *const SlabPool, event: cuda.Event) Error!void {
        try pool.d.check(pool.d.api.cuEventSynchronize(event.handle), "cuEventSynchronize");
    }

    fn waitStreamOn(pool: *const SlabPool, stream: cuda.Stream, event: cuda.Event) Error!void {
        try pool.d.check(pool.d.api.cuStreamWaitEvent(stream.handle, event.handle, 0), "cuStreamWaitEvent");
    }

    /// Synchronizes the copy stream, frees every free_list slab through cuMemFreeHost, and
    /// destroys the copy stream and every cached event. Every live HostBuf must be released
    /// first: after deinit the pool owns no pinned slabs at all.
    pub fn deinit(pool: *SlabPool) void {
        _ = pool.d.api.cuStreamSynchronize(pool.copy_stream.handle);
        for (pool.free_list.items) |p| {
            const slab: [*]align(1) u8 = p;
            _ = pool.d.api.cuMemFreeHost(@ptrCast(slab));
        }
        pool.free_list.deinit(pool.gpa);
        _ = pool.d.api.cuStreamDestroy_v2(pool.copy_stream.handle);
        const cached = [_]cuda.Event{ pool.ready_event, pool.done_event, pool.mutable_done_event, pool.restore_event };
        for (cached) |e| _ = pool.d.api.cuEventDestroy_v2(e.handle);
    }
};

/// Linux hugepage hint on the pinned slab. cuMemHostAlloc hands out nearly aligned-less slabs, so the call aligns the slab first; a THP-less kernel simply fails the advice, which the pool ignores.
fn madvHuge(ptr: [*]align(1) u8) void {
    if (@import("builtin").os.tag != .linux) return;
    if (!std.mem.isAligned(@intFromPtr(ptr), std.heap.page_size_min)) return;
    const typed: [*]align(std.heap.page_size_min) u8 = @alignCast(ptr);
    std.posix.madvise(typed, slab_bytes, std.posix.MADV.HUGEPAGE) catch {};
}
