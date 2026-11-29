//! Level Zero opened with dlopen and no C header: only the entries the XPU backend uses; a missing symbol fails closed.
const std = @import("std");

pub const H = ?*anyopaque;
pub const Error = error{ LoaderUnavailable, MissingSymbol, ZeFailed, NoDevice, OutOfMemory };

/// TF_DEV_FILL=<two hex digits> (a tool, off when unset): each new buffer of this module's allocators is set to the byte
/// before the allocator returns: the asked size, or the whole range (zeMemGetAddressRange) when the pointer is the range's
/// base and the range is at most the asked size rounded up to 4096 bytes. A device buffer is filled on an immediate list
/// of its own and waited for (capped at `wait_cap_ns`; a fill past the cap ends the process with no free under it), so
/// the fill is complete before the caller has the buffer. A host buffer is set by memset. A buffer a rank opens from the
/// peer's IPC handle and a shm segment are not allocations of this module, so they are not filled. Unset, or a value that
/// is not two hex digit characters: off, no added call and no memset (a bad value logs one error line).
pub const fill = struct {
    var state: u16 = 0x100; // 0x100 not read yet, 0x200 off, below 0x100 the byte
    /// The allocator modules that count into this struct, by index.
    pub const sites = [_][]const u8{"qg.ze", "qg.dev"};
    /// The cap of the wait for one device fill (a tool value): a fill that has not ended by then fails the allocation.
    pub const wait_cap_ns: u64 = 60 * std.time.ns_per_s;
    pub var dev_n: [sites.len]usize = @splat(0);
    pub var dev_req: [sites.len]usize = @splat(0);
    pub var dev_real: [sites.len]usize = @splat(0);
    pub var host_n: [sites.len]usize = @splat(0);
    pub var host_req: [sites.len]usize = @splat(0);
    pub var host_real: [sites.len]usize = @splat(0);
    /// The largest device fill of each module in bytes, and the longest device fill in ns.
    pub var dev_max: [sites.len]usize = @splat(0);
    pub var dev_max_ns: [sites.len]u64 = @splat(0);

    pub fn byte() ?u8 {
        var s = @atomicLoad(u16, &state, .acquire);
        if (s == 0x100) {
            s = 0x200;
            if (std.c.getenv("TF_DEV_FILL")) |z| {
                const v = std.mem.span(z);
                if (v.len == 2 and std.ascii.isHex(v[0]) and std.ascii.isHex(v[1])) {
                    s = std.fmt.parseInt(u8, v, 16) catch 0x200;
                }
                if (s == 0x200) std.log.err("TF_DEV_FILL must be two hex digit characters; the fill is off", .{});
            }
            @atomicStore(u16, &state, s, .release);
        }
        return if (s < 0x100) @intCast(s) else null;
    }

    fn add(c: *usize, n: usize) void {
        _ = @atomicRmw(usize, c, .Add, n, .monotonic);
    }

    fn nowNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    fn atomicMax(c: anytype, v: @TypeOf(c.*)) void {
        _ = @atomicRmw(@TypeOf(c.*), c, .Max, v, .monotonic);
    }

    /// The bytes to set at `p` (`n` asked): the whole range when `p` is its base and the range is at most `n` rounded
    /// up to 4096 bytes, else `n` (a pointer inside a larger range never reaches past its own `n` bytes).
    fn realSize(lib: *std.DynLib, ctx: H, p: *anyopaque, n: usize) Error!usize {
        const range = lib.lookup(*const fn (H, ?*const anyopaque, *?*anyopaque, *usize) callconv(.c) u32, "zeMemGetAddressRange") orelse return error.MissingSymbol;
        var base: ?*anyopaque = null;
        var size: usize = 0;
        if (range(ctx, p, &base, &size) != 0) return error.ZeFailed;
        const b = @intFromPtr(base orelse return error.ZeFailed);
        if (b == @intFromPtr(p) and size >= n and size <= std.mem.alignForward(usize, n, 4096)) return size;
        return n;
    }

    /// Fills the device buffer `p` (`n` bytes asked) over its real size, on an immediate list of its own, and waits.
    pub fn device(lib: *std.DynLib, ctx: H, dev: H, p: ?*anyopaque, n: usize, site: usize) Error!void {
        const v = byte() orelse return;
        const q = p orelse return;
        if (n == 0) return;
        const real = try realSize(lib, ctx, q, n);
        const create = lib.lookup(*const fn (H, H, *const QueueDesc, *H) callconv(.c) u32, "zeCommandListCreateImmediate") orelse return error.MissingSymbol;
        const append = lib.lookup(*const fn (H, ?*anyopaque, *const anyopaque, usize, usize, H, u32, ?[*]H) callconv(.c) u32, "zeCommandListAppendMemoryFill") orelse return error.MissingSymbol;
        const sync = lib.lookup(*const fn (H, u64) callconv(.c) u32, "zeCommandListHostSynchronize") orelse return error.MissingSymbol;
        const destroy = lib.lookup(*const fn (H) callconv(.c) u32, "zeCommandListDestroy") orelse return error.MissingSymbol;
        var l: H = null;
        if (create(ctx, dev, &.{ .ordinal = 0, .flags = queue_in_order, .mode = 2, .priority = 0 }, &l) != 0) return error.ZeFailed;
        defer _ = destroy(l);
        const t0 = nowNs();
        if (append(l, q, &v, 1, real, null, 0, null) != 0) return error.ZeFailed;
        const rc = sync(l, wait_cap_ns);
        if (rc != 0) {
            // the fill may still run: no list destroy and no free under it, the process ends here
            std.log.err("TF_DEV_FILL: the fill of {d} bytes ({s}) did not end in the cap (rc 0x{x})", .{ real, sites[site], rc });
            @panic("TF_DEV_FILL: a device fill passed the wait cap");
        }
        atomicMax(&dev_max[site], real);
        atomicMax(&dev_max_ns[site], nowNs() - t0);
        add(&dev_n[site], 1);
        add(&dev_req[site], n);
        add(&dev_real[site], real);
    }

    /// Sets the host buffer `p` (`n` bytes asked) to the byte over its real size.
    pub fn host(lib: *std.DynLib, ctx: H, p: ?*anyopaque, n: usize, site: usize) Error!void {
        const v = byte() orelse return;
        const q = p orelse return;
        if (n == 0) return;
        const real = try realSize(lib, ctx, q, n);
        const bytes: [*]u8 = @ptrCast(q);
        @memset(bytes[0..real], v);
        add(&host_n[site], 1);
        add(&host_req[site], n);
        add(&host_real[site], real);
    }
};

/// A device allocation's handle for another process (ze_ipc_mem_handle_t): the Intel driver puts a dma-buf fd in
/// the first four bytes, which the receiver replaces with the fd it got over a unix socket.
pub const IpcHandle = extern struct { data: [64]u8 };

pub const Api = struct {
    zeInit: *const fn (u32) callconv(.c) u32,
    zeDriverGet: *const fn (*u32, ?[*]H) callconv(.c) u32,
    zeDeviceGet: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zeDeviceGetProperties: *const fn (H, *DeviceProperties) callconv(.c) u32,
    zeContextCreate: *const fn (H, *const ContextDesc, *H) callconv(.c) u32,
    zeCommandQueueCreate: *const fn (H, H, *const QueueDesc, *H) callconv(.c) u32,
    zeCommandQueueExecuteCommandLists: *const fn (H, u32, [*]H, H) callconv(.c) u32,
    zeCommandQueueSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeCommandListCreate: *const fn (H, H, *const ListDesc, *H) callconv(.c) u32,
    zeCommandListCreateImmediate: *const fn (H, H, *const QueueDesc, *H) callconv(.c) u32,
    zeCommandListClose: *const fn (H) callconv(.c) u32,
    zeCommandListReset: *const fn (H) callconv(.c) u32,
    zeCommandListHostSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeCommandListAppendLaunchKernel: *const fn (H, H, *const GroupCount, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendMemoryCopy: *const fn (H, ?*anyopaque, ?*const anyopaque, usize, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendBarrier: *const fn (H, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendWaitOnEvents: *const fn (H, u32, [*]H) callconv(.c) u32, // list, count, events (TF_TP_DEVFLAG=3, 4)
    zeCommandListAppendMemoryFill: *const fn (H, ?*anyopaque, *const anyopaque, usize, usize, H, u32, ?[*]H) callconv(.c) u32, // the E6 lab
    zeMemAllocDevice: *const fn (H, *const DeviceAllocDesc, usize, usize, H, *?*anyopaque) callconv(.c) u32,
    zeMemAllocHost: *const fn (H, *const HostAllocDesc, usize, usize, *?*anyopaque) callconv(.c) u32,
    zeMemFree: *const fn (H, ?*anyopaque) callconv(.c) u32,
    zeMemGetIpcHandle: *const fn (H, *const anyopaque, *IpcHandle) callconv(.c) u32,
    zeMemOpenIpcHandle: *const fn (H, H, IpcHandle, u32, *?*anyopaque) callconv(.c) u32,
    zeMemCloseIpcHandle: *const fn (H, *const anyopaque) callconv(.c) u32,
    zeModuleCreate: *const fn (H, H, *const ModuleDesc, *H, ?*H) callconv(.c) u32,
    zeKernelCreate: *const fn (H, *const KernelDesc, *H) callconv(.c) u32,
    zeKernelSetGroupSize: *const fn (H, u32, u32, u32) callconv(.c) u32,
    zeKernelSetArgumentValue: *const fn (H, u32, usize, ?*const anyopaque) callconv(.c) u32,
    zeKernelSetIndirectAccess: *const fn (H, u32) callconv(.c) u32,
    zeKernelGetProperties: *const fn (H, *KernelProperties) callconv(.c) u32,
    zeEventPoolCreate: *const fn (H, *const EventPoolDesc, u32, ?[*]H, *H) callconv(.c) u32,
    zeEventCreate: *const fn (H, *const EventDesc, *H) callconv(.c) u32,
    zeEventHostSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeEventHostReset: *const fn (H) callconv(.c) u32,
    zeEventQueryKernelTimestamp: *const fn (H, *KernelTimestampResult) callconv(.c) u32,
    zeEventDestroy: *const fn (H) callconv(.c) u32,
    zeEventPoolDestroy: *const fn (H) callconv(.c) u32,
    zeKernelDestroy: *const fn (H) callconv(.c) u32,
    zeModuleDestroy: *const fn (H) callconv(.c) u32,
    zeCommandListDestroy: *const fn (H) callconv(.c) u32,
    zeContextDestroy: *const fn (H) callconv(.c) u32,
};

/// Sysman, for the free memory of the device's own memory modules (Gpu.freeMemory).
pub const SysApi = struct {
    zesInit: *const fn (u32) callconv(.c) u32,
    zesDriverGet: *const fn (*u32, ?[*]H) callconv(.c) u32,
    zesDeviceGet: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zesDeviceGetProperties: *const fn (H, *SysDeviceProperties) callconv(.c) u32,
    zesDeviceEnumMemoryModules: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zesMemoryGetProperties: *const fn (H, *MemProperties) callconv(.c) u32,
    zesMemoryGetState: *const fn (H, *MemState) callconv(.c) u32,
};
/// zes_device_properties_t: the core properties, then strings this backend does not read.
pub const SysDeviceProperties = extern struct {
    stype: u32 = 0x1, // ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES
    pNext: ?*anyopaque = null,
    core: DeviceProperties = .{ .stype = 0x3 }, // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
    num_subdevices: u32 = 0,
    strings: [6][64]u8 = @splat(@splat(0)), // serial, board, brand, model, vendor, driver version
};
pub const MemProperties = extern struct {
    stype: u32 = 0xb, // ZES_STRUCTURE_TYPE_MEM_PROPERTIES
    pNext: ?*anyopaque = null,
    type: u32 = 0,
    on_subdevice: u8 = 0,
    subdevice_id: u32 = 0,
    location: u32 = 0, // 1: on-board device memory
    physical_size: u64 = 0,
    bus_width: i32 = 0,
    channels: i32 = 0,
};
pub const MemState = extern struct {
    stype: u32 = 0x1e, // ZES_STRUCTURE_TYPE_MEM_STATE
    pNext: ?*const anyopaque = null,
    health: u32 = 0,
    free: u64 = 0,
    size: u64 = 0,
};

/// ZE_extension_record_replay_graph: capture an immediate list into a graph, then replay it.
pub const GraphApi = struct {
    zeCommandListBeginGraphCaptureExt: *const fn (H, ?*const anyopaque) callconv(.c) u32,
    zeCommandListEndGraphCaptureExt: *const fn (H, ?*const anyopaque, *H) callconv(.c) u32,
    zeGraphInstantiateExt: *const fn (H, ?*const anyopaque, *H) callconv(.c) u32,
    zeCommandListAppendGraphExt: *const fn (H, H, ?*const anyopaque, H, u32, ?[*]H) callconv(.c) u32,
};

/// The counter based event entries (spec WP1, "Second design"): the wait as a driver event on a word the
/// application manages. Resolved apart from `Api`, because a loader on another host can be older: a missing symbol
/// leaves the table null and the engine opens as before.
pub const CbApi = struct {
    zeEventCounterBasedCreate: *const fn (H, H, *const CbEventDesc, *H) callconv(.c) u32, // context, device, desc, out event
    zeDeviceGetCounterBasedEventMaxValue: *const fn (H, *u64) callconv(.c) u32, // device, out max
    zeContextMakeMemoryResident: *const fn (H, H, ?*anyopaque, usize) callconv(.c) u32, // context, device, ptr, size
};
/// ze_event_counter_based_desc_t. flags 1 = for immediate command lists. signal and wait are ze_event_scope_flags_t
/// (2 = device scope).
pub const CbEventDesc = extern struct { stype: u32 = 0x0002003A, pNext: ?*const anyopaque = null, flags: u32 = 1, signal: u32 = 0, wait: u32 = 0 };
/// ze_event_counter_based_external_sync_allocation_desc_t, passed as pNext of CbEventDesc.
pub const CbExternalSync = extern struct { stype: u32 = 0x0002003B, pNext: ?*const anyopaque = null, deviceAddress: ?*u64 = null, hostAddress: ?*u64 = null, completionValue: u64 = 0 };

/// The loader's entry to a driver's extension functions (lane p4-k-ex). Optional, as CbApi.
pub const ExtApi = struct {
    zeDriverGetExtensionFunctionAddress: *const fn (H, [*:0]const u8, *?*anyopaque) callconv(.c) u32, // driver, name, out
};
/// zex_write_to_mem_desc_t of the Intel driver (compute-runtime `driver_experimental/zex_common.h`): one u32,
/// writeScope, a zex_mem_action_scope_flags_t (1 sub-device, 2 device, 4 host). No stype, no pNext.
pub const ZexWriteDesc = extern struct { writeScope: u32 = 2 };
/// zexCommandListAppendWriteToMemory(list, desc, ptr, data): a barrier with a post-sync write of the 64-bit
/// immediate `data` at `ptr`, no kernel and no read (TF_TP_DEVFLAG=3, the flag of the EX exchange). On an in-order
/// list the driver puts the wait for the previous command before it (cmdlist_hw.inl, appendWriteToMemory).
pub const ZexWrite = *const fn (H, *const ZexWriteDesc, ?*anyopaque, u64) callconv(.c) u32;

pub const DeviceProperties = extern struct {
    stype: u32 = 0x00020006, // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: timerResolution in cycles per second
    pNext: ?*anyopaque = null,
    type: u32 = 0,
    vendorId: u32 = 0,
    deviceId: u32 = 0,
    flags: u32 = 0,
    subdeviceId: u32 = 0,
    coreClockRate: u32 = 0,
    maxMemAllocSize: u64 = 0,
    maxHardwareContexts: u32 = 0,
    maxCommandQueuePriority: u32 = 0,
    numThreadsPerEU: u32 = 0,
    physicalEUSimdWidth: u32 = 0,
    numEUsPerSubslice: u32 = 0,
    numSubslicesPerSlice: u32 = 0,
    numSlices: u32 = 0,
    timerResolution: u64 = 0,
    timestampValidBits: u32 = 0,
    kernelTimestampValidBits: u32 = 0,
    uuid: [16]u8 = @splat(0),
    name: [256]u8 = @splat(0),
};
pub const ContextDesc = extern struct { stype: u32 = 0xd, pNext: ?*const anyopaque = null, flags: u32 = 0 };
pub const QueueDesc = extern struct {
    stype: u32 = 0xe,
    pNext: ?*const anyopaque = null,
    ordinal: u32 = 0,
    index: u32 = 0,
    flags: u32 = 0,
    mode: u32 = 0, // 1 synchronous, 2 asynchronous
    priority: u32 = 0, // 0 normal, 1 low, 2 high
};
pub const queue_in_order: u32 = 1 << 1;
pub const ListDesc = extern struct { stype: u32 = 0xf, pNext: ?*const anyopaque = null, ordinal: u32 = 0, flags: u32 = 0 };
pub const list_in_order: u32 = 1 << 3;
pub const DeviceAllocDesc = extern struct { stype: u32 = 0x15, pNext: ?*const anyopaque = null, flags: u32 = 0, ordinal: u32 = 0 };
pub const HostAllocDesc = extern struct { stype: u32 = 0x16, pNext: ?*const anyopaque = null, flags: u32 = 0 };
pub const ModuleDesc = extern struct {
    stype: u32 = 0x1b,
    pNext: ?*const anyopaque = null,
    format: u32 = 1, // ZE_MODULE_FORMAT_NATIVE
    inputSize: usize,
    pInputModule: [*]const u8,
    pBuildFlags: ?[*:0]const u8 = null,
    pConstants: ?*const anyopaque = null,
};
pub const KernelDesc = extern struct { stype: u32 = 0x1d, pNext: ?*const anyopaque = null, flags: u32 = 0, pKernelName: [*:0]const u8 };
pub const KernelProperties = extern struct {
    stype: u32 = 0x1e,
    pNext: ?*anyopaque = null,
    numKernelArgs: u32 = 0,
    requiredGroupSize: [3]u32 = @splat(0),
    requiredNumSubGroups: u32 = 0,
    requiredSubgroupSize: u32 = 0,
    maxSubgroupSize: u32 = 0,
    maxNumSubgroups: u32 = 0,
    localMemSize: u32 = 0,
    privateMemSize: u32 = 0,
    spillMemSize: u32 = 0,
    uuid: [32]u8 = @splat(0),
};
pub const GroupCount = extern struct { x: u32, y: u32 = 1, z: u32 = 1 };
pub const EventPoolDesc = extern struct { stype: u32 = 0x10, pNext: ?*const anyopaque = null, flags: u32 = 0, count: u32 };
pub const pool_host_visible: u32 = 1 << 0;
pub const pool_kernel_timestamp: u32 = 1 << 2;
pub const EventDesc = extern struct { stype: u32 = 0x11, pNext: ?*const anyopaque = null, index: u32, signal: u32 = 1 << 2, wait: u32 = 1 << 2 };
pub const KernelTimestampResult = extern struct { global_start: u64 = 0, global_end: u64 = 0, context_start: u64 = 0, context_end: u64 = 0 };

pub fn check(r: u32) Error!void {
    if (r != 0) {
        std.debug.print("Level Zero : 0x{x}\n", .{r});
        return error.ZeFailed;
    }
}

pub fn resolve(comptime Table: type, lib: *std.DynLib) Error!Table {
    var api: Table = undefined;
    const info = @typeInfo(Table).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = lib.lookup(T, name) orelse {
            std.debug.print("missing Level Zero symbol: {s}\n", .{name});
            return error.MissingSymbol;
        };
    }
    return api;
}

/// `resolve` without the print: an optional table whose missing symbol leaves it null (CbApi on an older loader).
pub fn resolveOptional(comptime Table: type, lib: *std.DynLib) ?Table {
    var api: Table = undefined;
    const info = @typeInfo(Table).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = lib.lookup(T, name) orelse return null;
    }
    return api;
}

/// The loader, a context and the first device whose PCI id is `device_id`.
pub const Gpu = struct {
    lib: std.DynLib,
    api: Api,
    cbapi: ?CbApi = null, // the counter based event entries; null on a loader that lacks them
    zex_write: ?ZexWrite = null, // zexCommandListAppendWriteToMemory of the driver; null when the driver lacks it
    driver: H,
    device: H,
    context: H,
    props: DeviceProperties,
    owned: Owned = .{}, // what close() gives back

    /// Every allocation, kernel, module, list and event made through this Gpu, destroyed by close().
    const Owned = struct {
        mems: std.AutoHashMapUnmanaged(usize, void) = .empty,
        kernels: std.ArrayList(H) = .empty,
        modules: std.ArrayList(H) = .empty,
        lists: std.ArrayList(H) = .empty,
        events: std.ArrayList(H) = .empty,
        pools: std.ArrayList(H) = .empty,
    };
    const own_alloc = std.heap.c_allocator;

    fn keep(list: *std.ArrayList(H), h: H, destroy: *const fn (H) callconv(.c) u32) Error!H {
        list.append(own_alloc, h) catch {
            _ = destroy(h);
            return error.OutOfMemory;
        };
        return h;
    }

    fn keepMem(g: *Gpu, p: *anyopaque) Error!*anyopaque {
        g.owned.mems.put(own_alloc, @intFromPtr(p), {}) catch {
            _ = g.api.zeMemFree(g.context, p);
            return error.OutOfMemory;
        };
        return p;
    }

    /// Waits for every list this Gpu made, then destroys what it made and the context (startup errors included).
    pub fn close(g: *Gpu) void {
        if (release(&g.api, g.context, &g.owned)) g.lib.close();
    }

    /// `close` before the loader: false, with nothing destroyed, when a list does not drain (it may still run).
    fn release(api: *const Api, context: H, o: *Owned) bool {
        for (o.lists.items) |l| if (api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)) != 0) {
            std.log.warn("XPU: a command list did not drain at close; its memory and context stay until the process ends", .{});
            return false;
        };
        for (o.events.items) |e| _ = api.zeEventDestroy(e);
        for (o.pools.items) |p| _ = api.zeEventPoolDestroy(p);
        for (o.kernels.items) |k| _ = api.zeKernelDestroy(k);
        for (o.modules.items) |m| _ = api.zeModuleDestroy(m);
        for (o.lists.items) |l| _ = api.zeCommandListDestroy(l);
        var it = o.mems.keyIterator();
        while (it.next()) |p| _ = api.zeMemFree(context, @ptrFromInt(p.*));
        o.mems.deinit(own_alloc);
        inline for (.{ &o.kernels, &o.modules, &o.lists, &o.events, &o.pools }) |l| l.deinit(own_alloc);
        _ = api.zeContextDestroy(context);
        return true;
    }

    /// Opens the `XPU_DEVICE`-th (default the first) device with PCI id `device_id`. The context spans every device
    /// the driver shows: a TP rank that imports the other card's memory must see that card, so TP 2 ranks run with
    /// XPU_DEVICE and no ZE_AFFINITY_MASK (a masked driver hides the peer and the import fails at the first launch).
    pub fn open(device_id: u32) Error!Gpu {
        const want: u32 = if (std.c.getenv("XPU_DEVICE")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0 else 0;
        var seen: u32 = 0;
        var lib = std.DynLib.open("libze_loader.so.1") catch return error.LoaderUnavailable;
        errdefer lib.close();
        const api = try resolve(Api, &lib);
        const cbapi = resolveOptional(CbApi, &lib); // the flag lab's E5 only; null is not an error
        try check(api.zeInit(1)); // ZE_INIT_FLAG_GPU_ONLY
        var nd: u32 = 8;
        var drivers: [8]H = @splat(null);
        try check(api.zeDriverGet(&nd, &drivers));
        for (drivers[0..nd]) |drv| {
            var nv: u32 = 8;
            var devs: [8]H = @splat(null);
            try check(api.zeDeviceGet(drv, &nv, &devs));
            for (devs[0..nv]) |dev| {
                var p: DeviceProperties = .{};
                try check(api.zeDeviceGetProperties(dev, &p));
                if (p.deviceId != device_id) continue;
                if (seen != want) {
                    seen += 1;
                    continue;
                }
                var ctx: H = null;
                try check(api.zeContextCreate(drv, &.{}, &ctx));
                var zw: ?ZexWrite = null; // lane p4-k-ex: only TF_TP_DEVFLAG=3 calls it
                if (resolveOptional(ExtApi, &lib)) |x| {
                    var fp: ?*anyopaque = null;
                    if (x.zeDriverGetExtensionFunctionAddress(drv, "zexCommandListAppendWriteToMemory", &fp) == 0) {
                        if (fp) |f| zw = @ptrCast(f);
                    }
                }
                return .{ .lib = lib, .api = api, .cbapi = cbapi, .zex_write = zw, .driver = drv, .device = dev, .context = ctx, .props = p };
            }
        }
        return error.NoDevice;
    }

    /// On-board bytes free and in all by Sysman (device matched by UUID); an allocation leaves `free` once written.
    pub fn memory(g: *Gpu) Error!struct { free: u64, size: u64 } {
        const sys = try resolve(SysApi, &g.lib);
        try check(sys.zesInit(0));
        var nd: u32 = 8;
        var drivers: [8]H = @splat(null);
        try check(sys.zesDriverGet(&nd, &drivers));
        for (drivers[0..nd]) |drv| {
            var nv: u32 = 8;
            var devs: [8]H = @splat(null);
            try check(sys.zesDeviceGet(drv, &nv, &devs));
            for (devs[0..nv]) |dev| {
                var p: SysDeviceProperties = .{};
                try check(sys.zesDeviceGetProperties(dev, &p));
                if (!std.mem.eql(u8, &p.core.uuid, &g.props.uuid)) continue;
                var nm: u32 = 16;
                var mods: [16]H = @splat(null);
                try check(sys.zesDeviceEnumMemoryModules(dev, &nm, &mods));
                var left: u64 = 0;
                var all: u64 = 0;
                for (mods[0..nm]) |m| {
                    var mp: MemProperties = .{};
                    try check(sys.zesMemoryGetProperties(m, &mp));
                    if (mp.location != 1) continue;
                    var st: MemState = .{};
                    try check(sys.zesMemoryGetState(m, &st));
                    left += st.free;
                    all += if (mp.physical_size > 0) mp.physical_size else st.size;
                }
                return .{ .free = left, .size = all };
            }
        }
        return error.NoDevice;
    }

    pub fn deviceAlloc(g: *Gpu, size: usize) Error!*anyopaque {
        var p: ?*anyopaque = null;
        try check(g.api.zeMemAllocDevice(g.context, &.{}, size, 4096, g.device, &p));
        fill.device(&g.lib, g.context, g.device, p, size, 0) catch |e| {
            _ = g.api.zeMemFree(g.context, p);
            return e;
        };
        return g.keepMem(p.?);
    }

    pub fn hostAlloc(g: *Gpu, size: usize) Error!*anyopaque {
        var p: ?*anyopaque = null;
        try check(g.api.zeMemAllocHost(g.context, &.{}, size, 4096, &p));
        fill.host(&g.lib, g.context, p, size, 0) catch |e| {
            _ = g.api.zeMemFree(g.context, p);
            return e;
        };
        return g.keepMem(p.?);
    }

    pub fn free(g: *Gpu, p: *anyopaque) void {
        _ = g.owned.mems.remove(@intFromPtr(p));
        _ = g.api.zeMemFree(g.context, p);
    }

    /// In-order immediate list on queue group `ordinal` (0 compute, 1 copy on the B70).
    pub fn immediate(g: *Gpu, ordinal: u32, priority: u32) Error!H {
        var l: H = null;
        try check(g.api.zeCommandListCreateImmediate(g.context, g.device, &.{ .ordinal = ordinal, .flags = queue_in_order, .mode = 2, .priority = priority }, &l));
        return keep(&g.owned.lists, l, g.api.zeCommandListDestroy);
    }

    /// Immediate list without the in-order flag: commands with no barrier or event between them may overlap.
    pub fn immediateUnordered(g: *Gpu, ordinal: u32) Error!H {
        var l: H = null;
        try check(g.api.zeCommandListCreateImmediate(g.context, g.device, &.{ .ordinal = ordinal, .flags = 0, .mode = 2, .priority = 0 }, &l));
        return keep(&g.owned.lists, l, g.api.zeCommandListDestroy);
    }

    pub fn module(g: *Gpu, bin: []const u8) Error!H {
        var m: H = null;
        try check(g.api.zeModuleCreate(g.context, g.device, &.{ .inputSize = bin.len, .pInputModule = bin.ptr }, &m, null));
        return keep(&g.owned.modules, m, g.api.zeModuleDestroy);
    }

    pub fn kernel(g: *Gpu, m: H, name: [*:0]const u8) Error!H {
        var k: H = null;
        try check(g.api.zeKernelCreate(m, &.{ .pKernelName = name }, &k));
        _ = try keep(&g.owned.kernels, k, g.api.zeKernelDestroy);
        var kp: KernelProperties = .{};
        try check(g.api.zeKernelGetProperties(k, &kp));
        if (kp.spillMemSize != 0) std.debug.print("warning: {s} spills {d} bytes of registers\n", .{ name, kp.spillMemSize });
        return k;
    }

    /// The kernel reads device memory through addresses held in buffers: the driver keeps every allocation resident
    pub fn indirect(g: *Gpu, k: H) Error!void {
        try check(g.api.zeKernelSetIndirectAccess(k, 1 << 1)); // ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE
    }

    pub fn arg(g: *Gpu, k: H, i: u32, v: anytype) Error!void {
        try check(g.api.zeKernelSetArgumentValue(k, i, @sizeOf(@TypeOf(v)), @ptrCast(&v)));
    }

    /// Host-visible timestamped events (GPU time of each kernel).
    pub fn events(g: *Gpu, comptime n: usize) Error![n]H {
        @setEvalBranchQuota(100000);
        var pool: H = null;
        try check(g.api.zeEventPoolCreate(g.context, &.{ .flags = pool_host_visible | pool_kernel_timestamp, .count = n }, 1, @ptrCast(&g.device), &pool));
        _ = try keep(&g.owned.pools, pool, g.api.zeEventPoolDestroy);
        var out: [n]H = @splat(null);
        for (&out, 0..) |*e, i| {
            try check(g.api.zeEventCreate(pool, &.{ .index = @intCast(i) }, e));
            _ = try keep(&g.owned.events, e.*, g.api.zeEventDestroy);
        }
        return out;
    }

    /// GPU duration of a kernel signalled on `ev`, in seconds.
    pub fn seconds(g: *Gpu, ev: H) Error!f64 {
        var r: KernelTimestampResult = .{};
        try check(g.api.zeEventQueryKernelTimestamp(ev, &r));
        return @as(f64, @floatFromInt(r.global_end -% r.global_start)) / @as(f64, @floatFromInt(g.props.timerResolution));
    }
};

test "close drains every list before it destroys anything, and destroys nothing while one will not drain" {
    const Fake = struct {
        var calls: [16]u8 = undefined;
        var n: usize = 0;
        var stuck = true;
        fn note(c: u8) void {
            calls[n] = c;
            n += 1;
        }
        fn sync(_: H, _: u64) callconv(.c) u32 {
            note('s');
            return @intFromBool(stuck);
        }
        fn destroy(_: H) callconv(.c) u32 {
            note('d');
            return 0;
        }
        fn free(_: H, _: ?*anyopaque) callconv(.c) u32 {
            note('f');
            return 0;
        }
    };
    var api: Api = undefined;
    api.zeCommandListHostSynchronize = Fake.sync;
    inline for (.{ "zeEventDestroy", "zeEventPoolDestroy", "zeKernelDestroy", "zeModuleDestroy", "zeCommandListDestroy", "zeContextDestroy" }) |f| @field(api, f) = Fake.destroy;
    api.zeMemFree = Fake.free;
    var o: Gpu.Owned = .{};
    for ([_]usize{ 0x10, 0x18 }) |l| try o.lists.append(Gpu.own_alloc, @ptrFromInt(l));
    try o.kernels.append(Gpu.own_alloc, @ptrFromInt(0x20));
    try o.mems.put(Gpu.own_alloc, 0x30, {});
    // a queued fill that never completes: the first list's wait fails, and the kernel, the memory and the context stay
    try std.testing.expect(!Gpu.release(&api, null, &o));
    try std.testing.expectEqualStrings("s", Fake.calls[0..Fake.n]);
    Fake.n = 0;
    Fake.stuck = false;
    try std.testing.expect(Gpu.release(&api, null, &o));
    // both lists drained, then the kernel, both lists, the memory and the context
    try std.testing.expectEqualStrings("ssdddfd", Fake.calls[0..Fake.n]);
}
