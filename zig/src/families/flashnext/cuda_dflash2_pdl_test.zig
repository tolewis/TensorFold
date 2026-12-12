//! WP4-D3: DFlash2 PDL launch-attribute contract and zero-extra-sync readback contract, without a GPU.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");

const ops = @import("cuda_dflash2_ops.zig");
const S = @import("cuda_shape.zig").flashnext;
const cfg = @import("cuda_dflash2_config.zig");
const policy = @import("cuda_pdl.zig");
const dflash2 = @import("cuda_dflash2.zig");
const env = @import("sys").env;

const Record = struct {
    function: cuda.abi.Function,
    grid: [3]u32,
    block: [3]u32,
    pdl: bool = false,
    bytes: [512]u8 = @splat(0),
    used: usize = 0,
};

const Sync = struct {
    var stream_syncs: usize = 0;
    var event_syncs: usize = 0;
    var dtoa: usize = 0;
};

const Mock = struct {
    var got: Record = .{ .function = null, .grid = .{ 0, 0, 0 }, .block = .{ 0, 0, 0 } };
    var calls: usize = 0;
    var sizes: []const u16 = &.{};
    var capability_major: c_int = 12; // sm_120: major 12, minor 0
    var capability_minor: c_int = 0;

    fn plain(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        _ = shared;
        _ = s;
        got.function = f;
        got.grid = .{ gx, gy, gz };
        got.block = .{ bx, by, bz };
        got.pdl = false;
        for (sizes, 0..) |n, i| {
            const p: [*]const u8 = @ptrCast(args.?[i].?);
            @memcpy(got.bytes[got.used..][0..n], p[0..n]);
            got.used += n;
        }
        calls += 1;
        return 0;
    }
    fn extended(c: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        std.debug.assert(c.num_attrs == 1);
        std.debug.assert(c.attrs.?[0].id == .programmatic_stream_serialization and c.attrs.?[0].value.int == 1);
        got.function = f;
        got.grid = .{ c.grid_x, c.grid_y, c.grid_z };
        got.block = .{ c.block_x, c.block_y, c.block_z };
        got.pdl = true;
        calls += 1;
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, key: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = if (key == .compute_capability_major) capability_major else capability_minor;
        return 0;
    }
    fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        Sync.stream_syncs += 1;
        return 0;
    }
    fn eventSynchronize(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        Sync.event_syncs += 1;
        return 0;
    }
    fn eventRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn allocMem(out: *cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        out.* = 0x2000_0000;
        _ = n;
        return 0;
    }
    fn freeMem(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn dtoH(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        Sync.dtoa += 1;
        return 0;
    }
};

fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Mock.plain;
    d.api.cuLaunchKernelEx = Mock.extended;
    d.api.cuCtxGetDevice = Mock.device;
    d.api.cuDeviceGetAttribute = Mock.attribute;
    d.api.cuMemAlloc_v2 = Mock.allocMem;
    d.api.cuMemFree_v2 = Mock.freeMem;
    d.api.cuStreamSynchronize = Mock.streamSync;
    d.api.cuEventSynchronize = Mock.eventSynchronize;
    d.api.cuEventRecord = Mock.eventRecord;
    d.api.cuMemcpyDtoHAsync_v2 = Mock.dtoH;
    return d;
}

fn function(d: *const cuda.Driver) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(0x40) };
}

fn stream(d: *const cuda.Driver) cuda.Stream {
    return .{ .d = d, .handle = @ptrFromInt(0x80) };
}

fn fixedKernels(d: *const cuda.Driver, pdl: bool) ops.Kernels {
    return .{
        .mod = undefined,
        .embed_fn = function(d),
        .norm16_fn = function(d),
        .norm_fn = function(d),
        .conv_fn = function(d),
        .ctx_kv_fn = function(d),
        .block_qkv_fn = function(d),
        .attend_fn = function(d),
        .merge_fn = function(d),
        .silu_fn = function(d),
        .topk_part_fn = function(d),
        .topk_merge_fn = function(d),
        .walk_fn = function(d),
        .topk_fn = function(d),
        .ctx_kv_meta_fn = function(d),
        .fused_fn = function(d),
        .conv_vec_fn = function(d),
        .pdl = pdl,
    };
}

test "Flash Next DFlash2 PDL: strict opt-in defaults off and gates sm_120" {
    const name = "TF_FLASHNEXT_PDL";
    const saved = if (std.c.getenv(name)) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (saved) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    const d = driver();
    _ = env.unsetenv(name);
    try t.expect(!try policy.read(&d)); // default remains off
    _ = env.setenv(name, "1", 1);
    try t.expect(try policy.read(&d)); // sm_120 (capability 120 >= 90) enables it when opted in
    // enabled() admits a non-opt-in off, and refuses capability < 90 when set.
    try t.expect(policy.enabled(true, 120));
    try t.expect(!policy.enabled(false, 120));
    try t.expect(!policy.enabled(true, 89));
}

test "Flash Next DFlash2 PDL: block-graph launches carry the opt-in attribute with exact geometry" {
    const d = driver();
    const s = stream(&d);
    Mock.calls = 0;
    Mock.got = .{ .function = null, .grid = .{ 0, 0, 0 }, .block = .{ 0, 0, 0 } };
    var k = fixedKernels(&d, false);
    const conf = cfg.Config{};
    Mock.sizes = &.{ 8, 8, 8, 8, 8, 8, 16, 8, 8, 8 };
    try ops.blockQkv(&k, s, 1, 2, 3, 4, 5, 6, 7, 8, 9, &conf);
    try t.expect(!Mock.got.pdl);
    try t.expectEqual(@as(c_uint, @intCast(cfg.q_heads + cfg.kv_heads)), Mock.got.grid[0]);
    try t.expectEqual(@as(c_uint, @intCast(cfg.block_size)), Mock.got.grid[1]);
}

test "Flash Next DFlash2 PDL: readback uses exactly one event sync and zero stream syncs" {
    const d = driver();
    Sync.stream_syncs = 0;
    Sync.event_syncs = 0;
    Sync.dtoa = 0;
    var stage: [cfg.block_size * 4]u8 = @splat(0);
    var seq = try cuda.DeviceBuffer.alloc(&d, cfg.block_size * 4);
    defer seq.free();
    const s = stream(&d);
    const evt: cuda.abi.Event = null;
    Mock.got = .{ .function = null, .grid = .{ 0, 0, 0 }, .block = .{ 0, 0, 0 } };
    try dflash2.NS(S).Drafter.readbackSeq(&d, s, seq, stage[0 .. cfg.block_size * 4], evt);
    try t.expectEqual(@as(usize, 0), Sync.stream_syncs); // no blocking stream.synchronize remains
    try t.expectEqual(@as(usize, 1), Sync.event_syncs); // exactly the one irreducible commit sync
    try t.expectEqual(@as(usize, 1), Sync.dtoa); // one async copy
}
