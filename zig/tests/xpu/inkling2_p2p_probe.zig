//! WP-2C: a standalone peer-to-peer probe for the XPU pair. It opens device 0 and device 1 of this host, makes a 4 KiB
//! device buffer on device 1, exports it with zeMemGetIpcHandle, opens that handle on device 0 with zeMemOpenIpcHandle,
//! and launches a one-line write kernel on device 0 whose argument is the peer IPC pointer. The result of the open and
//! of the launch are printed as exact ze_result_t values. It exits 0 either way: a refused peer mapping is a finding,
//! not a failure. Build: `zig build xpu-inkling2-tests` (tf-xpu-p2p-probe in zig-out/bin).
const std = @import("std");
const xpu = @import("xpu");
const ze = xpu.ze;
const image = @import("p2p_probe_image");

const IpcHandle = extern struct { data: [64]u8 };
const GetIpc = *const fn (ze.H, *const anyopaque, *IpcHandle) callconv(.c) u32;
const OpenIpc = *const fn (ze.H, ze.H, IpcHandle, u32, *?*anyopaque) callconv(.c) u32;

const success: u32 = 0;
const invalid_argument: u32 = 0x70000003;

fn name(r: u32) []const u8 {
    return switch (r) {
        success => "SUCCESS",
        invalid_argument => "INVALID_ARGUMENT",
        0x70000001 => "DEVICE_LOST",
        0x70000002 => "OUT_OF_DEVICE_MEMORY",
        0x70000006 => "DEVICE_REQUIRES_RESET",
        0x78000001 => "UNINITIALIZED",
        else => "OTHER",
    };
}

pub fn main(init: std.process.Init) !void {
    _ = init;
    var drv = xpu.Driver.open() catch {
        std.debug.print("p2p probe: skipped, no Level Zero loader\n", .{});
        return;
    };
    defer drv.close();
    var all: [xpu.context.max_devices]xpu.context.Entry = undefined;
    const list = xpu.context.enumerate(&drv, &all) catch |e| {
        std.debug.print("p2p probe: no devices ({s})\n", .{@errorName(e)});
        return;
    };
    if (list.len < 2) {
        std.debug.print("p2p probe: {d} device(s), need 2\n", .{list.len});
        return;
    }
    var ctx1 = try xpu.Context.init(&drv, 1);
    defer ctx1.deinit();
    var ctx0 = try xpu.Context.init(&drv, 0);
    defer ctx0.deinit();
    var s1 = try xpu.Stream.init(&ctx1);
    defer s1.deinit();
    var s0 = try xpu.Stream.init(&ctx0);
    defer s0.deinit();

    // 4 KiB on device 1, then the export/import pair. DeviceBuffer, not the runtime: the probe must not trip the
    // runtime's VRAM guard while a model holds the cards.
    var buf = try xpu.DeviceBuffer.alloc(&ctx1, 4096);
    defer buf.free();
    const getipc = drv.lib.lookup(GetIpc, "zeMemGetIpcHandle") orelse {
        std.debug.print("p2p probe: no zeMemGetIpcHandle in the loader\n", .{});
        return;
    };
    const openipc = drv.lib.lookup(OpenIpc, "zeMemOpenIpcHandle") orelse {
        std.debug.print("p2p probe: no zeMemOpenIpcHandle in the loader\n", .{});
        return;
    };
    var handle: IpcHandle = undefined;
    const rget = getipc(ctx1.gpu.context, buf.ptr.?, &handle);
    std.debug.print("p2p probe: zeMemGetIpcHandle 0x{x} ({s})\n", .{ rget, name(rget) });
    if (rget != success) return;
    var peer: ?*anyopaque = null;
    const ropen = openipc(ctx0.gpu.context, ctx0.gpu.device, handle, 0, &peer);
    std.debug.print("p2p probe: zeMemOpenIpcHandle 0x{x} ({s})\n", .{ ropen, name(ropen) });
    if (ropen != success) return;

    // The one-line write kernel on device 0, the peer pointer as its argument.
    var module = try xpu.Module.loadNative(&ctx0, &image.p2p_probe);
    defer module.unload();
    var k = try module.kernel("tf_p2p_probe_write", .{ 1, 1, 1 });
    defer k.deinit();
    try xpu.launch.dispatch(k, s0, .{ 1, 1, 1 }, .{peer});
    try s0.synchronize();
    std.debug.print("p2p probe: launch on device 0 with the device 1 pointer SUCCESS\n", .{});

    // Read the word back through device 1's own memory, to prove the write landed.
    var word: [4]u8 = undefined;
    try buf.download(s1, 0, &word);
    std.debug.print("p2p probe: device 1 word 0x{x}\n", .{std.mem.readInt(u32, &word, .little)});
    drv.check(drv.api.zeMemFree(ctx0.gpu.context, peer), "zeMemFree peer") catch {};
}
