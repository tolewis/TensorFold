const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Lane admission through the real lane opener with virtual device allocations, without loading CUDA.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const host_cache = @import("cuda_host_cache.zig");
        const fixtures = @import("cuda_lanes_restore_test.zig").NS(S);

        const HostMock = struct {
            var next_handle: usize = 1;
            var d2h: usize = 0;
            var h2d: usize = 0;

            fn streamCreate(out: *cuda.abi.Stream, _: c_uint) callconv(.c) c_int {
                out.* = @ptrFromInt(next_handle);
                next_handle += 1;
                return 0;
            }
            fn streamDestroy(_: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn eventCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) c_int {
                out.* = @ptrFromInt(next_handle);
                next_handle += 1;
                return 0;
            }
            fn eventDestroy(_: cuda.abi.Event) callconv(.c) c_int {
                return 0;
            }
            fn eventRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn eventSync(_: cuda.abi.Event) callconv(.c) c_int {
                return 0;
            }
            fn streamWaitEvent(_: cuda.abi.Stream, _: cuda.abi.Event, _: c_uint) callconv(.c) c_int {
                return 0;
            }
            fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) c_int {
                out.* = @ptrFromInt(0x1000_0000 + next_handle * 0x1000);
                next_handle += 1;
                return 0;
            }
            fn hostFree(_: ?*anyopaque) callconv(.c) c_int {
                return 0;
            }
            fn copyDtoH(_: ?*anyopaque, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                d2h += 1;
                return 0;
            }
            fn copyHtoD(_: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                h2d += 1;
                return 0;
            }
            fn attach(d: *cuda.Driver) void {
                next_handle = 1;
                d2h = 0;
                h2d = 0;
                d.api.cuStreamCreate = streamCreate;
                d.api.cuStreamDestroy_v2 = streamDestroy;
                d.api.cuEventCreate = eventCreate;
                d.api.cuEventDestroy_v2 = eventDestroy;
                d.api.cuEventRecord = eventRecord;
                d.api.cuEventSynchronize = eventSync;
                d.api.cuStreamWaitEvent = streamWaitEvent;
                d.api.cuMemHostAlloc = hostAlloc;
                d.api.cuMemFreeHost = hostFree;
                d.api.cuMemcpyDtoHAsync_v2 = copyDtoH;
                d.api.cuMemcpyHtoDAsync_v2 = copyHtoD;
            }
        };

        /// A drafting backend over a fake driver; `init` in place, since the backend points into it.
        fn Rig(comptime Cuda: type, comptime drop: anytype) type {
            return struct {
                driver: cuda.Driver,
                stream: cuda.Stream,
                engine: prompt.Engine,
                ids: [1]u32,
                head: mtp.Head,
                self: Cuda,

                fn init(r: *@This(), a: std.mem.Allocator) void {
                    r.driver = fixtures.fakeDriver();
                    r.stream = .{ .d = &r.driver, .handle = null };
                    r.engine = undefined;
                    r.engine.gpa = a;
                    r.engine.driver = &r.driver;
                    r.engine.stream = &r.stream;
                    r.engine.eos = 7;
                    r.engine.chunk = 16;
                    r.engine.round_graph = .{};
                    r.engine.heads = .full;
                    r.engine.kv8 = false;
                    r.engine.fp8 = null;
                    r.engine.loop = null;
                    r.engine.carve = null;
                    r.ids = .{1};
                    r.head = undefined;
                    r.head.ids = &r.ids;
                    r.self = undefined;
                    r.self.gpa = a;
                    r.self.context = 1024;
                    r.self.engine = &r.engine;
                    r.self.stream = r.stream;
                    r.self.ranks = null;
                    r.self.head = &r.head;
                    r.self.dflash = null;
                    r.self.lanes = .empty;
                    r.self.parts = .{};
                    r.self.kv = .{};
                    r.self.host_snaps = false;
                    r.self.host_cache = null;
                }

                fn deinit(r: *@This()) void {
                    var it = r.self.lanes.valueIterator();
                    while (it.next()) |lane| drop(&r.self, lane);
                    r.self.lanes.deinit(r.self.gpa);
                }
            };
        }

        fn run(comptime Cuda: type, comptime open: anytype, comptime drop: anytype, count: usize) !void {
            const a = std.testing.allocator;
            var streams: [8]lanes.Stream = undefined;
            var made: usize = 0;
            defer for (streams[0..made]) |*s| s.deinit(a);
            var rig: Rig(Cuda, drop) = undefined;
            rig.init(a);
            defer rig.deinit();
            for (streams[0..count]) |*s| {
                s.* = try lanes.Stream.init(a, .{
                    .id = "drafted",
                    .prompt = &.{ 1, 2, 3 },
                    .max_new = 2,
                    .drafts = true,
                });
                made += 1;
                const lane = try open(&rig.self, s);
                try std.testing.expect(s.drafts);
                try std.testing.expect(lane.draft != null);
                try std.testing.expect(lane.seq.cap >= s.prompt().len + s.max_new + mtp.bufferRows());
            }
            try std.testing.expectEqual(count, rig.self.lanes.count());
            for (streams[0..count]) |*s| {
                try std.testing.expect(s.drafts);
                try std.testing.expect(rig.self.lanes.getPtr(s).?.draft != null);
            }
        }

        /// A warm pass's yield hook, real work waiting from the start, and the keeps its pass offered the cache.
        const Waiting = struct {
            asked: usize = 0,
            kept: usize = 0,
            fn yields(ptr: *anyopaque) bool {
                const w: *Waiting = @ptrCast(@alignCast(ptr));
                w.asked += 1;
                return true;
            }
            fn keep(ptr: *anyopaque, _: *lanes.Stream, _: u32) void {
                const w: *Waiting = @ptrCast(@alignCast(ptr));
                w.kept += 1;
            }
        };

        pub fn Cases(comptime Cuda: type, comptime open: anytype, comptime snaps: anytype, comptime drop: anytype) type {
            return struct {
                test "four concurrent streams all retain MTP draft state" {
                    try run(Cuda, open, drop, 4);
                }

                test "eight concurrent streams all retain MTP draft state" {
                    try run(Cuda, open, drop, 8);
                }

                test "a reply's warm pass that real work waits on steps aside before its first chunk, keeping nothing" {
                    const a = std.testing.allocator;
                    var waiting: Waiting = .{};
                    var s = try lanes.Stream.init(a, .{ .id = "warm", .prompt = &.{ 1, 2, 3 }, .max_new = 0, .drafts = true, .yield_check = .{ .ptr = &waiting, .check = Waiting.yields }, .reuse = .{ .hook = .{ .ptr = &waiting, .at = Waiting.keep } } });
                    defer s.deinit(a);
                    var rig: Rig(Cuda, drop) = undefined;
                    rig.init(a);
                    defer rig.deinit();
                    const be = rig.self.backend();
                    try std.testing.expectEqual(false, be.warm_images);
                    try std.testing.expectError(error.Yielded, be.vtable.prefill(be.ptr, &s));
                    try std.testing.expect(waiting.asked == 1 and waiting.kept == 0); // it stands where it opened: nothing new
                    try std.testing.expectEqual(@as(?usize, 0), rig.self.lanes.getPtr(&s).?.filled); // and no chunk ran
                }

                test "a reply's warm pass with DFlash2 opens KV rings without verify buffers and saves a restorable snapshot" {
                    const a = std.testing.allocator;
                    var rig: Rig(Cuda, drop) = undefined;
                    rig.init(a);
                    defer rig.deinit();
                    HostMock.attach(&rig.driver);
                    var fake_df: dflash2.Drafter = undefined;
                    rig.self.head = null;
                    rig.self.dflash = &fake_df;

                    for ([_]bool{ false, true }) |use_host_cache| {
                        if (use_host_cache) {
                            rig.self.host_snaps = true;
                            rig.self.host_cache = try host_cache.SlabPool.init(&rig.driver, a, 256 << 20);
                        }
                        defer if (use_host_cache) {
                            if (rig.self.host_cache) |*hc| hc.deinit();
                            rig.self.host_cache = null;
                            rig.self.host_snaps = false;
                        };

                        var warm = try lanes.Stream.init(a, .{ .id = "warm-df2", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 0, .drafts = true });
                        defer warm.deinit(a);
                        const wl = try open(&rig.self, &warm);
                        try std.testing.expect(warm.drafts);
                        try std.testing.expect(wl.draft == null); // max_new == 0 skips unused verify/rollback buffers
                        try std.testing.expect(wl.dflash != null); // must track DFlash2 KV rings for snapshots
                        try std.testing.expectEqual(@as(usize, 5), wl.seq.cap);

                        // Simulate prefill advancing seq and DFlash2 rings to mark at=4, then snapshot save.
                        wl.seq.fed = 4;
                        wl.dflash.?.from = 0;
                        wl.dflash.?.end = 4;
                        const saved = try snaps.save(&rig.self, &warm, 4);
                        defer snaps.drop(&rig.self, saved);

                        // Foreground drafted stream resumes from the warm-pass snapshot without RestoreRejected.
                        var fg = try lanes.Stream.init(a, .{
                            .id = "fg-df2",
                            .prompt = &.{ 1, 2, 3, 4, 5 },
                            .max_new = 4,
                            .drafts = true,
                            .reuse = .{ .saved = saved, .at = 4 },
                        });
                        defer fg.deinit(a);
                        const fl = try open(&rig.self, &fg);
                        try std.testing.expect(!fg.reuse_failed);
                        try std.testing.expectEqual(@as(u32, 4), fg.cached);
                        try std.testing.expectEqual(@as(?usize, 4), fl.filled);
                        try std.testing.expect(fl.draft != null);
                        try std.testing.expect(fl.dflash != null);
                        try std.testing.expectEqual(@as(u64, 0), fl.dflash.?.from);
                        try std.testing.expectEqual(@as(u64, 4), fl.dflash.?.end);
                        if (use_host_cache) {
                            try std.testing.expect(HostMock.d2h > 0 and HostMock.h2d > 0);
                        }
                        if (rig.self.lanes.fetchRemove(&warm)) |kv| {
                            var l = kv.value;
                            drop(&rig.self, &l);
                        }
                        if (rig.self.lanes.fetchRemove(&fg)) |kv| {
                            var l = kv.value;
                            drop(&rig.self, &l);
                        }
                    }

                    // Negative control: a stream with drafts=false saves no DFlash2 state and is refused by a drafted foreground stream.
                    var nodraft = try lanes.Stream.init(a, .{ .id = "nodraft", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 0, .drafts = false });
                    defer nodraft.deinit(a);
                    const nl = try open(&rig.self, &nodraft);
                    try std.testing.expect(nl.dflash == null);
                    nl.seq.fed = 4;
                    const bad = try snaps.save(&rig.self, &nodraft, 4);
                    defer snaps.drop(&rig.self, bad);
                    var fg_rej = try lanes.Stream.init(a, .{
                        .id = "fg-rej",
                        .prompt = &.{ 1, 2, 3, 4, 5 },
                        .max_new = 4,
                        .drafts = true,
                        .reuse = .{ .saved = bad, .at = 4 },
                    });
                    defer fg_rej.deinit(a);
                    _ = try open(&rig.self, &fg_rej);
                    try std.testing.expect(fg_rej.reuse_failed);
                    try std.testing.expectEqual(@as(u32, 0), fg_rej.cached);
                }
            };
        }
    };
}
