const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig).
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const snap = @import("cuda_snap.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const host_cache = @import("cuda_host_cache.zig");

        fn dflashRegions(dl: anytype) [2 * @typeInfo(@TypeOf(dl.k)).array.len]host_cache.Region {
            var out: [2 * @typeInfo(@TypeOf(dl.k)).array.len]host_cache.Region = undefined;
            for (dl.k, dl.v, 0..) |k, v, i| {
                out[2 * i] = .{ .dev_ptr = k.ptr, .bytes = k.len, .mutable = true };
                out[2 * i + 1] = .{ .dev_ptr = v.ptr, .bytes = v.len, .mutable = true };
            }
            return out;
        }

        /// Minimum free VRAM kept when pre-allocating an in-pass snapshot before prompt-cache eviction runs.
        const inpass_headroom: usize = 256 << 20;

        /// True when free device memory covers `need` plus headroom so in-pass prepare never triggers cuMemAlloc OOM.
        pub fn hasHeadroom(driver: *const cuda.Driver, need: usize) bool {
            var free: usize = 0;
            var total: usize = 0;
            if (driver.api.cuMemGetInfo_v2(&free, &total) != cuda.abi.success) return true;
            return free >= need +| inpass_headroom;
        }

        /// Marks inside a chunk kept without cutting the pass, read once.
        pub fn keepInPass() bool {
            return keepInPassSet() orelse true;
        }

        /// TF_FLASHNEXT_KEEP_INPASS as set (null: unset); the startup check refused every malformed value already.
        pub fn keepInPassSet() ?bool {
            return @import("sys").environment.read(?bool, "TF_FLASHNEXT_KEEP_INPASS", null) catch null;
        }

        pub fn Snaps(comptime Cuda: type) type {
            return struct {
                const share = @import("cuda_lanes_share.zig").NS(S).Share(Cuda);

                /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
                pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
                    if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
                    if (to - from == 1) return .{ old[1], ids[to - 1] };
                    return old;
                }

                /// The chunk's stop: the first cache mark it cannot keep on the way.
                pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
                    var n: usize = 0;
                    const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
                    // --loop-adapter and --drafter: in-pass marks hold model slots only; passes cut at marks instead
                    const shared = self.kv.share; // TF_KV_SHARE: states keep in pool pages, never a pass's buffer
                    const inpass = forms.in_pass and self.ranks == null and l.seq.media == null and (forms.gdn_fused or forms.gdn_vsplit) and self.engine.loop == null and self.dflash == null and !shared and !self.host_snaps;
                    for (if (shared) l.shared.marks else s.reuse.marks) |m| if (m > at and m < stop0) {
                        if (inpass and n < parts.max_marks) {
                            const need = snap.bytesMode(m, self.head != null and l.draft != null, l.seq.heads, l.seq.kv8);
                            if (hasHeadroom(self.engine.driver, need)) {
                                if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), self.head != null and l.draft != null, l.seq.heads, l.seq.kv8)) |p| {
                                    l.prepared[n] = p;
                                    marks[n] = .{ .at = m, .base = p.buf.ptr };
                                    n += 1;
                                    continue;
                                } else |_| {} // no room for it now: the pass stops at the mark as before
                            }
                        }
                        return .{ .stop = m, .kept = n };
                    };
                    return .{ .stop = stop0, .kept = n };
                }

                /// The pass stands at `stop`: TF_KV_SHARE's store keeps it at a mark; else the cache's hook does.
                pub fn reached(self: *Cuda, s: *lanes.Stream, l: anytype, stop: usize, last: bool) !void {
                    if (self.kv.share) return share.reached(self, s, l, stop, last);
                    if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
                }

                /// After the pass: each kept state finished, then offered to the cache.
                pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, mtp_d, p.?);
                    try self.stream.synchronize();
                    if (s.reuse.hook) |k| for (marks) |m| k.at(k.ptr, s, @intCast(m.at));
                }

                /// The kept states a chunk prepared that the cache did not take.
                pub fn dropPrepared(self: *Cuda, l: anytype) void {
                    for (&l.prepared) |*p| if (p.*) |x| {
                        snap.drop(self.gpa, self.stream, x);
                        p.* = null;
                    };
                }

                fn of(ptr: *anyopaque) *Cuda {
                    return @ptrCast(@alignCast(ptr));
                }

                pub fn bytes(ptr: *anyopaque, at: u32) u64 {
                    const self = of(ptr);
                    if (self.kv.share) return share.bytes(self);
                    const base = snap.bytesOfMode(at, self.head != null, self.engine.heads, @import("cuda_loop_state.zig").slotsOf(self.engine.loop), self.engine.kv8);
                    return base + if (self.dflash != null) dflash2.ringBytes() else 0;
                }

                /// The owner stream's state, its prompt pass standing at `at`.
                ///
                /// WP4-P5 async token-1: with TF_FLASHNEXT_DEFER_SNAP=1 a prompt shorter than
                /// TF_FLASHNEXT_DEFER_SNAP_MIN tokens refuses its prompt-end save here, before any
                /// slab pin or event records (0 in-flight saves, 0 leaks). Wave 3 spent 1,219.6 MB
                /// over 394 D2H memcpys (105.01 ms) on the full-page save before the first SSE token;
                /// the pool path (saveAsync) already copies mutable regions first, signals
                /// mutable_done_event so compute waits only ~5 ms of GDN state, and streams the
                /// read-only FP8 KV pages on copy_stream overlapped with Token 1 (decode writes
                /// rows >= prompt_len only; positions 0..prompt_len-1 stay read-only).
                pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
                    const self = of(ptr);
                    if (self.kv.share) return try share.save(self, owner orelse return error.NoStream, at);
                    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
                    const flags = host_cache.deferFlags();
                    if (flags.on) if (host_cache.skipShortPrompt(flags.on, s.prompt().len, flags.min_tokens))
                        return error.PromptEndSnapshotDeferred;
                    const l = try self.lane(s);
                    // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
                    for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                        p.* = null;
                        return x;
                    };
                    if (l.seq.fed != at) return error.NotAtMark;
                    // pending DeltaNet rows into the states first: a snapshot holds them as they stand
                    if (l.draft) |*d| {
                        if (self.dflash != null) try dflash2.Drafter.flushLate(self.engine, self.stream, &l.seq, d) else try self.ops().flushLate(&l.seq, d);
                    }
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    if (self.ranks) |r| return try r.save(&l.seq, mtp_d);
                    if (self.dflash != null) if (l.dflash) |*dl| {
                        if (dl.end != at) return error.NotAtMark;
                    };
                    if (self.host_cache) |*hc| {
                        var df_buf: [2 * 5]host_cache.Region = undefined;
                        var df_slice: ?[]const host_cache.Region = null;
                        if (self.dflash != null) if (l.dflash) |*dl| {
                            const rings = dflashRegions(dl);
                            df_buf = rings;
                            df_slice = df_buf[0..rings.len];
                        };
                        const saved = try snap.saveHost(self.gpa, hc, self.stream, &l.seq, mtp_d, df_slice);
                        if (self.dflash != null) if (l.dflash) |*dl| {
                            saved.dflash_from = dl.from;
                            saved.dflash_end = dl.end;
                        };
                        return saved;
                    }
                    const saved = try snap.save(self.gpa, self.engine.driver, self.stream, &l.seq, mtp_d);
                    errdefer snap.drop(self.gpa, self.stream, saved);
                    if (self.dflash != null) if (l.dflash) |*dl| {
                        var buf = try @import("cuda").DeviceBuffer.alloc(self.engine.driver, dflash2.ringBytes());
                        errdefer buf.free();
                        try dl.saveRings(self.stream, buf.ptr);
                        try self.stream.synchronize();
                        saved.dflash_buf = buf;
                        saved.dflash_from = dl.from;
                        saved.dflash_end = dl.end;
                    };
                    return saved;
                }

                /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
                pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize, shared: *const @import("cuda_lanes_share.zig").NS(S).Begun) !void {
                    // TF_KV_SHARE: the store's state, not reuse's
                    if (self.kv.share) return share.resumeAt(self, s, l, shared);
                    const saved = s.reuse.saved orelse return;
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    const has_df_state = kept.dflash_buf != null or kept.host_dflash;
                    if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                        s.reuse_failed = true;
                    } else if (l.dflash != null and (!has_df_state or kept.dflash_end != kept.at)) {
                        s.reuse_failed = true;
                    } else if (kept.host != null) {
                        const hc = &(self.host_cache orelse return error.SnapShape);
                        var df_buf: [2 * 5]host_cache.Region = undefined;
                        var df_slice: ?[]const host_cache.Region = null;
                        if (l.dflash) |*dl| {
                            const rings = dflashRegions(dl);
                            df_buf = rings;
                            df_slice = df_buf[0..rings.len];
                        }
                        if (snap.restoreHost(self.gpa, hc, self.stream, &l.seq, mtp_d, kept, df_slice)) |_| {
                            if (l.dflash) |*dl| {
                                dl.from = kept.dflash_from;
                                dl.end = kept.dflash_end;
                            }
                            l.filled = kept.at;
                            s.cached = @intCast(kept.at);
                        } else |err| switch (err) {
                            error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                            else => return err,
                        }
                    } else if (if (self.ranks) |r| r.restore(&l.seq, mtp_d, kept) else snap.restore(self.stream, &l.seq, mtp_d, kept)) |_| {
                        if (l.dflash) |*dl| {
                            try dl.restoreRings(self.stream, kept.dflash_buf.?.ptr, kept.dflash_from, kept.dflash_end);
                            try self.stream.synchronize();
                        }
                        l.filled = kept.at;
                        s.cached = @intCast(kept.at);
                    } else |err| switch (err) {
                        error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                        else => return err,
                    }
                }

                pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
                    const self = of(ptr);
                    if (self.kv.share) { // TF_KV_SHARE: put in once the lane holds the adopted pages (share.resumeAt)
                        const o: *@import("cuda_lanes_share.zig").NS(S).Owner = @ptrCast(@alignCast(owner orelse return error.NoStream));
                        o.pending = @ptrCast(@alignCast(saved));
                        return;
                    }
                    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
                    const l = try self.lane(s);
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    const has_df_state = kept.dflash_buf != null or kept.host_dflash;
                    if (l.dflash != null and (!has_df_state or kept.dflash_end != kept.at)) return error.NoHeadState;
                    if (self.ranks) |r| return r.restore(&l.seq, mtp_d, kept);
                    if (kept.host != null) {
                        const hc = &(self.host_cache orelse return error.SnapShape);
                        var df_buf: [2 * 5]host_cache.Region = undefined;
                        var df_slice: ?[]const host_cache.Region = null;
                        if (l.dflash) |*dl| {
                            const rings = dflashRegions(dl);
                            df_buf = rings;
                            df_slice = df_buf[0..rings.len];
                        }
                        try snap.restoreHost(self.gpa, hc, self.stream, &l.seq, mtp_d, kept, df_slice);
                        if (l.dflash) |*dl| {
                            dl.from = kept.dflash_from;
                            dl.end = kept.dflash_end;
                        }
                        return;
                    }
                    try snap.restore(self.stream, &l.seq, mtp_d, kept);
                    if (l.dflash) |*dl| {
                        try dl.restoreRings(self.stream, kept.dflash_buf.?.ptr, kept.dflash_from, kept.dflash_end);
                        try self.stream.synchronize();
                    }
                }

                pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
                    const self = of(ptr);
                    if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
                    if (self.kv.share) return share.drop(self, @ptrCast(@alignCast(saved)));
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    snap.dropHost(self.gpa, if (self.host_cache) |*hc| hc else null, self.stream, kept);
                }
            };
        }

        test "hasHeadroom: skips in-pass prepare when free VRAM cannot cover snapshot plus headroom" {
            const Mock = struct {
                var free_bytes: usize = 0;
                var rc: cuda.abi.Result = cuda.abi.success;
                fn memInfo(free: *usize, total: *usize) callconv(.c) cuda.abi.Result {
                    free.* = free_bytes;
                    total.* = 32 << 30;
                    return rc;
                }
            };
            var d: cuda.Driver = undefined;
            d.api.cuMemGetInfo_v2 = Mock.memInfo;
            Mock.rc = cuda.abi.success;
            Mock.free_bytes = 1200 << 20;
            try std.testing.expect(!hasHeadroom(&d, 1100 << 20));
            try std.testing.expect(hasHeadroom(&d, 900 << 20));
            Mock.rc = 1;
            try std.testing.expect(hasHeadroom(&d, 2000 << 20));
        }
    };
}
