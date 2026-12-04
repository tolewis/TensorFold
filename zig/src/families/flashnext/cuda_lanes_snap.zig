//! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig), called with the lane namespace's target.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const snap = @import("cuda_snap.zig");
const parts = @import("cuda_batch_state.zig");

/// Minimum free VRAM kept when pre-allocating an in-pass snapshot before prompt-cache eviction runs.
const inpass_headroom: usize = 256 << 20;

/// True when free device memory covers `need` plus headroom so in-pass prepare never triggers cuMemAlloc OOM.
pub fn hasHeadroom(driver: *const cuda.Driver, need: usize) bool {
    var free: usize = 0;
    var total: usize = 0;
    if (driver.api.cuMemGetInfo_v2(&free, &total) != cuda.abi.success) return true;
    return free >= need +| inpass_headroom;
}

/// Marks inside a chunk kept without cutting the pass (TF_FLASHNEXT_KEEP_INPASS=0: cut there), read once at load.
pub fn keepInPass() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_KEEP_INPASS", true) catch true;
}

pub fn Snaps(comptime Cuda: type) type {
    return struct {
        /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
        pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
            if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
            if (to - from == 1) return .{ old[1], ids[to - 1] };
            return old;
        }

        /// The chunk's stop: the first cache mark in [at, stop0) it cannot keep on the way; kept ones into `marks`.
        pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
            var n: usize = 0;
            const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
            const inpass = forms.in_pass and self.ranks == null and !self.host_snaps and l.seq.media == null and forms.gdn_fused;
            for (s.reuse.marks) |m| if (m > at and m < stop0) {
                if (inpass and n < parts.max_marks) {
                    const need = snap.bytesMode(m, headDraft(self, l) != null, l.seq.heads, l.seq.kv8);
                    if (hasHeadroom(self.engine.driver, need)) {
                        if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), headDraft(self, l) != null, l.seq.heads, l.seq.kv8)) |p| {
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

        /// After the pass: each kept state finished (its attention rows), then offered to the cache (save takes it).
        pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
            for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, headDraft(self, l), p.?);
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

        fn headDraft(self: *const Cuda, l: anytype) ?*@import("cuda_mtp.zig").Draft {
            return if (self.head != null and l.draft != null) &l.draft.? else null;
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            return snap.bytesMode(at, of(ptr).head != null, of(ptr).engine.heads, of(ptr).engine.kv8);
        }

        /// The owner stream's state, its prompt pass standing at `at` (a drafting stream's with the head's rows).
        pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
            for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                p.* = null;
                return x;
            };
            if (l.seq.fed != at) return error.NotAtMark;
            // pending DeltaNet rows into the states first: a snapshot holds them as they stand
            if (l.draft) |*d| try self.ops().flushLate(&l.seq, d);
            if (self.ranks) |r| return try r.save(&l.seq, headDraft(self, l));
            if (self.host_snaps) return try snap.saveHost(self.gpa, self.engine.driver, self.stream, &l.seq, headDraft(self, l));
            return try snap.save(self.gpa, self.engine.driver, self.stream, &l.seq, headDraft(self, l));
        }

        /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
        pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize) !void {
            const saved = s.reuse.saved orelse return;
            const kept: *snap.Snap = @ptrCast(@alignCast(saved));
            if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                s.reuse_failed = true;
            } else if (if (self.ranks) |r| r.restore(&l.seq, headDraft(self, l), kept) else snap.restore(self.stream, &l.seq, headDraft(self, l), kept)) |_| {
                l.filled = kept.at;
                s.cached = @intCast(kept.at);
            } else |err| switch (err) {
                error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                else => return err,
            }
        }

        pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            if (self.ranks) |r| return r.restore(&l.seq, headDraft(self, l), @ptrCast(@alignCast(saved)));
            try snap.restore(self.stream, &l.seq, headDraft(self, l), @ptrCast(@alignCast(saved)));
        }

        pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
            const self = of(ptr);
            if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
            snap.drop(self.gpa, self.stream, @ptrCast(@alignCast(saved)));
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
    try std.testing.expect(!hasHeadroom(&d, 1100 << 20)); // 1100 + 256 > 1200 MiB
    try std.testing.expect(hasHeadroom(&d, 900 << 20)); // 900 + 256 <= 1200 MiB
    Mock.rc = 1; // driver query failure falls back to trying prepare as before
    try std.testing.expect(hasHeadroom(&d, 2000 << 20));
}
