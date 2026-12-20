//! Stepped and solo-chunked prompt fill for `native/xpu_lane.zig` sequence backends.
const std = @import("std");
const lanes = @import("lanes");

pub const vision_start_token: u32 = 248053;

/// Returns the smallest index of `<|vision_start|>` (248053) in `ids`, or `ids.len` if absent.
pub fn firstVisPos(ids: []const u32) usize {
    return std.mem.indexOfScalar(u32, ids, vision_start_token) orelse ids.len;
}

/// True when a saved snapshot at `snap_at` can be restored for a prompt of length `ids_len`
/// with its first vision token at `first_vis` (for text-only prompts, `first_vis == ids_len`).
pub fn snapEligible(snap_at: usize, ids_len: usize, first_vis: usize) bool {
    return snap_at < ids_len and snap_at <= first_vis;
}

pub fn Prompt(comptime Self: type, comptime S: type) type {
    return struct {
        const has_solo = @hasDecl(S, "soloRows");

        pub fn open(self: *Self, s: *lanes.Stream, ids: []const u32) !*Self.Lane {
            const e = self.e;
            if (ids.len == 0 or ids.len + s.max_new + 1 > e.max_len) return error.PromptTooLong;
            const gop = try self.lane_of.getOrPut(self.gpa, s);
            if (gop.found_existing) self.dropSeq(gop.value_ptr.seq);
            const own = self.own_free;
            gop.value_ptr.* = .{ .seq = if (own) &e.own else e.newSeq() catch |err| {
                self.lane_of.removeByPtr(gop.key_ptr);
                return err;
            } };
            if (own) self.own_free = false;
            const l = gop.value_ptr;
            e.bind(l.seq);
            if (comptime @hasDecl(S.Engine, "clearMedia")) e.clearMedia(l.seq);
            s.cached = 0;
            var at: usize = 0;
            const first_vis = if (s.images.len > 0) firstVisPos(ids) else ids.len;
            if (s.images.len > 0) s.reuse.hook = null;
            if (s.reuse.saved) |saved| {
                const snap: *S.Engine.Snapshot = @ptrCast(@alignCast(saved));
                if (snapEligible(snap.at, ids.len, first_vis)) {
                    try e.snapRestore(snap);
                    at = snap.at;
                    s.cached = snap.at;
                } else s.reuse_failed = true;
            }
            if (at == 0) try e.reset();
            if (comptime @hasDecl(S.Engine, "attachMedia")) {
                if (s.images.len > 0) try e.attachMedia(ids, s.images);
            }
            l.filled = at;
            s.fill_at.store(@intCast(at), .release);
            return l;
        }

        pub fn step(self: *Self, s: *lanes.Stream, l: *Self.Lane, max_rows_cap: u32) !bool {
            const ids = s.prompt();
            const at = l.filled orelse return true;
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(at));
                return error.Cancelled;
            }
            if (self.stopped()) return error.ShuttingDown;
            const e = self.e;
            e.bind(l.seq);
            const busy: usize = S.promptRows(e);
            const solo: usize = if (comptime has_solo) S.soloRows(e) else busy;
            var rows = lanes.solo_chunk.passRows(&self.lane_of, s, "filled", solo, busy);
            if (max_rows_cap > 0) rows = @min(rows, max_rows_cap);
            var stop = @min(ids.len, at + @max(rows, 1));
            for (s.chunks) |c| if (c > at and c < stop) {
                stop = c;
                break;
            };
            for (s.reuse.marks) |m| if (m > at and m < stop) {
                stop = m;
                break;
            };
            try e.prefillSpan(ids, at, stop, @intCast(stop - at));
            s.fill_at.store(@intCast(stop), .release);
            const last = stop == ids.len;
            l.filled = if (last) null else stop;
            if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
            if (last) {
                if (s.isCancelled()) return error.Cancelled;
                var first: [1]u32 = undefined;
                try self.drawRows(0, 1, s.sampling, &.{ids.len}, &first);
                l.first_handle = self.take(first[0]);
            }
            return last;
        }

        pub fn cancel(self: *Self, s: *lanes.Stream) void {
            if (self.lane_of.getPtr(s)) |l| if (l.filled) |at| s.keepInterruptedPrefill(@intCast(at));
        }
    };
}

test "firstVisPos and snapEligible for multimodal text-prefix cache reuse" {
    const text_only = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectEqual(@as(usize, 4), firstVisPos(&text_only));
    try std.testing.expect(snapEligible(3, text_only.len, firstVisPos(&text_only)));
    try std.testing.expect(!snapEligible(4, text_only.len, firstVisPos(&text_only)));

    const with_vis = [_]u32{ 10, 20, 30, vision_start_token, 40, 50, vision_start_token, 60 };
    const fv = firstVisPos(&with_vis);
    try std.testing.expectEqual(@as(usize, 3), fv);
    try std.testing.expect(snapEligible(2, with_vis.len, fv));
    try std.testing.expect(snapEligible(3, with_vis.len, fv));
    try std.testing.expect(!snapEligible(4, with_vis.len, fv));
    try std.testing.expect(!snapEligible(with_vis.len, with_vis.len, fv));
}
