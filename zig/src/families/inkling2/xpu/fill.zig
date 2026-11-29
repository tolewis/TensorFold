//! TF_DEV_FILL (a tool, off when unset; xpu/ze.zig and qwen_group/ze.zig hold the switch): the fill line of a rank,
//! one after the load and one after the first request has ended. Off: no line.
const std = @import("std");
const xpu = @import("xpu");
const qg = @import("qwen_group");

fn line(rank: u32, when: []const u8) void {
    const b = xpu.ze.fill.byte() orelse return;
    const a = xpu.ze.fill;
    const q = qg.ze.fill;
    std.log.info("inkling2: fill r{d} {s}: byte {x:0>2}, device buffers {d} bytes {d}, host buffers {d} bytes {d} (xpu device {d} bytes {d} host {d} bytes {d}, qwen_group device {d} bytes {d} host {d} bytes {d})", .{
        rank,                                                                               when,                                                                                                                b,
        @atomicLoad(usize, &a.dev_n, .monotonic) + @atomicLoad(usize, &q.dev_n, .monotonic), @atomicLoad(usize, &a.dev_bytes, .monotonic) + @atomicLoad(usize, &q.dev_bytes, .monotonic),
        @atomicLoad(usize, &a.host_n, .monotonic) + @atomicLoad(usize, &q.host_n, .monotonic), @atomicLoad(usize, &a.host_bytes, .monotonic) + @atomicLoad(usize, &q.host_bytes, .monotonic),
        @atomicLoad(usize, &a.dev_n, .monotonic),                                            @atomicLoad(usize, &a.dev_bytes, .monotonic),
        @atomicLoad(usize, &a.host_n, .monotonic),                                           @atomicLoad(usize, &a.host_bytes, .monotonic),
        @atomicLoad(usize, &q.dev_n, .monotonic),                                            @atomicLoad(usize, &q.dev_bytes, .monotonic),
        @atomicLoad(usize, &q.host_n, .monotonic),                                           @atomicLoad(usize, &q.host_bytes, .monotonic),
    });
}

/// After the load of the rank.
pub fn loaded(rank: u32) void {
    line(rank, "after the load");
}

var late_done = false;
/// Once, after the first request of the process has ended (rank 0 at the stream release, rank 1 in its release action).
pub fn released(rank: u32) void {
    if (late_done) return;
    late_done = true;
    line(rank, "after the first request");
}
