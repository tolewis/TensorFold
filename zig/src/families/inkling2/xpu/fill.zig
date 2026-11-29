//! TF_DEV_FILL (a tool, off when unset; xpu/ze.zig and qwen_group/ze.zig hold the switch and the counts): the fill line
//! of a rank, one after the load and one after the first request has ended. Off: no line. Each allocator module has its
//! own counts (rt, memory, xpu.ze, qg.ze, qg.dev): buffers, bytes asked and real bytes filled, device and host.
const std = @import("std");
const xpu = @import("xpu");
const qg = @import("qwen_group");

fn ld(c: *const usize) usize {
    return @atomicLoad(usize, c, .monotonic);
}

fn part(w: *std.Io.Writer, comptime F: type, tot: *[6]usize) !void {
    inline for (F.sites, 0..) |name, i| {
        const dn = ld(&F.dev_n[i]);
        const dr = ld(&F.dev_real[i]);
        const hn = ld(&F.host_n[i]);
        const hr = ld(&F.host_real[i]);
        tot[0] += dn;
        tot[1] += dr;
        tot[2] += hn;
        tot[3] += hr;
        const mx = ld(&F.dev_max[i]);
        const mns = @atomicLoad(u64, &F.dev_max_ns[i], .monotonic);
        tot[4] = @max(tot[4], mx);
        tot[5] = @max(tot[5], mns);
        try w.print("; {s} dev {d} asked {d} real {d} largest {d} longest_ms {d} host {d} asked {d} real {d}", .{ name, dn, ld(&F.dev_req[i]), dr, mx, mns / 1_000_000, hn, ld(&F.host_req[i]), hr });
    }
}

fn line(rank: u32, when: []const u8) void {
    const b = xpu.ze.fill.byte() orelse return;
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var tot: [6]usize = .{ 0, 0, 0, 0, 0, 0 };
    part(&w, xpu.ze.fill, &tot) catch {};
    part(&w, qg.ze.fill, &tot) catch {};
    std.log.info("inkling2: fill r{d} {s}: byte {x:0>2}, device buffers {d} real bytes {d}, host buffers {d} real bytes {d}, largest device fill {d} bytes, longest device fill_ms {d}{s}", .{ rank, when, b, tot[0], tot[1], tot[2], tot[3], tot[4], tot[5] / 1_000_000, w.buffered() });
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
