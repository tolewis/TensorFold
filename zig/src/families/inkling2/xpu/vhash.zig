//! Tools for the TP 2 start-to-start bisect, both off by default.
//! TF_TP_LOADHASH (T1): =1 after the load of each rank and before the first request, =2 late: nothing between the load
//! and the first request, the lines come once after the first request has ended (rank 0 at its stream release, rank 1
//! in its release action). One `LH` log line for each weight
//! tensor (the Weights struct by field name, the head slice and the embed table among them; a pinned host tensor is read
//! on the host) and for each buffer of `Model.owned` that no named tensor starts at: rank, name, bytes, Wyhash. Then one
//! `LH r<rank> done` line with the count, the bytes and the seconds it took.
//! TF_TP_VHASH=<n> (T2): for the first n forward calls of the process (prompt chunks and decode forwards, counted the
//! same way on each rank), a `VH` line after each layer visit with the hash of the rank's row buffer, and an `XH` line
//! at each exchange with the hash of the partial before and after the all-reduce (and of the head slice at the pull).
//! Each hash syncs the queue, so the tool changes the timing of what it reads.
const std = @import("std");
const xpu = @import("xpu");
const model_mod = @import("model.zig");
const experts = @import("experts.zig");
const rt = xpu.rt;

const chunk: usize = 64 << 20;
var host_buf: ?rt.Buffer = null;

fn hostChunk(r: *rt.Runtime) ![]u8 {
    if (host_buf == null) host_buf = try r.allocHost(chunk);
    const p: [*]u8 = @ptrCast(host_buf.?.ptr.?);
    return p[0..chunk];
}

/// Wyhash of `bytes` device bytes at `ptr`, read in 64 MiB pieces after the queue drains.
pub fn deviceHash(r: *rt.Runtime, ptr: *anyopaque, bytes: usize) !u64 {
    const h = try hostChunk(r);
    try r.sync();
    var w = std.hash.Wyhash.init(0);
    var off: usize = 0;
    while (off < bytes) {
        const n = @min(chunk, bytes - off);
        try r.download(h[0..n], .{ .rt = r, .ptr = @ptrFromInt(@intFromPtr(ptr) + off), .len = n });
        try r.sync();
        w.update(h[0..n]);
        off += n;
    }
    return w.final();
}

fn nowS() f64 {
    return @as(f64, @floatFromInt(xpu.profile.nowNs())) * 1e-9;
}

const Walk = struct {
    r: *rt.Runtime,
    rank: u32,
    count: usize = 0,
    bytes: usize = 0,
    starts: std.ArrayList(usize) = .empty,
    gpa: std.mem.Allocator,

    fn tensor(w: *Walk, name: []const u8, t: model_mod.Tensor) anyerror!void {
        const ptr = t.buf.ptr orelse {
            std.log.info("LH r{d} {s} empty", .{ w.rank, name });
            return;
        };
        if (t.bytes == 0) return;
        const h = if (t.host) blk: {
            const p: [*]const u8 = @ptrCast(ptr);
            break :blk std.hash.Wyhash.hash(0, p[0..t.bytes]);
        } else try deviceHash(w.r, ptr, t.bytes);
        std.log.info("LH r{d} {s} bytes {d} {s} hash {x:0>16}", .{ w.rank, name, t.bytes, if (t.host) "host" else "device", h });
        try w.starts.append(w.gpa, @intFromPtr(ptr));
        w.count += 1;
        w.bytes += t.bytes;
    }

    fn walk(w: *Walk, comptime T: type, v: *const T, name: []const u8) anyerror!void {
        if (T == model_mod.Tensor) return w.tensor(name, v.*);
        var b: [192]u8 = undefined;
        switch (@typeInfo(T)) {
            .optional => |o| if (v.*) |x| try w.walk(o.child, &x, name),
            .array => |a| for (v, 0..) |*x, i| {
                const n = std.fmt.bufPrint(&b, "{s}[{d}]", .{ name, i }) catch name;
                try w.walk(a.child, x, n);
            },
            .@"struct" => |s| inline for (s.field_names, s.field_types) |fname, ftype| {
                const n = std.fmt.bufPrint(&b, "{s}.{s}", .{ name, fname }) catch name;
                try w.walk(ftype, &@field(v.*, fname), n);
            },
            .@"union" => switch (v.*) {
                inline else => |x, tag| {
                    const n = std.fmt.bufPrint(&b, "{s}.{s}", .{ name, @tagName(tag) }) catch name;
                    try w.walk(@TypeOf(x), &x, n);
                },
            },
            else => {},
        }
    }
};

/// 0 off, 1 at the load, 2 after the first request.
fn loadMode() u8 {
    const z = std.c.getenv("TF_TP_LOADHASH") orelse return 0;
    return if (std.mem.eql(u8, std.mem.span(z), "2")) 2 else 1;
}

/// T1 at the load (TF_TP_LOADHASH=1).
pub fn loadHash(m: *const model_mod.Model, rank: u32) void {
    if (loadMode() == 1) hashAll(m, rank);
}

var late_done = false;
/// T1 late (TF_TP_LOADHASH=2): once, after the first request of the process has ended.
pub fn loadHashLate(m: *const model_mod.Model, rank: u32) void {
    if (late_done or loadMode() != 2) return;
    late_done = true;
    std.log.info("LH r{d} late: after the first request", .{rank});
    hashAll(m, rank);
}

/// Logs and goes on if a hash fails: a tool must not stop the start.
fn hashAll(m: *const model_mod.Model, rank: u32) void {
    const t0 = nowS();
    var w: Walk = .{ .r = m.r, .rank = rank, .gpa = m.gpa };
    defer w.starts.deinit(m.gpa);
    w.walk(model_mod.Weights, &m.weights, "weights") catch |e| {
        std.log.err("LH r{d} stopped ({s})", .{ rank, @errorName(e) });
        return;
    };
    var extra: usize = 0;
    for (m.owned.items, 0..) |b, i| {
        const p = b.ptr orelse continue;
        if (std.mem.indexOfScalar(usize, w.starts.items, @intFromPtr(p)) != null) continue;
        const h = if (b.host) blk: {
            const q: [*]const u8 = @ptrCast(p);
            break :blk std.hash.Wyhash.hash(0, q[0..b.len]);
        } else deviceHash(m.r, p, b.len) catch |e| {
            std.log.err("LH r{d} owned[{d}] ({s})", .{ rank, i, @errorName(e) });
            continue;
        };
        std.log.info("LH r{d} owned[{d}] bytes {d} {s} hash {x:0>16}", .{ rank, i, b.len, if (b.host) "host" else "device", h });
        extra += 1;
        w.bytes += b.len;
    }
    // The one device buffer that lives for the process outside Model.owned and that no request writes: the routed-expert
    // fault word (experts.armFault, 4 bytes, a kernel writes it only on a fault). Not counted in the done line.
    if (experts.faultHits()) |p| {
        if (deviceHash(m.r, p, 4)) |h| {
            std.log.info("LH r{d} fault_word bytes 4 device hash {x:0>16}", .{ rank, h });
        } else |e| std.log.err("LH r{d} fault_word ({s})", .{ rank, @errorName(e) });
    } else std.log.info("LH r{d} fault_word not armed", .{rank});
    std.log.info("LH r{d} done: {d} tensors, {d} other owned buffers, {d} bytes, {d:.3} s", .{ rank, w.count, extra, w.bytes, nowS() - t0 });
}

var vh_read = false;
var vh_limit: u32 = 0;
var vh_calls: u32 = 0;
/// The forward call being hashed, or null.
pub var cur: ?u32 = null;
var ex_i: u32 = 0;

/// T2: a forward call starts (a prompt chunk or a decode forward).
pub fn begin() void {
    if (!vh_read) {
        vh_read = true;
        if (std.c.getenv("TF_TP_VHASH")) |z| vh_limit = std.fmt.parseInt(u32, std.mem.span(z), 10) catch 0;
    }
    if (vh_limit == 0) return;
    cur = if (vh_calls < vh_limit) vh_calls else null;
    vh_calls += 1;
    ex_i = 0;
}

pub fn end() void {
    cur = null;
}

/// T2: the rank's row after visit `visit` (`bytes` from `ptr`).
pub fn row(r: *rt.Runtime, rank: u32, visit: usize, rows: usize, ptr: ?*anyopaque, bytes: usize) void {
    const c = cur orelse return;
    const p = ptr orelse return;
    const h = deviceHash(r, p, bytes) catch |e| {
        std.log.err("VH c{d} v{d} r{d} ({s})", .{ c, visit, rank, @errorName(e) });
        return;
    };
    std.log.info("VH c{d} v{d} r{d} rows {d} bytes {d} hash {x:0>16}", .{ c, visit, rank, rows, bytes, h });
}

/// T2: one side of an exchange. `when` is "in" or "out"; the index counts the exchanges of the call.
pub fn exchange(r: *rt.Runtime, rank: u32, what: []const u8, when: []const u8, ptr: ?*anyopaque, bytes: usize) void {
    const c = cur orelse return;
    const p = ptr orelse return;
    const h = deviceHash(r, p, bytes) catch |e| {
        std.log.err("XH c{d} x{d} r{d} ({s})", .{ c, ex_i, rank, @errorName(e) });
        return;
    };
    std.log.info("XH c{d} x{d} r{d} {s} {s} bytes {d} hash {x:0>16}", .{ c, ex_i, rank, what, when, bytes, h });
    if (std.mem.eql(u8, when, "out")) ex_i += 1;
}
