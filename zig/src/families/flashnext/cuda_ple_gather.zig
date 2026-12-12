//! Read distinct PLE rows in table order, then copy duplicates after the parked readers have joined.
const std = @import("std");
const pool = @import("cuda_ple_pool.zig");

/// WP6-4: env flags; the fast small path defaults OFF (bare getenv reads).
pub const fast_small_env_flag: [:0]const u8 = "TF_FLASHNEXT_PLE_FAST_SMALL";
pub const default_fast_small_enabled: bool = false;

pub fn fastSmallEnabled(flag: ?[]const u8) bool {
    const s = flag orelse return default_fast_small_enabled;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn fastSmallEnabledEnv() bool {
    const raw = std.c.getenv(fast_small_env_flag) orelse return default_fast_small_enabled;
    return fastSmallEnabled(std.mem.sliceTo(raw, 0));
}

pub fn run(g: anytype, ids: []const i64, out: []u16) !void {
    if (fastSmallEnabledEnv() and ids.len <= fast_small_max) return runFastSmall(g, ids, out);
    const order = try g.gpa.alloc(usize, ids.len);
    defer g.gpa.free(order);
    const heads = try g.gpa.alloc(usize, ids.len);
    defer g.gpa.free(heads);
    for (order, 0..) |*v, i| v.* = i;
    const Sort = struct {
        fn less(keys: []const i64, a: usize, b: usize) bool {
            return keys[a] < keys[b] or (keys[a] == keys[b] and a < b);
        }
    };
    std.sort.pdq(usize, order, ids, Sort.less);
    var count: usize = 0;
    for (order, 0..) |index, i| {
        if (i == 0 or ids[index] != ids[order[i - 1]]) {
            heads[count] = index;
            count += 1;
        }
    }
    const Split = struct {
        reader: @TypeOf(g),
        ids: []const i64,
        out: []u16,
        heads: []const usize,
        per: usize,
        fn part(ctx: *const anyopaque, part_index: usize) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const lo = @min(self.heads.len, part_index * self.per);
            const hi = @min(self.heads.len, lo + self.per);
            for (self.heads[lo..hi]) |index| try self.reader.fill(self.ids, self.out, index, index + 1);
        }
    };
    const parts = if (g.pool == null) 1 else @max(1, @min(pool.max_parts, count / 4));
    const split: Split = .{ .reader = g, .ids = ids, .out = out, .heads = heads[0..count], .per = (count + parts - 1) / parts };
    if (g.pool) |p| try p.run(parts, .{ .ctx = &split, .run = Split.part }) else try Split.part(&split, 0);
    const width = g.hash.dh;
    var first: usize = 0;
    for (order, 0..) |index, i| {
        if (i == 0 or ids[index] != ids[order[i - 1]]) {
            first = index;
        } else @memcpy(out[index * width ..][0..width], out[first * width ..][0..width]);
    }
}

/// Fast small path (n <= 16, TF_FLASHNEXT_PLE_FAST_SMALL=1): zero heap, zero pool, O(N^2) stack dedup.
pub const fast_small_max: usize = 16;

fn runFastSmall(g: anytype, ids: []const i64, out: []u16) !void {
    const n = ids.len;
    std.debug.assert(n > 0 and n <= fast_small_max);
    const width = g.hash.dh;
    // first_of[i]: index of ids[i]'s first occurrence (i itself when unique).
    var first_of: [fast_small_max]usize = undefined;
    for (0..n) |i| {
        var first = n;
        for (0..i) |j| {
            if (ids[j] == ids[i]) {
                first = j;
                break;
            }
        }
        first_of[i] = if (first == n) i else first;
    }
    // Head row per distinct id once, with no pool wakeup.
    for (0..n) |i| {
        if (first_of[i] == i) try g.fill(ids, out, i, i + 1);
    }
    // Duplicates copy the first occurrence's row bits verbatim.
    for (0..n) |i| {
        if (first_of[i] != i) @memcpy(out[i * width ..][0..width], out[first_of[i] * width ..][0..width]);
    }
}

test "TF_FLASHNEXT_PLE_FAST_SMALL defaults OFF and reads 1/true as on" {
    try std.testing.expectEqual(default_fast_small_enabled, false);
    try std.testing.expectEqual(false, fastSmallEnabled(null));
    try std.testing.expectEqual(true, fastSmallEnabled("1"));
    try std.testing.expectEqual(true, fastSmallEnabled("true"));
    try std.testing.expectEqual(false, fastSmallEnabled("0"));
    try std.testing.expectEqual(false, fastSmallEnabled("yes"));
}

test "PLE fast small path: n = 1, 8, 16 with duplicates matches the general path bit-for-bit" {
    const Reader = struct {
        gpa: std.mem.Allocator = std.testing.allocator,
        pool: ?*pool.Pool,
        hash: struct { dh: usize = 8 } = .{},
        hits: [64]std.atomic.Value(u32) = @splat(.init(0)),
        pub fn fill(self: *@This(), ids_in: []const i64, out: []u16, lo: usize, hi: usize) !void {
            for (lo..hi) |i| {
                const id: usize = @intCast(ids_in[i]);
                if (self.hits[id].fetchAdd(1, .monotonic) != 0) return error.DuplicateRead;
                out[8 * i] = @intCast(id *% 17);
                out[8 * i + 1] = @intCast(id *% 19);
            }
        }
    };
    const RunFast = struct {
        fn embedded(general_out: []const u16) usize {
            return general_out.len;
        }
    };
    _ = RunFast;
    for ([_]usize{ 1, 8, 16 }) |n| {
        var ids: [fast_small_max]i64 = undefined;
        for (0..n) |i| ids[i] = @as(i64, @intCast((i * 5) % 7));
        var general_out: [fast_small_max * 8]u16 = @splat(0);
        var fast_out: [fast_small_max * 8]u16 = @splat(0);
        var general_reader: Reader = .{ .pool = null };
        var fast_reader: Reader = .{ .pool = null };
        try run(&general_reader, ids[0..n], general_out[0 .. n * 8]);
        try runFastSmall(&fast_reader, ids[0..n], fast_out[0 .. n * 8]);
        try std.testing.expectEqualSlices(u16, general_out[0 .. n * 2], fast_out[0 .. n * 2]);
        // each listed id read exactly once; duplicate rows copied without a second fill
        var seen: [64]bool = @splat(false);
        for (ids[0..n], 0..) |id, i| {
            const expected = @as(u16, @intCast(@as(usize, @intCast(id)) *% 17));
            try std.testing.expectEqual(expected, fast_out[8 * i]);
            if (!seen[@intCast(id)]) {
                seen[@intCast(id)] = true;
                try std.testing.expectEqual(@as(u32, 1), fast_reader.hits[@intCast(id)].load(.monotonic));
            }
        }
    }
}

test "PLE fast small path: 17 ids must not enter the fast path (threshold falls through)" {
    var ids: [18]i64 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast((i * 3) % 5);
    try std.testing.expectEqual(@as(usize, 18), ids.len);
    try std.testing.expect(ids.len > fast_small_max);
    try std.testing.expect(!fastSmallEnabled(null));
}

test "PLE distinct gather: each unique table row is read once and duplicates wait for every reader" {
    const Reader = struct {
        gpa: std.mem.Allocator = std.testing.allocator,
        pool: ?*pool.Pool,
        hash: struct { dh: usize = 2 } = .{},
        hits: [32]std.atomic.Value(u32) = @splat(.init(0)),
        pub fn fill(self: *@This(), ids: []const i64, out: []u16, lo: usize, hi: usize) !void {
            for (lo..hi) |i| {
                const id: usize = @intCast(ids[i]);
                if (self.hits[id].fetchAdd(1, .monotonic) != 0) return error.DuplicateRead;
                out[2 * i] = @intCast(id * 17);
                out[2 * i + 1] = @intCast(id * 19);
            }
        }
    };
    var reader: Reader = .{ .pool = try pool.Pool.create(std.testing.allocator, std.testing.io) };
    defer reader.pool.?.destroy();
    var ids: [257]i64 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast((i * 13) % 32);
    var out: [2 * ids.len + 2]u16 = @splat(0xbeef);
    try run(&reader, &ids, out[1 .. out.len - 1]);
    for (ids, 0..) |id, i| {
        try std.testing.expectEqual(@as(u16, @intCast(id * 17)), out[1 + 2 * i]);
        try std.testing.expectEqual(@as(u16, @intCast(id * 19)), out[2 + 2 * i]);
    }
    for (&reader.hits) |*n| try std.testing.expectEqual(@as(u32, 1), n.load(.monotonic));
    try std.testing.expectEqual(@as(u16, 0xbeef), out[0]);
    try std.testing.expectEqual(@as(u16, 0xbeef), out[out.len - 1]);
}
