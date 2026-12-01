//! The RDMA rings' environment settings, read the same way on every rank.
//!
//!   TF_RDMA_GID_INDEX=N   the RoCE GID index of every ring's queue pairs (0..255; unset: 5). TF_RDMA_GID is an alias,
//!                         read when TF_RDMA_GID_INDEX is not set.
//!   TF_DS_RDMA_CPUS=a,b,c the RDMA proxy threads' CPUs, in the four-node order (the ring's, the column pair's, the row
//!                         pair's); a two-node ring's one proxy takes the first. Unset: each keeps the affinity it
//!                         inherits.
const std = @import("std");

pub const default_gid_index: u8 = 5;
pub const gid_env = "TF_RDMA_GID_INDEX";
pub const gid_alias_env = "TF_RDMA_GID";

/// A GID index as the environment spells it: decimal digits only, 0..255. Null (unset) is the default.
pub fn parseGidIndex(text: ?[]const u8) error{InvalidRdmaGidIndex}!u8 {
    const value = text orelse return default_gid_index;
    if (value.len == 0 or value.len > 3) return error.InvalidRdmaGidIndex;
    for (value) |c| if (c < '0' or c > '9') return error.InvalidRdmaGidIndex;
    return std.fmt.parseInt(u8, value, 10) catch error.InvalidRdmaGidIndex;
}

/// The value the GID index is read from: TF_RDMA_GID_INDEX, else its alias TF_RDMA_GID, else null.
pub fn pickGidText(index: ?[]const u8, alias: ?[]const u8) ?[]const u8 {
    return index orelse alias;
}

/// The served rings' GID index from the environment (every rank reads it; the default when neither name is set).
pub fn servedGidIndex() error{InvalidRdmaGidIndex}!u8 {
    return parseGidIndex(pickGidText(env(gid_env), env(gid_alias_env)));
}

/// TF_DS_RDMA_CPUS: one CPU per proxy in order. A word that is not a CPU number leaves that proxy unpinned.
pub fn parseProxyCpus(text: ?[]const u8) [3]?u16 {
    var cpus: [3]?u16 = .{ null, null, null };
    const value = text orelse return cpus;
    var it = std.mem.splitScalar(u8, value, ',');
    for (&cpus) |*c| c.* = if (it.next()) |w| std.fmt.parseInt(u16, std.mem.trim(u8, w, " "), 10) catch null else null;
    return cpus;
}

pub fn proxyCpus() [3]?u16 {
    return parseProxyCpus(env("TF_DS_RDMA_CPUS"));
}

fn env(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

test "TF_RDMA_GID_INDEX: unset is 5, 3 parses, malformed or out-of-range values are refused" {
    try std.testing.expectEqual(@as(u8, 5), try parseGidIndex(null));
    try std.testing.expectEqual(@as(u8, 3), try parseGidIndex("3"));
    try std.testing.expectEqual(@as(u8, 0), try parseGidIndex("0"));
    try std.testing.expectEqual(@as(u8, 255), try parseGidIndex("255"));
    for ([_][]const u8{ "", "256", "-1", "+3", " 3", "3 ", "0x3", "3a", "1000", "x" }) |bad|
        try std.testing.expectError(error.InvalidRdmaGidIndex, parseGidIndex(bad));
}

test "TF_RDMA_GID is an alias: TF_RDMA_GID_INDEX wins when both are set" {
    try std.testing.expectEqual(@as(?[]const u8, null), pickGidText(null, null));
    try std.testing.expectEqualStrings("3", pickGidText(null, "3").?);
    try std.testing.expectEqualStrings("4", pickGidText("4", "3").?);
    try std.testing.expectEqual(@as(u8, 3), try parseGidIndex(pickGidText(null, "3")));
    try std.testing.expectEqual(@as(u8, 3), try parseGidIndex(pickGidText("3", "7")));
}

test "TF_RDMA_GID_INDEX=3 from the environment: the served rings take GID 3" {
    const c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const saved_index = env(gid_env);
    const saved_alias = env(gid_alias_env);
    var keep_index: [16:0]u8 = @splat(0);
    var keep_alias: [16:0]u8 = @splat(0);
    if (saved_index) |v| @memcpy(keep_index[0..@min(v.len, 16)], v[0..@min(v.len, 16)]);
    if (saved_alias) |v| @memcpy(keep_alias[0..@min(v.len, 16)], v[0..@min(v.len, 16)]);
    defer {
        if (saved_index != null) _ = c.setenv(gid_env, &keep_index, 1) else _ = c.unsetenv(gid_env);
        if (saved_alias != null) _ = c.setenv(gid_alias_env, &keep_alias, 1) else _ = c.unsetenv(gid_alias_env);
    }
    _ = c.unsetenv(gid_env);
    _ = c.unsetenv(gid_alias_env);
    try std.testing.expectEqual(@as(u8, 5), try servedGidIndex());
    try std.testing.expectEqual(@as(c_int, 0), c.setenv(gid_env, "3", 1));
    try std.testing.expectEqual(@as(u8, 3), try servedGidIndex());
    _ = c.unsetenv(gid_env);
    try std.testing.expectEqual(@as(c_int, 0), c.setenv(gid_alias_env, "3", 1));
    try std.testing.expectEqual(@as(u8, 3), try servedGidIndex());
    try std.testing.expectEqual(@as(c_int, 0), c.setenv(gid_env, "x", 1));
    try std.testing.expectError(error.InvalidRdmaGidIndex, servedGidIndex());
}

test "TF_DS_RDMA_CPUS: one CPU per proxy in order, unset or a bad word leaves that proxy unpinned" {
    const none: [3]?u16 = .{ null, null, null };
    try std.testing.expectEqual(none, parseProxyCpus(null));
    try std.testing.expectEqual(none, parseProxyCpus(""));
    try std.testing.expectEqual([3]?u16{ 0, null, null }, parseProxyCpus("0"));
    try std.testing.expectEqual([3]?u16{ 0, 10, 11 }, parseProxyCpus("0,10,11"));
    try std.testing.expectEqual([3]?u16{ 3, 4, null }, parseProxyCpus(" 3 , 4"));
    try std.testing.expectEqual([3]?u16{ 1, 2, 3 }, parseProxyCpus("1,2,3,4"));
    try std.testing.expectEqual([3]?u16{ null, 12, null }, parseProxyCpus("x,12,"));
    try std.testing.expectEqual([3]?u16{ null, null, 5 }, parseProxyCpus("-1,70000,5"));
}
