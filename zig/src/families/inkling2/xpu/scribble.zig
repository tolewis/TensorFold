//! TF_SRC_SCRIBBLE (a tool, off when unset): after a split load upload is appended, write a fixed byte into its host
//! source, at the point where the code lets that source go (free, reuse or scope end). On a base where a wait covers the
//! copy before that point, the write comes after the wait. Each site adds only the host write: no list, no append and
//! no sync. Unset, every site is one branch on a value read one time.
//!
//! Keys:
//!   TF_SRC_SCRIBBLE=<two hex digit characters>   the byte. Any other value is refused (one error line, the key is off).
//!   TF_SRC_SCRIBBLE_SITES=<site numbers, commas>  default all of 1 to 7. Site 9 runs only when it is named here.
//!   TF_SRC_SCRIBBLE_FLAG=<decimal 1 to 4294967295> the word value of site 9 (needs site 9 in the list).
//!
//! Sites (model.zig unless named): 1 getRows, 2 getCols (bf16 branch), 3 getCols (q8 branch), 4 expertAt, 5 byteSlice,
//! 6 colSlice, 7 experts.zig armFault, 9 group.zig handshake (the ready and consumed words, blk_flag + 16 and + 24).
//! Site 9 writes the word value into the ready and consumed words of the Inkling block (16 bytes) after their allocation,
//! with a wait, before the peer gets the handle. It does not need TF_SRC_SCRIBBLE. No Qwen direct block write: on the
//! device-flag path selfTest (qwen_group/tp.zig) sets those 32 bytes before any exchange, so a write there has no effect.
const std = @import("std");

pub const max_site = 9;

var state: u8 = 0; // 0 not read, 1 read
var byte_v: ?u8 = null;
var sites_v: u16 = 0; // bit s for site s
var flag_v: ?u64 = null;

pub var writes: [max_site + 1]usize = @splat(0);
/// The Inkling group's exchange mode (group.zig handshake): this rank's mode byte, the peer's, and g.ex. 0xff: no group.
pub var group_mode: u8 = 0xff;
pub var group_peer_mode: u8 = 0xff;
pub var group_ex: u8 = 0xff;
pub var bytes: [max_site + 1]usize = @splat(0);

/// Only the characters 0 to 9, 1 to `max` of them (parseInt also takes a sign and '_').
fn allDigits(v: []const u8, max: usize) bool {
    if (v.len == 0 or v.len > max) return false;
    for (v) |ch| if (!std.ascii.isDigit(ch)) return false;
    return true;
}

fn read() void {
    if (state == 1) return;
    state = 1;
    var sites: u16 = 0b0_1111_1110; // 1 to 7
    if (std.c.getenv("TF_SRC_SCRIBBLE_SITES")) |z| {
        sites = 0;
        var it = std.mem.splitScalar(u8, std.mem.span(z), ',');
        while (it.next()) |t| {
            const n = if (allDigits(t, 1)) std.fmt.parseInt(u8, t, 10) catch 0 else 0;
            if (n == 0 or n > max_site or n == 8) {
                std.log.err("TF_SRC_SCRIBBLE_SITES must list site numbers 1 to 7 or 9, with commas; the scribble is off", .{});
                return;
            }
            sites |= @as(u16, 1) << @intCast(n);
        }
    }
    if (std.c.getenv("TF_SRC_SCRIBBLE")) |z| {
        const v = std.mem.span(z);
        if (v.len == 2 and std.ascii.isHex(v[0]) and std.ascii.isHex(v[1])) {
            byte_v = std.fmt.parseInt(u8, v, 16) catch null;
        }
        if (byte_v == null) std.log.err("TF_SRC_SCRIBBLE must be two hex digit characters; the scribble is off", .{});
    }
    if (std.c.getenv("TF_SRC_SCRIBBLE_FLAG")) |z| {
        const v = std.mem.span(z);
        const n = if (allDigits(v, 10)) std.fmt.parseInt(u64, v, 10) catch 0 else 0;
        if (n >= 1 and n <= std.math.maxInt(u32)) {
            flag_v = n;
        } else std.log.err("TF_SRC_SCRIBBLE_FLAG must be a decimal from 1 to 4294967295; site 9 is off", .{});
    }
    sites_v = sites;
}

fn siteOn(site: u8) bool {
    return (sites_v >> @intCast(site)) & 1 == 1;
}

/// The byte for `site`, or null when that site is off.
pub fn on(site: u8) ?u8 {
    read();
    const b = byte_v orelse return null;
    return if (siteOn(site)) b else null;
}

/// Sites 1 to 7: write the byte into `src` (the host source of the upload appended before this call).
pub fn write(site: u8, src: []u8) void {
    const b = on(site) orelse return;
    @memset(src, b);
    writes[site] += 1;
    bytes[site] += src.len;
}

/// Site 9: the word value, or null when site 9 is off.
pub fn flag() ?u64 {
    read();
    if (!siteOn(9)) return null;
    return flag_v;
}

pub fn noteFlag(n: usize) void {
    writes[9] += 1;
    bytes[9] += n;
}

/// The line of a rank after the load: the group's mode (a split placement), then with a key set the byte, the word value
/// and each site's writes and bytes. No group and no key: no line. A log line only: no launch and no wait.
pub fn loaded(rank: u32) void {
    read();
    if (byte_v == null and flag() == null and group_mode == 0xff) return;
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (1..max_site + 1) |s| {
        if (s == 8 or !siteOn(@intCast(s))) continue;
        w.print("; site {d} writes {d} bytes {d}", .{ s, writes[s], bytes[s] }) catch break;
    }
    var bb: [8]u8 = undefined;
    const bs = if (byte_v) |b| std.fmt.bufPrint(&bb, "{x:0>2}", .{b}) catch "?" else "off";
    std.log.info("inkling2: scribble r{d} after the load: group mode {d} peer mode {d} ex {d}, byte {s}, flag {d}{s}", .{ rank, group_mode, group_peer_mode, group_ex, bs, flag() orelse 0, w.buffered() });
}

test "scribble keys: digits only" {
    try std.testing.expect(allDigits("9", 1));
    try std.testing.expect(!allDigits("+3", 1));
    try std.testing.expect(!allDigits("1_0", 10));
    try std.testing.expect(!allDigits("", 10));
    try std.testing.expect(allDigits("4294967295", 10));
    try std.testing.expect(!allDigits("42949672950", 10));
}
