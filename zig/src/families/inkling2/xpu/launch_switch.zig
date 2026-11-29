//! TP 2 part 4 switches (Recipe lanes/inkspeed/briefs/tp2.md, "Part 4, the build"). Each is off by default, is read
//! once at the group open and is set by "1". Both ranks must run the same set: `agree` at the handshake stops a pair
//! whose sets differ, on both ranks.
const std = @import("std");
const linux = std.os.linux;

pub const Switch = enum(u3) {
    /// C4: tp_add folded into the next consumer (tf_ink2_conv_attn_partial_tp after wo, tf_ink2_conv_mlp_partial_tp
    /// after the expert combine).
    add_fold = 0,
    /// The check mode of C4 and C5: the base kernels run and serve, the folded kernels run on the same inputs into
    /// scratch, and each call counts the outputs that differ by bits.
    fold_check = 1,
    /// C5: tp_keep_local folded into the router pick (tf_ink2_router_pick_keep).
    keep_fold = 2,
    /// C2: the split head with no host wait on exchange mode 3 (no synchronize before headPull, no sync in it). It
    /// needs XPU_TP_HEAD_KEEP=1: without it the head buffers are fresh allocations freed at the end of the head block.
    head_nowait = 3,
    /// XPU_TP_HEAD_KEEP (forward.headKeep reads it too): in the agreed set because C2 depends on it (review J7).
    head_keep = 4,
    /// The C2 proof by a run (review J5, K4): rank 0 logs one hash of the logits rows of each decode or verify forward
    /// (one row, or all rows of an .all window in one value), after the forward's final synchronize, so the hash adds
    /// no wait inside the head. The prefill row is not hashed (prefill.zig keeps its head with the waits). A server
    /// with the head waits and one without them, on the same requests, must log the same hashes in order.
    head_hash = 5,
    /// tp2-even (XPU_TP_EXPERT_EVEN): each rank loads all 128 experts and the decode-path keep gives it 4 of the 8 picks of
    /// each row (tf_ink2_router_pick_even, tp_keep_even). The prefill chunk keeps the half rule.
    expert_even = 6,
    /// tp2-even form 2 (XPU_TP_EXPERT_EVEN=2): the even rule and the full load on the NVFP4 layers only. The MXFP8 layers
    /// keep the half rule and the half load. It is the value 2 of XPU_TP_EXPERT_EVEN, so a rank sets bit 6 or bit 7, never
    /// both, and a pair with the two forms differs in both bits.
    expert_even_nv = 7,
};

pub const names = [_][:0]const u8{ "XPU_TP_ADD_FOLD", "XPU_TP_FOLD_CHECK", "XPU_TP_KEEP_FOLD", "XPU_TP_HEAD_NOWAIT", "XPU_TP_HEAD_KEEP", "XPU_TP_HEAD_HASH", "XPU_TP_EXPERT_EVEN", "XPU_TP_EXPERT_EVEN=2" };

var bits: u8 = 0;
var read_done = false;

pub fn mask() u8 {
    if (!read_done) {
        read_done = true;
        for (names, 0..) |n, i| {
            if (i == @intFromEnum(Switch.expert_even_nv)) continue; // the value 2 of XPU_TP_EXPERT_EVEN, not a variable
            if (std.c.getenv(n)) |v| bits |= bitOf(i, v);
        }
    }
    return bits;
}

/// The bit that value `v` of switch variable `i` sets. A switch is on when its value starts with "1" (the rule of
/// 8da6eaa81). XPU_TP_EXPERT_EVEN takes only the exact strings: "1" sets bit 6 (form 1), "2" sets bit 7 (form 2), any
/// other value sets no bit, and the start refuses it (`evenBadValue`).
fn bitOf(i: usize, v: [*:0]const u8) u8 {
    if (i == @intFromEnum(Switch.expert_even)) {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "1")) return @as(u8, 1) << @intFromEnum(Switch.expert_even);
        if (std.mem.eql(u8, s, "2")) return @as(u8, 1) << @intFromEnum(Switch.expert_even_nv);
        return 0;
    }
    if (v[0] == '1') return @as(u8, 1) << @intCast(i);
    return 0;
}

/// A value of XPU_TP_EXPERT_EVEN that is set and is not one of "0", "1", "2" (review N1): the native start prints it and
/// refuses to start. Null when the key is unset or valid.
pub fn evenBadValue() ?[:0]const u8 {
    const v = std.c.getenv(names[@intFromEnum(Switch.expert_even)]) orelse return null;
    const s = std.mem.span(v);
    return if (evenValid(s)) null else s;
}

fn evenValid(s: []const u8) bool {
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "2");
}

/// The form of XPU_TP_EXPERT_EVEN: 0 off, 1 the even rule on every layer, 2 on the NVFP4 layers only.
pub fn evenForm() u2 {
    if (on(.expert_even)) return 1;
    if (on(.expert_even_nv)) return 2;
    return 0;
}

pub fn on(s: Switch) bool {
    return mask() & (@as(u8, 1) << @intFromEnum(s)) != 0;
}

/// One byte each way on the pair socket. A difference stops both ranks with the names of the switches that differ.
pub fn agree(sock: linux.fd_t, rank: u32, ex: u8) !void {
    var out = [1]u8{mask()};
    if (linux.errno(linux.write(sock, &out, 1)) != .SUCCESS) return error.ByteSend;
    var in = [1]u8{0};
    const n = linux.read(sock, &in, 1);
    if (linux.errno(n) != .SUCCESS or n != 1) return error.ByteRecv;
    const diff = differ(out[0], in[0]);
    if (diff != 0) {
        for (names, 0..) |name, i| if (diff & (@as(u8, 1) << @intCast(i)) != 0) {
            std.log.err("inkling2: TP rank {d}: {s} is {d} here and {d} on the peer; both ranks need the same part 4 switches, refusing to start", .{ rank, name, (out[0] >> @intCast(i)) & 1, (in[0] >> @intCast(i)) & 1 });
        };
        return error.Inkling2TpSwitchMismatch;
    }
    std.log.info("inkling2: TP rank {d}: part 4 switches 0x{x:0>2} on both ranks", .{ rank, out[0] });
    nowaitNote(rank, ex);
}

/// The switches whose state differs between this rank's set and the peer's, as a mask of `Switch` bits.
pub fn differ(here: u8, peer: u8) u8 {
    return here ^ peer;
}

/// Review K3: one start line that says whether C2 is active, or why not (it has no kernel name of its own). A forward
/// with more rows than the kept head buffers (state.max_rows) still takes the head with the waits.
fn nowaitNote(rank: u32, ex: u8) void {
    if (!on(.head_nowait)) return;
    const why: ?[]const u8 = if (!on(.head_keep)) "needs XPU_TP_HEAD_KEEP=1" else if (ex != 3) "needs exchange mode 3 (TF_TP_DEVFLAG=3 on both ranks)" else if (std.c.getenv("TF_TP_DUMP") != null) "TF_TP_DUMP is set" else null;
    if (why) |w| std.log.warn("inkling2: TP rank {d}: head nowait not taken: {s}; the head keeps its host waits", .{ rank, w }) else std.log.info("inkling2: TP rank {d}: head nowait active (exchange mode 3, head kept, rows up to the kept buffers)", .{rank});
}

fn pair() ![2]linux.fd_t {
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.socketpair(linux.AF.UNIX, linux.SOCK.STREAM, 0, &fds)) != .SUCCESS) return error.SocketPair;
    return .{ fds[0], fds[1] };
}

test "TP 2 part 4: equal switch sets agree on the socket" {
    const fds = try pair();
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);
    read_done = true;
    bits = 0b01;
    var peer_byte = [1]u8{0b01};
    _ = linux.write(fds[1], &peer_byte, 1);
    try agree(fds[0], 0, 0);
    var got = [1]u8{0};
    _ = linux.read(fds[1], &got, 1);
    try std.testing.expectEqual(@as(u8, 0b01), got[0]);
    bits = 0;
    read_done = false;
}

test "TP 2 part 4: the switches that differ between two sets" {
    try std.testing.expectEqual(@as(u8, 0), differ(0b01, 0b01));
    const d = differ(0b01, 0b11);
    try std.testing.expectEqual(@as(u8, 1) << @intFromEnum(Switch.fold_check), d);
    try std.testing.expectEqual(@as(u8, 0b110000), differ(1 << @intFromEnum(Switch.head_keep), 1 << @intFromEnum(Switch.head_hash)));
}

test "tp2-even: the expert even switch is bit 6 of the agreed byte" {
    try std.testing.expectEqualStrings("XPU_TP_EXPERT_EVEN", names[@intFromEnum(Switch.expert_even)]);
    try std.testing.expectEqual(@as(u8, 0x40), differ(0x15, 0x55));
    try std.testing.expectEqual(names.len, std.enums.values(Switch).len);
}

test "tp2-even form 2: the value 2 sets bit 7, and the two forms of a pair differ" {
    const t = std.testing;
    const ev = @intFromEnum(Switch.expert_even);
    try t.expectEqual(@as(u8, 0x40), bitOf(ev, "1"));
    try t.expectEqual(@as(u8, 0x80), bitOf(ev, "2"));
    try t.expectEqual(@as(u8, 0), bitOf(ev, "0"));
    try t.expectEqual(@as(u8, 0), bitOf(0, "2"));
    // review N1: only the exact strings 0, 1, 2 for this key; others set no bit and the start refuses them
    for ([_][:0]const u8{ "3", "on", "true", "20", "2x", "10", "12", "" }) |bad| {
        try t.expectEqual(@as(u8, 0), bitOf(ev, bad));
        try t.expect(!evenValid(bad));
    }
    for ([_][:0]const u8{ "0", "1", "2" }) |good| try t.expect(evenValid(good));
    // the other switches keep the first-character rule of 8da6eaa81
    try t.expectEqual(@as(u8, 0x01), bitOf(0, "10"));
    try t.expectEqual(@as(u8, 0x01), bitOf(0, "1"));
    try t.expectEqualStrings("XPU_TP_EXPERT_EVEN=2", names[@intFromEnum(Switch.expert_even_nv)]);
    // the live ship set with form 1 (0x55) against form 2 (0x95): bits 6 and 7 differ, so the pair stops
    try t.expectEqual(@as(u8, 0xc0), differ(0x55, 0x95));
    try t.expectEqual(@as(u8, 0x80), differ(0x15, 0x95));
}
