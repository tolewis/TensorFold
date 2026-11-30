//! Inkling 2 Mini's exact lazy proxy head over XPU: the kernels of kernels/xpu/inkling2/head_lazy.cl and their launches.
//! The proxy is proxy4.zig's block-32 symmetric 4-bit encoding of the head; the rescore reads the resident bf16 head's
//! 256 candidate rows and one work-group picks the token. Two launches, no device-scope atomic.
//!
//! `XPU_HEAD_LAZY=1` turns the path on (off by default); `XPU_HEAD_LAZY_CHECK=1` also runs the full head and the pick
//! it feeds, so a run can count token differences. Buffers are Level Zero device addresses with offsets applied; every
//! launch queues on the stream and the caller synchronizes.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("inkling2_xpu_images");
const proxy4 = @import("proxy4.zig");

pub const hidden: u32 = 2304;
/// Candidate ids the proxy names: two a work-group of the candidate kernel's 128.
pub const candidates: u32 = 256;
/// Work-groups of the candidate kernel (a work-group takes one contiguous slice of the vocabulary).
pub const groups: u32 = 128;
/// Work-groups of the rescore: 32 * 8 sub-groups, one a candidate.
pub const rescore_groups: u32 = 32;
/// A device address; offsets are already applied.
pub const Ref = ?*anyopaque;

/// The 4 KiB scratch the path needs, all in one buffer: the candidate ids, the rescored values, the race keys and the
/// token. `state.Scratch.lazy` holds it, zeroed at allocation.
pub const scratch_bytes: usize = 4 << 10;
pub const Scratch = struct {
    cand_ids: Ref,
    cand_val: Ref,
    cand_key: Ref,
    out_tok: Ref,
};

/// The scratch of a buffer that holds `scratch_bytes`.
pub fn scratchOf(base: Ref) Scratch {
    const b = @intFromPtr(base.?);
    return .{
        .cand_ids = @ptrFromInt(b),
        .cand_val = @ptrFromInt(b + 1024),
        .cand_key = @ptrFromInt(b + 2048),
        .out_tok = @ptrFromInt(b + 3072),
    };
}

pub const Kernels = struct {
    cand: xpu.Kernel,
    cand_race: xpu.Kernel,
    rescore: xpu.Kernel,
    rescore_race: xpu.Kernel,
    pick: xpu.Kernel,
    race_pick: xpu.Kernel,

    /// The kernels of a loaded image (the `head_lazy` production image, at 256 GRF a thread).
    pub fn loadModule(module: xpu.Module) !Kernels {
        var out: Kernels = undefined;
        out.cand = try module.kernel("tf_ink2_head_q4_cand", .{ groups, 1, 1 });
        errdefer out.cand.deinit();
        out.cand_race = try module.kernel("tf_ink2_head_q4_cand_race", .{ groups, 1, 1 });
        errdefer out.cand_race.deinit();
        out.rescore = try module.kernel("tf_ink2_head_bf16_rescore", .{ groups, 1, 1 });
        errdefer out.rescore.deinit();
        out.rescore_race = try module.kernel("tf_ink2_head_bf16_rescore_race", .{ groups, 1, 1 });
        errdefer out.rescore_race.deinit();
        out.pick = try module.kernel("tf_ink2_head_rescore_pick", .{ candidates, 1, 1 });
        errdefer out.pick.deinit();
        out.race_pick = try module.kernel("tf_ink2_head_rescore_race_pick", .{ candidates, 1, 1 });
        return out;
    }

    pub fn deinit(p: *Kernels) void {
        p.race_pick.deinit();
        p.pick.deinit();
        p.rescore_race.deinit();
        p.rescore.deinit();
        p.cand_race.deinit();
        p.cand.deinit();
    }
};

/// The image loaded by this file for a caller that has no module of its own (the device test).
pub const Owned = struct {
    module: xpu.Module,
    k: Kernels,

    pub fn load(ctx: *const xpu.Context) !Owned {
        var module = try xpu.Module.loadNative(ctx, &images.head_lazy);
        errdefer module.unload();
        return .{ .module = module, .k = try Kernels.loadModule(module) };
    }

    pub fn deinit(o: *Owned) void {
        o.k.deinit();
        o.module.unload();
        o.* = undefined;
    }
};

/// Kernel 1A: the greedy proxy's 256 candidate ids (`h` is the row of bf16 activations, `w4` the proxy).
pub fn cand(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32) !void {
    std.debug.assert(vocab > 0);
    try xpu.launch.dispatch(p.cand, s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab });
}

/// Kernel 1B: the same with the Gumbel race's noise: `seed` is sample.cl's seed, `pos` the row's position.
pub fn candRace(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32, seed: u64, pos: u32, inv_t: f32) !void {
    std.debug.assert(vocab > 0 and inv_t > 0);
    try xpu.launch.dispatch(p.cand_race, s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos, inv_t });
}

/// Kernel 2A: the exact bf16 logit of every candidate row, into `cand_val` (`n_cand` of them).
pub fn rescore(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, n_cand: u32, vocab: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.rescore, s, .{ rescore_groups, 1, 1 }, .{ h, unembed, cand_ids, cand_val, n_cand, vocab });
}

/// Kernel 2B: the exact race score and order key of every candidate row.
pub fn rescoreRace(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, cand_key: Ref, n_cand: u32, vocab: u32, seed: u64, pos: u32, inv_t: f32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and inv_t > 0);
    try xpu.launch.dispatch(p.rescore_race, s, .{ rescore_groups, 1, 1 }, .{ h, unembed, cand_ids, cand_val, cand_key, n_cand, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos, inv_t });
}

/// Kernel 3A: the greedy token of the rescored candidates, one work-group, no atomics.
pub fn pick(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_ids: Ref, out_tok: Ref, n_cand: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.pick, s, .{ candidates, 1, 1 }, .{ cand_val, cand_ids, out_tok, n_cand });
}

/// Kernel 3B: the race's token of the rescored candidates, the order of sample.cl's final reduce.
pub fn racePick(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_key: Ref, cand_ids: Ref, out_tok: Ref, n_cand: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.race_pick, s, .{ candidates, 1, 1 }, .{ cand_val, cand_key, cand_ids, out_tok, n_cand });
}

/// Greedy (T 0): the 256 proxy candidates, their exact bf16 logits, then the token into `sc.out_tok`.
pub fn pickGreedy(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch) !void {
    try cand(p, s, h, w4, sc.cand_ids, vocab);
    try rescore(p, s, h, unembed, sc.cand_ids, sc.cand_val, candidates, vocab);
    try pick(p, s, sc.cand_val, sc.cand_ids, sc.out_tok, candidates);
}

/// The Gumbel race (T above 0): the same two launches with the race's noise, key and order.
pub fn pickRace(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch, seed: u64, pos: u32, inv_t: f32) !void {
    try candRace(p, s, h, w4, sc.cand_ids, vocab, seed, pos, inv_t);
    try rescoreRace(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, seed, pos, inv_t);
    try racePick(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, candidates);
}

/// The proxy's bytes for `n` rows of `k` values (codes then scales).
pub fn bytes(n: usize, k: usize) usize {
    return proxy4.bytes(n, k);
}

fn envOn(name: [*:0]const u8) bool {
    const p = std.c.getenv(name) orelse return false;
    const v = std.mem.span(p);
    return v.len > 0 and v[0] == '1';
}

/// `XPU_HEAD_LAZY=1`: the lazy proxy head. Off by default. Read once a process, with one log line.
pub fn on() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) {
        S.v = envOn("XPU_HEAD_LAZY");
        std.log.info("head lazy: XPU_HEAD_LAZY {s}, check {s}", .{ if (S.v.?) "on" else "off", if (envOn("XPU_HEAD_LAZY_CHECK")) "on" else "off" });
    }
    return S.v.?;
}

/// `XPU_HEAD_LAZY_CHECK=1`: also run the full head and its pick, so a run counts token differences.
pub fn check() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = envOn("XPU_HEAD_LAZY_CHECK");
    return S.v.?;
}

/// Whether the full logits row must be written for a diagnostic: the lazy check, and `XPU_SERVE_PICK_CHECK`'s host
/// argmax, both read it.
pub fn keepRow() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = envOn("XPU_HEAD_LAZY_CHECK") or envOn("XPU_SERVE_PICK_CHECK");
    return S.v.?;
}

test "scratch: the four regions fit the 4 KiB buffer, one apart" {
    const b: usize = 0x1000_0000;
    const sc = scratchOf(@ptrFromInt(b));
    try std.testing.expectEqual(b, @intFromPtr(sc.cand_ids.?));
    try std.testing.expectEqual(b + 1024, @intFromPtr(sc.cand_val.?));
    try std.testing.expectEqual(b + 2048, @intFromPtr(sc.cand_key.?));
    try std.testing.expectEqual(b + 3072, @intFromPtr(sc.out_tok.?));
    try std.testing.expect(scratch_bytes >= 3072 + candidates * 4);
}

test "bytes: the proxy of the head's 200,058 rows" {
    try std.testing.expectEqual(@as(usize, 259_275_168), bytes(200058, 2304));
    try std.testing.expectEqual(@as(usize, 1296), bytes(1, 2304));
}
