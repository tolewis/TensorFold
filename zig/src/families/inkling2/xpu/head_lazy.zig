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
/// Work-groups of the drafter's proxy draft head (TF_DFLASH2_PROXY4=1), 16 candidates a work-group.
pub const draft_groups: u32 = 256;
/// Entries one work-group of the draft head writes (dflash2_state's lists are `draft_groups * draft_topk`).
pub const draft_topk: u32 = 16;
/// A device address; offsets are already applied.
pub const Ref = ?*anyopaque;

/// `XPU_HEAD_LAZY_MR=1`: the multi-row lazy head for a verify window of 2 to 8 rows. Off by default; it also needs
/// `XPU_HEAD_LAZY=1` and its proxy.
pub fn mr() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) {
        S.v = envOn("XPU_HEAD_LAZY_MR");
        std.log.info("head lazy: XPU_HEAD_LAZY_MR {s}", .{if (S.v.?) "on" else "off"});
    }
    return S.v.?;
}

/// The 4 KiB scratch the one-row path needs, all in one buffer: the candidate ids, the rescored values, the race keys,
/// the token, and WP-2A (TP 2)'s two 16-byte winners (this rank's and the peer's, merged on rank 0). `state.Scratch.lazy`
/// holds it, zeroed at allocation. WP-3A (XPU_HEAD_LAZY_MR=1) needs 32 KiB for eight rows; `mrScratchOf` lays them out in
/// the same buffer.
/// The scratch buffer size: 128 KiB holds up to 32 multi-stream rows (99,456 B) plus `[32]RowRace` at offset 102,400.
pub const scratch_bytes: usize = 128 << 10;
/// Rows the single-launch WP-3A multi-row kernels take: a verify window of 2 to 8 rows.
pub const max_rows: u32 = 8;
/// The bytes a row's candidate ids, rescored values, race keys and 16-byte winner take in the multi-row layout.
pub const row_bytes: usize = candidates * 4;

pub const Scratch = struct {
    cand_ids: Ref,
    cand_val: Ref,
    cand_key: Ref,
    out_tok: Ref,
    /// WP-2A: this rank's 16-byte winner (head_lazy.cl's hl_win) and the peer's, after headPull.
    win16: Ref,
    peer_win16: Ref,
    /// Multi-stream per-row race config (`[32]RowRace`, 512 B at offset 25,600 inside `scratch_bytes`).
    row_cfg: Ref = null,
};

/// Per-row race config matching `hl_row_race` in head_lazy.cl (16 bytes).
pub const RowRace = extern struct {
    base: u64 = 0,
    inv_t: f32 = 0,
    greedy: u32 = 1,
};

comptime {
    if (@sizeOf(RowRace) != 16) @compileError("head_lazy.RowRace ABI drift");
}

/// Exact match of `hl_mix` in head_lazy.cl / `race_mix` in sample.cl.
pub fn raceMix(x0: u64) u64 {
    var x = x0;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Exact per-row Gumbel base hash matching `head_lazy.cl` (`hl_mix(hl_mix(seed + C1) ^ (pos * C2))`).
pub fn raceBase(seed: u64, pos: u32) u64 {
    return raceMix(raceMix(seed +% 0x9E3779B97F4A7C15) ^ (@as(u64, pos) *% 0xD1B54A32D192ED03));
}

pub fn rowGreedy() RowRace {
    return .{ .base = 0, .inv_t = 0, .greedy = 1 };
}

pub fn rowRace(seed: u64, pos: u32, inv_t: f32) RowRace {
    return .{ .base = raceBase(seed, pos), .inv_t = inv_t, .greedy = 0 };
}

/// Offset in `scratch_bytes` for up to 32 `RowRace` entries (512 bytes, 256-byte aligned, past both 8-row and 32-row layouts).
pub const row_cfg_offset: usize = 102400;
pub const max_cfg_rows: usize = 32;

/// The scratch of a buffer that holds `scratch_bytes`, one-row layout.
pub fn scratchOf(base: Ref) Scratch {
    const b = @intFromPtr(base.?);
    return .{
        .cand_ids = @ptrFromInt(b),
        .cand_val = @ptrFromInt(b + 1024),
        .cand_key = @ptrFromInt(b + 2048),
        .out_tok = @ptrFromInt(b + 3072),
        .win16 = @ptrFromInt(b + 3076),
        .peer_win16 = @ptrFromInt(b + 3092),
        .row_cfg = @ptrFromInt(b + row_cfg_offset),
    };
}

/// The multi-row layout of the same buffer: `rows` rows of 256 candidates, values and keys, then `rows` tokens and
/// `rows` 16-byte winners (this rank's, then the peer's, after headPull). Offsets for `rows` up to `max_rows` stay inside
/// `scratch_bytes`.
pub fn mrScratchOf(base: Ref) Scratch {
    const b = @intFromPtr(base.?);
    return .{
        .cand_ids = @ptrFromInt(b),
        .cand_val = @ptrFromInt(b + max_rows * row_bytes),
        .cand_key = @ptrFromInt(b + 2 * max_rows * row_bytes),
        .out_tok = @ptrFromInt(b + 3 * max_rows * row_bytes),
        .win16 = @ptrFromInt(b + 3 * max_rows * row_bytes + max_rows * 4),
        .peer_win16 = @ptrFromInt(b + 3 * max_rows * row_bytes + max_rows * 4 + max_rows * @sizeOf(Winner)),
        .row_cfg = @ptrFromInt(b + row_cfg_offset),
    };
}

/// Multi-stream batch layout of the 128 KiB buffer for up to `max_cfg_rows` (32) rows in one pass.
pub fn batchScratchOf(base: Ref) Scratch {
    const b = @intFromPtr(base.?);
    return .{
        .cand_ids = @ptrFromInt(b),
        .cand_val = @ptrFromInt(b + max_cfg_rows * row_bytes),
        .cand_key = @ptrFromInt(b + 2 * max_cfg_rows * row_bytes),
        .out_tok = @ptrFromInt(b + 3 * max_cfg_rows * row_bytes),
        .win16 = @ptrFromInt(b + 3 * max_cfg_rows * row_bytes + max_cfg_rows * 4),
        .peer_win16 = @ptrFromInt(b + 3 * max_cfg_rows * row_bytes + max_cfg_rows * 4 + max_cfg_rows * @sizeOf(Winner)),
        .row_cfg = @ptrFromInt(b + row_cfg_offset),
    };
}

/// The 16-byte winner a rank's pick writes (`hl_win` in head_lazy.cl): the exact score, the race's order key (0 for
/// greedy) and the global token id (vocab_base + the local id the pick chose; `none` when it chose nothing).
pub const Winner = extern struct {
    score: f32 = -std.math.inf(f32),
    key: u32 = 0,
    global_id: u32 = none,
    pad: u32 = 0,
};

/// No token: a rank that chose nothing, or two winners that both did.
pub const none: u32 = 0xFFFFFFFF;

/// WP-2A: the one token two ranks' winners name, by the exact order of head_lazy.cl's picks and sample.cl's race:
/// higher score, then higher key for the race, then the lower global id. A NaN is -inf; an entry with no token loses
/// to one with a token. Both ranks' winners cover disjoint vocabulary slices, so the merged winner is the full head's.
pub fn pickWinner(a: Winner, b: Winner, race: bool) u32 {
    var best: ?Winner = null;
    for ([2]Winner{ a, b }) |w| {
        if (w.global_id == none) continue;
        var c = w;
        c.score = if (std.math.isNan(c.score)) -std.math.inf(f32) else c.score;
        const cur = best orelse {
            best = c;
            continue;
        };
        const better = if (c.score > cur.score) true else if (c.score < cur.score) false else if (race and c.key != cur.key) c.key > cur.key else c.global_id < cur.global_id;
        if (better) best = c;
    }
    return if (best) |w| w.global_id else none;
}

pub const Kernels = struct {
    cand: xpu.Kernel,
    cand_race: xpu.Kernel,
    rescore: xpu.Kernel,
    rescore_race: xpu.Kernel,
    pick: xpu.Kernel,
    race_pick: xpu.Kernel,
    /// WP-3A (XPU_HEAD_LAZY_MR=1): the multi-row variants, `cand_mr[0]` two rows to `cand_mr[6]` eight.
    cand_mr: [7]xpu.Kernel,
    cand_race_mr: [7]xpu.Kernel,
    /// Multi-stream generalized per-row race/greedy variants (`row_cfg[r]`), `cand_race_gen_mr[0]` 2 rows to `[6]` 8.
    cand_race_gen_mr: [7]xpu.Kernel,
    /// Multi-stream batched candidate selection for >8 rows (`grid = (ceil(rows/8), 128, 1)`).
    cand_race_gen_batch: xpu.Kernel,
    rescore_mr: xpu.Kernel,
    rescore_race_mr: xpu.Kernel,
    rescore_race_gen_mr: xpu.Kernel,
    pick_mr: xpu.Kernel,
    race_pick_mr: xpu.Kernel,
    /// WP-3A (TF_DFLASH2_PROXY4=1): the draft head's proxy top-16, `draft_topk[0]` one row to `draft_topk[6]` seven.
    draft_topk: [7]xpu.Kernel,
    /// Multi-stream batched draft head top-16 for >=8 rows (`grid = (ceil(rows/8), 256, 1)`).
    draft_topk_batch: xpu.Kernel,
    /// XMX DPAS batched 4-bit draft head top-16 for arbitrary rows (`grid = (ceil(rows/16), 256, 1)`).
    draft_topk_dpas: xpu.Kernel,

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
        errdefer out.race_pick.deinit();
        // WP-3A: one entry point a row count, named `tf_ink2_head_q4_cand_mr{2..8}` and `tf_ink2_draft_head_q4_topk{1..7}`.
        inline for (2..9) |r| {
            const name = std.fmt.comptimePrint("tf_ink2_head_q4_cand_mr{d}", .{r});
            out.cand_mr[r - 2] = try module.kernel(name, .{ groups, 1, 1 });
            errdefer out.cand_mr[r - 2].deinit();
        }
        inline for (2..9) |r| {
            const name = std.fmt.comptimePrint("tf_ink2_head_q4_cand_race_mr{d}", .{r});
            out.cand_race_mr[r - 2] = try module.kernel(name, .{ groups, 1, 1 });
            errdefer out.cand_race_mr[r - 2].deinit();
        }
        inline for (2..9) |r| {
            const name = std.fmt.comptimePrint("tf_ink2_head_q4_cand_race_gen_mr{d}", .{r});
            out.cand_race_gen_mr[r - 2] = try module.kernel(name, .{ groups, 1, 1 });
            errdefer out.cand_race_gen_mr[r - 2].deinit();
        }
        out.cand_race_gen_batch = try module.kernel("tf_ink2_head_q4_cand_race_gen_batch", .{ groups, 1, 1 });
        errdefer out.cand_race_gen_batch.deinit();
        out.rescore_mr = try module.kernel("tf_ink2_head_bf16_rescore_mr", .{ groups, 1, 1 });
        errdefer out.rescore_mr.deinit();
        out.rescore_race_mr = try module.kernel("tf_ink2_head_bf16_rescore_race_mr", .{ groups, 1, 1 });
        errdefer out.rescore_race_mr.deinit();
        out.rescore_race_gen_mr = try module.kernel("tf_ink2_head_bf16_rescore_race_gen_mr", .{ groups, 1, 1 });
        errdefer out.rescore_race_gen_mr.deinit();
        out.pick_mr = try module.kernel("tf_ink2_head_rescore_pick_mr", .{ candidates, 1, 1 });
        errdefer out.pick_mr.deinit();
        out.race_pick_mr = try module.kernel("tf_ink2_head_rescore_race_pick_mr", .{ candidates, 1, 1 });
        errdefer out.race_pick_mr.deinit();
        inline for (1..8) |r| {
            const name = std.fmt.comptimePrint("tf_ink2_draft_head_q4_topk{d}", .{r});
            out.draft_topk[r - 1] = try module.kernel(name, .{ groups, 1, 1 });
            errdefer out.draft_topk[r - 1].deinit();
        }
        out.draft_topk_batch = try module.kernel("tf_ink2_draft_head_q4_topk_batch", .{ groups, 1, 1 });
        errdefer out.draft_topk_batch.deinit();
        out.draft_topk_dpas = try module.kernel("tf_ink2_draft_head_q4_dpas_batch", .{ groups, 1, 1 });
        errdefer out.draft_topk_dpas.deinit();
        return out;
    }

    pub fn deinit(p: *Kernels) void {
        p.draft_topk_dpas.deinit();
        p.draft_topk_batch.deinit();
        for (&p.draft_topk) |*kk| kk.deinit();
        p.race_pick_mr.deinit();
        p.pick_mr.deinit();
        p.rescore_race_gen_mr.deinit();
        p.rescore_race_mr.deinit();
        p.rescore_mr.deinit();
        p.cand_race_gen_batch.deinit();
        for (&p.cand_race_gen_mr) |*kk| kk.deinit();
        for (&p.cand_race_mr) |*kk| kk.deinit();
        for (&p.cand_mr) |*kk| kk.deinit();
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

/// Kernel 1B: the same with the Gumbel race's noise: `seed` is sample.cl's seed, `pos` the row's position, and
/// `vocab_base` the global id of this slice's first row, so the noise hashes the global token id.
pub fn candRace(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32, vocab_base: u32, seed: u64, pos: u32, inv_t: f32) !void {
    std.debug.assert(vocab > 0 and inv_t > 0);
    try xpu.launch.dispatch(p.cand_race, s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos, inv_t, vocab_base });
}

/// Kernel 2A: the exact bf16 logit of every candidate row, into `cand_val` (`n_cand` of them).
pub fn rescore(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, n_cand: u32, vocab: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.rescore, s, .{ rescore_groups, 1, 1 }, .{ h, unembed, cand_ids, cand_val, n_cand, vocab });
}

/// Kernel 2B: the exact race score and order key of every candidate row, the noise hashed on the global token id.
pub fn rescoreRace(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, cand_key: Ref, n_cand: u32, vocab: u32, vocab_base: u32, seed: u64, pos: u32, inv_t: f32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and inv_t > 0);
    try xpu.launch.dispatch(p.rescore_race, s, .{ rescore_groups, 1, 1 }, .{ h, unembed, cand_ids, cand_val, cand_key, n_cand, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos, inv_t, vocab_base });
}

/// Kernel 3A: the greedy token of the rescored candidates, one work-group, no atomics. Also writes the 16-byte winner
/// (the global id) to `win16`.
pub fn pick(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_ids: Ref, out_tok: Ref, win16: Ref, n_cand: u32, vocab_base: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.pick, s, .{ candidates, 1, 1 }, .{ cand_val, cand_ids, out_tok, win16, n_cand, vocab_base });
}

/// Kernel 3B: the race's token of the rescored candidates, the order of sample.cl's final reduce. Also writes the
/// 16-byte winner to `win16`.
pub fn racePick(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_key: Ref, cand_ids: Ref, out_tok: Ref, win16: Ref, n_cand: u32, vocab_base: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates);
    try xpu.launch.dispatch(p.race_pick, s, .{ candidates, 1, 1 }, .{ cand_val, cand_key, cand_ids, out_tok, win16, n_cand, vocab_base });
}

/// Greedy (T 0): the 256 proxy candidates, their exact bf16 logits, then the token into `sc.out_tok`.
pub fn pickGreedy(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch) !void {
    try cand(p, s, h, w4, sc.cand_ids, vocab);
    try rescore(p, s, h, unembed, sc.cand_ids, sc.cand_val, candidates, vocab);
    try pick(p, s, sc.cand_val, sc.cand_ids, sc.out_tok, sc.win16, candidates, 0);
}

/// The Gumbel race (T above 0): the same two launches with the race's noise, key and order.
pub fn pickRace(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch, seed: u64, pos: u32, inv_t: f32) !void {
    try candRace(p, s, h, w4, sc.cand_ids, vocab, 0, seed, pos, inv_t);
    try rescoreRace(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, 0, seed, pos, inv_t);
    try racePick(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, 0);
}

/// WP-2A (TP 2): the same greedy path on one rank's slice of `vocab` rows at `vocab_base`, with the winner's global id.
pub fn pickGreedySlice(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, vocab_base: u32, sc: Scratch) !void {
    try cand(p, s, h, w4, sc.cand_ids, vocab);
    try rescore(p, s, h, unembed, sc.cand_ids, sc.cand_val, candidates, vocab);
    try pick(p, s, sc.cand_val, sc.cand_ids, sc.out_tok, sc.win16, candidates, vocab_base);
}

/// WP-2A (TP 2): the race on one rank's slice, its noise the global id's.
pub fn pickRaceSlice(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, vocab_base: u32, sc: Scratch, seed: u64, pos: u32, inv_t: f32) !void {
    try candRace(p, s, h, w4, sc.cand_ids, vocab, vocab_base, seed, pos, inv_t);
    try rescoreRace(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, vocab_base, seed, pos, inv_t);
    try racePick(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, vocab_base);
}

/// WP-3A (XPU_HEAD_LAZY_MR=1): the multi-row candidate kernel for `rows` 2 to 8 (one entry point a row count), one
/// contiguous slice of the vocabulary a work-group.
pub fn candMr(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32, rows: u32) !void {
    std.debug.assert(vocab > 0 and rows >= 2 and rows <= max_rows);
    try xpu.launch.dispatch(p.cand_mr[rows - 2], s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab });
}

/// The same with the Gumbel race's noise per row: row `r`'s position is `pos0 + r`, so a split rank's candidate scores
/// are TP 1's bits for bits.
pub fn candRaceMr(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32, vocab_base: u32, seed: u64, pos0: u32, inv_t: f32, rows: u32) !void {
    std.debug.assert(vocab > 0 and inv_t > 0 and rows >= 2 and rows <= max_rows);
    try xpu.launch.dispatch(p.cand_race_mr[rows - 2], s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos0, inv_t, vocab_base });
}

/// The exact bf16 logits of every row's candidates, one work-group row a row (`rows` rows of `h`).
pub fn rescoreMr(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, n_cand: u32, vocab: u32, rows: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and rows >= 2 and rows <= max_rows);
    try xpu.launch.dispatch(p.rescore_mr, s, .{ rescore_groups, rows, 1 }, .{ h, unembed, cand_ids, cand_val, n_cand, vocab });
}

/// The same with the race's exact score and order key per row.
pub fn rescoreRaceMr(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, cand_key: Ref, n_cand: u32, vocab: u32, vocab_base: u32, seed: u64, pos0: u32, inv_t: f32, rows: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and inv_t > 0 and rows >= 2 and rows <= max_rows);
    try xpu.launch.dispatch(p.rescore_race_mr, s, .{ rescore_groups, rows, 1 }, .{ h, unembed, cand_ids, cand_val, cand_key, n_cand, vocab, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos0, inv_t, vocab_base });
}

/// The greedy token of each row's candidates and its 16-byte winner (`win16[r]`).
pub fn pickMr(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_ids: Ref, out_tok: Ref, win16: Ref, n_cand: u32, vocab_base: u32, rows: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and rows >= 2 and rows <= max_rows);
    try xpu.launch.dispatch(p.pick_mr, s, .{ 1, rows, 1 }, .{ cand_val, cand_ids, out_tok, win16, n_cand, vocab_base });
}

/// The race's token of each row's candidates, the order of sample.cl's final reduce.
pub fn racePickMr(p: *const Kernels, s: xpu.Stream, cand_val: Ref, cand_key: Ref, cand_ids: Ref, out_tok: Ref, win16: Ref, n_cand: u32, vocab_base: u32, rows: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and rows >= 2 and rows <= max_cfg_rows);
    try xpu.launch.dispatch(p.race_pick_mr, s, .{ 1, rows, 1 }, .{ cand_val, cand_key, cand_ids, out_tok, win16, n_cand, vocab_base });
}

/// WP-3A: the greedy tokens of `rows` rows into `out_tok[0..rows]` (one rank's whole vocabulary).
pub fn pickGreedyRows(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch, rows: u32) !void {
    try candMr(p, s, h, w4, sc.cand_ids, vocab, rows);
    try rescoreMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, candidates, vocab, rows);
    try pickMr(p, s, sc.cand_val, sc.cand_ids, sc.out_tok, sc.win16, candidates, 0, rows);
}

/// WP-3A: the Gumbel race of `rows` rows into `out_tok[0..rows]`.
pub fn pickRaceRows(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch, seed: u64, pos0: u32, inv_t: f32, rows: u32) !void {
    try candRaceMr(p, s, h, w4, sc.cand_ids, vocab, 0, seed, pos0, inv_t, rows);
    try rescoreRaceMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, 0, seed, pos0, inv_t, rows);
    try racePickMr(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, 0, rows);
}

/// WP-3A (TP 2): the same greedy path on one rank's slice of `vocab` rows at `vocab_base`, one 16-byte winner a row.
pub fn pickGreedyRowsSlice(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, vocab_base: u32, sc: Scratch, rows: u32) !void {
    try candMr(p, s, h, w4, sc.cand_ids, vocab, rows);
    try rescoreMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, candidates, vocab, rows);
    try pickMr(p, s, sc.cand_val, sc.cand_ids, sc.out_tok, sc.win16, candidates, vocab_base, rows);
}

/// WP-3A (TP 2): the race on one rank's slice, its noise the global id's.
pub fn pickRaceRowsSlice(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, vocab_base: u32, sc: Scratch, seed: u64, pos0: u32, inv_t: f32, rows: u32) !void {
    try candRaceMr(p, s, h, w4, sc.cand_ids, vocab, vocab_base, seed, pos0, inv_t, rows);
    try rescoreRaceMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, vocab_base, seed, pos0, inv_t, rows);
    try racePickMr(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, vocab_base, rows);
}

/// Multi-stream / mixed-sampling candidate selection for 2 to 32 rows using device `row_cfg[0..rows]`.
/// Uses specialized mr2..mr8 for <=8 rows and L2-shared `(ceil(rows/8), 128)` batch kernel for 9..32 rows.
pub fn candRaceGenMr(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, cand_ids: Ref, vocab: u32, row_cfg: Ref, vocab_base: u32, rows: u32) !void {
    std.debug.assert(vocab > 0 and rows >= 2 and rows <= max_cfg_rows);
    if (rows <= max_rows) {
        try xpu.launch.dispatch(p.cand_race_gen_mr[rows - 2], s, .{ groups, 1, 1 }, .{ h, w4, cand_ids, vocab, row_cfg, vocab_base });
    } else {
        const tiles = (rows + 7) / 8;
        try xpu.launch.dispatch(p.cand_race_gen_batch, s, .{ tiles, groups, 1 }, .{ h, w4, cand_ids, vocab, row_cfg, vocab_base, rows });
    }
}

/// Multi-stream / mixed-sampling BF16 rescore for 2 to 32 rows using device `row_cfg[0..rows]`.
pub fn rescoreRaceGenMr(p: *const Kernels, s: xpu.Stream, h: Ref, unembed: Ref, cand_ids: Ref, cand_val: Ref, cand_key: Ref, n_cand: u32, vocab: u32, row_cfg: Ref, vocab_base: u32, rows: u32) !void {
    std.debug.assert(n_cand > 0 and n_cand <= candidates and rows >= 2 and rows <= max_cfg_rows);
    try xpu.launch.dispatch(p.rescore_race_gen_mr, s, .{ rescore_groups, rows, 1 }, .{ h, unembed, cand_ids, cand_val, cand_key, n_cand, vocab, row_cfg, vocab_base });
}

/// Multi-stream / mixed-sampling lazy head for 2 to 32 rows on one card (`vocab_base = 0`).
pub fn pickGenRows(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, sc: Scratch, row_cfg: Ref, rows: u32) !void {
    try candRaceGenMr(p, s, h, w4, sc.cand_ids, vocab, row_cfg, 0, rows);
    try rescoreRaceGenMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, row_cfg, 0, rows);
    try racePickMr(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, 0, rows);
}

/// Multi-stream / mixed-sampling lazy head for 2 to 32 rows on one rank's slice (`vocab_base`).
pub fn pickGenRowsSlice(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, unembed: Ref, vocab: u32, vocab_base: u32, sc: Scratch, row_cfg: Ref, rows: u32) !void {
    try candRaceGenMr(p, s, h, w4, sc.cand_ids, vocab, row_cfg, vocab_base, rows);
    try rescoreRaceGenMr(p, s, h, unembed, sc.cand_ids, sc.cand_val, sc.cand_key, candidates, vocab, row_cfg, vocab_base, rows);
    try racePickMr(p, s, sc.cand_val, sc.cand_key, sc.cand_ids, sc.out_tok, sc.win16, candidates, vocab_base, rows);
}

/// WP-3A (TF_DFLASH2_PROXY4=1): the drafter's draft head and its top-16 in one launch, `rows` 1 to 7 draft rows of `h`
/// against the 4-bit proxy of `vocab` rows. `top_v` and `top_i` are the layout tf_ink2_dflash2_topk writes (a row's
/// 4,096 entries), so the host merge is unchanged.
pub fn draftHeadQ4Topk(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, top_v: Ref, top_i: Ref, vocab: u32, rows: u32) !void {
    std.debug.assert(vocab > 0 and rows >= 1 and rows <= 7);
    try xpu.launch.dispatch(p.draft_topk[rows - 1], s, .{ draft_groups, 1, 1 }, .{ h, w4, top_v, top_i, vocab });
}

/// Multi-stream batched draft head top-16 for arbitrary row count in one launch (reads 259 MB proxy once via L2-shared tiles).
pub fn draftHeadQ4TopkBatch(p: *const Kernels, s: xpu.Stream, h: Ref, w4: Ref, top_v: Ref, top_i: Ref, vocab: u32, rows: u32) !void {
    std.debug.assert(vocab > 0 and rows >= 1);
    if (rows <= 7) return draftHeadQ4Topk(p, s, h, w4, top_v, top_i, vocab, rows);
    const tiles = (rows + 7) / 8;
    try xpu.launch.dispatch(p.draft_topk_batch, s, .{ tiles, draft_groups, 1 }, .{ h, w4, top_v, top_i, vocab, rows });
}

/// XMX DPAS batched 4-bit draft head top-16: 16 draft rows per pass over DPAS-tiled 4-bit proxy, 4 KiB SLM.
pub fn draftHeadQ4DpasBatch(p: *const Kernels, s: xpu.Stream, h: Ref, w4_dpas: Ref, top_v: Ref, top_i: Ref, vocab: u32, rows: u32) !void {
    std.debug.assert(vocab > 0 and rows >= 1);
    const tiles = (rows + 15) / 16;
    try xpu.launch.dispatch(p.draft_topk_dpas, s, .{ tiles, draft_groups, 1 }, .{ h, w4_dpas, top_v, top_i, vocab, rows });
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
    try std.testing.expectEqual(b + 3076, @intFromPtr(sc.win16.?));
    try std.testing.expectEqual(b + 3092, @intFromPtr(sc.peer_win16.?));
    try std.testing.expect(scratch_bytes >= 3072 + candidates * 4);
    try std.testing.expect(scratch_bytes >= 3092 + 2 * @sizeOf(Winner));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Winner));
}

test "pickWinner: higher score, then the race's higher key, then the lower global id" {
    const t = std.testing;
    const a: Winner = .{ .score = 5.0, .key = 7, .global_id = 100 };
    const b: Winner = .{ .score = 5.0, .key = 9, .global_id = 200 };
    // greedy: the tie goes to the lower global id; race: to the higher key
    try t.expectEqual(@as(u32, 100), pickWinner(a, b, false));
    try t.expectEqual(@as(u32, 200), pickWinner(a, b, true));
    try t.expectEqual(@as(u32, 200), pickWinner(b, a, true));
    // a higher score wins whatever the key
    try t.expectEqual(@as(u32, 100), pickWinner(.{ .score = 6.0, .key = 1, .global_id = 100 }, b, true));
    // a NaN is -inf
    try t.expectEqual(@as(u32, 200), pickWinner(.{ .score = std.math.nan(f32), .key = 9, .global_id = 3 }, b, false));
    // no token loses to a token; two no-token winners name none
    try t.expectEqual(@as(u32, 200), pickWinner(.{ .global_id = none }, b, false));
    try t.expectEqual(none, pickWinner(.{ .global_id = none }, .{ .global_id = none }, true));
    // equal score, key and id: the same token either way
    try t.expectEqual(@as(u32, 100), pickWinner(a, a, true));
}

test "bytes: the proxy of the head's 200,058 rows" {
    try std.testing.expectEqual(@as(usize, 259_275_168), bytes(200058, 2304));
    try std.testing.expectEqual(@as(usize, 1296), bytes(1, 2304));
}

test "WP-3A: the multi-row scratch holds eight rows of candidates, values, keys, tokens and winners" {
    const t = std.testing;
    const b: usize = 0x2000_0000;
    const sc = mrScratchOf(@ptrFromInt(b));
    try t.expectEqual(b, @intFromPtr(sc.cand_ids.?));
    try t.expectEqual(b + max_rows * row_bytes, @intFromPtr(sc.cand_val.?));
    try t.expectEqual(b + 2 * max_rows * row_bytes, @intFromPtr(sc.cand_key.?));
    try t.expectEqual(b + 3 * max_rows * row_bytes, @intFromPtr(sc.out_tok.?));
    try t.expectEqual(b + 3 * max_rows * row_bytes + max_rows * 4, @intFromPtr(sc.win16.?));
    try t.expectEqual(b + 3 * max_rows * row_bytes + max_rows * 4 + max_rows * @sizeOf(Winner), @intFromPtr(sc.peer_win16.?));
    try t.expectEqual(@as(usize, 1024), row_bytes);
    // rows 1 to 8: every row's four regions are one row_bytes apart and stay inside the buffer
    var rows: u32 = 1;
    while (rows <= max_rows) : (rows += 1) {
        const r: usize = rows - 1;
        try t.expect(@intFromPtr(sc.cand_ids.?) + r * row_bytes + row_bytes <= @intFromPtr(sc.cand_val.?));
        try t.expect(@intFromPtr(sc.cand_val.?) + r * row_bytes + row_bytes <= @intFromPtr(sc.cand_key.?));
        try t.expect(@intFromPtr(sc.cand_key.?) + r * row_bytes + row_bytes <= @intFromPtr(sc.out_tok.?));
        try t.expect(@intFromPtr(sc.out_tok.?) + r * 4 + 4 <= @intFromPtr(sc.win16.?));
        try t.expect(@intFromPtr(sc.win16.?) + r * @sizeOf(Winner) + @sizeOf(Winner) <= @intFromPtr(sc.peer_win16.?));
        try t.expect(@intFromPtr(sc.peer_win16.?) + r * @sizeOf(Winner) + @sizeOf(Winner) <= b + scratch_bytes);
    }
    // the one-row layout keeps its offsets, and the larger buffer still holds it
    const one = scratchOf(@ptrFromInt(b));
    try t.expect(@intFromPtr(one.peer_win16.?) + 2 * @sizeOf(Winner) <= b + scratch_bytes);
    try t.expect(scratch_bytes >= 3 * max_rows * row_bytes + max_rows * 4 + 2 * max_rows * @sizeOf(Winner));
}

test "WP-3A: the draft head's lists are dflash2_state's, sixteen a work-group of 256" {
    try std.testing.expectEqual(@as(u32, 4096), draft_groups * draft_topk);
    try std.testing.expectEqual(@as(u32, 8), max_rows);
    try std.testing.expectEqual(@as(u32, 256), candidates);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Winner));
}

test "WP-3A: the multi-row merge pairs a row's own winner with that row's peer winner" {
    const t = std.testing;
    // rank 0's host buffer: this rank's row winners at 0 and the peer's at +128, as mrScratchOf lays the two lists out
    // in the scratch. Each list is rows * 16 bytes, not one 32-byte record a row.
    var buf: [2 * max_rows * @sizeOf(Winner)]u8 align(8) = @splat(0);
    var own: [max_rows]Winner = undefined;
    var peer: [max_rows]Winner = undefined;
    for (0..max_rows) |r| {
        own[r] = .{ .score = 10.0 + @as(f32, @floatFromInt(r)), .key = 100, .global_id = @intCast(1000 + 2 * r) };
        peer[r] = .{ .score = 10.5 + @as(f32, @floatFromInt(r)), .key = 200, .global_id = @intCast(1001 + 2 * r) };
    }
    @memcpy(buf[0 .. max_rows * @sizeOf(Winner)], std.mem.sliceAsBytes(own[0..max_rows]));
    @memcpy(buf[max_rows * @sizeOf(Winner) ..][0 .. max_rows * @sizeOf(Winner)], std.mem.sliceAsBytes(peer[0..max_rows]));
    const w: [*]const Winner = @ptrCast(@alignCast(&buf));
    // rows 2, 4 and 8: row r merges own[r] with peer[r], which is w[r] with w[max_rows + r]; the peer's score wins.
    for ([_]usize{ 2, 4, 8 }) |rows| {
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            try t.expectEqual(@as(u32, @intCast(1001 + 2 * r)), pickWinner(w[r], w[max_rows + r], false));
            try t.expectEqual(@as(u32, @intCast(1001 + 2 * r)), pickWinner(w[r], w[max_rows + r], true));
        }
    }
    // a flat 32-byte stride would pair row 0's own with row 1's own, and never read the peer at all
    try t.expectEqual(@as(u32, 1002), pickWinner(w[0], w[1], false));
    try t.expectEqual(@as(u32, 1001), pickWinner(w[0], w[max_rows], false));
    // a rank that named no token loses to one that did, at any row
    try t.expectEqual(@as(u32, 1001 + 2 * 5), pickWinner(.{ .global_id = none }, w[max_rows + 5], false));
}

test "multi-stream lazy head: batchScratchOf and row_cfg fit inside scratch_bytes and raceBase matches hl_mix" {
    const t = std.testing;
    const b: usize = 0x2000_0000;
    const sc = mrScratchOf(@ptrFromInt(b));
    const peer_end = @intFromPtr(sc.peer_win16.?) + max_rows * @sizeOf(Winner);
    const cfg_start = @intFromPtr(sc.row_cfg.?);
    try t.expect(cfg_start >= peer_end);
    const bsc = batchScratchOf(@ptrFromInt(b));
    const b_peer_end = @intFromPtr(bsc.peer_win16.?) + max_cfg_rows * @sizeOf(Winner);
    try t.expect(cfg_start >= b_peer_end);
    try t.expect(cfg_start + max_cfg_rows * @sizeOf(RowRace) <= b + scratch_bytes);
    try t.expectEqual(@as(usize, 16), @sizeOf(RowRace));
    try t.expectEqual(@as(u32, 1), rowGreedy().greedy);
    const r = rowRace(11, 42, 1.0);
    try t.expectEqual(@as(u32, 0), r.greedy);
    try t.expectEqual(@as(f32, 1.0), r.inv_t);
    try t.expect(r.base != raceBase(11, 43));
    try t.expect(r.base != raceBase(12, 42));
}
