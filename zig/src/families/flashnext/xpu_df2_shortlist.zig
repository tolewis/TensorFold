//! WP-K11b: DFlash-2 in-place vocabulary shortlist with hysteresis auto-widening (`XPU_DF2_SHORTLIST=1`)
//! and TP per-rank top-16 slice helpers (`XPU_DF2_TP_TOPK=1`).
//!
//! For Qwen4 (`vocab == 248320`), `[0, 98304)` and `[248000, 248320)` (`98,624` rows = `39.7%` of vocab) cover
//! English, code, math, and Qwen4 control tokens. All offsets and lengths are exact multiples of 16, so `rowView`
//! slices the target LM head in-place with zero extra VRAM. Target verification always uses the full vocabulary.
const std = @import("std");

pub const vocab_qwen4: usize = 248320;
pub const head_rows: usize = 98304;
pub const tail_lo: usize = 248000;
pub const tail_rows: usize = 320;
pub const total_rows: usize = head_rows + tail_rows;

pub fn inShortlist(tok: u32) bool {
    return tok < head_rows or (tok >= tail_lo and tok < tail_lo + tail_rows);
}

/// Sliding-window hysteresis tracker that widens a stream back to full vocabulary when sustained
/// outside-shortlist tokens appear (e.g. CJK or rare scripts). Reset on `resetSeq`.
pub const WidenTracker = struct {
    out_bits: u32 = 0,
    total: u32 = 0,
    widened: bool = false,

    pub fn reset(t: *WidenTracker) void {
        t.* = .{};
    }

    pub fn observe(t: *WidenTracker, tok: u32) void {
        const outside: u32 = @intFromBool(!inShortlist(tok));
        t.out_bits = (t.out_bits << 1) | outside;
        if (t.total < (1 << 30)) t.total += 1;
        const cnt: u32 = @popCount(t.out_bits);
        if (cnt >= 6 or (t.total <= 32 and cnt >= 4 and cnt * 2 >= t.total)) {
            t.widened = true;
        }
    }

    pub fn observeSlice(t: *WidenTracker, ids: []const u32) void {
        for (ids) |tok| t.observe(tok);
    }
};

pub const RankSlice = struct {
    local_lo: usize,
    len: usize,
    global_lo: usize,
};

/// Returns the single 16-aligned shortlist slice owned by rank `rk` for TP=2 (`vp == 124160`).
/// Rank 0 owns `[0, 98304)` (global `0`); Rank 1 owns `[123840, 124160)` (global `248000`, len `320`).
pub fn rankShortlistSlice(rk: usize, vp: usize) ?RankSlice {
    if (vp * 2 != vocab_qwen4) return null;
    if (rk == 0) return .{ .local_lo = 0, .len = head_rows, .global_lo = 0 };
    if (rk == 1) return .{ .local_lo = tail_lo - vp, .len = tail_rows, .global_lo = tail_lo };
    return null;
}

/// Whether TP > 1 shortlist narrowing is supported for `(vocab, tp)`.
pub fn tpShortlistSupported(vocab: usize, tp: usize) bool {
    return vocab == vocab_qwen4 and tp == 2;
}
