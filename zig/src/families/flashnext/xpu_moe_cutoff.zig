//! XPU_MOE_CUTOFF=1..512 host side of the prefix-safe MoE expert cutoff (zig/kernels/xpu/flashnext/fn_moe_cutoff.cl).
//!
//! A head-drafted verify window (w.held = rows - 1, no copy tokens, no tree) may cut off a speculative row r when
//! row r's live picks push the per-layer unique routed-expert budget past the cap: every mixer is strictly causal
//! inside the window, so rows 0..r-1 stay bit-identical while row r and everything deeper skip the routed expert
//! dispatch. LIVE_MASK bits only go 1 -> 0, so a cut row stays cut across all layers. This file keeps the kernel
//! handle bundle, the MS offset constants, the lane-side helpers (eligibility, first-cut row, forced-draft
//! mismatch truncation), and cpuSimulateCutoff, a host mirror of the kernel walks used by
//! xpu_moe_cutoff_test.zig.

const std = @import("std");

fn fillZeros(comptime T: type, comptime N: usize) [N]T {
    var out: [N]T = undefined;
    @memset(&out, std.mem.zeroes(T));
    return out;
}

/// The Level Zero kernel handle type.
pub const H = ?*anyopaque;

/// The three units of fn_moe_cutoff.cl (image flashnext_moecutoff / flashnext35_moecutoff).
pub const MoeCutoffKernels = struct {
    init: H = null,
    cutoff_mr: H = null,
    cutoff_multi_picks: H = null,
};

/// MultiSlotMeta byte offsets of the fn_moe_cutoff.cl MS_MS_I32(entry, i) reads (max_multi_slots = 8):
/// row_start = 32, row_len = 64, header = 96.
pub const ms_off_row_start: usize = 32;
pub const ms_off_row_len: usize = 64;
pub const ms_off_header: usize = 96;

/// The table stand-in for the .cl's anchor rows (MultislotMeta).
pub const MockMeta = struct {
    row_start: [8]i32,
    row_len: [8]i32,
    header: [8]i32,
};

/// A head-drafted, non-tree, single-window verify window is the only shape linear cutoff may touch.
pub fn eligibleWindow(held: u32, copy_len: usize, has_parents: bool, rows: usize) bool {
    return rows >= 2 and !has_parents and copy_len == 0 and held == rows - 1;
}

/// A DDTree verify window (`2..16` nodes, `tokens_len == rows - 1`, DFS pre-order parents) is eligible for
/// subtree-closed MoE branch pruning (`is_multislot == 2`).
pub fn eligibleTreeWindow(held: u32, tokens_len: usize, has_parents: bool, rows: usize) bool {
    return rows >= 2 and rows <= 16 and has_parents and held == 0 and tokens_len == rows - 1;
}

/// The first local row (1..rows-1) of the stream that LIVE_MASK cut; null when every row is live.
pub fn firstCutoffLocalRow(live_mask: u64, row_start: usize, rows: usize) ?usize {
    if (rows < 2) return null;
    var r: usize = 1;
    while (r < rows) : (r += 1) {
        if (row_start + r >= 64) return null;
        if ((live_mask >> @intCast(r + row_start)) & 1 == 0) return r;
    }
    return null;
}

/// Truncates verified drafts: forces drafts[first_cut - 1] to flip against sampled[first_cut - 1], so lane stops
/// at first_cut - 1 and keeps only the valid prefix rows 0..first_cut - 1 (the anchor + the matched drafts).
pub fn truncateVerifiedDrafts(live_mask: u64, row_start: usize, rows: usize, sampled: []const u32, drafts: []u32) ?usize {
    const first_cut = firstCutoffLocalRow(live_mask, row_start, rows) orelse return null;
    if (first_cut - 1 >= drafts.len or first_cut - 1 >= sampled.len) return null;
    drafts[first_cut - 1] = if (sampled[first_cut - 1] == 0) 1 else 0;
    return first_cut;
}

/// Flips `drafts[c - 1]` against `sampled[parents[c]]` for every cut tree node `c` (`1..rows-1`), guaranteeing
/// `lanes/verdict.zig` rejects every cut branch without entering any uncomputed subtree. Returns cut node count.
pub fn truncateVerifiedTreeDrafts(live_mask: u64, parents: []const i32, rows: usize, sampled: []const u32, drafts: []u32) usize {
    if (rows < 2 or parents.len < rows or sampled.len < rows or drafts.len < rows - 1) return 0;
    var cut_n: usize = 0;
    for (1..rows) |c| {
        if (c >= 64) break;
        if (((live_mask >> @intCast(c)) & 1) == 0) {
            const p_i = parents[c];
            if (p_i >= 0 and p_i < @as(i32, @intCast(rows))) {
                const p: usize = @intCast(p_i);
                drafts[c - 1] = if (sampled[p] == 0) 1 else 0;
                cut_n += 1;
            }
        }
    }
    return cut_n;
}

/// Host mirror of the kernel budget: single-stream row-by-row, or the multislot round-robin depth sweep where
/// the three anchors stay live whatever the cap. cut_rows[r] = PICK[r] = -1 for every cut row.
pub const Outcome = struct {
    mask: u64,
    cut_rows: [64]bool = fillZeros(bool, 64),
};

/// The .cl table accessor stand-in: reads the i-th int entry at byte off of the Meta table.
pub fn mkMeta(row_start: [8]i32, row_len: [8]i32, header: [8]i32) MockMeta {
    return .{ .row_start = row_start, .row_len = row_len, .header = header };
}

pub fn cpuSimulateCutoff(prev_mask: u64, rows: []const []const i32, fn_topk: usize, cutoff_cap_in: i32, is_multislot: bool, meta: MockMeta) Outcome {
    var res = Outcome{ .mask = prev_mask, .cut_rows = fillZeros(bool, 64) };
    var seen = fillZeros(u32, 2048);
    const mark = struct {
        fn call(seen_v: []u32, fill_in: i32) bool {
            if (fill_in < 0) return false;
            const fill: u32 = @intCast(fill_in);
            const bit: u32 = @as(u32, 1) << @as(u5, @intCast(fill % 32));
            const i: usize = @intCast(fill / 32);
            if ((seen_v[i] & bit) == 0) {
                seen_v[i] |= bit;
                return true;
            }
            return false;
        }
    }.call;
    const countRow = struct {
        fn call(seen_v: []const u32, row_picks: []const i32) i64 {
            var added: i64 = 0;
            for (row_picks, 0..) |fill_in, k| {
                if (fill_in < 0) continue;
                var dup = false;
                for (row_picks[0..k]) |prev| {
                    if (prev == fill_in) dup = true;
                }
                if (dup) continue;
                const fill: u32 = @intCast(fill_in);
                const bit: u32 = @as(u32, 1) << @as(u5, @intCast(fill % 32));
                const idx: usize = @intCast(fill / 32);
                if (idx < seen_v.len and (seen_v[idx] & bit) == 0) added += 1;
            }
            return added;
        }
    }.call;
    var cap: i64 = cutoff_cap_in;
    if (cap < 0) cap = 0;
    if (!is_multislot) {
        var mask = prev_mask;
        var unique: i64 = 0;
        for (rows[0][0..fn_topk]) |id| {
            if (mark(&seen, id)) unique += 1;
        }
        var r: usize = 1;
        while (r < rows.len and r < 64) : (r += 1) {
            if (((mask >> @intCast(r)) & 1) == 0) {
                mask &= (@as(u64, 1) << @intCast(r)) - 1;
                break;
            }
            const added = countRow(&seen, rows[r][0..fn_topk]);
            if (unique + added > cap) {
                mask &= (@as(u64, 1) << @intCast(r)) - 1;
                break;
            }
            for (rows[r][0..fn_topk]) |id| _ = mark(&seen, id);
            mask |= @as(u64, 1) << @intCast(r);
            unique += added;
        }
        res.mask = mask;
        for (1..rows.len) |q| {
            res.cut_rows[q] = ((mask >> @intCast(q)) & 1) == 0;
        }
        return res;
    }
    const slots: usize = @intCast(@min(meta.header[0], 8));
    const maxlen: usize = @intCast(@max(meta.header[2], 0));
    var mask = prev_mask;
    var unique: i64 = 0;
    for (0..slots) |s| {
        const rs: usize = @intCast(meta.row_start[s]);
        mask |= @as(u64, 1) << @intCast(rs);
        for (rows[rs][0..fn_topk]) |id| {
            if (mark(&seen, id)) unique += 1;
        }
    }
    var slot_cut = fillZeros(bool, 8);
    var d: usize = 1;
    while (d < maxlen and d < 48) : (d += 1) {
        for (0..slots) |s| {
            const rs: usize = @intCast(meta.row_start[s]);
            const len: usize = @intCast(meta.row_len[s]);
            if (len == 0 or d >= len or rs + len > rows.len) continue;
            if (slot_cut[s]) continue;
            const r = rs + d;
            if (((mask >> @intCast(r)) & 1) == 0) {
                for (d..len) |q| {
                    mask &= ~(@as(u64, 1) << @intCast(rs + q));
                    res.cut_rows[rs + q] = true;
                }
                slot_cut[s] = true;
                continue;
            }
            const added = countRow(&seen, rows[r][0..fn_topk]);
            if (unique + added > cap) {
                for (d..len) |q| {
                    mask &= ~(@as(u64, 1) << @intCast(rs + q));
                    res.cut_rows[rs + q] = true;
                }
                slot_cut[s] = true;
            } else {
                for (rows[r][0..fn_topk]) |id| _ = mark(&seen, id);
                mask |= @as(u64, 1) << @intCast(r);
                unique += added;
            }
        }
    }
    res.mask = mask;
    for (0..rows.len) |r| {
        var anchor = false;
        for (0..slots) |s| {
            if (r == @as(usize, @intCast(meta.row_start[s]))) anchor = true;
        }
        if (!anchor) res.cut_rows[r] = ((mask >> @intCast(r)) & 1) == 0;
    }
    return res;
}

/// Host mirror of `fn_moe_cutoff_mr` with `is_multislot == 2` (subtree-closed DDTree branch pruning).
pub fn cpuSimulateTreeCutoff(prev_mask: u64, rows: []const []const i32, anc_mask: []const u16, fn_topk: usize, cutoff_cap_in: i32) Outcome {
    var res = Outcome{ .mask = prev_mask, .cut_rows = fillZeros(bool, 64) };
    if (rows.len == 0) return res;
    var seen = fillZeros(u32, 2048);
    const mark = struct {
        fn call(seen_v: []u32, fill_in: i32) bool {
            if (fill_in < 0) return false;
            const fill: u32 = @intCast(fill_in);
            const bit: u32 = @as(u32, 1) << @as(u5, @intCast(fill % 32));
            const i: usize = @intCast(fill / 32);
            if ((seen_v[i] & bit) == 0) {
                seen_v[i] |= bit;
                return true;
            }
            return false;
        }
    }.call;
    const countRow = struct {
        fn call(seen_v: []const u32, row_picks: []const i32) i64 {
            var added: i64 = 0;
            for (row_picks, 0..) |fill_in, k| {
                if (fill_in < 0) continue;
                var dup = false;
                for (row_picks[0..k]) |prev| if (prev == fill_in) {
                    dup = true;
                };
                if (dup) continue;
                const fill: u32 = @intCast(fill_in);
                const bit: u32 = @as(u32, 1) << @as(u5, @intCast(fill % 32));
                const idx: usize = @intCast(fill / 32);
                if (idx < seen_v.len and (seen_v[idx] & bit) == 0) added += 1;
            }
            return added;
        }
    }.call;

    const full_mask: u64 = if (rows.len >= 64) ~@as(u64, 0) else ((@as(u64, 1) << @intCast(rows.len)) - 1);
    var mask: u64 = (prev_mask & full_mask) | 1;
    var cap: i64 = cutoff_cap_in;
    if (cap < 0) cap = 0;

    var unique: i64 = 0;
    for (rows[0][0..fn_topk]) |id| {
        if (mark(&seen, id)) unique += 1;
    }
    var r: usize = 1;
    while (r < rows.len and r < 16) : (r += 1) {
        const req: u64 = @as(u64, anc_mask[r] & ~(@as(u16, 1) << @intCast(r)));
        if (((mask >> @intCast(r)) & 1) == 0 or (mask & req) != req) {
            mask &= ~(@as(u64, 1) << @intCast(r));
            continue;
        }
        const added = countRow(&seen, rows[r][0..fn_topk]);
        if (unique + added > cap) {
            mask &= ~(@as(u64, 1) << @intCast(r));
            continue;
        }
        for (rows[r][0..fn_topk]) |id| _ = mark(&seen, id);
        mask |= @as(u64, 1) << @intCast(r);
        unique += added;
    }
    res.mask = mask;
    for (1..rows.len) |q| {
        res.cut_rows[q] = ((mask >> @intCast(q)) & 1) == 0;
    }
    return res;
}