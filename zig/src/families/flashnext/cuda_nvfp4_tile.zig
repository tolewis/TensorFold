//! Flash Next's NVFP4 expert tile: prompt tiles from factRows() rows, the 16-pair decode form below; same bits.
const std = @import("std");
const cuda = @import("cuda");

/// Rows from which NVFP4 experts take the prompt tiles (TF_FLASHNEXT_FACT_ROWS, 0 never), read once at load.
pub fn factRows() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_FACT_ROWS", 64) catch 64;
    return if (r == 0) std.math.maxInt(usize) else r;
}

/// Item pairs per n-row pass: FACT128 always; otherwise the prompt threshold or 16-pair decode.
pub fn size(k: anytype, n: usize) usize {
    if (k.forms.fact_rows == 128) return if (n >= 64) 128 else 16;
    if (n < k.forms.fact_rows) return 16;
    return cuda.experts.promptTile(.nvfp4);
}
/// FACT128 uses its WM=2 entries; K32 remains a 64-pair alternative; decode calls retain equal waves and the same bits.
pub fn run(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32) !void {
    if (pt == 64) if (k.expert_tile) |*tile| if (tile.takes(epi)) return tile.run(s, epi, in, l, p, out, items, skip);
    const launch = if (pt == 16) &cuda.experts_waves.run else if (pt == 128) &cuda.experts.Nvfp4Experts.runFact128 else &cuda.experts.Nvfp4Experts.runFact;
    return launch(&k.nvfp4, s, epi, in, l, p, out, items, skip);
}

/// The W4A4 tiles when this call takes them: opted in and loaded, a prompt form (not the 16-pair decode), rows enough.
/// `rows` is the row count of `in`: tokens for up, routed pairs for down. Kernels without the field never take them.
pub fn w4a4(k: anytype, pt: usize, epi: cuda.experts.Epi, l: cuda.experts.Layer, rows: usize) ?*const cuda.nvfp4_w4a4.W4a4 {
    if (comptime !@hasField(@typeInfo(@TypeOf(k)).pointer.child, "w4a4")) return null;
    if (pt == 16) return null;
    if (comptime @hasField(@TypeOf(k.forms), "w4a4_up_only")) {
        if (k.forms.w4a4_up_only and epi != .up) return null;
    }
    const w = if (k.w4a4) |*w| w else return null;
    return if (w.takes(cuda.nvfp4_w4a4.min_capability, epi, l, rows)) w else null;
}

/// The W4A8 down_f32 tiles when opted in (TF_FLASHNEXT_W4A8_DOWN=1), prompt form, rows enough.
pub fn w4a8(k: anytype, pt: usize, epi: cuda.experts.Epi, l: cuda.experts.Layer, rows: usize) ?*const cuda.nvfp4_w4a8.W4a8 {
    if (comptime !@hasField(@typeInfo(@TypeOf(k)).pointer.child, "w4a8")) return null;
    if (pt == 16) return null;
    const w = if (k.w4a8) |*w| w else return null;
    return if (w.takes(cuda.nvfp4_w4a8.min_capability, epi, l, rows)) w else null;
}

/// `run`, with the W4A4 / W4A8 tiles in its place when opted in and eligible.
pub fn runRows(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32, rows: usize) !void {
    if (w4a4(k, pt, epi, l, rows)) |w| return w.run(s, epi, in, l, p, out, items, skip, rows);
    if (w4a8(k, pt, epi, l, rows)) |w| return w.run(s, epi, in, l, p, out, items, skip, rows);
    return run(k, pt, s, epi, in, l, p, out, items, skip);
}

test {
    _ = @import("cuda_nvfp4_tile_test.zig");
}
