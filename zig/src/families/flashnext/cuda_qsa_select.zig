const flashnext_geom = @import("cuda_shape.zig");
const std = @import("std");

/// The pure threshold check: m rows, last row ends at `ends`, max_rows rows and min_blocks per index_ratio block.
/// Defaults (3, 32768): the cluster form pays only for a few long rows — 128K tokens at ratio 4 on GB10.
pub fn clusteredWith(m: usize, ends: usize, max_rows: usize, min_blocks: usize) bool {
    return m <= max_rows and ends / 4 >= min_blocks; // index_ratio 4
}

/// TF_FLASHNEXT_QSA_SELECT_CL_WIDTH: the cluster's CTAs. kQsaClMax is 8 (the portable); the kernel reads
/// cl.num_blocks() everywhere, so 2/4/8 run identically. Anything else falls back to the default 8.
pub fn envClusterWidth(default_width: u32) u32 {
    const raw = @import("std").c.getenv("TF_FLASHNEXT_QSA_SELECT_CL_WIDTH") orelse return default_width;
    const w = @import("std").fmt.parseInt(u32, @import("std").mem.span(raw), 10) catch return default_width;
    return if (w == 2 or w == 4 or w == 8) w else default_width;
}

/// TF_FLASHNEXT_QSA_SELECT_CL_MAX_ROWS: the rows a clustered launch takes (default 3, allowed 1..64).
pub fn envClusterMaxRows(default_rows: usize) usize {
    const raw = @import("std").c.getenv("TF_FLASHNEXT_QSA_SELECT_CL_MAX_ROWS") orelse return default_rows;
    const r = @import("std").fmt.parseInt(usize, @import("std").mem.span(raw), 10) catch return default_rows;
    return if (r >= 1 and r <= 64) r else default_rows;
}

/// TF_FLASHNEXT_QSA_SELECT_CL_MIN_BLOCKS: the complete blocks a row must reach for the cluster form
/// (default 32768, allowed 1..1048576).
pub fn envClusterMinBlocks(default_blocks: usize) usize {
    const raw = @import("std").c.getenv("TF_FLASHNEXT_QSA_SELECT_CL_MIN_BLOCKS") orelse return default_blocks;
    const b = @import("std").fmt.parseInt(usize, @import("std").mem.span(raw), 10) catch return default_blocks;
    return if (b >= 1 and b <= 1048576) b else default_blocks;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Top-block selection a CTA a row, or a cluster of CTAs a row for a few long rows: the same bytes.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        /// CTAs a cluster a row (fn_qsa_select_cl's kQsaClMax).
        pub const cluster: u32 = 8;
        /// Rows a launch at most for the cluster form (one stream's drafted round); 8 rows take two waves on GB10.
        pub const cluster_rows: usize = 3;
        /// Complete blocks a row from which the cluster form pays on GB10 (128K tokens at ratio 4).
        pub const cluster_blocks: usize = 32768;

        /// Whether `m` rows whose last row ends at `ends` take the cluster form (env-tuned thresholds).
        pub fn clustered(m: usize, ends: usize) bool {
            const rows = envClusterMaxRows(cluster_rows);
            const blocks = envClusterMinBlocks(cluster_blocks);
            return clusteredWith(m, ends, rows, blocks);
        }

        /// `m` rows' selections from `scores` into the pass's id, count and flag rows.
        pub fn run(self: anytype, m: usize, ends: usize, pos: u64, ids: u64, nkr: u64, spr: u64, nb: usize) !void {
            var a: cuda.Args = .{};
            a.add(self.seq.scores);
            a.add(pos);
            a.add(ids);
            a.add(nkr);
            a.add(spr);
            a.add(wt.cint(nb));
            a.add(wt.cint(wt.index_idw));
            a.add(wt.cint(wt.index_top));
            a.add(wt.cint(wt.index_ratio));
            const rows: u32 = @intCast(m);
            if (self.k.select_cl) |f| if (clustered(m, ends)) {
                const w = envClusterWidth(cluster);
                const cfg: cuda.launch.Config = .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = w, .y = rows },
                    .block = .{ .x = 1024 },
                    .cluster = .{ .x = w },
                };
                return cuda.launch.launch(f, cfg, self.stream, &a);
            };
            try cuda.launch.launch(self.k.select, .{ .pdl = self.k.pdl, .grid = .{ .x = rows }, .block = .{ .x = 1024 } }, self.stream, &a);
        }
    };
}

test "the cluster form takes few rows over long contexts only" {
    const sel = NS(flashnext_geom.qwen4_moe);
    try std.testing.expect(sel.clustered(1, 1_000_000));
    try std.testing.expect(sel.clustered(3, 4 * 32768));
    try std.testing.expect(!sel.clustered(3, 4 * 32768 - 1));
    try std.testing.expect(!sel.clustered(4, 1_000_000));
}

test "clusteredWith is pure: defaults give the old form, custom thresholds widen it" {
    try std.testing.expect(clusteredWith(3, 4 * 32768, 3, 32768));
    try std.testing.expect(!clusteredWith(4, 4 * 32768, 3, 32768));
    try std.testing.expect(clusteredWith(8, 40_000, 8, 10_000));
    try std.testing.expect(!clusteredWith(8, 8, 1, 10_000));
}

test "env width clamps to the kQsaClMax-safe values" {
    try std.testing.expectEqual(@as(u32, 8), envClusterWidth(8));
    try std.testing.expectEqual(@as(u32, 8), envClusterWidth(1)); // unknown/garbage falls back
}
