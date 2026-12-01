//! WP-4A (`TF_DFLASH2_Q4=1`): the launch of `tf_ink2_dense_nvfp4_ngen` (image `ink2_dense_nvfp4_ngen`), DFlash 2's
//! NVFP4 dense projections. One launch writes 1 to 3 segments that share the input rows: q, k and v; gate and up; or
//! one projection. The weights are `dflash2_nvfp4.zig`'s device images. Pointers are device addresses.
const std = @import("std");
const xpu = @import("xpu");
pub const format = @import("dflash2_nvfp4.zig");

pub const symbol: [:0]const u8 = "tf_ink2_dense_nvfp4_ngen";
/// Arguments: X, W0, W1, W2, Y0, Y1, Y2, k, n0, n1, n2, rows.
pub const args: u32 = 12;

pub const Ref = ?*anyopaque;

/// One output of a launch: the matrix image `w` [n][k] and the BF16 output `y` [rows][n].
pub const Segment = struct { w: Ref, y: Ref, n: u32 };

pub const Kernels = struct {
    kernel: xpu.Kernel,

    pub fn load(module: xpu.Module) !Kernels {
        return .{ .kernel = try module.kernel(symbol, format.threads) };
    }

    pub fn deinit(k: *Kernels) void {
        k.kernel.deinit();
        k.* = undefined;
    }
};

/// y_s[rows][n_s] = bf16(x[rows][width] . w_s[n_s][width]) for the 1 to 3 segments in one launch.
pub fn project(k: *const Kernels, s: xpu.Stream, x: Ref, segs: []const Segment, width: u32, rows: u32) !void {
    if (segs.len == 0 or segs.len > format.max_segments) return error.BadDenseNvfp4Shape;
    var n: [format.max_segments]u32 = @splat(0);
    var w: [format.max_segments]Ref = @splat(segs[0].w);
    var y: [format.max_segments]Ref = @splat(segs[0].y);
    for (segs, 0..) |seg, i| {
        n[i] = seg.n;
        w[i] = seg.w;
        y[i] = seg.y;
    }
    if (!format.launchFits(n, width, rows)) return error.BadDenseNvfp4Shape;
    try xpu.launch.dispatch(k.kernel, s, format.grid(n, rows), .{ x, w[0], w[1], w[2], y[0], y[1], y[2], width, n[0], n[1], n[2], rows });
}

test "the dense NVFP4 launch names one kernel of 12 arguments, a 64-lane group" {
    try std.testing.expectEqualStrings("tf_ink2_dense_nvfp4_ngen", symbol);
    try std.testing.expectEqual(@as(u32, 12), args);
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, format.threads);
}
