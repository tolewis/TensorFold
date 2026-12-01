//! WP-3B-1: the host arithmetic of the down epilogue's convolution. `convYStock` is fuse.cl's `conv_y` and `commit3`
//! line for line (the window read from global memory, the taps stores, one bf16 round of `sum / SQRT5`);
//! `convYRegs` is the recurrence `tf_ink2_down_epilogue_fast` runs, with the window's first three values in registers.
//! The host test holds the two to the same bytes for one, two, four and eight rows, so the register form can be checked
//! without a device. Both use this file's rounding, so the test proves the recurrence, not the hardware's bf16.
const std = @import("std");

/// fuse.cl's SQRT5: the divisor of `conv_y`.
pub const sqrt5: f32 = 0x1.1e377ap+1;

/// One bf16 value as the f32 fuse.cl reads it.
fn bf2f(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// `intel_convert_bfloat16_as_ushort`: one round to bf16, ties to even.
fn f2bf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7F80_0000) == 0x7F80_0000) return @truncate((u >> 16) | @as(u32, if (u & 0xFFFF != 0) 1 else 0));
    return @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
}

/// fuse.cl's `conv_y`: the window from `history` and `current`, the taps stores (`commit1` bit 1 skips them), one bf16
/// round of `sum / SQRT5`.
pub fn convYStock(history: []const u16, current: []const u16, taps: []u16, weight: []const u16, r: usize, c: usize, channels: usize, commit1: u32) u16 {
    var window: [4]f32 = undefined;
    for (0..4) |tap| {
        const k = r + tap;
        window[tap] = bf2f(if (k < 3) history[k * channels + c] else current[(k - 3) * channels + c]);
    }
    if ((commit1 & 2) == 0) {
        if (r == 0) for (0..3) |k| {
            taps[k * channels + c] = history[k * channels + c];
        };
        taps[(r + 3) * channels + c] = current[r * channels + c];
    }
    var sum: f32 = bf2f(current[r * channels + c]);
    for (0..4) |tap| sum += bf2f(weight[c * 4 + tap]) * window[tap];
    return f2bf(sum / sqrt5);
}

/// `tf_ink2_down_epilogue_fast`'s recurrence: `state` holds the window's first three values (history[r], history[r + 1],
/// history[r + 2], which the shift register has advanced by earlier rows) and `y` the row's own combine result.
pub fn convYRegs(state: *const [3]u16, y: u16, taps: []u16, weight: []const u16, r: usize, c: usize, channels: usize, commit1: u32) u16 {
    if ((commit1 & 2) == 0) {
        if (r == 0) for (0..3) |k| {
            taps[k * channels + c] = state[k];
        };
        taps[(r + 3) * channels + c] = y;
    }
    var sum: f32 = bf2f(y);
    sum += bf2f(weight[c * 4 + 0]) * bf2f(state[0]);
    sum += bf2f(weight[c * 4 + 1]) * bf2f(state[1]);
    sum += bf2f(weight[c * 4 + 2]) * bf2f(state[2]);
    sum += bf2f(weight[c * 4 + 3]) * bf2f(y);
    return f2bf(sum / sqrt5);
}

/// fuse.cl's `commit3` for one row: the next history is history[1], history[2], current[0], read before any store.
pub fn commit3(history: []u16, current: []const u16, c: usize, channels: usize) void {
    const h1 = history[channels + c];
    const h2 = history[2 * channels + c];
    const cur = current[c];
    history[c] = h1;
    history[channels + c] = h2;
    history[2 * channels + c] = cur;
}

fn randBf(rnd: std.Random) u16 {
    const v: f32 = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -1024, 1024))) / 1024.0;
    return f2bf(v);
}

test "WP-3B-1: the register window is conv_y's, row for row" {
    const t = std.testing;
    const channels: usize = 6;
    const max_rows = 8;
    var prng = std.Random.DefaultPrng.init(0x3b1);
    const rnd = prng.random();
    for ([_]usize{ 1, 2, 4, 8 }) |rows| {
        for ([_]u32{ 0, 1, 2, 3 }) |commit1| {
            var history: [3 * channels]u16 = undefined;
            var weight: [4 * channels]u16 = undefined;
            var ys: [max_rows * channels]u16 = undefined;
            for (&history) |*v| v.* = randBf(rnd);
            for (&weight) |*v| v.* = randBf(rnd);
            for (&ys) |*v| v.* = randBf(rnd);
            // the stock path: current and conv_out in memory, the history committed only after the rows
            var taps_a: [11 * channels]u16 = @splat(0);
            var cur_a: [max_rows * channels]u16 = @splat(0);
            var out_a: [max_rows * channels]u16 = @splat(0);
            var hist_a = history;
            // the register path: the window in three registers, the same stores
            var taps_b: [11 * channels]u16 = @splat(0);
            var cur_b: [max_rows * channels]u16 = @splat(0);
            var out_b: [max_rows * channels]u16 = @splat(0);
            var hist_b = history;
            var c: usize = 0;
            while (c < channels) : (c += 1) {
                var st = [3]u16{ hist_b[c], hist_b[channels + c], hist_b[2 * channels + c] };
                var r: usize = 0;
                while (r < rows) : (r += 1) {
                    const y = ys[r * channels + c];
                    cur_a[r * channels + c] = y;
                    out_a[r * channels + c] = convYStock(&hist_a, &cur_a, &taps_a, &weight, r, c, channels, commit1);
                    cur_b[r * channels + c] = y;
                    out_b[r * channels + c] = convYRegs(&st, y, &taps_b, &weight, r, c, channels, commit1);
                    st[0] = st[1];
                    st[1] = st[2];
                    st[2] = y;
                }
                if ((commit1 & 1) != 0 and rows == 1) {
                    commit3(&hist_a, &cur_a, c, channels);
                    hist_b[c] = st[0];
                    hist_b[channels + c] = st[1];
                    hist_b[2 * channels + c] = st[2];
                }
            }
            try t.expectEqualSlices(u16, &out_a, &out_b);
            try t.expectEqualSlices(u16, &cur_a, &cur_b);
            try t.expectEqualSlices(u16, &taps_a, &taps_b);
            try t.expectEqualSlices(u16, &hist_a, &hist_b);
            // the taps of a row are the row's own value at (r + 3), and row 0's three history taps
            if ((commit1 & 2) == 0) {
                for (0..rows) |r| {
                    for (0..channels) |cc| {
                        try t.expectEqual(ys[r * channels + cc], taps_a[(r + 3) * channels + cc]);
                        if (r == 0) try t.expectEqual(history[cc], taps_a[cc]);
                    }
                }
            }
        }
    }
}
