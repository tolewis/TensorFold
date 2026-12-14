//! WP7-3 host unit tests: 0-ULP bit-exact parity for the vectorized prefill writeback+norm and dense mix
//! (fn_hc_wbn_v7_0/_moe/_slices, fn_hc_dense_mix8_v7) against the stock kernels, and the TF_FLASHNEXT_HC_PREFILL_V7 flag.
const std = @import("std");
const testing = std.testing;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% bias) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn rbf(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn warpSumButterfly(vals: [32]f32) f32 {
    var lane = vals;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        var next = lane;
        for (0..32) |i| next[i] = lane[i] + lane[i ^ off];
        lane = next;
    }
    return lane[0];
}

fn bsig(x: f32) f32 {
    return rbf(1.0 / (1.0 + tfExp(-x)));
}

// glue_math.cuh's tf_exp op for op: e^x within one ulp, x = j ln2 + f, degree-7 Taylor in f, 2^j in two factors.
fn tfExp(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x > 104.0) return std.math.inf(f32);
    if (x < -104.0) return 0.0;
    const j = @mulAdd(f32, x, 0x1.715476p+0, 0x1.8p+23) - 0x1.8p+23;
    var f = @mulAdd(f32, j, -0x1.62e4p-1, x);
    f = @mulAdd(f32, j, -0x1.7f7d1cp-20, f);
    var p: f32 = 0x1.a01a02p-13;
    p = @mulAdd(f32, p, f, 0x1.6c16c2p-10);
    p = @mulAdd(f32, p, f, 0x1.111112p-7);
    p = @mulAdd(f32, p, f, 0x1.555556p-5);
    p = @mulAdd(f32, p, f, 0x1.555556p-3);
    p = @mulAdd(f32, p, f, 0.5);
    p = @mulAdd(f32, p, f, 1.0);
    p = @mulAdd(f32, p, f, 1.0);
    const i: i32 = @intFromFloat(j);
    const a: f32 = @bitCast(@as(u32, if (i > 0) 0x7f000000 else 0x02000000));
    const b: f32 = @bitCast(@as(u32, @intCast(if (i > 0) i << 23 else (i + 250) << 23)));
    return (p * a) * b;
}

const D: usize = 2048;
const NC: usize = D / 256;
const SS: usize = 4;
const eps: f32 = 1e-5;

// The stock hc_writeback_norm<4>: every warp a 32-column band of the slice, the 5-step butterfly,
// the warps' totals summed serially, then the normalize's rinv and the normed rows.
fn stockWritebackNormSlices(h_init: []const u16, scale: []const f32, inj: []const u16, br: []const f32,
                            h_out: []u16, pss: []f32, norm_out: []u16) void {
    for (0..NC) |c| {
        var red: [8][SS]f32 = undefined;
        for (0..SS) |s| {
            for (0..8) |w| {
                var wv: [32]f32 = undefined;
                for (0..32) |l| {
                    const d = c * 256 + w * 32 + l;
                    const branch = rbf(br[d]);
                    const hv = rbf(@mulAdd(f32, branch, bf16ToF32(inj[s]), bf16ToF32(h_init[s * D + d])));
                    h_out[s * D + d] = f32ToBf16(hv);
                    wv[l] = hv * hv;
                }
                red[w][s] = warpSumButterfly(wv);
            }
            var total: f32 = 0.0;
            for (0..8) |w| total += red[w][s];
            pss[c * SS + s] = total;
        }
    }
    for (0..SS) |s| {
        var all: f32 = 0.0;
        for (0..NC) |c| all += pss[c * SS + s];
        const rinv = 1.0 / @sqrt(all / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            const col = s * D + d;
            norm_out[col] = f32ToBf16((bf16ToF32(h_out[col]) * rinv) * scale[col]);
        }
    }
}

// fn_hc_wbn_v7_slices: one warp a slice, a lane eight columns in uint4 groups. The lane-xor 2/1 steps are
// the stock butterfly's xor-16/xor-8 within a 4-lane group; then the lane-local xor 4/2/1; then the eight
// warps' totals summed serially through shfl reads of lane w*4.
fn v7WritebackNormSlices(h_init: []const u16, scale: []const f32, inj: []const u16, br: []const f32,
                         h_out: []u16, pss: []f32, norm_out: []u16) void {
    for (0..NC) |c| {
        for (0..SS) |s| {
            // lane[l][e] = (branch * inj + h)^2 for the lane's eight columns
            var lane: [32][8]f32 = undefined;
            for (0..32) |l| {
                for (0..8) |e| {
                    const d = c * 256 + l * 8 + e;
                    const branch = rbf(br[d]);
                    const hv = rbf(@mulAdd(f32, branch, bf16ToF32(inj[s]), bf16ToF32(h_init[s * D + d])));
                    h_out[s * D + d] = f32ToBf16(hv);
                    lane[l][e] = hv * hv;
                }
            }
            // the stock butterfly's xor-16 and xor-8: lane l pairs with l^2, then l^1, same e.
            var step: [32][8]f32 = undefined;
            for (0..32) |l| { for (0..8) |e| step[l][e] = lane[l][e] + lane[l ^ 2][e]; }
            for (0..32) |l| { for (0..8) |e| lane[l][e] = step[l][e] + step[l ^ 1][e]; }
            // the stock butterfly's xor-4/2/1, local to the lane.
            // every lane of a group holds the group's tree; each group's e-tree, then the eight groups'
            // totals sum in warp order through the shfl reads of lane w*4.
            var total: f32 = 0.0;
            for (0..8) |w| {
                var p: [8]f32 = lane[w * 4];
                for (0..4) |e| p[e] += p[e + 4];
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                total += p[0];
            }
            pss[c * SS + s] = total;
        }
    }
    for (0..SS) |s| {
        var all: f32 = 0.0;
        for (0..NC) |c| all += pss[c * SS + s];
        const rinv = 1.0 / @sqrt(all / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            const col = s * D + d;
            norm_out[col] = f32ToBf16((bf16ToF32(h_out[col]) * rinv) * scale[col]);
        }
    }
}

test "WP7-3 HC prefill v7: vectorized slices writeback+norm matches stock at 0 ULP" {
    var h_init: [SS * D]u16 = undefined;
    var scale: [SS * D]f32 = undefined;
    var inj: [SS]u16 = undefined;
    var br: [D]f32 = undefined;
    for (0..SS) |s| {
        inj[s] = f32ToBf16(0.25 + 0.125 * @as(f32, @floatFromInt(s)));
        for (0..D) |d| {
            const seed = @as(i32, @intCast((s * 37 + d * 13) % 41)) - 20;
            h_init[s * D + d] = f32ToBf16(@as(f32, @floatFromInt(seed)) * 0.0625);
            scale[s * D + d] = 0.75 + 0.001 * @as(f32, @floatFromInt((s * 19 + d) % 64));
        }
    }
    for (0..D) |d| {
        const seed = @as(i32, @intCast((d * 29) % 31)) - 15;
        br[d] = @as(f32, @floatFromInt(seed)) * 0.03125;
    }
    var h_ref: [SS * D]u16 = undefined;
    var pss_ref: [NC * SS]f32 = undefined;
    var norm_ref: [SS * D]u16 = undefined;
    stockWritebackNormSlices(&h_init, &scale, &inj, &br, &h_ref, &pss_ref, &norm_ref);
    var h_got: [SS * D]u16 = undefined;
    var pss_got: [NC * SS]f32 = undefined;
    var norm_got: [SS * D]u16 = undefined;
    v7WritebackNormSlices(&h_init, &scale, &inj, &br, &h_got, &pss_got, &norm_got);
    try testing.expectEqualSlices(u16, &h_ref, &h_got);
    try testing.expectEqualSlices(f32, &pss_ref, &pss_got);
    try testing.expectEqualSlices(u16, &norm_ref, &norm_got);
}

test "WP7-3 HC prefill v7: MoE writeback+norm (branch from Y and WTS) matches stock at 0 ULP" {
    const TOPK: usize = 8;
    const SLOTS: usize = 9;
    var h_init: [SS * D]u16 = undefined;
    var scale: [SS * D]f32 = undefined;
    var inj: [SS]u16 = undefined;
    var y: [SLOTS * D]f32 = undefined;
    var wts: [SLOTS]f32 = undefined;
    for (0..SS) |s| {
        inj[s] = f32ToBf16(0.5 - 0.125 * @as(f32, @floatFromInt(s)));
        for (0..D) |d| {
            const seed = @as(i32, @intCast((s * 41 + d * 7) % 37)) - 18;
            h_init[s * D + d] = f32ToBf16(@as(f32, @floatFromInt(seed)) * 0.0625);
            scale[s * D + d] = 0.5 + 0.002 * @as(f32, @floatFromInt((s * 23 + d) % 48));
        }
    }
    for (0..SLOTS) |k| {
        wts[k] = 0.125 * @as(f32, @floatFromInt(k)) + 0.0625;
        for (0..D) |d| {
            y[k * D + d] = @as(f32, @floatFromInt(@as(i32, @intCast((k * 17 + d * 11) % 29)) - 14)) * 0.03125;
        }
    }
    // stock fn_hc_writeback_norm_moe: acc = 0; k = 0..TOPK: acc = fma(Y[at*D+d], WTS[at], acc); branch = rbf(acc).
    var h_ref: [SS * D]u16 = undefined;
    var pss_ref: [NC * SS]f32 = undefined;
    var norm_ref: [SS * D]u16 = undefined;
    for (0..NC) |c| {
        var red: [8][SS]f32 = undefined;
        for (0..SS) |s| {
            for (0..8) |w| {
                var wv: [32]f32 = undefined;
                for (0..32) |l| {
                    const d = c * 256 + w * 32 + l;
                    var acc: f32 = 0.0;
                    for (0..TOPK + 1) |k| acc = @mulAdd(f32, y[k * D + d], wts[k], acc);
                    const branch = rbf(acc);
                    const hv = rbf(@mulAdd(f32, branch, bf16ToF32(inj[s]), bf16ToF32(h_init[s * D + d])));
                    h_ref[s * D + d] = f32ToBf16(hv);
                    wv[l] = hv * hv;
                }
                red[w][s] = warpSumButterfly(wv);
            }
            var total: f32 = 0.0;
            for (0..8) |w| total += red[w][s];
            pss_ref[c * SS + s] = total;
        }
    }
    for (0..SS) |s| {
        var all: f32 = 0.0;
        for (0..NC) |c| all += pss_ref[c * SS + s];
        const rinv = 1.0 / @sqrt(all / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            const col = s * D + d;
            norm_ref[col] = f32ToBf16((bf16ToF32(h_ref[col]) * rinv) * scale[col]);
        }
    }
    // v7: the same per-column chain, the same warp-per-slice butterfly decomposition.
    var h_got: [SS * D]u16 = undefined;
    var pss_got: [NC * SS]f32 = undefined;
    var norm_got: [SS * D]u16 = undefined;
    for (0..NC) |c| {
        for (0..SS) |s| {
            var lane: [32][8]f32 = undefined;
            for (0..32) |l| {
                for (0..8) |e| {
                    const d = c * 256 + l * 8 + e;
                    var acc: f32 = 0.0;
                    for (0..TOPK + 1) |k| acc = @mulAdd(f32, y[k * D + d], wts[k], acc);
                    const branch = rbf(acc);
                    const hv = rbf(@mulAdd(f32, branch, bf16ToF32(inj[s]), bf16ToF32(h_init[s * D + d])));
                    h_got[s * D + d] = f32ToBf16(hv);
                    lane[l][e] = hv * hv;
                }
            }
            var step: [32][8]f32 = undefined;
            for (0..32) |l| { for (0..8) |e| step[l][e] = lane[l][e] + lane[l ^ 2][e]; }
            for (0..32) |l| { for (0..8) |e| lane[l][e] = step[l][e] + step[l ^ 1][e]; }
            var total: f32 = 0.0;
            for (0..8) |w| {
                var p: [8]f32 = lane[w * 4];
                for (0..4) |e| p[e] += p[e + 4];
                p[0] += p[2];
                p[1] += p[3];
                p[0] += p[1];
                total += p[0];
            }
            pss_got[c * SS + s] = total;
        }
    }
    for (0..SS) |s| {
        var all: f32 = 0.0;
        for (0..NC) |c| all += pss_got[c * SS + s];
        const rinv = 1.0 / @sqrt(all / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            const col = s * D + d;
            norm_got[col] = f32ToBf16((bf16ToF32(h_got[col]) * rinv) * scale[col]);
        }
    }
    try testing.expectEqualSlices(u16, &h_ref, &h_got);
    try testing.expectEqualSlices(f32, &pss_ref, &pss_got);
    try testing.expectEqualSlices(u16, &norm_ref, &norm_got);
}

test "WP7-3 HC prefill v7: dense mix8 v7's 32-column group sums match stock fn_hc_dense_mix8 at 0 ULP" {
    var up: [SS * D]u16 = undefined;
    var normed: [SS * D]u16 = undefined;
    for (0..SS) |s| for (0..D) |d| {
        const seed = @as(i32, @intCast((s * 31 + d * 17) % 43)) - 21;
        up[s * D + d] = f32ToBf16(@as(f32, @floatFromInt(seed)) * 0.0625);
        normed[s * D + d] = f32ToBf16(@as(f32, @floatFromInt(@rem(seed * 3, 23))) * 0.03125);
    };
    // stock: a warp a 32-column group, the stream mean in column order, lane 0 summing its group in order.
    var mixed_ref: [D]u16 = undefined;
    var xsm_ref: [D / 32]f32 = undefined;
    for (0..D / 32) |g| {
        var row: [32]f32 = undefined;
        for (0..32) |l| {
            const d = g * 32 + l;
            var total: f32 = 0.0;
            for (0..SS) |s| {
                const at = s * D + d;
                const value = rbf(bsig(bf16ToF32(up[at])) * bf16ToF32(normed[at]));
                total += value;
            }
            const m = rbf(total / @as(f32, @floatFromInt(SS)));
            mixed_ref[d] = f32ToBf16(m);
            row[l] = m;
        }
        var sum: f32 = 0.0;
        for (0..32) |i| sum += row[i];
        xsm_ref[g] = sum;
    }
    // v7: a lane eight columns, the group's sm row holding them by column, the same serial sum in column order.
    var mixed_got: [D]u16 = undefined;
    var xsm_got: [D / 32]f32 = undefined;
    var sm: [64][33]f32 = undefined;
    for (0..64) |g| { for (0..33) |i| sm[g][i] = 0.0; }
    for (0..D / 2048) |by| {
        for (0..256) |tid| {
            const d0 = by * 2048 + tid * 8;
            var total: [8]f32 = @splat(0.0);
            for (0..SS) |s| {
                for (0..8) |e| {
                    const at = s * D + d0 + e;
                    total[e] += rbf(bsig(bf16ToF32(up[at])) * bf16ToF32(normed[at]));
                }
            }
            for (0..8) |e| {
                const m = rbf(total[e] / @as(f32, @floatFromInt(SS)));
                mixed_got[d0 + e] = f32ToBf16(m);
                sm[tid >> 2][(tid & 3) * 8 + e] = m;
            }
        }
    }
    for (0..64) |g| {
        var sum: f32 = 0.0;
        for (0..32) |i| sum += sm[g][i];
        xsm_got[g] = sum;
    }
    try testing.expectEqualSlices(u16, &mixed_ref, &mixed_got);
    try testing.expectEqualSlices(f32, &xsm_ref, &xsm_got);
}

test "WP7-3 HC prefill v7 env: unset, blank and 0 are off; 1 is on; anything else is refused" {
    const sys = @import("sys");
    const env = sys.env;
    const name: [:0]const u8 = "TF_FLASHNEXT_HC_PREFILL_V7";
    _ = env.unsetenv(name);
    try testing.expect(!try sys.environment.read(bool, name, false));
    for ([_][:0]const u8{ "", " ", "\t\n" }) |blank| {
        _ = env.setenv(name, blank, 1);
        try testing.expect(!try sys.environment.read(bool, name, false));
    }
    _ = env.setenv(name, "0", 1);
    try testing.expect(!try sys.environment.read(bool, name, false));
    _ = env.setenv(name, "1", 1);
    try testing.expect(try sys.environment.read(bool, name, false));
    for ([_][:0]const u8{ "2", "-1", "yes", "on", "true", "1 " }) |bad| {
        _ = env.setenv(name, bad, 1);
        try testing.expectError(error.InvalidEnvironment, sys.environment.read(bool, name, false));
    }
    _ = env.unsetenv(name);
}
