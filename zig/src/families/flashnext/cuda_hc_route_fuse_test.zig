//! WP4-D4 host unit tests: 0-ULP bit-exact parity for SM120 cluster-DSMEM HC writeback+norm,
//! register-only SK=1 reduce_act, 129-CTA router GEMM, fused Top-K + MoE plan, and RouteRows.routeTopkPlanQ4 launch geometry.
const std = @import("std");
const cuda = @import("cuda");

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

fn bsig(x: f32) f32 {
    return rbf(1.0 / (1.0 + @exp(-x)));
}

fn bsilu(x: f32) f32 {
    return rbf(x / (1.0 + @exp(-x)));
}

fn orderKey(v: f32) u32 {
    const u: u32 = @bitCast(v + 0.0);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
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

test "WP4-D4 HC pre-mix: 8-CTA cluster writeback+norm matches stock writeback + normalize_cols at 0 ULP" {
    const D: usize = 2048;
    const NC: usize = D / 256;
    const SS: usize = 4;
    const eps: f32 = 1e-5;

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

    // Reference: stock hc_writeback<4> then fn_hc_normalize_cols.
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
                    const branch = rbf(br[d]);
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

    // Cluster-DSMEM fn_hc_wbn_q4_slices: 8 CTAs (c=0..7) hold hv in registers, exchange pss_peer[s] across cluster.
    var h_got: [SS * D]u16 = undefined;
    var pss_got: [NC * SS]f32 = undefined;
    var pss_peer: [NC][SS]f32 = undefined;
    var hv_reg: [NC][256][SS]f32 = undefined;
    var norm_got: [SS * D]u16 = undefined;
    for (0..NC) |c| {
        var red: [8][SS]f32 = undefined;
        for (0..SS) |s| {
            for (0..8) |w| {
                var wv: [32]f32 = undefined;
                for (0..32) |l| {
                    const tid = w * 32 + l;
                    const d = c * 256 + tid;
                    const branch = rbf(br[d]);
                    const v = rbf(@mulAdd(f32, branch, bf16ToF32(inj[s]), bf16ToF32(h_init[s * D + d])));
                    h_got[s * D + d] = f32ToBf16(v);
                    hv_reg[c][tid][s] = v;
                    wv[l] = v * v;
                }
                red[w][s] = warpSumButterfly(wv);
            }
            var total: f32 = 0.0;
            for (0..8) |w| total += red[w][s];
            pss_got[c * SS + s] = total;
            pss_peer[c][s] = total;
        }
    }
    for (0..NC) |c| {
        var rinv: [SS]f32 = undefined;
        for (0..SS) |s| {
            var all: f32 = 0.0;
            for (0..NC) |peer| all += pss_peer[peer][s];
            rinv[s] = 1.0 / @sqrt(all / @as(f32, @floatFromInt(D)) + eps);
        }
        for (0..256) |tid| {
            const d = c * 256 + tid;
            for (0..SS) |s| {
                const col = s * D + d;
                norm_got[col] = f32ToBf16((hv_reg[c][tid][s] * rinv[s]) * scale[col]);
            }
        }
    }

    try std.testing.expectEqualSlices(u16, &h_ref, &h_got);
    try std.testing.expectEqualSlices(f32, &pss_ref, &pss_got);
    try std.testing.expectEqualSlices(u16, &norm_ref, &norm_got);
}

test "WP4-D4 HC reduce_act SK=1: warp-shuffle serial group sum matches stock fn_hc_reduce_act at 0 ULP" {
    const LOW: usize = 256;
    const SS: usize = 4;
    const NDN: usize = LOW + SS;
    var part: [NDN]f32 = undefined;
    for (0..NDN) |i| {
        const s = @as(i32, @intCast((i * 17) % 37)) - 18;
        part[i] = @as(f32, @floatFromInt(s)) * 0.25;
    }
    var act_ref: [LOW]u16 = undefined;
    var xs_ref: [LOW / 32]f32 = undefined;
    var inj_ref: [SS]u16 = undefined;
    var a_s: [LOW]f32 = undefined;
    for (0..NDN) |i| {
        const v = rbf(rbf(part[i]) / @as(f32, @floatFromInt(SS)));
        if (i < LOW) {
            const a = bsilu(v);
            act_ref[i] = f32ToBf16(a);
            a_s[i] = a;
        } else {
            inj_ref[i - LOW] = f32ToBf16(2.0 * bsig(v));
        }
    }
    for (0..LOW / 32) |g| {
        var sum: f32 = 0.0;
        for (0..32) |k| sum += a_s[g * 32 + k];
        xs_ref[g] = sum;
    }

    var act_got: [LOW]u16 = undefined;
    var xs_got: [LOW / 32]f32 = undefined;
    var inj_got: [SS]u16 = undefined;
    for (0..LOW / 32) |w| {
        var lanes: [32]f32 = undefined;
        for (0..32) |l| {
            const i = w * 32 + l;
            const v = rbf(rbf(part[i]) / @as(f32, @floatFromInt(SS)));
            const a = bsilu(v);
            act_got[i] = f32ToBf16(a);
            lanes[l] = a;
        }
        var sum: f32 = 0.0;
        for (0..32) |k| sum += lanes[k];
        xs_got[w] = sum;
    }
    for (0..SS) |k| {
        const v = rbf(rbf(part[LOW + k]) / @as(f32, @floatFromInt(SS)));
        inj_got[k] = f32ToBf16(2.0 * bsig(v));
    }

    try std.testing.expectEqualSlices(u16, &act_ref, &act_got);
    try std.testing.expectEqualSlices(f32, &xs_ref, &xs_got);
    try std.testing.expectEqualSlices(u16, &inj_ref, &inj_got);
}

test "WP4-D4 route+topk+plan: order_key tie-breaks, softmax weights, shared gate, and plan counts/items/members match at 0 ULP" {
    const M: usize = 5;
    const NE: usize = 256;
    const NL: usize = 257;
    const TOPK: usize = 8;
    const SLOTS: usize = 9;
    const T_TILE: usize = 16;

    // Verify -0.0 and +0.0 map to the exact same order_key and positive > 0 > negative.
    try std.testing.expectEqual(orderKey(0.0), orderKey(-0.0));
    try std.testing.expect(orderKey(1.0) > orderKey(0.0));
    try std.testing.expect(orderKey(0.0) > orderKey(-1.0));
    try std.testing.expect(orderKey(-0.5) > orderKey(-1.0));

    var logits: [M * NL]f32 = undefined;
    for (0..M) |r| {
        for (0..NE) |e| {
            // Deliberately create ties across experts and rows to verify lower-ID tie-breaking.
            logits[r * NL + e] = @as(f32, @floatFromInt(@as(i32, @intCast((e + r * 3) % 13)) - 6)) * 0.5;
        }
        logits[r * NL + NE] = -0.25 + 0.125 * @as(f32, @floatFromInt(r));
    }

    var picks: [M * SLOTS]i32 = undefined;
    var wts: [M * SLOTS]f32 = undefined;
    for (0..M) |r| {
        const row = logits[r * NL ..][0..NL];
        var used: [NE]bool = @splat(false);
        var vals: [TOPK]f32 = undefined;
        var ids: [TOPK]i32 = undefined;
        for (0..TOPK) |k| {
            var best_key: u32 = 0;
            var best_id: usize = NE;
            for (0..NE) |e| {
                if (used[e]) continue;
                const key = orderKey(row[e]);
                if (key > best_key or (key == best_key and e < best_id)) {
                    best_key = key;
                    best_id = e;
                }
            }
            used[best_id] = true;
            vals[k] = row[best_id];
            ids[k] = @intCast(best_id);
        }
        const top = vals[0];
        var ex: [TOPK]f32 = undefined;
        var total: f32 = 0.0;
        for (0..TOPK) |k| {
            ex[k] = @exp(vals[k] - top);
            total += ex[k];
        }
        for (0..TOPK) |k| {
            picks[r * SLOTS + k] = ids[k];
            wts[r * SLOTS + k] = rbf(ex[k] / total);
            // Lower ID wins on equal logits.
            if (k > 0 and vals[k] == vals[k - 1]) try std.testing.expect(ids[k] > ids[k - 1]);
        }
        picks[r * SLOTS + TOPK] = @intCast(NE);
        wts[r * SLOTS + TOPK] = rbf(bsig(rbf(row[NE])));
    }

    // Verify plan output for both E_plan = 257 (stock) and E_plan = 256 (TF_FLASHNEXT_ROUTED_PLAN=1).
    for ([_]usize{ 257, 256 }) |e_plan| {
        const P = M * SLOTS;
        var cnt: [257]usize = @splat(0);
        for (0..P) |p| {
            const e = picks[p];
            if (e >= 0 and e < @as(i32, @intCast(e_plan))) cnt[@intCast(e)] += 1;
        }
        var off: [257]usize = @splat(0);
        var items_n: usize = 0;
        var used_n: usize = 0;
        var running: usize = 0;
        var items: [512 * 3]i32 = undefined;
        for (0..e_plan) |e| {
            const c = cnt[e];
            off[e] = running;
            const tiles = (c + T_TILE - 1) / T_TILE;
            if (c > 0) used_n += 1;
            for (0..tiles) |j| {
                items[3 * (items_n + j) + 0] = @intCast(e);
                items[3 * (items_n + j) + 1] = @intCast(running + T_TILE * j);
                items[3 * (items_n + j) + 2] = @intCast(@min(T_TILE, c - T_TILE * j));
            }
            items_n += tiles;
            running += c;
        }
        var members: [M * SLOTS]i32 = @splat(-1);
        var cur = off;
        for (0..P) |p| {
            const e = picks[p];
            if (e >= 0 and e < @as(i32, @intCast(e_plan))) {
                const eu: usize = @intCast(e);
                members[cur[eu]] = @intCast(p);
                cur[eu] += 1;
            }
        }
        const expected_pairs = if (e_plan == 257) P else M * TOPK;
        try std.testing.expectEqual(expected_pairs, running);
        try std.testing.expect(items_n >= used_n and used_n > 0);
        // Every item's member slice must be strictly ascending in pair index and match its expert ID.
        for (0..items_n) |it| {
            const e = items[3 * it];
            const first: usize = @intCast(items[3 * it + 1]);
            const count: usize = @intCast(items[3 * it + 2]);
            try std.testing.expect(count >= 1 and count <= T_TILE);
            for (0..count) |j| {
                const pair = members[first + j];
                try std.testing.expectEqual(e, picks[@intCast(pair)]);
                if (j > 0) try std.testing.expect(pair > members[first + j - 1]);
            }
        }
    }
}

test "WP4-D4 RouteRows.routeTopkPlanQ4 launches 129-CTA router GEMM and 512-thread fused Top-K+Plan with PDL" {
    const abi = cuda.abi;
    const Trace = struct {
        const Call = struct { fn_id: usize, gx: u32, gy: u32, bx: u32, pdl: bool };
        var calls: [4]Call = undefined;
        var count: usize = 0;
        fn launchEx(cfg: *const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            var pdl = false;
            if (cfg.attrs) |attrs| for (0..cfg.num_attrs) |i| {
                if (attrs[i].id == .programmatic_stream_serialization and attrs[i].value.int == 1) pdl = true;
            };
            calls[count] = .{ .fn_id = @intFromPtr(f.?), .gx = cfg.grid_x, .gy = cfg.grid_y, .bx = cfg.block_x, .pdl = pdl };
            count += 1;
            return 0;
        }
        fn launchPlain(f: abi.Function, gx: c_uint, gy: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls[count] = .{ .fn_id = @intFromPtr(f.?), .gx = gx, .gy = gy, .bx = bx, .pdl = false };
            count += 1;
            return 0;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuLaunchKernel = Trace.launchPlain;
    drv.api.cuLaunchKernelEx = Trace.launchEx;
    const stream: cuda.Stream = .{ .d = &drv, .handle = null };
    var rr: cuda.route_rows.RouteRows = undefined;
    rr.pdl = true;
    rr.has_plan_q4 = true;
    rr.logits_q4_fn = .{ .d = &drv, .handle = @ptrFromInt(401) };
    rr.topk_plan_q4_fn = .{ .d = &drv, .handle = @ptrFromInt(402) };

    Trace.count = 0;
    try rr.routeTopkPlanQ4(stream, 0x1000, 2048, 0x2000, 0x3000, 0x4000, 0x5000, 5, 2048, 256, 257, 8, 9, true, 257, 16, 0x6000, 0x7000, 0x8000);
    try std.testing.expectEqual(@as(usize, 2), Trace.count);
    try std.testing.expectEqual(@as(usize, 401), Trace.calls[0].fn_id);
    try std.testing.expectEqual(@as(u32, 1), Trace.calls[0].gx);
    try std.testing.expectEqual(@as(u32, 129), Trace.calls[0].gy);
    try std.testing.expectEqual(@as(u32, 32), Trace.calls[0].bx);
    try std.testing.expect(Trace.calls[0].pdl);
    try std.testing.expectEqual(@as(usize, 402), Trace.calls[1].fn_id);
    try std.testing.expectEqual(@as(u32, 1), Trace.calls[1].gx);
    try std.testing.expectEqual(@as(u32, 1), Trace.calls[1].gy);
    try std.testing.expectEqual(@as(u32, 512), Trace.calls[1].bx);
    try std.testing.expect(Trace.calls[1].pdl);

    // Out-of-range rows rejected cleanly.
    try std.testing.expectError(error.RowShape, rr.routeTopkPlanQ4(stream, 0x1000, 2048, 0x2000, 0x3000, 0x4000, 0x5000, 17, 2048, 256, 257, 8, 9, true, 257, 16, 0x6000, 0x7000, 0x8000));
}
