//! WP-3D pure-Zig bit-exact contract tests for `fn_gdn_chain_v8` vs `fn_gdn_rows` (`warp_sum` tree order).
const std = @import("std");
const testing = std.testing;
const vs = @import("cuda_gdn_vsplit.zig");

const nk = vs.nk;
const nv = vs.nv;
const dk = vs.dk;
const dv = vs.dv;

/// RTNE BF16 rounding matching `__bfloat162float(__float2bfloat16_rn(x))`.
fn bf(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F800000) == 0x7F800000) return x;
    const lsb = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @bitCast(rounded & 0xFFFF0000);
}

/// `fn_gdn_rows` 32-lane `warp_sum` reduction (XOR offsets 16, 8, 4, 2, 1).
fn warpSum32(lanes: [32]f32) f32 {
    var x = lanes;
    var off: usize = 16;
    while (off >= 1) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = x[l] + x[l ^ off];
        x = next;
    }
    return x[0];
}

/// `gdn_vsplit::tree<16>` reduction (in-thread 2->1 per thread t=0..15, then XOR masks 8, 4, 2, 1).
fn tree16(x_in: [16][2]f32) f32 {
    var r: [16]f32 = undefined;
    for (0..16) |t| r[t] = x_in[t][0] + x_in[t][1];
    var m: usize = 8;
    while (m >= 1) : (m >>= 1) {
        var next: [16]f32 = undefined;
        for (0..16) |t| next[t] = r[t] + r[t ^ m];
        r = next;
    }
    return r[0];
}

/// CPU mirror of `fn_gdn_chain_v8` (GQA-2x 16x10 grid, 13/12 rows/head, TPR=16, `tree<16>`, `cut0`/`cut1`, aliasing safe).
fn runChainV8(
    qn: []const f32,
    kn: []const f32,
    v: []const f32,
    gb: []const f32,
    state_in: []const f32,
    state_out: []f32,
    rows: usize,
    ys_out: []f32,
    cut0: usize,
    cut0_state: ?[]f32,
    cut1: usize,
    cut1_state: ?[]f32,
) void {
    const batches = (rows + vs.steps - 1) / vs.steps;
    for (0..nk) |hk| {
        for (0..vs.v_splits) |split| {
            const nrows: usize = if (split < 8) 13 else 12;
            const dv0: usize = if (split < 8) split * 13 else 104 + (split - 8) * 12;
            for (0..vs.heads_per_blk) |hs| {
                const hv = hk * vs.heads_per_blk + hs;
                for (0..nrows) |local_row| {
                    const row = dv0 + local_row;
                    const sbase = (hv * dv + row) * dk;
                    var s: [16][2][4]f32 = undefined;
                    for (0..16) |t| {
                        for (0..2) |l| {
                            for (0..4) |i| {
                                s[t][l][i] = state_in[sbase + (l * 16 + t) * 4 + i];
                            }
                        }
                    }
                    for (0..batches) |bi| {
                        const r0 = bi * vs.steps;
                        const n = @min(vs.steps, rows - r0);
                        for (0..n) |rr| {
                            const r = r0 + rr;
                            const kbase = (r * nk + hk) * dk;
                            const vv = v[(r * nv + hv) * dv + row];
                            const g = gb[(r * nv + hv) * 2];
                            const beta = gb[(r * nv + hv) * 2 + 1];
                            var x: [16][2]f32 = undefined;
                            for (0..16) |t| {
                                for (0..2) |l| {
                                    var kv: f32 = 0.0;
                                    for (0..4) |i| {
                                        const c = (l * 16 + t) * 4 + i;
                                        s[t][l][i] = s[t][l][i] * g;
                                        kv = kv + s[t][l][i] * kn[kbase + c];
                                    }
                                    x[t][l] = kv;
                                }
                            }
                            const kv = tree16(x);
                            const delta = (vv - kv) * beta;
                            for (0..16) |t| {
                                for (0..2) |l| {
                                    var o: f32 = 0.0;
                                    for (0..4) |i| {
                                        const c = (l * 16 + t) * 4 + i;
                                        s[t][l][i] = s[t][l][i] + kn[kbase + c] * delta;
                                        o = o + s[t][l][i] * qn[kbase + c];
                                    }
                                    x[t][l] = o;
                                }
                            }
                            ys_out[(r * nv + hv) * dv + row] = bf(tree16(x));
                            const done = r + 1;
                            if (done == cut0) {
                                if (cut0_state) |cs| {
                                    for (0..16) |t| for (0..2) |l| for (0..4) |i| {
                                        cs[sbase + (l * 16 + t) * 4 + i] = s[t][l][i];
                                    };
                                }
                            }
                            if (done == cut1) {
                                if (cut1_state) |cs| {
                                    for (0..16) |t| for (0..2) |l| for (0..4) |i| {
                                        cs[sbase + (l * 16 + t) * 4 + i] = s[t][l][i];
                                    };
                                }
                            }
                        }
                    }
                    for (0..16) |t| for (0..2) |l| for (0..4) |i| {
                        state_out[sbase + (l * 16 + t) * 4 + i] = s[t][l][i];
                    };
                }
            }
        }
    }
}

/// CPU mirror of `fn_gdn_rows` (32-lane `warp_sum` reference).
fn runGdnRows(
    qn: []const f32,
    kn: []const f32,
    v: []const f32,
    gb: []const f32,
    state_in: []const f32,
    state_out: []f32,
    rows: usize,
    ys_out: []f32,
) void {
    @memcpy(state_out, state_in);
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        for (0..dv) |row| {
            const sbase = (hv * dv + row) * dk;
            for (0..rows) |r| {
                const kbase = (r * nk + hk) * dk;
                const vv = v[(r * nv + hv) * dv + row];
                const g = gb[(r * nv + hv) * 2];
                const beta = gb[(r * nv + hv) * 2 + 1];
                var lanes: [32]f32 = undefined;
                for (0..32) |lane| {
                    var kv: f32 = 0.0;
                    for (0..4) |i| {
                        const c = lane * 4 + i;
                        state_out[sbase + c] = state_out[sbase + c] * g;
                        kv = kv + state_out[sbase + c] * kn[kbase + c];
                    }
                    lanes[lane] = kv;
                }
                const kv = warpSum32(lanes);
                const delta = (vv - kv) * beta;
                for (0..32) |lane| {
                    var o: f32 = 0.0;
                    for (0..4) |i| {
                        const c = lane * 4 + i;
                        state_out[sbase + c] = state_out[sbase + c] + kn[kbase + c] * delta;
                        o = o + state_out[sbase + c] * qn[kbase + c];
                    }
                    lanes[lane] = o;
                }
                ys_out[(r * nv + hv) * dv + row] = bf(warpSum32(lanes));
            }
        }
    }
}

fn fillTest(prng: *std.Random.DefaultPrng, slice: []f32, scale: f32) void {
    const r = prng.random();
    for (slice) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

fn expectBitExact(a: []const f32, b: []const f32) !void {
    try testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| {
        try testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "cuda_gdn_vsplit: geometry constants and env parsing" {
    try testing.expectEqual([3]u32{ 16, 10, 1 }, vs.grid());
    try testing.expectEqual(@as(u32, 416), vs.threads);
    try testing.expectEqual(@as(u32, 36864), vs.smem_bytes);
    try testing.expectEqual(@as(usize, 0), vs.row_bytes % 16);
    try testing.expect(!vs.enabled(null));
    try testing.expect(!vs.enabled(""));
    try testing.expect(!vs.enabled("0"));
    try testing.expect(!vs.enabled("true"));
    try testing.expect(vs.enabled("1"));
    try testing.expect(vs.enabled(" 1\n"));
}

test "cuda_gdn_vsplit: 0-ULP bit-exact parity vs fn_gdn_rows across row counts, in-place, and cuts" {
    const gpa = testing.allocator;
    const state_len = nv * dv * dk;
    const max_rows: usize = 33;
    const qn = try gpa.alloc(f32, max_rows * nk * dk);
    defer gpa.free(qn);
    const kn = try gpa.alloc(f32, max_rows * nk * dk);
    defer gpa.free(kn);
    const v = try gpa.alloc(f32, max_rows * nv * dv);
    defer gpa.free(v);
    const gb = try gpa.alloc(f32, max_rows * nv * 2);
    defer gpa.free(gb);
    const st_init = try gpa.alloc(f32, state_len);
    defer gpa.free(st_init);
    const st_v8 = try gpa.alloc(f32, state_len);
    defer gpa.free(st_v8);
    const st_ref = try gpa.alloc(f32, state_len);
    defer gpa.free(st_ref);
    const ys_v8 = try gpa.alloc(f32, max_rows * nv * dv);
    defer gpa.free(ys_v8);
    const ys_ref = try gpa.alloc(f32, max_rows * nv * dv);
    defer gpa.free(ys_ref);

    var prng = std.Random.DefaultPrng.init(0x5090_3D00);
    fillTest(&prng, qn, 1.5);
    fillTest(&prng, kn, 1.2);
    fillTest(&prng, v, 3.0);
    fillTest(&prng, st_init, 0.75);
    for (0..max_rows * nv) |i| {
        gb[2 * i] = 0.6 + 0.39 * prng.random().float(f32);
        gb[2 * i + 1] = 0.1 + 0.8 * prng.random().float(f32);
    }
    v[0] = -1234.5;
    v[17] = 9876.25;

    for ([_]usize{ 0, 1, 15, 16, 17, 33 }) |rows| {
        const ylen = rows * nv * dv;
        runChainV8(qn, kn, v, gb, st_init, st_v8, rows, ys_v8[0..ylen], 0, null, 0, null);
        runGdnRows(qn, kn, v, gb, st_init, st_ref, rows, ys_ref[0..ylen]);
        try expectBitExact(st_v8, st_ref);
        try expectBitExact(ys_v8[0..ylen], ys_ref[0..ylen]);

        @memcpy(st_v8, st_init);
        runChainV8(qn, kn, v, gb, st_v8, st_v8, rows, ys_v8[0..ylen], 0, null, 0, null);
        try expectBitExact(st_v8, st_ref);
        try expectBitExact(ys_v8[0..ylen], ys_ref[0..ylen]);
    }

    const c0 = try gpa.alloc(f32, state_len);
    defer gpa.free(c0);
    const c1 = try gpa.alloc(f32, state_len);
    defer gpa.free(c1);
    runChainV8(qn, kn, v, gb, st_init, st_v8, 33, ys_v8, 7, c0, 23, c1);

    runGdnRows(qn, kn, v, gb, st_init, st_ref, 7, ys_ref[0 .. 7 * nv * dv]);
    try expectBitExact(c0, st_ref);

    runGdnRows(qn, kn, v, gb, st_init, st_ref, 23, ys_ref[0 .. 23 * nv * dv]);
    try expectBitExact(c1, st_ref);
}
