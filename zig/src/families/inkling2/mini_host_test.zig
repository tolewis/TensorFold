//! Inkling 2 Mini (inkling2_loop) on the host: its config.json, the loop's visits and slots, the weight map against
//! the published headers (folded fixtures), each layer's expert precision and what the loop parse refuses.
const std = @import("std");
const config = @import("config.zig");
const names = @import("names.zig");
const plan = @import("plan.zig");
const st = @import("safetensors");
const unfold = @import("names_test.zig").unfold;

const t = std.testing;
pub const mini = @embedFile("fixtures/mini_config.json");
const model_fixture = @embedFile("fixtures/mini_model_header.txt");
const mtp_fixture = @embedFile("fixtures/mini_mtp_header.txt");

fn parse(a: std.mem.Allocator) !config.Config {
    var why: config.Why = .{};
    return config.parse(a, mini, &why);
}

fn refused(from: []const u8, to: []const u8, want: anyerror, says: []const u8) !void {
    if (std.mem.count(u8, mini, from) != 1) return error.EditAnchor;
    const edited = try std.mem.replaceOwned(u8, t.allocator, mini, from, to);
    defer t.allocator.free(edited);
    var why: config.Why = .{};
    try t.expectError(want, config.parse(t.allocator, edited, &why));
    if (std.mem.indexOf(u8, why.text(), says) == null) {
        std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why.text(), says });
        return error.TestUnexpectedResult;
    }
}

test "Mini's config.json parses: 24 layers, a core of 6..17 three times (48 visits), rank 64, taps by visit" {
    const c = try parse(t.allocator);
    try t.expectEqual(@as(u32, 2304), c.text.hidden);
    try t.expectEqual(@as(u32, 24), c.text.layers);
    try t.expectEqual(config.Heads{ .q = 24, .kv = 8, .dim = 128 }, c.text.global);
    try t.expectEqual(config.Heads{ .q = 24, .kv = 8, .dim = 128 }, c.text.local);
    try t.expectEqual(@as(u32, 128), c.text.experts);
    try t.expectEqual(@as(u32, 1152), c.text.expert_inter);
    try t.expectEqual(@as(u32, 8192), c.text.log_floor);
    try t.expectEqual(config.Loop{ .start = 6, .end = 18, .passes = 3, .rank = 64 }, c.text.loop.?);
    try t.expectEqual(@as(u32, 48), c.text.visits());
    const m = c.mtp.?;
    try t.expectEqual(@as(u32, 3), m.layers);
    try t.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, m.taps[0..m.taps_n]);
}

test "Mini's visits: prelude 0..5, the core three passes, coda 18..23; 40 sliding, 8 full and 48 conv slots" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parse(a);
    var prec: [24]plan.Precision = undefined;
    try names.precisions(try unfold(a, model_fixture, "inkling2-mini-model"), 24, &prec);
    const p = try plan.build(&c.text, &prec);
    const v = &p.visits;
    try t.expectEqual(@as(u32, 48), v.len);
    try t.expectEqual(@as(u32, 40), v.count(.sliding));
    try t.expectEqual(@as(u32, 8), v.count(.full));
    try t.expectEqual(@as(u32, 48), v.count(.conv));
    try t.expectEqual(@as(u32, 1), p.pre_blocks);
    try t.expectEqual(@as(u32, 1), p.bank_blocks);
    for (v.slice(), 0..) |s, k| {
        const want: u32 = if (k < 6) @intCast(k) else if (k < 42) 6 + @as(u32, @intCast(k - 6)) % 12 else @intCast(k - 24);
        try t.expectEqual(want, s.layer);
        try t.expectEqual(@as(u8, if (k < 6 or k >= 42) 0 else @intCast((k - 6) / 12)), s.pass);
        try t.expectEqual(k >= 18 and k < 42, p.messages(@intCast(k)));
        try t.expectEqual(k == 18 or k == 30, p.restarts(@intCast(k)));
        try t.expectEqual(@as(?u16, @intCast(k)), s.of(.conv));
    }
    // the taps' visits: 5 is L5 pass 0, 23 is L11 pass 1, 41 is L17 pass 2 (global slots 0, 3 and 6); 48 the output
    for ([_]u32{ 5, 23, 41 }, [_]u32{ 5, 11, 17 }, [_]u16{ 0, 3, 6 }) |tap, layer, full| {
        const s = v.steps[(try v.tap(tap)).input];
        try t.expectEqual(layer, s.layer);
        try t.expectEqual(@as(?u16, full), s.of(.full));
    }
    try t.expectEqual(@as(@TypeOf(try v.tap(48)), .output), try v.tap(48));
    try t.expectEqual(@as(u32, 5), p.coreIndex(23));
    try t.expectEqual(@as(u32, 0), p.coreIndex(3));
}

test "Mini's folded headers unfold to its 1244 and 54 tensors, digests equal" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try t.expectEqual(@as(usize, 1244), (try unfold(arena.allocator(), model_fixture, "inkling2-mini-model")).count());
    try t.expectEqual(@as(usize, 54), (try unfold(arena.allocator(), mtp_fixture, "inkling2-mini-mtp")).count());
}

test "the map names exactly Mini's tensors: controllers, cross-pass queries, NVFP4 L0-19 and MXFP8 L20-23" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parse(a);
    const entries = try unfold(a, model_fixture, "inkling2-mini-model");
    const r = try names.check(a, &c, entries, .model);
    try t.expectEqual(@as(usize, 1244), r.expected);
    try t.expect(r.clean());
    var prec: [24]plan.Precision = undefined;
    try names.precisions(entries, 24, &prec);
    for (prec, 0..) |p, i| try t.expectEqual(if (i < 20) plan.Precision.nvfp4 else plan.Precision.mxfp8, p);
    const mtp = try names.check(a, &c, try unfold(a, mtp_fixture, "inkling2-mini-mtp"), .mtp);
    try t.expectEqual(@as(usize, 54), mtp.expected);
    try t.expect(mtp.clean());
}

test "a missing controller and a wrong cross-pass shape are reported by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parse(a);
    const all = try unfold(a, model_fixture, "inkling2-mini-model");
    var kept: st.Header = .empty;
    for (all.keys(), all.values()) |name, e| {
        var x = e;
        if (std.mem.eql(u8, name, "model.llm.layers.9.controllers.v.gain_weight")) continue;
        if (std.mem.eql(u8, name, "model.llm.middle_cycle_cross_pass_kv_queries")) x.shape[0] = 12;
        try kept.put(a, name, x);
    }
    const r = try names.check(a, &c, kept, .model);
    try t.expectEqual(@as(usize, 1), r.missing.items.len);
    try t.expectEqualStrings("model.llm.layers.9.controllers.v.gain_weight", r.missing.items[0]);
    try t.expectEqual(@as(usize, 1), r.wrong.items.len);
    try t.expectEqualStrings("model.llm.middle_cycle_cross_pass_kv_queries", r.wrong.items[0]);
}

test "the loop parse refuses is_varloop, a core off the blocks, one pass, a wide rank and a loop on Small by name" {
    try refused("\"is_varloop\": false", "\"is_varloop\": true", error.Unsupported, "is_varloop must be false");
    try refused("\"core_end\": 18", "\"core_end\": 17", error.Layout, "not whole blocks of 6");
    try refused("\"core_end\": 18", "\"core_end\": 30", error.Layout, "not whole blocks of 6");
    try refused("\"num_passes\": 3", "\"num_passes\": 1", error.Layout, "at least 2");
    try refused("\"gate_rank\": 64", "\"gate_rank\": 129", error.Layout, "gate_rank 129 at most 128");
    try refused("\"num_passes\": 3", "\"num_passes\": 40", error.Layout, "the plan tables hold 256");
    try refused("\"loop_config\"", "\"loop_cfg\"", error.BadConfig, "no loop_config");
    try refused("\"attn_res_normalize_values\": true", "\"attn_res_normalize_values\": false", error.Unsupported, "attn_res_normalize_values");
    try refused("\"model_type\": \"inkling2_loop\"", "\"model_type\": \"inkling2\"", error.NotInkling2, "inkling2_loop");
    try refused("23,\n      41,", "41,\n      23,", error.Layout, "must rise");
    try refused("23,\n      41,", "23,\n      49,", error.Layout, "a layer the backbone does not have");
}

test "Small with a loop_config is refused: the loop needs model_type inkling2_loop" {
    const tiny = @import("config_test.zig").tiny;
    const from = "\"n_layers_per_attn_res_block\": 6,";
    const to = from ++ " \"loop_config\": {\"core_start\": 6, \"core_end\": 12, \"num_passes\": 2, \"gate_rank\": 8},";
    const edited = try std.mem.replaceOwned(u8, t.allocator, tiny, from, to);
    defer t.allocator.free(edited);
    var why: config.Why = .{};
    try t.expectError(error.Unsupported, config.parse(t.allocator, edited, &why));
    try t.expectEqualStrings("loop_config needs model_type inkling2_loop", why.text());
}

test "Mini's quantization_config goes through core.modelopt: NVFP4 without config_groups, FP8 refused" {
    try refused("\"quant_algo\": \"NVFP4\"", "\"quant_algo\": \"FP8\"", error.Quant, "ModelOpt FP8");
    try refused("\"quant_method\": \"modelopt\"", "\"quant_method\": \"awq\"", error.Quant, "no ModelOpt quantization_config");
}

/// A file's header read from disk (the shard holds data too; only the header is read).
fn headerOf(a: std.mem.Allocator, dir: []const u8, file: []const u8) !st.Header {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, file });
    const f = try std.Io.Dir.cwd().openFile(t.io, path, .{});
    defer f.close(t.io);
    var prefix: [8]u8 = undefined;
    if (try f.readPositionalAll(t.io, &prefix, 0) != 8) return error.BadSafetensors;
    const size = std.math.cast(usize, try f.length(t.io)) orelse return error.BadSafetensors;
    const json = try a.alloc(u8, try st.headerSize(std.mem.readInt(u64, &prefix, .little), size));
    if (try f.readPositionalAll(t.io, json, 8) != json.len) return error.BadSafetensors;
    return st.parseHeader(a, json, std.math.maxInt(usize));
}

test "the released Mini's model and mtp headers and config match the map (TF_INKLING2_MINI=<dir>)" {
    const dir = std.mem.span(std.c.getenv("TF_INKLING2_MINI") orelse return error.SkipZigTest);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parse(a);
    const model = try names.check(a, &c, try headerOf(a, dir, "model-00001-of-00001.safetensors"), .model);
    try t.expectEqual(@as(usize, 1244), model.expected);
    try t.expect(model.clean());
    const mtp = try names.check(a, &c, try headerOf(a, dir, "mtp.safetensors"), .mtp);
    try t.expect(mtp.clean());
}

// ---- WP-P1B: head_lazy4.cu's 4-bit proxy, its bound, LoopCD's bins, the host tier (CPU mirrors, no GPU)

/// tf_ink2_h4_pack's divisors: a block's scale is amax / d (as fp16) for the d with the least squared error.
const h4_divs = [_]f32{ 7.0, 7.5, 8.0, 8.5, 9.0, 10.0 };

fn h4Code(x: f32, s: f32) f32 {
    if (!(s > 0)) return 0;
    return std.math.clamp(@round(x / s) + roundFix(x / s), -8.0, 7.0);
}

/// rintf rounds half to even; @round rounds half away from zero: the difference on exact halves.
fn roundFix(q: f32) f32 {
    const r = @round(q);
    if (@abs(q - @trunc(q)) != 0.5) return 0;
    return if (@mod(r, 2.0) != 0) (if (q > 0) -1.0 else 1.0) else 0;
}

fn h4Scale(x: []const f32) f32 {
    var amax: f32 = 0;
    for (x) |v| amax = @max(amax, @abs(v));
    if (!(amax > 0)) return 0;
    var best: f32 = 0;
    var best_e: f32 = std.math.inf(f32);
    for (h4_divs) |d| {
        const s: f32 = @floatCast(@as(f16, @floatCast(amax / d)));
        if (!(s > 0) or !std.math.isFinite(s)) continue;
        var e: f32 = 0;
        for (x) |v| {
            const r = v - h4Code(v, s) * s;
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best = s;
        }
    }
    return best;
}

/// A row's codes (q + 8 nibbles, 4 u32 a block), scales and delta as tf_ink2_h4_pack makes them.
const Row4 = struct {
    words: []u32,
    scales: []f32,
    delta: f32,

    fn pack(a: std.mem.Allocator, w: []const f32) !Row4 {
        const blocks = w.len / 32;
        const r: Row4 = .{ .words = try a.alloc(u32, blocks * 4), .scales = try a.alloc(f32, blocks), .delta = 0 };
        var err: f64 = 0;
        for (0..blocks) |b| {
            const x = w[b * 32 ..][0..32];
            const s = h4Scale(x);
            r.scales[b] = s;
            @memset(r.words[b * 4 ..][0..4], 0);
            for (x, 0..) |v, i| {
                const q = h4Code(v, s);
                const n: u32 = @intCast(@as(i32, @intFromFloat(q)) + 8);
                r.words[b * 4 + i / 8] |= n << @intCast(4 * (i % 8));
                const d = @as(f64, v) - @as(f64, q) * @as(f64, s);
                err += d * d;
            }
        }
        var out = r;
        out.delta = @floatCast(@sqrt(err) * 1.0001 + 1e-7);
        return out;
    }

    fn free(r: Row4, a: std.mem.Allocator) void {
        a.free(r.words);
        a.free(r.scales);
    }

    /// head_lazy4.cu's nib(): 2^23 + n as a float, less 2^23 + 8.
    fn code(r: Row4, i: usize) f32 {
        const n = (r.words[i / 8] >> @intCast(4 * (i % 8))) & 0xF;
        return @as(f32, @bitCast(@as(u32, 0x4B000000) | n)) - 8388616.0;
    }

    fn deq(r: Row4, i: usize) f32 {
        return r.code(i) * r.scales[i / 32];
    }

    /// The GEMV's fp32 sum in its order: chunk by chunk within a group of 8 chunks (a warp), the 9 warps' partials
    /// added in order (K 2304 a group each); `fma` explicit as __fmaf_rn.
    fn dot(r: Row4, x: []const f32) f32 {
        const groups = x.len / 256;
        var part: [9]f32 = @splat(0);
        for (0..groups) |g| {
            var acc: f32 = 0;
            for (0..256) |j| {
                const i = g * 256 + j;
                acc = @mulAdd(f32, r.deq(i), x[i], acc);
            }
            part[g] = acc; // K <= 2304: one group a warp
        }
        var z: f32 = part[0];
        for (1..@min(groups, 9)) |i| z += part[i];
        return z;
    }
};

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    const r = b +% 0x7FFF +% ((b >> 16) & 1); // round to nearest even, as __float2bfloat16_rn (finite inputs)
    return @bitCast(r & 0xFFFF0000);
}

fn randomRow(rng: std.Random, out: []f32, sd: f32) void {
    for (out) |*v| v.* = bf16(rng.floatNorm(f32) * sd);
}

test "h4: a block's codes are q + 8 nibbles in [-8, 7], decoded exactly by the magic-number add" {
    var prng = std.Random.DefaultPrng.init(0x4b1d);
    const rng = prng.random();
    var w: [256]f32 = undefined;
    randomRow(rng, &w, 0.03);
    w[5] = 0;
    w[40] = -w[41];
    const r = try Row4.pack(t.allocator, &w);
    defer r.free(t.allocator);
    for (0..w.len) |i| {
        const q = r.code(i);
        try t.expect(q >= -8 and q <= 7 and q == @trunc(q));
        try t.expectEqual(h4Code(w[i], r.scales[i / 32]), q);
        try t.expect(@abs(w[i] - r.deq(i)) <= r.scales[i / 32] * 0.5 + 1e-12 or @abs(w[i]) > 7 * r.scales[i / 32]);
    }
    // a scale is an fp16 value: the kernel stores it exactly
    for (r.scales) |s| try t.expectEqual(s, @as(f32, @floatCast(@as(f16, @floatCast(s)))));
    // a zero block keeps scale 0 and code 0 (nibble 8)
    var z: [32]f32 = @splat(0);
    const r0 = try Row4.pack(t.allocator, &z);
    defer r0.free(t.allocator);
    try t.expectEqual(@as(f32, 0), r0.scales[0]);
    try t.expectEqual(@as(u32, 0x88888888), r0.words[0]);
    try t.expectEqual(@as(f32, 0), r0.delta - 1e-7);
}

test "h4: half-way codes round to even (rintf), clamps at -8 and 7" {
    try t.expectEqual(@as(f32, 2), h4Code(2.5, 1));
    try t.expectEqual(@as(f32, 4), h4Code(3.5, 1));
    try t.expectEqual(@as(f32, -2), h4Code(-2.5, 1));
    try t.expectEqual(@as(f32, 7), h4Code(9.0, 1));
    try t.expectEqual(@as(f32, -8), h4Code(-9.0, 1));
    try t.expectEqual(@as(f32, 0), h4Code(5.0, 0));
}

test "h4: the bound |zt - z| <= (delta + eps) ||x|| + abs holds for random rows and the worst x (the error itself)" {
    var prng = std.Random.DefaultPrng.init(0x9e37);
    const rng = prng.random();
    const K = 2304;
    var w: [K]f32 = undefined;
    var x: [K]f32 = undefined;
    const eps: f32 = 4e-3; // ops.Lazy.eps / abs
    const abs_: f32 = 0.02;
    for (0..24) |trial| {
        randomRow(rng, &w, 0.02 + 0.01 * @as(f32, @floatFromInt(trial % 4)));
        const r = try Row4.pack(t.allocator, &w);
        defer r.free(t.allocator);
        for (0..3) |kind| {
            switch (kind) {
                0 => randomRow(rng, &x, 1.0),
                1 => for (&x, 0..) |*v, i| {
                    v.* = bf16((w[i] - r.deq(i)) * 1000); // aligned with the error: the bound's worst case
                },
                else => for (&x, 0..) |*v, i| {
                    v.* = bf16(if (i % 7 == 0) 30.0 else -0.5); // large, structured
                },
            }
            var xn2: f64 = 0;
            var exact: f64 = 0;
            for (x, w) |a, b| {
                xn2 += @as(f64, a) * a;
                exact += @as(f64, a) * b;
            }
            const xn: f32 = @floatCast(@sqrt(xn2) * 1.0001);
            const zt = r.dot(&x);
            const B = (r.delta + eps) * xn + abs_;
            try t.expect(@abs(@as(f64, zt) - exact) <= B);
            // the int4 part alone stays under delta ||x|| (Cauchy-Schwarz; fp64 sums)
            var d64: f64 = 0;
            for (x, 0..) |a, i| d64 += @as(f64, a) * (@as(f64, w[i]) - r.deq(i));
            try t.expect(@abs(d64) <= @as(f64, r.delta) * @sqrt(xn2));
        }
    }
}

test "h4: the certified candidates hold the exact argmax for head rows 1..8, whatever the row count" {
    var prng = std.Random.DefaultPrng.init(0x1234);
    const rng = prng.random();
    const V = 384;
    const K = 512;
    const W = try t.allocator.alloc(f32, V * K);
    defer t.allocator.free(W);
    randomRow(rng, W, 0.03);
    // near ties: a few rows copy row 0 with one input nudged
    for (1..4) |v| {
        @memcpy(W[v * K ..][0..K], W[0..K]);
        W[v * K + v] = bf16(W[v * K + v] + 0.004);
    }
    var rows4: [V]Row4 = undefined;
    for (0..V) |v| rows4[v] = try Row4.pack(t.allocator, W[v * K ..][0..K]);
    defer for (rows4) |r| r.free(t.allocator);
    for (1..9) |rows| {
        for (0..rows) |_| {
            var x: [K]f32 = undefined;
            randomRow(rng, &x, 1.0);
            var xn2: f64 = 0;
            for (x) |a| xn2 += @as(f64, a) * a;
            const xn: f32 = @floatCast(@sqrt(xn2) * 1.0001);
            var best: usize = 0;
            var best_z: f64 = -std.math.inf(f64);
            var floor: f32 = -std.math.inf(f32);
            var zt: [V]f32 = undefined;
            var bound: [V]f32 = undefined;
            for (0..V) |v| {
                var z: f64 = 0;
                for (0..K) |i| z += @as(f64, x[i]) * W[v * K + i];
                if (z > best_z) {
                    best_z = z;
                    best = v;
                }
                zt[v] = rows4[v].dot(&x);
                bound[v] = (rows4[v].delta + 4e-3) * xn + 0.02;
                floor = @max(floor, zt[v] - bound[v]);
            }
            // lazy_pick's greedy rule: a token whose ceiling reaches the floor may be the top
            try t.expect(zt[best] + bound[best] >= floor);
        }
    }
}

/// head_lazy4.cu's cdBin and tf_ink2_cd_cut.
fn cdBin(z: f32, B: f32, l0: f32, inv_width: f32, nb: i32) i32 {
    const d = l0 - (z + B);
    if (!(d > 0)) return 0;
    const b = d * inv_width;
    return if (b >= @as(f32, @floatFromInt(nb))) nb + 1 else 1 + @as(i32, @intFromFloat(b));
}

fn cdCut(hist: []const i32, C: i32) i32 {
    if (hist[0] > C) return -1;
    var sum: i32 = 0;
    var b: usize = 0;
    while (b < hist.len) : (b += 1) {
        if (sum + hist[b] > C) break;
        sum += hist[b];
    }
    return @as(i32, @intCast(b)) - 1;
}

test "LoopCD bins: the top logit in bin 0, the cut keeps at most C, a crowded top bin overflows" {
    const nb = 256;
    const inv: f32 = 8; // 1 / bin_width
    var prng = std.Random.DefaultPrng.init(77);
    const rng = prng.random();
    var z: [5000]f32 = undefined;
    for (&z) |*v| v.* = rng.floatNorm(f32) * 3;
    var l0: f32 = -std.math.inf(f32);
    for (z) |v| l0 = @max(l0, v); // exact rows: B = 0, the floor is the max
    var hist: [nb + 1]i32 = @splat(0);
    for (z) |v| {
        const b = cdBin(v, 0, l0, inv, nb);
        if (b <= nb) hist[@intCast(b)] += 1;
    }
    try t.expect(hist[0] >= 1);
    for ([_]i32{ 1, 16, 256 }) |C| {
        const cut = cdCut(&hist, C);
        try t.expect(cut >= 0);
        var kept: i32 = 0;
        var top_kept = false;
        for (z) |v| {
            const b = cdBin(v, 0, l0, inv, nb);
            if (b <= cut) {
                kept += 1;
                if (v == l0) top_kept = true;
            }
        }
        try t.expect(kept <= C and top_kept);
        // the next bin would pass C (or every bin is in)
        if (cut + 1 <= nb) try t.expect(kept + hist[@intCast(cut + 1)] > C or hist[@intCast(cut + 1)] == 0);
    }
    var crowded: [nb + 1]i32 = @splat(0);
    crowded[0] = 300;
    try t.expectEqual(@as(i32, -1), cdCut(&crowded, 256));
    // with bounds, a token whose ceiling clears the floor is bin 0 too
    try t.expectEqual(@as(i32, 0), cdBin(1.0, 0.5, 1.4, inv, nb));
    try t.expectEqual(@as(i32, 1), cdBin(1.0, 0.0, 1.1, inv, nb));
    try t.expectEqual(@as(i32, nb + 1), cdBin(-100, 0, 0, inv, nb));
}

test "LoopCD-Hidden: w = 0 keeps every bf16 bit; w != 0 lands within half a bf16 step of h + w (h - hk)" {
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();
    for (0..1000) |_| {
        const r = bf16(rng.floatNorm(f32));
        const k = bf16(rng.floatNorm(f32));
        try t.expectEqual(r, bf16(r + 0 * (r - k))); // tf_ink2_cd_hidden's form at w = 0
        for ([_]f32{ 0.3, 0.5, 1.0 }) |w| {
            const want = @as(f64, r) + @as(f64, w) * (@as(f64, r) - @as(f64, k));
            const got = bf16(r + w * (r - k));
            try t.expect(@abs(got - want) <= @abs(want) * (1.0 / 256.0) + 1e-6);
        }
    }
}

const snap_math = @import("mini_snap.zig");

test "host tier: page pool, splits and budgets (mini_snap's own tests, run here without a GPU)" {
    _ = snap_math.Pages;
    try t.expectEqual(@as(u64, 2 << 20), snap_math.page);
    // a 125k-token Mini state of ~2.2 GB needs whole pages; the store charges exactly them
    const n: u64 = 2_200_000_123;
    try t.expectEqual(snap_math.pagesFor(n) * snap_math.page, snap_math.charged(true, n));
    try t.expect(snap_math.charged(true, n) - n < snap_math.page);
    // --prompt-cache-gib 24 on popeye (62 GiB, ~59 GiB available): 24 pinned chunks
    try t.expectEqual(@as(u64, 24), snap_math.hostChunks(24 << 30, 59 << 30));
}
