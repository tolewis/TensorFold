//! tf-xpu-inkling2-experts-bench: the decode kernels' memory bandwidth at Inkling 2 Mini's served shapes.
//! Every call routes to experts the call before did not read (the weights of all 128 experts are far beyond the cache),
//! so the time is the bytes of the weights and scales the call reads over the card's bandwidth.
const std = @import("std");
const xpu = @import("xpu");
const host = @import("inkling2_xpu_experts");
const images = @import("xpu_contract_images");
const dq4 = @import("inkling2_dense_nvfp4_host");
const df = @import("inkling2_dflash2_host");
const dsp = @import("inkling2_dspark_host");
const dff = @import("inkling2_dflash2_fast_host");

const HID: u32 = host.hidden;
const FF: u32 = host.intermediate;
const E: u32 = host.expert_count;
const TOPK: u32 = host.top_k;

/// The card's peak memory bandwidth in GB/s that the lane measured with a streaming read.
const peak_gbs = 605.7;

fn ms(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

const Case = struct { fmt: host.Format, gu: bool, rows: u32 };

/// `--mode`: which NVFP4 one-row decode kernels to time. `base` is the baseline image (the default, so the old
/// scripts keep their numbers), `bf16` and `fp16` the factored `experts_fast` variants, `ngen` the nGEN kernel pair,
/// `all` the four in a row on the same random weights, scales and activations, with each variant's error against the
/// baseline output. `ngen_mr` (and `all`) also times the grouped nGEN pair on the 2, 4 and 8 row calls. `dflash_q4`
/// times only WP-4A's DFlash 2 NVFP4 dense projections (`dflashQ4`). `dflash_fast` checks and times WP-4A2's fast
/// DFlash 2 kernels against the shipped ones (`dflashFast`) and exits 1 on a failed check.
const Mode = enum { base, bf16, fp16, ngen, ngen_mr, all, dflash_q4, dflash_fast };

fn modeName(m: u8) []const u8 {
    return switch (m) {
        1 => "bf16",
        2 => "fp16",
        3 => "ngen",
        4 => "ngen_mr",
        else => "base",
    };
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    // --down-n <n>: the down calls write n rows (default the hidden size). An n that is not a multiple of 16 leaves the
    // last tile part empty (p3-review R3).
    var down_n: u32 = HID;
    var mode: Mode = .base;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        if (std.mem.eql(u8, argv[ai], "--down-n") and ai + 1 < argv.len) {
            ai += 1;
            down_n = try std.fmt.parseInt(u32, argv[ai], 10);
        } else if (std.mem.eql(u8, argv[ai], "--mode") and ai + 1 < argv.len) {
            ai += 1;
            mode = std.meta.stringToEnum(Mode, argv[ai]) orelse return error.UnknownArgument;
        } else return error.UnknownArgument;
    }
    var drv = try xpu.Driver.open();
    defer drv.close();
    var ctx = try xpu.Context.init(&drv, null);
    defer ctx.deinit();
    var s = try xpu.Stream.init(&ctx);
    defer s.deinit();
    if (mode == .dflash_q4) {
        try dflashQ4(a, init.io, &ctx, s);
        return 0;
    }
    if (mode == .dflash_fast) return if (try dflashFast(a, init.io, &ctx, s)) 0 else 1;
    var module = try xpu.Module.loadNative(&ctx, &images.inkling2_experts);
    defer module.unload();
    var ks = try host.Kernels.load(&module, host.default_prefix, null);
    defer ks.deinit();
    var fast_module = try xpu.Module.loadNative(&ctx, &images.inkling2_experts_fast);
    defer fast_module.unload();
    try ks.loadFast(&fast_module, host.default_prefix);
    var ngen_gu_module = try xpu.Module.loadNative(&ctx, &images.ink2_nvfp4_gu_ngen);
    defer ngen_gu_module.unload();
    var ngen_down_module = try xpu.Module.loadNative(&ctx, &images.ink2_nvfp4_down_ngen);
    defer ngen_down_module.unload();
    try ks.loadNgen(&ngen_gu_module, &ngen_down_module);
    var ngen_gu_mr_module = try xpu.Module.loadNative(&ctx, &images.ink2_nvfp4_gu_ngen_mr);
    defer ngen_gu_mr_module.unload();
    var ngen_down_mr_module = try xpu.Module.loadNative(&ctx, &images.ink2_nvfp4_down_ngen_mr);
    defer ngen_down_mr_module.unload();
    try ks.loadNgenMr(&ngen_gu_mr_module, &ngen_down_mr_module);

    var prng = std.Random.DefaultPrng.init(0xb70);
    const rng = prng.random();
    var worst: f64 = 1e9;
    var best: f64 = 0;
    for ([_]host.Format{ .nvfp4, .mxfp8 }) |fmt| for ([_]bool{ true, false }) |gu| {
        const k: u32 = if (gu) HID else FF;
        const n: u32 = if (gu) FF else down_n;
        const rpe: usize = if (gu) 2 * @as(usize, n) else n;
        const code_bytes: usize = if (fmt == .nvfp4) k / 2 else k;
        const block: usize = if (fmt == .nvfp4) 16 else 32;
        const per_w = rpe * code_bytes;
        const per_s = rpe * (k / block);
        var wbuf = try xpu.DeviceBuffer.alloc(&ctx, E * per_w);
        defer wbuf.free();
        var sbuf = try xpu.DeviceBuffer.alloc(&ctx, E * per_s);
        defer sbuf.free();
        // random bytes in 64 MiB pieces (one upload buffer) so no matrix is a repeat of its neighbour
        const piece = try a.alloc(u8, 64 << 20);
        defer a.free(piece);
        var at: usize = 0;
        while (at < wbuf.len) : (at += piece.len) {
            rng.bytes(piece);
            const n_bytes = @min(piece.len, wbuf.len - at);
            try wbuf.upload(s, at, piece[0..n_bytes]);
        }
        at = 0;
        while (at < sbuf.len) : (at += piece.len) {
            const n_bytes = @min(piece.len, sbuf.len - at);
            for (piece[0..n_bytes]) |*v| v.* = if (fmt == .nvfp4) 0x20 + rng.uintLessThan(u8, 0x28) else 120 + rng.uintLessThan(u8, 5);
            try sbuf.upload(s, at, piece[0..n_bytes]);
        }
        var amax = try xpu.DeviceBuffer.alloc(&ctx, E * 4);
        defer amax.free();
        var den = try xpu.DeviceBuffer.alloc(&ctx, 4);
        defer den.free();
        // A realistic factor: bf16 globals with a mantissa, so phi is not a power of two (2688 for every expert would
        // make it exactly 1 and hide a wrong placement of the factor).
        const ones = try a.alloc(f32, E);
        defer a.free(ones);
        for (ones) |*v| v.* = 2000.0 + rng.float(f32) * 1000.0;
        const den_v: f32 = 1800.0 + rng.float(f32) * 900.0;
        try amax.upload(s, 0, std.mem.sliceAsBytes(ones));
        try den.upload(s, 0, std.mem.sliceAsBytes((&den_v)[0..1]));
        for ([_]u32{ 1, 2, 4, 8, 16 }) |rows| {
            if (!gu and down_n != HID and rows != 1) continue; // the one-row path only: the rows path assumes whole tiles
            const routes = rows * TOPK;
            const ids = try a.alloc(i32, @as(usize, routes) * 64); // 64 distinct id sets, each calls reads its own
            defer a.free(ids);
            for (ids, 0..) |*id, i| id.* = @intCast((i + (i / routes) * 8) % E);
            var idb = try xpu.DeviceBuffer.alloc(&ctx, ids.len * 4);
            defer idb.free();
            try idb.upload(s, 0, std.mem.sliceAsBytes(ids));
            const x_len: usize = if (gu) rows * k else routes * k;
            var xb = try xpu.DeviceBuffer.alloc(&ctx, x_len * 2);
            defer xb.free();
            const xs = try a.alloc(u16, x_len);
            defer a.free(xs);
            for (xs) |*v| v.* = 0x3c00 | rng.uintLessThan(u16, 0x100); // bf16 near 0.0078 to 0.0156
            try xb.upload(s, 0, std.mem.sliceAsBytes(xs));
            var ob = try xpu.DeviceBuffer.alloc(&ctx, @as(usize, routes) * n * 2);
            defer ob.free();
            const cl: host.Call = .{ .rows = rows, .k = k, .n = n, .format = fmt };
            const reps: usize = 64;
            // the distinct experts each call reads: its routes' ids, once
            var unique: usize = 0;
            {
                var seen: [E]bool = @splat(false);
                for (ids[0..routes]) |id| {
                    if (!seen[@intCast(id)]) unique += 1;
                    seen[@intCast(id)] = true;
                }
            }
            var round: usize = 0;
            var best_ns: i96 = std.math.maxInt(i96);
            while (round < 5) : (round += 1) {
                try s.synchronize();
                const t0 = ms(init.io);
                for (0..reps) |r| {
                    const idp = try idb.at(r * routes * 4);
                    try launchOne(&ks, s, fmt, gu, xb.ptr, wbuf.ptr, sbuf.ptr, amax.ptr, den.ptr, idp, ob.ptr, cl);
                }
                try s.synchronize();
                const dt = ms(init.io) - t0;
                best_ns = @min(best_ns, dt);
            }
            // the output of the last call (ids set 63), as sha256: a variant's bits against the base
            const got = try a.alloc(u8, ob.len);
            defer a.free(got);
            try ob.download(s, 0, got);
            var hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(got, &hash, .{});
            std.debug.print("{s} {s} rows {d}: output sha256 {x}\n", .{ @tagName(fmt), if (gu) "gu  " else "down", rows, hash[0..8] });
            const bytes = @as(f64, @floatFromInt(unique)) * @as(f64, @floatFromInt(per_w + per_s)) * @as(f64, @floatFromInt(reps));
            const gbs = bytes / @as(f64, @floatFromInt(best_ns));
            if (rows == 1) {
                worst = @min(worst, gbs);
                best = @max(best, gbs);
            }
            std.debug.print("{s} {s} rows {d}: {d} experts a call, {d:.1} MB a call, {d:.1} us a call, {d:.1} GB/s, {d:.3} of {d:.1}\n", .{
                @tagName(fmt), if (gu) "gu  " else "down", rows, unique, bytes / reps / 1e6, @as(f64, @floatFromInt(best_ns)) / reps / 1e3, gbs, gbs / peak_gbs, peak_gbs,
            });
            // The factored variants, only where they apply (a one-row NVFP4 call; the grouped nGEN pair at 2 to 8 rows),
            // against the baseline's output.
            if (fmt == .nvfp4 and rows >= 2 and rows <= 8 and (mode == .ngen_mr or mode == .all)) {
                try timeVariant(&ks, s, init.io, a, gu, 4, xb.ptr, wbuf.ptr, sbuf.ptr, amax.ptr, den.ptr, &idb, &ob, cl, routes, n, reps, bytes, got);
            }
            if (fmt == .nvfp4 and rows == 1 and mode != .base) {
                var variants: [3]u8 = undefined;
                var count: usize = 0;
                switch (mode) {
                    .bf16 => {
                        variants[0] = 1;
                        count = 1;
                    },
                    .fp16 => {
                        variants[0] = 2;
                        count = 1;
                    },
                    .ngen => {
                        variants[0] = 3;
                        count = 1;
                    },
                    .all => {
                        variants = .{ 1, 2, 3 };
                        count = 3;
                    },
                    .base, .ngen_mr, .dflash_q4, .dflash_fast => {},
                }
                for (variants[0..count]) |m| {
                    var vbest: i96 = std.math.maxInt(i96);
                    var vround: usize = 0;
                    while (vround < 5) : (vround += 1) {
                        try s.synchronize();
                        const t0 = ms(init.io);
                        for (0..reps) |r| {
                            const idp = try idb.at(r * routes * 4);
                            try launchMode(&ks, s, gu, m, xb.ptr, wbuf.ptr, sbuf.ptr, amax.ptr, den.ptr, idp, ob.ptr, cl);
                        }
                        try s.synchronize();
                        vbest = @min(vbest, ms(init.io) - t0);
                    }
                    const vgot = try a.alloc(u8, ob.len);
                    defer a.free(vgot);
                    try ob.download(s, 0, vgot);
                    const e = errStats(got, vgot);
                    const vgbs = bytes / @as(f64, @floatFromInt(vbest));
                    std.debug.print("{s} {s} rows 1 mode {s}: {d:.1} us a call, {d:.1} GB/s, {d:.3} of {d:.1}; vs base max_abs_err {e:.6}, mean_abs_err {e:.6}, cosine_sim {d:.9}\n", .{
                        @tagName(fmt), if (gu) "gu  " else "down", modeName(m), @as(f64, @floatFromInt(vbest)) / reps / 1e3, vgbs, vgbs / peak_gbs, peak_gbs, e.max, e.mean, e.cos,
                    });
                    if (e.cos < 0.999) diagRoutes(got, vgot, routes, n);
                }
            }
        }
    };
    std.debug.print("decode, 8 experts a token: {d:.1} to {d:.1} GB/s ({d:.3} to {d:.3} of {d:.1})\n", .{ worst, best, worst / peak_gbs, best / peak_gbs, peak_gbs });
    return 0;
}

/// One variant's best of 5 rounds of `reps` calls, and its output against the baseline's (`base`).
fn timeVariant(ks: *const host.Kernels, s: xpu.Stream, io: std.Io, a: std.mem.Allocator, gu: bool, m: u8, x: ?*anyopaque, w: ?*anyopaque, sc: ?*anyopaque, amax: ?*anyopaque, den: ?*anyopaque, idb: *const xpu.DeviceBuffer, ob: *const xpu.DeviceBuffer, cl: host.Call, routes: u32, n: u32, reps: usize, bytes: f64, base: []const u8) !void {
    var vbest: i96 = std.math.maxInt(i96);
    var vround: usize = 0;
    while (vround < 5) : (vround += 1) {
        try s.synchronize();
        const t0 = ms(io);
        for (0..reps) |r| {
            const idp = try idb.at(r * routes * 4);
            try launchMode(ks, s, gu, m, x, w, sc, amax, den, idp, ob.ptr, cl);
        }
        try s.synchronize();
        vbest = @min(vbest, ms(io) - t0);
    }
    const vgot = try a.alloc(u8, ob.len);
    defer a.free(vgot);
    try ob.download(s, 0, vgot);
    const e = errStats(base, vgot);
    const vgbs = bytes / @as(f64, @floatFromInt(vbest));
    std.debug.print("nvfp4 {s} rows {d} mode {s}: {d:.1} us a call, {d:.1} GB/s, {d:.3} of {d:.1}; vs base max_abs_err {e:.6}, mean_abs_err {e:.6}, cosine_sim {d:.9}\n", .{
        if (gu) "gu  " else "down", cl.rows, modeName(m), @as(f64, @floatFromInt(vbest)) / @as(f64, @floatFromInt(reps)) / 1e3, vgbs, vgbs / peak_gbs, peak_gbs, e.max, e.mean, e.cos,
    });
    if (e.cos < 0.999) diagRoutes(base, vgot, routes, n);
}

fn launchOne(ks: *const host.Kernels, s: xpu.Stream, fmt: host.Format, gu: bool, x: ?*anyopaque, w: ?*anyopaque, sc: ?*anyopaque, amax: ?*anyopaque, den: ?*anyopaque, ids: ?*anyopaque, out: ?*anyopaque, cl: host.Call) !void {
    switch (fmt) {
        // mode 0 is the baseline kernel itself: the bench's base never follows XPU_NVFP4_FAST
        .nvfp4 => try launchMode(ks, s, gu, 0, x, w, sc, amax, den, ids, out, cl),
        .mxfp8 => if (gu) try ks.mxfp8Gu(s, x, w, sc, ids, out, cl) else try ks.mxfp8Down(s, x, w, sc, ids, out, cl),
    }
}

fn launchMode(ks: *const host.Kernels, s: xpu.Stream, gu: bool, mode: u8, x: ?*anyopaque, w: ?*anyopaque, sc: ?*anyopaque, amax: ?*anyopaque, den: ?*anyopaque, ids: ?*anyopaque, out: ?*anyopaque, cl: host.Call) !void {
    if (gu) try ks.nvfp4GuMode(s, x, w, sc, amax, den, ids, out, cl, mode) else try ks.nvfp4DownMode(s, x, w, sc, amax, den, ids, out, cl, mode);
}

const ErrStats = struct { max: f64, mean: f64, cos: f64 };

/// A failed variant: each route's cosine and largest error, and the first 16 BF16 values of routes 0 and 5.
fn diagRoutes(base: []const u8, got: []const u8, routes: u32, n: u32) void {
    const row = @as(usize, n) * 2;
    for (0..routes) |r| {
        const st = errStats(base[r * row ..][0..row], got[r * row ..][0..row]);
        std.debug.print("  route {d}: cosine_sim {d:.9}, max_abs_err {e:.6}\n", .{ r, st.cos, st.max });
    }
    for ([_]usize{ 0, 5 }) |r| {
        if (r >= routes) continue;
        std.debug.print("  route {d} first 16 base:", .{r});
        for (0..16) |i| std.debug.print(" {d:.4}", .{bfToF(std.mem.readInt(u16, base[r * row + 2 * i ..][0..2], .little))});
        std.debug.print("\n  route {d} first 16 ngen:", .{r});
        for (0..16) |i| std.debug.print(" {d:.4}", .{bfToF(std.mem.readInt(u16, got[r * row + 2 * i ..][0..2], .little))});
        std.debug.print("\n", .{});
    }
}

fn bfToF(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// The variant's BF16 rows against the baseline's: the largest and the mean of the absolute differences, and the
/// cosine of the two vectors (1 when the direction matches).
fn errStats(base: []const u8, got: []const u8) ErrStats {
    std.debug.assert(base.len == got.len and base.len % 2 == 0);
    var max: f64 = 0;
    var sum: f64 = 0;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    const count = base.len / 2;
    for (0..count) |i| {
        const av: f64 = @floatCast(bfToF(std.mem.readInt(u16, base[2 * i..][0..2], .little)));
        const bv: f64 = @floatCast(bfToF(std.mem.readInt(u16, got[2 * i..][0..2], .little)));
        const d = @abs(av - bv);
        max = @max(max, d);
        sum += d;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const len: f64 = @floatFromInt(count);
    return .{ .max = max, .mean = sum / len, .cos = dot / @sqrt(na * nb) };
}

/// One DFlash 2 dense launch: 1 to 3 segments that share the input rows, and how many a drafter round makes (5 layers;
/// 0 for the absorb and selector launches, which are not part of the per-layer total).
const Q4Shape = struct { name: []const u8, n: [3]u32, k: u32, per_round: u32 };

const q4_shapes = [_]Q4Shape{
    .{ .name = "attn_kernel", .n = .{ 576, 0, 0 }, .k = 2304, .per_round = 5 },
    .{ .name = "qkv (3 seg)", .n = .{ 4096, 1024, 1024 }, .k = 2304, .per_round = 5 },
    .{ .name = "o", .n = .{ 2304, 0, 0 }, .k = 4096, .per_round = 5 },
    .{ .name = "mlp_kernel", .n = .{ 576, 0, 0 }, .k = 2304, .per_round = 5 },
    .{ .name = "gate_up (2 seg)", .n = .{ 6912, 6912, 0 }, .k = 2304, .per_round = 5 },
    .{ .name = "down", .n = .{ 2304, 0, 0 }, .k = 6912, .per_round = 5 },
    .{ .name = "fc", .n = .{ 2304, 0, 0 }, .k = 9216, .per_round = 0 },
    .{ .name = "k_v absorb (2 seg)", .n = .{ 1024, 1024, 0 }, .k = 2304, .per_round = 0 },
    .{ .name = "selector", .n = .{ 256, 0, 0 }, .k = 2304, .per_round = 0 },
    .{ .name = "q (1 seg)", .n = .{ 4096, 0, 0 }, .k = 2304, .per_round = 0 },
    .{ .name = "gate (1 seg)", .n = .{ 6912, 0, 0 }, .k = 2304, .per_round = 0 },
};

/// WP-4A (`--mode dflash_q4`): the NVFP4 dense kernel at DFlash 2's shapes and 1, 7, 8 and 64 rows. Weights are
/// Gaussian BF16 (sigma 0.02) encoded by dflash2_nvfp4.zig; each timed launch reads its own copy of them (at least
/// 256 MB of copies, beyond the cache). Prints the output against the float64 dot with the dequantized weights (cos,
/// max_abs) and with the BF16 weights (cos), the best-of-5 time a launch, its bytes over that time, and the 5-layer
/// total of the per-layer launches.
fn dflashQ4(a: std.mem.Allocator, io: std.Io, ctx: *xpu.Context, s: xpu.Stream) !void {
    const f4 = dq4.format;
    var module = try xpu.Module.loadNative(ctx, &images.ink2_dense_nvfp4_ngen);
    defer module.unload();
    var kern = try dq4.Kernels.load(module);
    defer kern.deinit();
    var prng = std.Random.DefaultPrng.init(0x4a4a);
    const rng = prng.random();
    for ([_]u32{ 1, 7, 8, 64 }) |rows| {
        var total_us: f64 = 0;
        var total_bytes: f64 = 0;
        for (q4_shapes) |sh| {
            const k = sh.k;
            var nseg: usize = 0;
            var img_bytes: usize = 0;
            for (sh.n) |n| if (n != 0) {
                nseg += 1;
                img_bytes += f4.bytes(n, k);
            };
            // host weights and their images, one per segment
            var wsrc: [3][]u16 = undefined;
            var imgs: [3][]u8 = undefined;
            const rc = try a.alloc(u8, k / 2);
            defer a.free(rc);
            const rs = try a.alloc(u8, k / f4.block);
            defer a.free(rs);
            for (0..nseg) |i| {
                const n = sh.n[i];
                wsrc[i] = try a.alloc(u16, @as(usize, n) * k);
                for (wsrc[i]) |*v| v.* = bf16Of(rng.floatNorm(f32) * 0.02);
                imgs[i] = try a.alloc(u8, f4.bytes(n, k));
                f4.encodeMatrix(wsrc[i], n, k, imgs[i], rc, rs);
            }
            defer for (0..nseg) |i| {
                a.free(wsrc[i]);
                a.free(imgs[i]);
            };
            const copies: usize = std.math.clamp((256 << 20) / img_bytes + 1, 2, 64);
            const wdev = try a.alloc(xpu.DeviceBuffer, copies * nseg);
            defer a.free(wdev);
            var made: usize = 0;
            defer for (wdev[0..made]) |*b| b.free();
            for (0..copies) |c| for (0..nseg) |i| {
                wdev[c * nseg + i] = try xpu.DeviceBuffer.fromHost(ctx, s, imgs[i]);
                made += 1;
            };
            const xs = try a.alloc(u16, @as(usize, rows) * k);
            defer a.free(xs);
            for (xs) |*v| v.* = bf16Of(rng.floatNorm(f32));
            var xb = try xpu.DeviceBuffer.fromHost(ctx, s, std.mem.sliceAsBytes(xs));
            defer xb.free();
            var ydev: [3]xpu.DeviceBuffer = undefined;
            for (0..nseg) |i| ydev[i] = try xpu.DeviceBuffer.alloc(ctx, @as(usize, rows) * sh.n[i] * 2);
            defer for (0..nseg) |i| ydev[i].free();

            var segs: [3]dq4.Segment = undefined;
            const reps: usize = 64;
            var best_ns: i96 = std.math.maxInt(i96);
            for (0..5) |_| {
                try s.synchronize();
                const t0 = ms(io);
                for (0..reps) |r| {
                    const c = r % copies;
                    for (0..nseg) |i| segs[i] = .{ .w = wdev[c * nseg + i].ptr, .y = ydev[i].ptr, .n = sh.n[i] };
                    try dq4.project(&kern, s, xb.ptr, segs[0..nseg], k, rows);
                }
                try s.synchronize();
                best_ns = @min(best_ns, ms(io) - t0);
            }
            // the last launch read copy (reps - 1) % copies: the same image bytes as every copy
            var dot_q: f64 = 0;
            var nq: f64 = 0;
            var ng: f64 = 0;
            var dot_b: f64 = 0;
            var nb: f64 = 0;
            var max_abs: f64 = 0;
            var nonfinite: usize = 0;
            const wrow = try a.alloc(f64, k);
            defer a.free(wrow);
            const brow = try a.alloc(f64, k);
            defer a.free(brow);
            const xf = try a.alloc(f64, @as(usize, rows) * k);
            defer a.free(xf);
            for (xs, xf) |v, *o| o.* = bfToF(v);
            for (0..nseg) |i| {
                const n = sh.n[i];
                const got = try a.alloc(u16, @as(usize, rows) * n);
                defer a.free(got);
                try ydev[i].download(s, 0, std.mem.sliceAsBytes(got));
                for (0..n) |o| {
                    for (0..k) |c| {
                        wrow[c] = f4.dequant(imgs[i], n, k, o, c);
                        brow[c] = bfToF(wsrc[i][o * k + c]);
                    }
                    for (0..rows) |r| {
                        var yq: f64 = 0;
                        var yb: f64 = 0;
                        for (xf[r * k ..][0..k], wrow, brow) |x, w, b| {
                            yq += x * w;
                            yb += x * b;
                        }
                        const g: f64 = bfToF(got[r * n + o]);
                        if (!std.math.isFinite(g)) nonfinite += 1;
                        max_abs = @max(max_abs, @abs(g - yq));
                        dot_q += g * yq;
                        nq += yq * yq;
                        ng += g * g;
                        dot_b += g * yb;
                        nb += yb * yb;
                    }
                }
            }
            const us = @as(f64, @floatFromInt(best_ns)) / @as(f64, @floatFromInt(reps)) / 1e3;
            var out_elems: usize = 0;
            for (sh.n) |n| out_elems += n;
            const bytes = @as(f64, @floatFromInt(img_bytes + @as(usize, rows) * k * 2 + @as(usize, rows) * out_elems * 2));
            if (sh.per_round != 0) {
                total_us += us * @as(f64, @floatFromInt(sh.per_round));
                total_bytes += bytes * @as(f64, @floatFromInt(sh.per_round));
            }
            std.debug.print("dflash_q4 rows {d:>2} {s:<20} n {d}/{d}/{d} k {d}: {d:.1} us, {d:.1} GB/s, {d:.3} of {d:.1}; vs f64 dequant cos {d:.9} max_abs {e:.3}; vs bf16 cos {d:.6}; non-finite {d}; copies {d}\n", .{
                rows, sh.name, sh.n[0], sh.n[1], sh.n[2], k, us, bytes / us / 1e3, bytes / us / 1e3 / peak_gbs, peak_gbs, dot_q / @sqrt(nq * ng), max_abs, dot_b / @sqrt(nb * ng), nonfinite, copies,
            });
        }
        std.debug.print("dflash_q4 rows {d}: 5-layer total (attn_kernel, qkv, o, mlp_kernel, gate_up, down) {d:.3} ms, {d:.1} GB/s\n", .{ rows, total_us / 1e3, total_bytes / total_us / 1e3 });
    }
}

fn bf16Of(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// A device buffer of random BF16 values, normal with deviation `sigma` around `mean`.
fn randBf(ctx: *xpu.Context, s: xpu.Stream, a: std.mem.Allocator, rng: std.Random, n: usize, mean: f32, sigma: f32) !xpu.DeviceBuffer {
    const h = try a.alloc(u16, n);
    defer a.free(h);
    for (h) |*v| v.* = bf16Of(mean + rng.floatNorm(f32) * sigma);
    return xpu.DeviceBuffer.fromHost(ctx, s, std.mem.sliceAsBytes(h));
}

fn zeros(ctx: *xpu.Context, s: xpu.Stream, a: std.mem.Allocator, bytes: usize) !xpu.DeviceBuffer {
    const h = try a.alloc(u8, bytes);
    defer a.free(h);
    @memset(h, 0);
    return xpu.DeviceBuffer.fromHost(ctx, s, h);
}

const Cmp = struct { cos: f64, max_abs: f64, non_finite: usize };

/// The new BF16 output against the reference BF16 output of the same length.
fn compareBf(a: std.mem.Allocator, s: xpu.Stream, want: *const xpu.DeviceBuffer, got: *const xpu.DeviceBuffer, n: usize) !Cmp {
    const w = try a.alloc(u16, n);
    defer a.free(w);
    const g = try a.alloc(u16, n);
    defer a.free(g);
    try want.download(s, 0, std.mem.sliceAsBytes(w));
    try got.download(s, 0, std.mem.sliceAsBytes(g));
    var dot: f64 = 0;
    var nw: f64 = 0;
    var ng: f64 = 0;
    var out: Cmp = .{ .cos = 0, .max_abs = 0, .non_finite = 0 };
    for (w, g) |wv, gv| {
        const x: f64 = bfToF(wv);
        const y: f64 = bfToF(gv);
        if (!std.math.isFinite(y) or !std.math.isFinite(x)) {
            out.non_finite += 1;
            continue;
        }
        dot += x * y;
        nw += x * x;
        ng += y * y;
        out.max_abs = @max(out.max_abs, @abs(x - y));
    }
    // two all-zero outputs are the same output
    out.cos = if (nw == 0 and ng == 0) 1 else dot / @sqrt(nw * ng);
    return out;
}

/// Best-of-5 microseconds a call of `f.run()`, `reps` calls a sample.
fn timeUs(io: std.Io, s: xpu.Stream, reps: usize, f: anytype) !f64 {
    try f.run();
    var best: i96 = std.math.maxInt(i96);
    for (0..5) |_| {
        try s.synchronize();
        const t0 = ms(io);
        for (0..reps) |_| try f.run();
        try s.synchronize();
        best = @min(best, ms(io) - t0);
    }
    return @as(f64, @floatFromInt(best)) / @as(f64, @floatFromInt(reps)) / 1e3;
}

fn report(name: []const u8, c: Cmp, old_us: f64, new_us: f64) bool {
    const ok = c.non_finite == 0 and c.cos >= 0.9999 and c.max_abs <= 0.05;
    std.debug.print("dflash_fast {s:<44} cos {d:.9} max_abs {e:.3} non_finite {d} old_us {d:.2} new_us {d:.2} speedup {d:.2}x {s}\n", .{
        name, c.cos, c.max_abs, c.non_finite, old_us, new_us, old_us / new_us, if (ok) "ok" else "FAIL",
    });
    return ok;
}

/// WP-4A2 (`--mode dflash_fast`): every kernel of the `dflash2_fast` image against the shipped dflash2 and dspark kernels
/// on the same random BF16 inputs: cos, max_abs and non-finite count of the outputs, and the best-of-5 time of each.
/// Returns false if any output has a non-finite value, cos under 0.9999 or max_abs over 0.05.
fn dflashFast(a: std.mem.Allocator, io: std.Io, ctx: *xpu.Context, s: xpu.Stream) !bool {
    var mod_old = try xpu.Module.loadNative(ctx, &images.inkling2_dflash2);
    defer mod_old.unload();
    var old = try df.Kernels.load(mod_old, false);
    defer old.deinit();
    var mod_spark = try xpu.Module.loadNative(ctx, &images.inkling2_dspark);
    defer mod_spark.unload();
    var spark = try dsp.Kernels.load(mod_spark, false);
    defer spark.deinit();
    var mod_new = try xpu.Module.loadNative(ctx, &images.inkling2_dflash2_fast);
    defer mod_new.unload();
    var new = try dff.Kernels.load(mod_new);
    defer new.deinit();
    var prng = std.Random.DefaultPrng.init(0x4a2);
    const rng = prng.random();
    var all_ok = true;
    const H: usize = df.hidden;
    const ring: u32 = df.window;

    // attention: attendPartial + attendMerge against attn_fast + merge_fast
    {
        var q = try randBf(ctx, s, a, rng, 8 * df.query_width, 0, 1);
        defer q.free();
        var bk = try randBf(ctx, s, a, rng, 8 * df.kv_width, 0, 1);
        defer bk.free();
        var bv = try randBf(ctx, s, a, rng, 8 * df.kv_width, 0, 1);
        defer bv.free();
        var ck = try randBf(ctx, s, a, rng, @as(usize, ring) * df.kv_width, 0, 1);
        defer ck.free();
        var cv = try randBf(ctx, s, a, rng, @as(usize, ring) * df.kv_width, 0, 1);
        defer cv.free();
        const part_bytes = @as(usize, 8) * df.kv_heads * df.max_chunks * df.part_floats * 4;
        var part_old = try zeros(ctx, s, a, part_bytes);
        defer part_old.free();
        var part_new = try zeros(ctx, s, a, part_bytes);
        defer part_new.free();
        var out_old = try zeros(ctx, s, a, 8 * df.query_width * 2);
        defer out_old.free();
        var out_new = try zeros(ctx, s, a, 8 * df.query_width * 2);
        defer out_new.free();
        for ([_]u32{ 0, 1, 129, 2048, 5000, 20001 }) |committed| for ([_]u32{ 0, committed -| 10 }, 0..) |from, fi| {
            if (fi == 1 and from == 0) continue;
            const Old = struct {
                k: *const df.Kernels,
                s: xpu.Stream,
                b: [8]?*anyopaque,
                c: u32,
                f: u32,
                fn run(o: @This()) !void {
                    try df.attend(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.b[5], o.b[6], o.c, df.window, o.f);
                }
            };
            const New = struct {
                k: *const dff.Kernels,
                s: xpu.Stream,
                b: [8]?*anyopaque,
                c: u32,
                f: u32,
                fn run(o: @This()) !void {
                    try dff.attend(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.b[5], o.b[6], o.c, dff.window, o.f);
                }
            };
            const o = Old{ .k = &old, .s = s, .b = .{ q.ptr, bk.ptr, bv.ptr, ck.ptr, cv.ptr, part_old.ptr, out_old.ptr, null }, .c = committed, .f = from };
            const n = New{ .k = &new, .s = s, .b = .{ q.ptr, bk.ptr, bv.ptr, ck.ptr, cv.ptr, part_new.ptr, out_new.ptr, null }, .c = committed, .f = from };
            const old_us = try timeUs(io, s, 200, o);
            const new_us = try timeUs(io, s, 200, n);
            const c = try compareBf(a, s, &out_old, &out_new, 8 * df.query_width);
            var name_buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "attn committed {d} from {d} chunks {d}", .{ committed, from, df.chunksFor(committed, from) });
            all_ok = report(name, c, old_us, new_us) and all_ok;
            if (from == 0) std.debug.print("dflash_fast 5-layer attention committed {d}: old {d:.3} ms new {d:.3} ms\n", .{ committed, 5 * old_us / 1e3, 5 * new_us / 1e3 });
        };
    }

    // conv (out) + residual_norm against conv_residual_norm
    {
        var x = try randBf(ctx, s, a, rng, 8 * H, 0, 1);
        defer x.free();
        var dyn = try randBf(ctx, s, a, rng, 8 * df.dyn_width, 0, 0.3);
        defer dyn.free();
        var base = try randBf(ctx, s, a, rng, 2 * H, 0, 0.5);
        defer base.free();
        var resid = try randBf(ctx, s, a, rng, 8 * H, 0, 1);
        defer resid.free();
        var weight = try randBf(ctx, s, a, rng, H, 1, 0.1);
        defer weight.free();
        var conv = try zeros(ctx, s, a, 8 * H * 2);
        defer conv.free();
        var nr_old = try zeros(ctx, s, a, 8 * H * 2);
        defer nr_old.free();
        var y_old = try zeros(ctx, s, a, 8 * H * 2);
        defer y_old.free();
        var nr_new = try zeros(ctx, s, a, 8 * H * 2);
        defer nr_new.free();
        var y_new = try zeros(ctx, s, a, 8 * H * 2);
        defer y_new.free();
        const Old = struct {
            k: *const df.Kernels,
            sp: *const dsp.Kernels,
            s: xpu.Stream,
            b: [8]?*anyopaque,
            fn run(o: @This()) !void {
                try df.conv(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], 8);
                try dsp.residualNorm(o.sp, o.s, o.b[3], o.b[4], o.b[5], o.b[6], o.b[7], 8, false);
            }
        };
        const New = struct {
            k: *const dff.Kernels,
            s: xpu.Stream,
            b: [7]?*anyopaque,
            fn run(o: @This()) !void {
                try dff.convResidualNorm(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.b[5], o.b[6], 8);
            }
        };
        const old_us = try timeUs(io, s, 500, Old{ .k = &old, .sp = &spark, .s = s, .b = .{ x.ptr, dyn.ptr, base.ptr, conv.ptr, resid.ptr, weight.ptr, nr_old.ptr, y_old.ptr } });
        const new_us = try timeUs(io, s, 500, New{ .k = &new, .s = s, .b = .{ x.ptr, dyn.ptr, base.ptr, resid.ptr, weight.ptr, nr_new.ptr, y_new.ptr } });
        all_ok = report("conv_residual_norm new_residual", try compareBf(a, s, &nr_old, &nr_new, 8 * H), old_us, new_us) and all_ok;
        all_ok = report("conv_residual_norm normalized", try compareBf(a, s, &y_old, &y_new, 8 * H), old_us, new_us) and all_ok;
    }

    // residual_norm against residual_norm_fast: 8 rows (the block) and 64 rows (an absorb), init on and off
    for ([_]u32{ 8, 64 }) |rows| for ([_]bool{ true, false }) |init_on| {
        const n: usize = rows * H;
        var x = try randBf(ctx, s, a, rng, n, 0, 1);
        defer x.free();
        var resid = try randBf(ctx, s, a, rng, n, 0, 1);
        defer resid.free();
        var weight = try randBf(ctx, s, a, rng, H, 1, 0.1);
        defer weight.free();
        var bufs: [4]xpu.DeviceBuffer = undefined;
        for (&bufs) |*b| b.* = try zeros(ctx, s, a, n * 2);
        defer for (&bufs) |*b| b.free();
        const Old = struct {
            k: *const dsp.Kernels,
            s: xpu.Stream,
            b: [5]?*anyopaque,
            r: u32,
            i: bool,
            fn run(o: @This()) !void {
                try dsp.residualNorm(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.r, o.i);
            }
        };
        const New = struct {
            k: *const dff.Kernels,
            s: xpu.Stream,
            b: [5]?*anyopaque,
            r: u32,
            i: bool,
            fn run(o: @This()) !void {
                try dff.residualNorm(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.r, o.i);
            }
        };
        const old_us = try timeUs(io, s, 300, Old{ .k = &spark, .s = s, .b = .{ x.ptr, resid.ptr, weight.ptr, bufs[0].ptr, bufs[1].ptr }, .r = rows, .i = init_on });
        const new_us = try timeUs(io, s, 300, New{ .k = &new, .s = s, .b = .{ x.ptr, resid.ptr, weight.ptr, bufs[2].ptr, bufs[3].ptr }, .r = rows, .i = init_on });
        var name_buf: [64]u8 = undefined;
        all_ok = report(try std.fmt.bufPrint(&name_buf, "residual_norm rows {d} init {} new_residual", .{ rows, init_on }), try compareBf(a, s, &bufs[0], &bufs[2], n), old_us, new_us) and all_ok;
        all_ok = report(try std.fmt.bufPrint(&name_buf, "residual_norm rows {d} init {} normalized", .{ rows, init_on }), try compareBf(a, s, &bufs[1], &bufs[3], n), old_us, new_us) and all_ok;
    };

    // block_qk against block_qk_fast, at a small and a large position
    for ([_]u32{ 37, 20001 }) |position| {
        var q_raw = try randBf(ctx, s, a, rng, 8 * df.query_width, 0, 1);
        defer q_raw.free();
        var k_raw = try randBf(ctx, s, a, rng, 8 * df.kv_width, 0, 1);
        defer k_raw.free();
        var qw = try randBf(ctx, s, a, rng, 128, 1, 0.1);
        defer qw.free();
        var kw = try randBf(ctx, s, a, rng, 128, 1, 0.1);
        defer kw.free();
        var bufs: [4]xpu.DeviceBuffer = .{ try zeros(ctx, s, a, 8 * df.query_width * 2), try zeros(ctx, s, a, 8 * df.kv_width * 2), try zeros(ctx, s, a, 8 * df.query_width * 2), try zeros(ctx, s, a, 8 * df.kv_width * 2) };
        defer for (&bufs) |*b| b.free();
        const Old = struct {
            k: *const df.Kernels,
            s: xpu.Stream,
            b: [6]?*anyopaque,
            p: u32,
            fn run(o: @This()) !void {
                try df.blockQk(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.b[5], o.p);
            }
        };
        const New = struct {
            k: *const dff.Kernels,
            s: xpu.Stream,
            b: [6]?*anyopaque,
            p: u32,
            fn run(o: @This()) !void {
                try dff.blockQk(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], o.b[5], o.p);
            }
        };
        const old_us = try timeUs(io, s, 500, Old{ .k = &old, .s = s, .b = .{ q_raw.ptr, k_raw.ptr, qw.ptr, kw.ptr, bufs[0].ptr, bufs[1].ptr }, .p = position });
        const new_us = try timeUs(io, s, 500, New{ .k = &new, .s = s, .b = .{ q_raw.ptr, k_raw.ptr, qw.ptr, kw.ptr, bufs[2].ptr, bufs[3].ptr }, .p = position });
        var name_buf: [64]u8 = undefined;
        all_ok = report(try std.fmt.bufPrint(&name_buf, "block_qk position {d} q", .{position}), try compareBf(a, s, &bufs[0], &bufs[2], 8 * df.query_width), old_us, new_us) and all_ok;
        all_ok = report(try std.fmt.bufPrint(&name_buf, "block_qk position {d} k", .{position}), try compareBf(a, s, &bufs[1], &bufs[3], 8 * df.kv_width), old_us, new_us) and all_ok;
    }

    // context_kv against context_kv_fast: 64 rows into the ring, across its wrap
    {
        const rows: u32 = 64;
        const start: u32 = 20001;
        var k_raw = try randBf(ctx, s, a, rng, rows * df.kv_width, 0, 1);
        defer k_raw.free();
        var v_raw = try randBf(ctx, s, a, rng, rows * df.kv_width, 0, 1);
        defer v_raw.free();
        var kw = try randBf(ctx, s, a, rng, 128, 1, 0.1);
        defer kw.free();
        const ring_bytes = @as(usize, ring) * df.kv_width * 2;
        var bufs: [4]xpu.DeviceBuffer = undefined;
        for (&bufs) |*b| b.* = try zeros(ctx, s, a, ring_bytes);
        defer for (&bufs) |*b| b.free();
        const Old = struct {
            k: *const df.Kernels,
            s: xpu.Stream,
            b: [5]?*anyopaque,
            fn run(o: @This()) !void {
                try df.commitContext(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], start, rows, df.window);
            }
        };
        const New = struct {
            k: *const dff.Kernels,
            s: xpu.Stream,
            b: [5]?*anyopaque,
            fn run(o: @This()) !void {
                try dff.commitContext(o.k, o.s, o.b[0], o.b[1], o.b[2], o.b[3], o.b[4], start, rows, dff.window);
            }
        };
        const old_us = try timeUs(io, s, 500, Old{ .k = &old, .s = s, .b = .{ k_raw.ptr, v_raw.ptr, kw.ptr, bufs[0].ptr, bufs[1].ptr } });
        const new_us = try timeUs(io, s, 500, New{ .k = &new, .s = s, .b = .{ k_raw.ptr, v_raw.ptr, kw.ptr, bufs[2].ptr, bufs[3].ptr } });
        all_ok = report("context_kv rows 64 at 20001 keys", try compareBf(a, s, &bufs[0], &bufs[2], ring_bytes / 2), old_us, new_us) and all_ok;
        all_ok = report("context_kv rows 64 at 20001 values", try compareBf(a, s, &bufs[1], &bufs[3], ring_bytes / 2), old_us, new_us) and all_ok;
    }
    std.debug.print("dflash_fast: {s}\n", .{if (all_ok) "PASS" else "FAIL"});
    return all_ok;
}
