//! tf-xpu-inkling2-experts-bench: the decode kernels' memory bandwidth at Inkling 2 Mini's served shapes.
//! Every call routes to experts the call before did not read (the weights of all 128 experts are far beyond the cache),
//! so the time is the bytes of the weights and scales the call reads over the card's bandwidth.
const std = @import("std");
const xpu = @import("xpu");
const host = @import("inkling2_xpu_experts");
const images = @import("xpu_contract_images");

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
/// baseline output. `ngen_mr` (and `all`) also times the grouped nGEN pair on the 2, 4 and 8 row calls.
const Mode = enum { base, bf16, fp16, ngen, ngen_mr, all };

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
                    .base, .ngen_mr => {},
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
