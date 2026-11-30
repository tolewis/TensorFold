//! tf-xpu-inkling2-head-lazy-bench: Inkling 2 Mini's XPU lazy proxy head (`XPU_HEAD_LAZY=1`) held to the full bf16 head
//! and timed against it. For each of 16 hidden states the bench takes the full bf16 head's row (`tf_inkling2_logits`),
//! the lazy head's greedy token and the device base race's token (`tf_ink2_sample_race`), then the lazy head's race
//! token, and compares them. A difference fails the run. Then it times, on the same device, the lazy greedy and race
//! pairs, the full bf16 head, and the Q8 head with the 108-part argmax the lazy head replaces, with GB/s of the bytes
//! each reads.
//!
//!   tf-xpu-inkling2-head-lazy-bench
//!
//! Run it on a card under the GPU lock.
const std = @import("std");
const xpu = @import("xpu");
const ink = @import("inkling2_xpu");
const images = @import("inkling2_xpu_images");
const q8 = ink.q8;

pub const panic = std.debug.FullPanic(xpu.rt.panicDrain);

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

const vocab: u32 = 200058;
const hidden: u32 = 2304;
const states: usize = 16;
const iterations = 100;
const rounds = 5;
/// Rows of the synthetic head a chunk encodes and uploads at a time.
const chunk_rows: usize = 64;
/// The card's measured read bandwidth in GB/s (lanes/roof/ROOFLINE.md of the recipe).
const roof = 605.7;

fn bf(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}
fn unbf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// The largest value of a row, ties to the lowest id, a NaN as -inf (the host argmax `backend.draw` takes).
fn argmax(row: []const f32) u32 {
    var best: u32 = 0;
    var v: f32 = -std.math.inf(f32);
    for (row, 0..) |x, i| {
        const w = if (std.math.isNan(x)) -std.math.inf(f32) else x;
        if (w > v) {
            v = w;
            best = @intCast(i);
        }
    }
    return best;
}

const Bench = struct {
    ctx: *const xpu.Context,
    stream: xpu.Stream,
    r: *xpu.rt.Runtime,
    gpa: std.mem.Allocator,
    lazy: ink.head_lazy.Owned,
    glue_mod: xpu.Module,
    glue: ink.glue.Pipelines,
    q8_mod: xpu.Module,
    q8k: ink.dense_q8.Kernels,
    fuse_mod: xpu.Module,
    fuse: ink.fuse.Pipelines,
    sampler: ink.sampler.Sampler,
    head: xpu.DeviceBuffer,
    proxy: xpu.DeviceBuffer,
    qhead: xpu.DeviceBuffer,
    logits: xpu.DeviceBuffer,
    out_tok: xpu.DeviceBuffer,
    scratch: xpu.DeviceBuffer,
    pick_scratch: xpu.DeviceBuffer,
    h: xpu.DeviceBuffer,

    fn deinit(b: *Bench) void {
        b.h.free();
        b.pick_scratch.free();
        b.scratch.free();
        b.out_tok.free();
        b.logits.free();
        b.qhead.free();
        b.proxy.free();
        b.head.free();
        b.sampler.deinit();
        b.fuse.deinit();
        b.fuse_mod.unload();
        b.q8k.deinit();
        b.q8_mod.unload();
        b.glue.deinit();
        b.glue_mod.unload();
        b.lazy.deinit();
    }

    fn runLazyGreedy(b: *Bench, h: ?*anyopaque) !void {
        const sc = ink.head_lazy.scratchOf(try b.scratch.at(0));
        try ink.head_lazy.pickGreedy(&b.lazy.k, b.stream, h, try b.proxy.at(0), try b.head.at(0), vocab, sc);
    }
    fn runLazyRace(b: *Bench, h: ?*anyopaque, seed: u64, pos: u32, inv_t: f32) !void {
        const sc = ink.head_lazy.scratchOf(try b.scratch.at(0));
        try ink.head_lazy.pickRace(&b.lazy.k, b.stream, h, try b.proxy.at(0), try b.head.at(0), vocab, sc, seed, pos, inv_t);
    }
    fn runFull(b: *Bench, h: ?*anyopaque) !void {
        try ink.glue.logits(&b.glue, b.stream, h, try b.head.at(0), try b.logits.at(0), 1, vocab);
    }
    fn runQ8(b: *Bench, h: ?*anyopaque) !void {
        try ink.dense_q8.head(&b.q8k, b.stream, try b.qhead.at(0), h, try b.logits.at(0), 1, vocab);
        try ink.fuse.argmax(&b.fuse, b.stream, try b.logits.at(0), try b.pick_scratch.at(0), try b.out_tok.at(0), vocab);
    }
    fn runQ8Head(b: *Bench, h: ?*anyopaque) !void {
        try ink.dense_q8.head(&b.q8k, b.stream, try b.qhead.at(0), h, try b.logits.at(0), 1, vocab);
    }

    /// Microseconds of one call: the median of `rounds` rounds of `iterations` launches of `run`.
    fn time(b: *Bench, comptime run: anytype, args: anytype) !f64 {
        for (0..8) |_| try @call(.auto, run, args);
        try b.stream.synchronize();
        var t: [rounds]f64 = undefined;
        for (&t) |*r| {
            const t0 = nowNs();
            for (0..iterations) |_| try @call(.auto, run, args);
            try b.stream.synchronize();
            r.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3 / @as(f64, iterations);
        }
        std.mem.sort(f64, &t, {}, std.sort.asc(f64));
        return t[rounds / 2];
    }

    fn readTok(b: *Bench) !u32 {
        const sc = ink.head_lazy.scratchOf(try b.scratch.at(0));
        const off = @intFromPtr(sc.out_tok.?) - @intFromPtr(b.scratch.ptr.?);
        try b.stream.synchronize();
        var bytes: [4]u8 = undefined;
        try b.scratch.download(b.stream, off, &bytes);
        return std.mem.readInt(u32, &bytes, .little);
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    // The driver's own register and spill sizes for every kernel this bench makes: the offline compiler's .ze_info
    // reports grf_count but no spill field, and TF_XPU_KPROPS prints zeKernelGetProperties' spillMemSize a kernel.
    _ = setenv("TF_XPU_KPROPS", "1", 1);
    var drv = xpu.Driver.open() catch {
        std.debug.print("skipped: no Level Zero loader\n", .{});
        return;
    };
    var ctx = try xpu.Context.init(&drv, null);
    const stream = try xpu.Stream.init(&ctx);
    var r = try xpu.rt.Runtime.init(&ctx, stream);

    var b: Bench = .{
        .ctx = &ctx,
        .stream = stream,
        .r = &r,
        .gpa = gpa,
        .lazy = undefined,
        .glue_mod = undefined,
        .glue = undefined,
        .q8_mod = undefined,
        .q8k = undefined,
        .fuse_mod = undefined,
        .fuse = undefined,
        .sampler = undefined,
        .head = undefined,
        .proxy = undefined,
        .qhead = undefined,
        .logits = undefined,
        .out_tok = undefined,
        .scratch = undefined,
        .pick_scratch = undefined,
        .h = undefined,
    };
    b.lazy = try ink.head_lazy.Owned.load(&ctx);
    errdefer b.lazy.deinit();
    b.glue_mod = try xpu.Module.loadNative(&ctx, &images.glue);
    errdefer b.glue_mod.unload();
    b.glue = try ink.glue.Pipelines.load(b.glue_mod, false);
    errdefer b.glue.deinit();
    b.q8_mod = try xpu.Module.loadNative(&ctx, &images.dense_q8);
    errdefer b.q8_mod.unload();
    b.q8k = try ink.dense_q8.Kernels.load(b.q8_mod, false);
    errdefer b.q8k.deinit();
    b.fuse_mod = try xpu.Module.loadNative(&ctx, &images.fuse);
    errdefer b.fuse_mod.unload();
    b.fuse = try ink.fuse.Pipelines.load(b.fuse_mod);
    errdefer b.fuse.deinit();
    b.sampler = try ink.sampler.Sampler.init(gpa, &r, &ctx, 16);
    errdefer b.sampler.deinit();
    b.head = try xpu.DeviceBuffer.alloc(&ctx, @as(usize, vocab) * hidden * 2);
    errdefer b.head.free();
    b.proxy = try xpu.DeviceBuffer.alloc(&ctx, ink.proxy4.bytes(vocab, hidden));
    errdefer b.proxy.free();
    b.qhead = try xpu.DeviceBuffer.alloc(&ctx, q8.bytes(vocab, hidden));
    errdefer b.qhead.free();
    b.logits = try xpu.DeviceBuffer.alloc(&ctx, @as(usize, vocab) * 4);
    errdefer b.logits.free();
    b.out_tok = try xpu.DeviceBuffer.alloc(&ctx, 4);
    errdefer b.out_tok.free();
    b.scratch = try xpu.DeviceBuffer.alloc(&ctx, ink.head_lazy.scratch_bytes);
    errdefer b.scratch.free();
    b.pick_scratch = try xpu.DeviceBuffer.alloc(&ctx, 2 * ink.fuse.argmax_parts * 4 + 4);
    errdefer b.pick_scratch.free();
    b.h = try xpu.DeviceBuffer.alloc(&ctx, @as(usize, states) * hidden * 2);
    errdefer b.h.free();
    defer b.deinit();
    try b.scratch.fill8(stream, 0);

    // The synthetic head: bf16 weights of std 0.02 (a 2,304-value row of unit-norm activations gives logits of about 1),
    // encoded to the proxy and to Q8_0 as the loader does. One chunk at a time, so the host holds no whole matrix.
    var prng = std.Random.DefaultPrng.init(0x1a2b3c4d);
    const rng = prng.random();
    const src = try gpa.alloc(u16, chunk_rows * hidden);
    defer gpa.free(src);
    const pcodes = try gpa.alloc(u8, chunk_rows * (hidden / 2));
    defer gpa.free(pcodes);
    const pscales = try gpa.alloc(u16, chunk_rows * (hidden / 32));
    defer gpa.free(pscales);
    const qcodes = try gpa.alloc(u8, chunk_rows * hidden);
    defer gpa.free(qcodes);
    const qscales = try gpa.alloc(u16, chunk_rows * (hidden / 32));
    defer gpa.free(qscales);
    var row: usize = 0;
    while (row < vocab) {
        const m = @min(chunk_rows, vocab - row);
        for (src[0 .. m * hidden]) |*v| v.* = bf(rng.floatNorm(f32) * 0.02);
        ink.proxy4.encodeRows(src[0 .. m * hidden], m, hidden, pcodes[0 .. m * (hidden / 2)], pscales[0 .. m * (hidden / 32)]);
        try b.head.upload(b.stream, row * hidden * 2, std.mem.sliceAsBytes(src[0 .. m * hidden]));
        try b.proxy.upload(b.stream, row * (hidden / 2), pcodes[0 .. m * (hidden / 2)]);
        try b.proxy.upload(b.stream, ink.proxy4.scaleOffset(vocab, hidden) + row * (hidden / 32) * 2, std.mem.sliceAsBytes(pscales[0 .. m * (hidden / 32)]));
        q8.encodeRows(src[0 .. m * hidden], m, hidden, qcodes[0 .. m * hidden], qscales[0 .. m * (hidden / 32)]);
        try b.qhead.upload(b.stream, row * hidden, qcodes[0 .. m * hidden]);
        try b.qhead.upload(b.stream, q8.scaleOffset(vocab, hidden) + row * (hidden / 32) * 2, std.mem.sliceAsBytes(qscales[0 .. m * (hidden / 32)]));
        row += m;
    }
    try b.stream.synchronize();

    // The hidden states: unit-norm rows of bf16, as the forward's final norm leaves them.
    const hs = try gpa.alloc(u16, states * hidden);
    defer gpa.free(hs);
    for (0..states) |s| {
        var sum: f64 = 0;
        for (hs[s * hidden ..][0..hidden]) |*v| {
            v.* = bf(rng.floatNorm(f32));
            const x: f64 = unbf(v.*);
            sum += x * x;
        }
        const scale = @as(f32, @floatCast(1.0 / @sqrt(sum)));
        for (hs[s * hidden ..][0..hidden]) |*v| v.* = bf(unbf(v.*) * scale);
    }
    try b.h.upload(b.stream, 0, std.mem.sliceAsBytes(hs));
    try b.stream.synchronize();

    const row_host = try gpa.alloc(f32, vocab);
    defer gpa.free(row_host);

    std.debug.print("BENCH Mini lazy proxy head, card 0x{x}, {d} hidden states, median of {d} rounds of {d} launches, roof {d:.1} GB/s\n", .{ ctx.gpu.props.deviceId, states, rounds, iterations, roof });

    var fails: usize = 0;
    for (0..states) |s| {
        const h = try b.h.at(s * hidden * 2);
        try b.runFull(h);
        try b.stream.synchronize();
        try b.logits.download(b.stream, 0, std.mem.sliceAsBytes(row_host));
        const want = argmax(row_host);
        try b.runLazyGreedy(h);
        const got_greedy = try b.readTok();
        const seed: u64 = 0x9E3779B97F4A7C15 ^ @as(u64, s) *% 0x2545F4914F6CDD1D;
        const pos: u32 = @intCast(17 + s);
        const inv_t: f32 = 1.0;
        const base = try b.sampler.raceRows(try b.logits.at(0), vocab, &[_]u32{pos}, seed, inv_t);
        try b.runLazyRace(h, seed, pos, inv_t);
        const got_race = try b.readTok();
        const ok_greedy = got_greedy == want;
        const ok_race = got_race == base[0];
        if (!ok_greedy or !ok_race) fails += 1;
        std.debug.print("CHECK state {d}: full argmax {d}, lazy {d} {s}; base race {d}, lazy race {d} {s}\n", .{ s, want, got_greedy, if (ok_greedy) "same" else "DIFFERS", base[0], got_race, if (ok_race) "same" else "DIFFERS" });
    }

    const h0 = try b.h.at(0);
    const greedy_us = try b.time(Bench.runLazyGreedy, .{ &b, h0 });
    const race_us = try b.time(Bench.runLazyRace, .{ &b, h0, @as(u64, 0x9E3779B97F4A7C15), @as(u32, 17), @as(f32, 1.0) });
    const full_us = try b.time(Bench.runFull, .{ &b, h0 });
    const q8_us = try b.time(Bench.runQ8, .{ &b, h0 });
    const q8head_us = try b.time(Bench.runQ8Head, .{ &b, h0 });
    const proxy_mb: f64 = @floatFromInt(ink.proxy4.bytes(vocab, hidden));
    const full_mb: f64 = @floatFromInt(@as(usize, vocab) * hidden * 2);
    const q8_mb: f64 = @floatFromInt(q8.bytes(vocab, hidden));
    std.debug.print("BENCH lazy greedy (proxy, rescore, pick): {d:.1} us, {d:.1} MB, {d:.1} GB/s ({d:.3} of {d:.1})\n", .{ greedy_us, proxy_mb / 1e6, proxy_mb / (greedy_us * 1e-6) / 1e9, proxy_mb / (greedy_us * 1e-6) / 1e9 / roof, roof });
    std.debug.print("BENCH lazy race (proxy, rescore, pick): {d:.1} us, {d:.1} MB, {d:.1} GB/s\n", .{ race_us, proxy_mb / 1e6, proxy_mb / (race_us * 1e-6) / 1e9 });
    std.debug.print("BENCH full bf16 head: {d:.1} us, {d:.1} MB, {d:.1} GB/s\n", .{ full_us, full_mb / 1e6, full_mb / (full_us * 1e-6) / 1e9 });
    std.debug.print("BENCH q8 head + argmax: {d:.1} us, {d:.1} MB, {d:.1} GB/s (head alone {d:.1} us)\n", .{ q8_us, q8_mb / 1e6, q8_mb / (q8_us * 1e-6) / 1e9, q8head_us });
    std.debug.print("RESULT {s}: {d} of {d} states differ; lazy greedy {d:.1} us vs q8 head+argmax {d:.1} us, lazy race {d:.1} us\n", .{ if (fails == 0) "PASS" else "FAIL", fails, states, greedy_us, q8_us, race_us });
    if (fails != 0) std.process.exit(1);
}
