//! Standalone silicon test for Qwen4-VL XPU Vision Tower (xpu_vision.zig).
const std = @import("std");
const ze = @import("ze");
const safetensors = @import("../../core/safetensors.zig");
const xpu_vision = @import("xpu_vision.zig");

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn cosineSim(a_bf16: []const u16, b_bf16: []const u16) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a_bf16, b_bf16) |av, bv| {
        const fa: f64 = bf16ToF32(av);
        const fb: f64 = bf16ToF32(bv);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    if (na == 0 or nb == 0) return 0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn main() !void {
    var gpa_state = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa_state.deinit();
    const gpa = gpa_state.allocator();

    var io_state = std.Io.Threaded.init(gpa, .{});
    defer io_state.deinit();
    const io = io_state.io();

    var dev = try ze.Device.initFirst(gpa);
    defer dev.deinit();

    var q = try dev.createQueue();
    defer q.deinit();

    const weights_dir = "/mnt/raid/Data/tmp/agent-builds/qwen4-vision";
    var tower = try xpu_vision.Tower.load(gpa, io, &dev, weights_dir, .{});
    defer tower.deinit();

    const cases = [_]struct {
        name: []const u8,
        path: []const u8,
        gh: u32,
        gw: u32,
    }{
        .{ .name = "small_64x64_png", .path = "/mnt/raid/Data/tmp/agent-builds/qwen4-vision/golden/small_64x64_png.safetensors", .gh = 16, .gw = 16 },
        .{ .name = "probe_768_jpg", .path = "/mnt/raid/Data/tmp/agent-builds/qwen4-vision/golden/probe_768_jpg.safetensors", .gh = 36, .gw = 48 },
    };

    for (cases) |c| {
        var sf = try safetensors.File.open(gpa, io, c.path);
        defer sf.close(io);

        const pix_bytes = try sf.readTensorAlloc(gpa, io, "pixel_values_f32");
        defer gpa.free(pix_bytes);
        const pix_f32 = std.mem.bytesAsSlice(f32, pix_bytes);
        const pix_bf16 = try gpa.alloc(u16, pix_f32.len);
        defer gpa.free(pix_bf16);
        for (pix_f32, 0..) |v, i| pix_bf16[i] = f32ToBf16(v);

        const gold_bytes = try sf.readTensorAlloc(gpa, io, "merger_out_bf16");
        defer gpa.free(gold_bytes);
        const gold_bf16 = std.mem.bytesAsSlice(u16, gold_bytes);

        const n_llm = (c.gh * c.gw) / 4;
        var out_buf = try dev.allocDevice(@as(usize, n_llm) * xpu_vision.out_dim * 2);
        defer out_buf.deinit();

        const t0 = std.time.nanoTimestamp();
        try tower.encode(&q, pix_bf16, c.gh, c.gw, out_buf.ptr);
        const t1 = std.time.nanoTimestamp();
        const ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;

        const got_bytes = try gpa.alloc(u8, gold_bytes.len);
        defer gpa.free(got_bytes);
        try q.download(got_bytes, out_buf.ptr);
        try q.finish();

        const got_bf16 = std.mem.bytesAsSlice(u16, got_bytes);
        const cos = cosineSim(got_bf16, gold_bf16);
        std.debug.print("{s}: cos={d:.6}, time={d:.2} ms\n", .{ c.name, cos, ms });
        if (cos <= 0.9999) return error.CosineBelowThreshold;
    }
}
