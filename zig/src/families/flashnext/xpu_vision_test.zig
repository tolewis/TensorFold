//! Standalone silicon test for Qwen4-VL XPU Vision Tower (xpu_vision.zig).
const std = @import("std");
const ze = @import("ze");
const safetensors = @import("core").safetensors;
const xpu_vision = @import("xpu_vision.zig");
const ld = @import("xpu_load.zig");
const Dev = xpu_vision.Dev;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn cosineSim(a_bf16: []align(1) const u16, b_bf16: []align(1) const u16) f64 {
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args = init.minimal.args.iterate();
    _ = args.next();
    const weights_path = args.next() orelse "/mnt/raid/Data/tmp/agent-builds/qwen4-vision/model-visual.safetensors";
    const golden_dir = args.next() orelse "/mnt/raid/Data/tmp/agent-builds/qwen4-vision/golden";

    const dev_id = try ld.detectDeviceId();
    var gpu = try ze.Gpu.open(dev_id);
    defer gpu.close();

    var dev = try Dev.initFromGpu(gpu, .qwen4_35b, false, false);
    defer dev.deinit();

    var tower = try xpu_vision.Tower.load(gpa, io, &dev, weights_path, .{});
    defer tower.deinit();

    const cases = [_]struct {
        name: []const u8,
        file: []const u8,
        gh: u32,
        gw: u32,
    }{
        .{ .name = "small_64x64_png", .file = "small_64x64_png.safetensors", .gh = 16, .gw = 16 },
        .{ .name = "probe_768_jpg", .file = "probe_768_jpg.safetensors", .gh = 36, .gw = 48 },
    };

    for (cases) |c| {
        const gpath = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ golden_dir, c.file });
        defer gpa.free(gpath);

        var sf = try safetensors.File.open(gpa, io, gpath);
        defer sf.close(io);

        const pix_t = sf.get("pixel_values_f32") orelse return error.MissingPixelValues;
        const pix_f32 = std.mem.bytesAsSlice(f32, pix_t.bytes);
        const pix_bf16 = try gpa.alloc(u16, pix_f32.len);
        defer gpa.free(pix_bf16);
        for (pix_f32, 0..) |v, i| pix_bf16[i] = f32ToBf16(v);

        const gold_t = sf.get("merger_out_bf16") orelse return error.MissingMergerOut;
        const gold_bf16 = std.mem.bytesAsSlice(u16, gold_t.bytes);

        const n_llm = (c.gh * c.gw) / 4;
        const out_ptr = try dev.allocZero(@as(usize, n_llm) * xpu_vision.out_dim * 2);
        defer dev.g.free(out_ptr);

        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        try tower.encode(pix_bf16, c.gh, c.gw, out_ptr);
        const t1 = std.Io.Clock.Timestamp.now(io, .awake);
        const ms = @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) / 1e6;

        const got_bytes = try gpa.alloc(u8, gold_t.bytes.len);
        defer gpa.free(got_bytes);
        try ze.check(dev.g.api.zeCommandListAppendMemoryCopy(dev.list, got_bytes.ptr, out_ptr, got_bytes.len, null, 0, null));
        try dev.sync();

        const got_bf16 = std.mem.bytesAsSlice(u16, got_bytes);
        const cos = cosineSim(got_bf16, gold_bf16);
        std.debug.print("{s}: merger_out cos={d:.6}, time={d:.2} ms\n", .{ c.name, cos, ms });
    }
}
