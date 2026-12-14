//! Wave 5 WP5-4: NVFP4 routed experts' down_proj prompt tiles on Blackwell's W4A8 MXFP8 MMA
//! (m16n8k32, kind::mxf8f6f4.block_scale.scale_vec::1X, sm_120a):
//! SwiGLU BF16 rows quantized to MXFP8 E4M3 + UE8M0 scales, multiplied against native packed NVFP4
//! weights (zero repacking; register e2m1x2->f16x2->e4m3x2 decode) at full-rate 628 TFLOPS.
//! Opt-in via TF_FLASHNEXT_W4A8_DOWN=1 (default OFF).
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const completion = @import("completion.zig");
const experts = @import("experts.zig");
const grouped = @import("grouped.zig");
const w4a4_ref = @import("nvfp4_w4a4.zig").reference;

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;
const Plan = grouped.Plan;

pub const symbols = struct {
    pub const quant: [:0]const u8 = "tf_nvfp4_w4a8_quant_x_sm120";
    pub const down_f32: [:0]const u8 = "tf_nvfp4_w4a8_down_f32_sm120";
    pub const down_f32_v2: [:0]const u8 = "tf_nvfp4_w4a8_down_f32_v2_sm120";
};

pub const col_blocks_v2 = 4;

/// Launch group count per 384 rows for the v2 tile (WN=4 column blocks): ceil(nb / 4).
pub fn v2_groups(nb: usize) usize {
    return (nb + col_blocks_v2 - 1) / col_blocks_v2;
}

pub const min_capability = 120;
pub const min_rows = 32;
pub const tile_rows = 128;
pub const col_blocks = 2;
pub const threads = 256;
pub const quant_rows_per_block = 8;

pub const W4a8 = struct {
    mod: Module,
    quant: Function,
    down_f32: Function,
    down_f32_v2: Function,
    use_v2: bool = false, // TF_FLASHNEXT_W4A8_V2
    codes: ?memory.DeviceBuffer = null, // [rows, K] E4M3 codes
    scales: ?memory.DeviceBuffer = null, // [rows, K/32] UE8M0 scales

    pub fn load(d: *const Driver) !W4a8 {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_experts_w4a8_sm120);
        errdefer mod.unload();
        const use_v2 = @import("sys").environment.read(bool, "TF_FLASHNEXT_W4A8_V2", false) catch false;
        return .{
            .mod = mod,
            .quant = try mod.function(symbols.quant),
            .down_f32 = try mod.function(symbols.down_f32),
            .down_f32_v2 = try mod.function(symbols.down_f32_v2),
            .use_v2 = use_v2,
        };
    }

    pub fn unload(w: *W4a8) void {
        inline for (.{ &w.codes, &w.scales }) |b| if (b.*) |*buf| buf.free();
        w.mod.unload();
    }

    /// Eligible for down_f32 prompt passes on sm_120+ with K % 64 == 0, N % 32 == 0, rows >= min_rows.
    pub fn takes(w: *const W4a8, capability: u32, epi: Epi, l: Layer, rows: usize) bool {
        _ = w;
        if (capability < min_capability or rows < min_rows) return false;
        if (epi != .down_f32 or l.relu2) return false;
        const k = l.width;
        const n = l.dims;
        return k % 64 == 0 and n % 32 == 0 and n != 0 and k != 0;
    }

    fn scratch(w: *const W4a8, s: Stream, rows: usize, k: usize) !struct { codes: u64, scales: u64 } {
        const me: *W4a8 = @constCast(w);
        const need = [2]usize{ rows * k, rows * (k / 32) };
        const bufs = [2]*?memory.DeviceBuffer{ &me.codes, &me.scales };
        for (bufs, need) |slot, n| {
            if (slot.*) |b| if (b.len >= n) continue;
            if (slot.*) |*b| {
                completion.drain(s.d, s, "a W4A8 scratch's pass did not drain");
                b.free();
                slot.* = null;
            }
            slot.* = try memory.DeviceBuffer.alloc(s.d, n);
        }
        return .{ .codes = me.codes.?.ptr, .scales = me.scales.?.ptr };
    }

    /// Run W4A8 down_f32: quantize BF16 SwiGLU rows [rows, l.width] -> MXFP8 E4M3, then QMMA.SF.16832 down_f32.
    pub fn run(w: *const W4a8, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, rows: usize) !void {
        if (epi != .down_f32 or l.relu2) return error.EpilogueNotBuilt;
        const n = l.dims;
        const k = l.width;
        if (n == 0 or n % 32 != 0 or k == 0 or k % 64 != 0 or in.stride < k or in.stride % 8 != 0 or rows == 0) return error.BadExpertShape;
        if (items < 1) return;
        const sc = try w.scratch(s, rows, k);
        var q: launch_.Args = .{};
        q.add(in.x);
        q.add(@as(i32, @intCast(in.stride)));
        q.add(@as(i32, @intCast(rows)));
        q.add(@as(i32, @intCast(k)));
        q.add(sc.codes);
        q.add(sc.scales);
        try launch_.launch(w.quant, .{
            .grid = .{ .x = @intCast((rows + quant_rows_per_block - 1) / quant_rows_per_block), .y = 1, .z = 1 },
            .block = .{ .x = quant_rows_per_block * 32, .y = 1, .z = 1 },
        }, s, &q);
        const nb = n / 32;
        const cta_wn: usize = if (w.use_v2) col_blocks_v2 else col_blocks;
        const groups = (nb + cta_wn - 1) / cta_wn;
        var a: launch_.Args = .{};
        a.add(sc.codes);
        a.add(sc.scales);
        a.add(@as(i32, 0)); // down_f32: 1 row per routed pair
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(k / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(skip);
        try launch_.launch(if (w.use_v2) w.down_f32_v2 else w.down_f32, .{
            .grid = .{ .x = @intCast(items * groups), .y = 1, .z = 1 },
            .block = .{ .x = threads, .y = 1, .z = 1 },
        }, s, &a);
    }
};

/// Host reference arithmetic mirroring tf_nvfp4_w4a8_quant_x_sm120 and tf_nvfp4_w4a8_down_f32_sm120.
pub const reference = struct {
    pub fn ue8m0Exp(amax: f32) i32 {
        const p: f32 = @max(amax, 1e-30) * (1.0 / 448.0);
        const b: u32 = @bitCast(p);
        var e: i32 = @as(i32, @intCast((b >> 23) & 0xFF)) - 127 + (if ((b & 0x7FFFFF) != 0) @as(i32, 1) else 0);
        if (e < -126) e = -126;
        if (e > 126) e = 126;
        return e;
    }

    pub fn e4m3SignedEncode(v: f32) u8 {
        const sign: u8 = if (v < 0.0) 0x80 else 0x00;
        return sign | w4a4_ref.e4m3Encode(@abs(v));
    }

    pub fn e4m3SignedValue(code: u8) f32 {
        const mag = w4a4_ref.e4m3(code & 0x7F);
        return if ((code & 0x80) != 0) -mag else mag;
    }

    /// Reference W4A8 dot product over one k32 group (two 16-elem NVFP4 weight blocks with E4M3 scales s0, s1).
    pub fn dotK32(x: *const [32]f32, w_nibbles: *const [32]u4, s0_byte: u8, s1_byte: u8) f32 {
        var amax: f32 = 0;
        for (x) |v| amax = @max(amax, @abs(v));
        const ea = ue8m0Exp(amax);
        const inv_ea = std.math.ldexp(@as(f32, 1.0), -ea);
        const sf0 = w4a4_ref.e4m3(if ((s0_byte & 0x7F) == 0x7F) 0x7E else (s0_byte & 0x7F));
        const sf1 = w4a4_ref.e4m3(if ((s1_byte & 0x7F) == 0x7F) 0x7E else (s1_byte & 0x7F));
        const eb = ue8m0Exp(6.0 * @max(sf0, sf1));
        const inv_eb = std.math.ldexp(@as(f32, 1.0), -eb);
        var acc: f32 = 0;
        for (0..32) |i| {
            const xq = e4m3SignedValue(e4m3SignedEncode(x[i] * inv_ea));
            const wf = w4a4_ref.e2m1Value(w_nibbles[i]) * (if (i < 16) sf0 else sf1) * inv_eb;
            const wq = e4m3SignedValue(e4m3SignedEncode(wf));
            acc += xq * wq;
        }
        return acc * std.math.ldexp(@as(f32, 1.0), ea + eb);
    }
};

test "w4a8: eligibility takes only down_f32 on sm_120+ with aligned shape and rows >= 32" {
    var w: W4a8 = undefined;
    const layer = Layer{ .format = .nvfp4, .up = 0, .down = 0, .up_scale = 0, .down_scale = 0, .dims = 2048, .width = 512, .experts = 256, .limit = 0, .relu2 = false };
    try std.testing.expect(w.takes(120, .down_f32, layer, 32));
    try std.testing.expect(!w.takes(120, .up, layer, 128));
    try std.testing.expect(!w.takes(120, .down_bf16, layer, 128));
    try std.testing.expect(!w.takes(89, .down_f32, layer, 128));
    try std.testing.expect(!w.takes(120, .down_f32, layer, 31));
}

test "w4a8: spiked SwiGLU activations match exact FP32 NVFP4 dot product within E4M3 precision" {
    // Full down_proj K=512 (16 k32 groups) with realistic SwiGLU spikes across groups.
    const K = 512;
    var x: [K]f32 = undefined;
    var w_nib: [K]u4 = undefined;
    for (0..K) |i| {
        const sign: f32 = if (i % 3 == 0) -1.0 else 1.0;
        x[i] = if (i % 64 == 5) 150.0 * sign else sign * (0.5 + @as(f32, @floatFromInt(i % 7)) * 0.4);
        w_nib[i] = @intCast((i * 5 + 1) & 15);
    }
    var exact: f32 = 0;
    var got: f32 = 0;
    var x2: f32 = 0;
    var w2: f32 = 0;
    for (0..K / 32) |g| {
        const s0_b = w4a4_ref.e4m3Encode(1.0 + @as(f32, @floatFromInt(g % 4)) * 0.25);
        const s1_b = w4a4_ref.e4m3Encode(0.625 + @as(f32, @floatFromInt((g + 1) % 4)) * 0.25);
        const sf0 = w4a4_ref.e4m3(s0_b);
        const sf1 = w4a4_ref.e4m3(s1_b);
        for (0..32) |i| {
            const wf = w4a4_ref.e2m1Value(w_nib[g * 32 + i]) * (if (i < 16) sf0 else sf1);
            exact += x[g * 32 + i] * wf;
            x2 += x[g * 32 + i] * x[g * 32 + i];
            w2 += wf * wf;
        }
        got += reference.dotK32(x[g * 32 ..][0..32], w_nib[g * 32 ..][0..32], s0_b, s1_b);
    }
    const rel_norm = @abs(got - exact) / (@sqrt(x2 * w2) + 1e-6);
    try std.testing.expect(rel_norm < 0.005);
}

test "v2_groups: ceil on col_blocks_v2" {
    try std.testing.expectEqual(@as(usize, 1), v2_groups(1));
    try std.testing.expectEqual(@as(usize, 1), v2_groups(4));
    try std.testing.expectEqual(@as(usize, 2), v2_groups(5));
    try std.testing.expectEqual(@as(usize, 4), v2_groups(14));
}

test "w4a8 v2: constant-cache scale LUT matches v1 bit-for-bit across all 127x127 (s0, s1) pairs" {
    var eb_sb_lut: [128]u8 = undefined;
    var inv_eb_lut: [128]f16 = undefined;
    for (0..128) |m| {
        const mc: u8 = if (m == 0x7F) 0x7E else @intCast(m);
        const sf = w4a4_ref.e4m3(mc);
        const eb = reference.ue8m0Exp(6.0 * sf);
        eb_sb_lut[m] = @intCast(eb + 127);
        inv_eb_lut[m] = if (mc == 0) 0.0 else @floatCast(std.math.ldexp(@as(f32, 1.0), -eb));
    }
    try std.testing.expectEqual(@as(u8, 19), eb_sb_lut[0]);
    try std.testing.expectEqual(@as(u8, 112), eb_sb_lut[1]);
    try std.testing.expectEqual(@as(u8, 113), eb_sb_lut[2]);
    try std.testing.expectEqual(@as(u8, 114), eb_sb_lut[3]);
    try std.testing.expectEqual(@as(u8, 130), eb_sb_lut[126]);
    try std.testing.expectEqual(@as(u16, 0x0000), @as(u16, @bitCast(inv_eb_lut[0])));
    try std.testing.expectEqual(@as(u16, 0x7800), @as(u16, @bitCast(inv_eb_lut[1])));
    try std.testing.expectEqual(@as(u16, 0x7400), @as(u16, @bitCast(inv_eb_lut[2])));
    try std.testing.expectEqual(@as(u16, 0x7000), @as(u16, @bitCast(inv_eb_lut[3])));
    try std.testing.expectEqual(@as(u16, 0x3000), @as(u16, @bitCast(inv_eb_lut[126])));
    for (0..127) |s0| {
        const sf0 = w4a4_ref.e4m3(@intCast(s0));
        const h0: f16 = @floatCast(sf0);
        for (0..127) |s1| {
            const sf1 = w4a4_ref.e4m3(@intCast(s1));
            const h1: f16 = @floatCast(sf1);
            const eb_v1 = reference.ue8m0Exp(6.0 * @max(sf0, sf1));
            const sb_v1: u8 = @intCast(eb_v1 + 127);
            const inv_v1 = std.math.ldexp(@as(f32, 1.0), -eb_v1);
            const f0_v1: f16 = @floatCast(sf0 * inv_v1);
            const f1_v1: f16 = @floatCast(sf1 * inv_v1);
            const m = @max(s0, s1);
            try std.testing.expectEqual(sb_v1, eb_sb_lut[m]);
            const inv_h = inv_eb_lut[m];
            const f0_v2: f16 = h0 * inv_h;
            const f1_v2: f16 = h1 * inv_h;
            try std.testing.expectEqual(@as(u16, @bitCast(f0_v1)), @as(u16, @bitCast(f0_v2)));
            try std.testing.expectEqual(@as(u16, @bitCast(f1_v1)), @as(u16, @bitCast(f1_v2)));
        }
    }
}
