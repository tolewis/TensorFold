//! Stored-format experts for Inkling 2 Mini: MXFP8 (fp8_experts.cu) and the soft-capped SwiGLU on NVFP4's kernels.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const driver = @import("driver.zig");
const experts = @import("experts.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const cuda_grouped = @import("grouped.zig");
const Plan = cuda_grouped.Plan;
const Layer = experts.Layer;
const Epi = experts.Epi;
const Rows = experts.Rows;

/// NVFP4's per-expert factor: amax / denominator, each rounded to bf16 as the reference loads it (open question F1).
pub fn nvfp4Factor(amax: f32, denominator: f32) f32 {
    return bf16(amax) / bf16(denominator);
}

/// x rounded to bf16 (nearest, ties to even), as an f32; the checkpoint's amax values are finite.
fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7FFF +% ((b >> 16) & 1)) & 0xFFFF0000);
}

/// A layer's caps: both 0 (plain), or both positive and finite (soft-capped SwiGLU); refused where no kernel has them.
pub fn capsBuilt(l: Layer) !void {
    if (l.caps[0] == 0 and l.caps[1] == 0) {
        if (l.format == .mxfp8) return error.OptionNotBuilt; // MXFP8's gate-up is built soft-capped only
        return;
    }
    for (l.caps) |c| if (!(c > 0 and c < std.math.inf(f32))) return error.BadSoftcap;
    if (l.format != .nvfp4 and l.format != .mxfp8) return error.OptionNotBuilt;
    if (l.relu2 or l.limit != 0 or l.swiglu or l.after) return error.OptionNotBuilt;
    if (l.width % 32 != 0 or l.dims % 32 != 0) return error.UnexpectedShape; // whole blocks of 32 both ways
}

/// Inkling's w13 interleaves rows (2j gate j, 2j + 1 up j): one expert's rows of `row_bytes` split into gate, up.
pub fn splitGateUp(rows: []const u8, row_bytes: usize, gate: []u8, up: []u8) void {
    const pairs = rows.len / (2 * row_bytes);
    std.debug.assert(rows.len == 2 * pairs * row_bytes and gate.len == pairs * row_bytes and up.len == gate.len);
    for (0..pairs) |j| {
        @memcpy(gate[j * row_bytes ..][0..row_bytes], rows[2 * j * row_bytes ..][0..row_bytes]);
        @memcpy(up[j * row_bytes ..][0..row_bytes], rows[(2 * j + 1) * row_bytes ..][0..row_bytes]);
    }
}

/// The caps as the kernels take them: a negative up cap asks for gate and up rounded to bf16 first (round_caps).
pub fn kernelCaps(l: Layer) [2]f32 {
    return .{ l.caps[0], if (l.round_caps) -l.caps[1] else l.caps[1] };
}

/// An expert call's arguments as the soft-capped and MXFP8 entries take them; `scale` null for MXFP8 (in its blocks).
pub fn argsOf(in: Rows, gate: bool, w: u64, scale: ?u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, caps: [2]f32, skip: i32) launch_.Args {
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
    a.add(w);
    if (scale) |v| a.add(v);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(n)));
    a.add(caps[0]);
    a.add(caps[1]);
    a.add(skip);
    return a;
}

/// TF_INKLING2_PREFILL_TC: Blackwell native FP4/MXFP8 block-scaled tensor cores for prefill experts (pre-quantized X).
/// 0 (default in engine): exact BF16 MMA; 1: pre-quantized NVFP4 W4A4 + MXFP8 W8A8 on sm_120a / sm_121a.
pub fn prefillTcMode() u8 {
    const S = struct {
        var v: ?u8 = null;
    };
    if (S.v == null) {
        S.v = if (std.c.getenv("TF_INKLING2_PREFILL_TC")) |e| (if (e[0] != '0') @as(u8, 1) else 0) else 0;
    }
    return S.v.?;
}

/// TF_INKLING2_EXPERTS_FAST=1: decode experts on the *_tile entries (a CTA a 32-column unit, a warp an n8 tile), so a
/// decode row's 288 gate-up and 576 down units fill every SM. The bits are the 4-warp and half entries' (same tiles,
/// scale words and k order), so plain and drafted rounds stay equal. Off (the default): the entries before it.
pub fn fastOn() bool {
    const v = std.c.getenv("TF_INKLING2_EXPERTS_FAST") orelse return false;
    return v[0] == '1';
}

/// One format's tile entries: soft-capped gate-up, fp32 down, bf16 down (nvfp4_experts.cu, fp8_experts.cu).
pub const Fast = struct {
    fns: [3]Function,
    resident: [3]usize, // CTAs a grid may hold: per SM times SMs

    pub const nvfp4_symbols = [3][:0]const u8{ "tf_nvfp4_softcap_tile", "tf_nvfp4_down_f32_tile", "tf_nvfp4_down_bf16_tile" };
    pub const mxfp8_symbols = [3][:0]const u8{ "tf_mxfp8_softcap_tile", "tf_mxfp8_down_f32_tile", "tf_mxfp8_down_bf16_tile" };

    pub fn resolve(mod: Module, sms: usize, names: [3][:0]const u8) !Fast {
        var f: Fast = undefined;
        for (names, &f.fns, &f.resident) |name, *func, *r| {
            func.* = try mod.function(name);
            r.* = @max(1, try func.occupancy(128, 0)) * sms;
        }
        return f;
    }

    /// The most token rows a call takes the tile entry at, by format and entry (gate-up, fp32 down, bf16 down).
    /// RTX 5090 p1d_experts_parity (40/40 bit-exact): NVFP4 soft-capped gate-up wins at rows 1-8, its downs at 1-4
    /// (0.76-0.87x at 6-8); MXFP8 gate-up wins at 1-6 (0.93x at 8), its downs at 1-3 (0.91-0.98x at 4-8).
    pub const max_rows = struct {
        pub const nvfp4 = [3]usize{ std.math.maxInt(usize), 4, 4 };
        pub const mxfp8 = [3]usize{ 6, 3, 3 };
    };

    /// The tile entry at `rows` token rows, else the entries before it (same bits); 0 rows (not said) takes it.
    pub fn takes(fmt: experts.Format, epi: Epi, rows: usize) bool {
        const caps = switch (fmt) {
            .mxfp8 => max_rows.mxfp8,
            else => max_rows.nvfp4,
        };
        return rows <= caps[entry(epi)];
    }

    pub fn entry(epi: Epi) usize {
        return switch (epi) {
            .up => 0,
            .down_f32 => 1,
            .down_bf16 => 2,
        };
    }

    /// A CTA a unit: the grid is the plan's units, at most the resident CTAs (each strides on).
    pub fn grid(f: Fast, epi: Epi, l: Layer, items: usize) usize {
        const n = if (epi == .up) l.width else l.dims;
        return @min(items * (n / 32), f.resident[entry(epi)]);
    }

    /// One decode call on a plan of at most `items` items (16 pairs each); `scale` NVFP4's factors, null for MXFP8.
    /// Whole 32-column blocks both ways, as capsBuilt and Mxfp8Experts.run check first. Its errors are the launch's
    /// only, so Nvfp4Experts.run keeps the error set runFact and experts_waves.run share (families take either).
    pub fn run(f: Fast, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, scale: ?u64) !void {
        const gate = epi == .up;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        const g = f.grid(epi, l, items);
        if (g < 1) return;
        var a = argsOf(in, gate, if (gate) l.up else l.down, scale, k / 32, n / 32, p, out, n, kernelCaps(l), skip);
        try launch_.launch(f.fns[entry(epi)], .{ .grid = .{ .x = @intCast(g), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }
};

/// nvfp4_experts.cu's soft-capped SwiGLU gate-up: decode units of 4 warps, and the prompt tiles of 4 warps.
pub const Softcap = struct {
    fns: [3]Function = undefined, // decode, prompt, prompt_tc_q
    resident: usize = 0,

    pub const symbols = [3][:0]const u8{ "tf_nvfp4_softcap", "tf_nvfp4_prompt_softcap", "tf_nvfp4_prompt_softcap_tc_q" };
    pub const prompt_wn = 4;

    pub fn resolve(mod: Module, sms: usize) !Softcap {
        var c: Softcap = .{};
        for (symbols, &c.fns) |name, *f| f.* = try mod.function(name);
        try c.fns[1].allowDynamicShared(experts.Nvfp4Experts.promptSmem(2, prompt_wn));
        try c.fns[2].allowDynamicShared(experts.Nvfp4Experts.promptQSmem(2, prompt_wn));
        c.resident = @max(1, try c.fns[0].occupancy(128, 0)) * sms;
        return c;
    }

    /// Gate-up on a plan of at most `items` items (16 pairs decode, 64 prompt); capsBuilt checked the layer.
    pub fn run(c: Softcap, s: Stream, prompt: bool, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const nb = l.width / 32;
        var a = argsOf(in, true, l.up, l.up_scale, l.dims / 32, nb, p, out, l.width, kernelCaps(l), skip);
        const grid = if (prompt) items * ((nb + prompt_wn - 1) / prompt_wn) else @min((items * nb + 3) / 4, c.resident);
        if (grid < 1) return;
        const smem: u32 = if (prompt) experts.Nvfp4Experts.promptSmem(2, prompt_wn) else 0;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = smem };
        try launch_.launch(c.fns[@intFromBool(prompt)], cfg, s, &a);
    }

    pub fn runTcQ(c: Softcap, s: Stream, xc: u64, xsc: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const nb = l.width / 32;
        const grid = items * ((nb + prompt_wn - 1) / prompt_wn);
        if (grid < 1) return;
        const caps = kernelCaps(l);
        var a: launch_.Args = .{};
        a.add(xc);
        a.add(xsc);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(l.dims / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(caps[0]);
        a.add(caps[1]);
        a.add(skip);
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = experts.Nvfp4Experts.promptQSmem(2, prompt_wn) };
        try launch_.launch(c.fns[2], cfg, s, &a);
    }
};

/// MXFP8 experts: e4m3 codes with one E8M0 scale per output row per 32 inputs, blocks of 32 columns by 32 inputs.
pub const Mxfp8Experts = struct {
    mod: Module,
    fns: [8]Function, // decode: 0..2; prompt: 3..4; tc_q: 5..6; quant_x: 7
    resident: [3]usize, // the decode entries' blocks a grid may hold
    fast: ?Fast = null, // TF_INKLING2_EXPERTS_FAST: the decode entries a CTA a unit

    pub const words = 264; // int32 a block: fp8g's 256 code words ([32 lanes][2][4]), then 32 E8M0 bytes
    pub const prompt_cw = [2]usize{ 2, 4 }; // column warps a prompt CTA: gate-up, down (64 pairs an item)
    pub const symbols = [8][:0]const u8{ "tf_mxfp8_softcap", "tf_mxfp8_down_f32", "tf_mxfp8_down_bf16", "tf_mxfp8_prompt_softcap", "tf_mxfp8_prompt_down", "tf_mxfp8_prompt_softcap_tc_q", "tf_mxfp8_prompt_down_tc_q", "tf_mxfp8_quant_x" };

    pub fn load(d: *const driver.Driver, sms: usize) !Mxfp8Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.fp8_experts);
        errdefer mod.unload();
        var e: Mxfp8Experts = .{ .mod = mod, .fns = undefined, .resident = undefined };
        for (symbols, &e.fns) |name, *f| f.* = try mod.function(name);
        for (&e.resident, 0..) |*r, i| r.* = @max(1, try e.fns[i].occupancy(128, 0)) * sms;
        if (fastOn()) e.fast = try Fast.resolve(mod, sms, Fast.mxfp8_symbols);
        return e;
    }

    pub fn unload(e: *Mxfp8Experts) void {
        e.mod.unload();
    }

    pub fn quantX(e: *const Mxfp8Experts, s: Stream, x: u64, stride: usize, rows: usize, cols: usize, codes: u64, scales: u64) !void {
        const blocks = rows * (cols / 32);
        const grid = (blocks + 255) / 256;
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(stride)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(cols)));
        a.add(codes);
        a.add(scales);
        try launch_.launch(e.fns[7], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runPromptTc(e: *const Mxfp8Experts, s: Stream, epi: Epi, xc: u64, xsc: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const fi: usize = if (gate) 5 else 6;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        if (n % 32 != 0 or k % 32 != 0) return error.UnexpectedShape;
        const nb = n / 32;
        const cw = prompt_cw[@intFromBool(!gate)];
        if (nb % cw != 0) return error.UnexpectedShape;
        const grid = items * (nb / cw);
        if (grid < 1) return;
        const caps = kernelCaps(l);
        var a: launch_.Args = .{};
        a.add(xc);
        a.add(xsc);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(if (gate) slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(@as(i32, @intCast(k / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(caps[0]);
        a.add(caps[1]);
        a.add(skip);
        try launch_.launch(e.fns[fi], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// The entry a call takes, or the refusal: prompt rows have no fp32 down.
    pub fn entry(prompt: bool, epi: Epi) !usize {
        return switch (epi) {
            .up => if (prompt) 3 else 0,
            .down_f32 => if (prompt) error.EpilogueNotBuilt else 1,
            .down_bf16 => if (prompt) 4 else 2,
        };
    }

    /// One call on a plan of at most `items` items (16 pairs decode, 64 prompt); the layer's caps already checked.
    pub fn run(e: *const Mxfp8Experts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const fi = try entry(prompt, epi);
        const gate = epi == .up;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        if (n % 32 != 0 or k % 32 != 0) return error.UnexpectedShape;
        if (!prompt) if (e.fast) |f| if (Fast.takes(.mxfp8, epi, in.rows)) return f.run(s, epi, in, l, p, out, items, skip, null);
        const nb = n / 32;
        const cw = prompt_cw[@intFromBool(!gate)];
        if (prompt and nb % cw != 0) return error.UnexpectedShape;
        const grid = if (prompt) items * (nb / cw) else @min((items * nb + 3) / 4, e.resident[fi]);
        if (grid < 1) return;
        var a = argsOf(in, gate, if (gate) l.up else l.down, null, k / 32, nb, p, out, n, kernelCaps(l), skip);
        try launch_.launch(e.fns[fi], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Bytes of `count` experts' blocks for n outputs from k inputs: [E][n/32][k/32][parts][264] int32.
    pub fn bytes(count: usize, n: usize, k: usize, parts: usize) usize {
        return count * (n / 32) * (k / 32) * parts * words * 4;
    }

    /// One expert's e4m3 codes [n, k] and E8M0 scales [n, k/32] (row-major, as stored) as blocks [n/32][k/32][264].
    pub fn packOne(out: []u32, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        packPart(out, 1, 0, codes, scales, n, k);
    }

    /// Gate and up interleaved per (column block, k32 group): [n/32][k/32][2][264], each [codes, scales] as stored.
    pub fn packGateUp(out: []u32, gate: [2][]const u8, up: [2][]const u8, n: usize, k: usize) void {
        packPart(out, 2, 0, gate[0], gate[1], n, k);
        packPart(out, 2, 1, up[0], up[1], n, k);
    }

    /// Lane (gq, t)'s words [h][j]: row j * 8 + gq, inputs 16h + 4t .. + 3 (fp8g's order); scale byte 4 gq + j.
    fn packPart(out: []u32, parts: usize, part: usize, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        const kg = k / 32;
        std.debug.assert(n % 32 == 0 and k % 32 == 0 and out.len == n / 32 * kg * parts * words and part < parts);
        std.debug.assert(codes.len == n * k and scales.len == n * kg);
        for (0..n / 32) |cb| for (0..kg) |g| {
            const block = out[((cb * kg + g) * parts + part) * words ..][0..words];
            for (0..8) |gq| for (0..4) |t| for (0..2) |h| for (0..4) |j| {
                const row = cb * 32 + j * 8 + gq;
                const at = row * k + g * 32 + h * 16 + t * 4;
                block[((gq * 4 + t) * 2 + h) * 4 + j] = std.mem.readInt(u32, codes[at..][0..4], .little);
            };
            const sc = std.mem.sliceAsBytes(block[256..]);
            for (0..8) |gq| for (0..4) |j| {
                sc[gq * 4 + j] = scales[(cb * 32 + j * 8 + gq) * kg + g];
            };
        };
    }
};

test "the NVFP4 factor rounds amax and the denominator to bf16 before it divides" {
    const amax: f32 = 0.3310546875 + 0x1p-12; // not a bf16
    const want = @as(f32, 0.33203125) / 2688.0; // bf16(amax) is 0.33203125; 2688 = 6 x 448 is a bf16
    try std.testing.expectEqual(want, nvfp4Factor(amax, 2688));
    try std.testing.expect(nvfp4Factor(amax, 2688) != amax / 2688);
}

test "w13's row 1 is up row 0 and row 2 gate row 1: a code planted in row 1 lands in the up part, never the gate" {
    const n = 32; // gate and up rows each
    const k = 32;
    var rows: [2 * n * k]u8 = @splat(0x00);
    var sc: [2 * n]u8 = @splat(127);
    rows[1 * k + 5] = 0x38; // stored row 1 (up row 0), input 5
    rows[2 * k + 7] = 0x40; // stored row 2 (gate row 1), input 7
    var g: [n * k]u8 = undefined;
    var u: [n * k]u8 = undefined;
    var gs: [n]u8 = undefined;
    var us: [n]u8 = undefined;
    splitGateUp(&rows, k, &g, &u);
    splitGateUp(&sc, 1, &gs, &us);
    try std.testing.expectEqual(@as(u8, 0x38), u[5]);
    try std.testing.expectEqual(@as(u8, 0x40), g[k + 7]);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, &u, &.{0x38}) + std.mem.count(u8, &u, &.{0x40}));
    var out: [2 * Mxfp8Experts.words]u32 = undefined;
    Mxfp8Experts.packGateUp(&out, .{ &g, &gs }, .{ &u, &us }, n, k);
    // row 0, input 5 = lane (gq 0, t 1), half 0, tile j 0, byte 1 of the word; part 1 (up) holds it, part 0 not
    const at = ((0 * 4 + 1) * 2 + 0) * 4 + 0;
    try std.testing.expectEqual(@as(u32, 0x38), (out[Mxfp8Experts.words + at] >> 8) & 0xFF);
    try std.testing.expectEqual(@as(u32, 0), (out[at] >> 8) & 0xFF);
}

test "a packed MXFP8 block holds fp8g's code words and each row's scale at byte 4 gq + j" {
    const gpa = std.testing.allocator;
    const n = 64;
    const k = 96;
    const codes = try gpa.alloc(u8, n * k);
    defer gpa.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 31 + 7);
    var scales: [n * k / 32]u8 = undefined;
    for (&scales, 0..) |*c, i| c.* = @truncate(i * 13 + 5);
    const out = try gpa.alloc(u32, Mxfp8Experts.bytes(1, n, k, 1) / 4);
    defer gpa.free(out);
    Mxfp8Experts.packOne(out, codes, &scales, n, k);
    // the code words of every block are Fp8Experts.packOne's order (fp8_experts.cu's lane loads)
    for (0..n / 32) |cb| for (0..k / 32) |g| for (0..8) |gq| for (0..4) |t| for (0..2) |h| for (0..4) |j| {
        const row = cb * 32 + j * 8 + gq;
        const w = std.mem.readInt(u32, codes[row * k + g * 32 + h * 16 + t * 4 ..][0..4], .little);
        try std.testing.expectEqual(w, out[(cb * (k / 32) + g) * Mxfp8Experts.words + ((gq * 4 + t) * 2 + h) * 4 + j]);
    };
    // block (cb 1, g 2): row 32 + 8 j + gq's scale for group 2 at byte 4 gq + j of the block's last 32
    const sc = std.mem.sliceAsBytes(out[(1 * 3 + 2) * Mxfp8Experts.words + 256 ..][0..8]);
    for (0..8) |gq| for (0..4) |j| try std.testing.expectEqual(scales[(32 + 8 * j + gq) * 3 + 2], sc[gq * 4 + j]);
}

test "packGateUp stacks gate then up per (column block, k32 group)" {
    const n = 32;
    const k = 64;
    var codes: [2][n * k]u8 = undefined;
    var scales: [2][n * k / 32]u8 = undefined;
    for (0..2) |m| {
        for (&codes[m], 0..) |*c, i| c.* = @truncate(i * 29 + 3 + m * 101);
        for (&scales[m], 0..) |*c, i| c.* = @truncate(i * 7 + 1 + m * 13);
    }
    var one: [2][Mxfp8Experts.bytes(1, n, k, 1) / 4]u32 = undefined;
    for (0..2) |m| Mxfp8Experts.packOne(&one[m], &codes[m], &scales[m], n, k);
    var both: [2 * one[0].len]u32 = undefined;
    Mxfp8Experts.packGateUp(&both, .{ &codes[0], &scales[0] }, .{ &codes[1], &scales[1] }, n, k);
    const w = Mxfp8Experts.words;
    for (0..one[0].len / w) |b| for (0..2) |m| {
        try std.testing.expectEqualSlices(u32, one[m][b * w ..][0..w], both[(2 * b + m) * w ..][0..w]);
    };
}

test "TF_INKLING2_EXPERTS_FAST: a decode call takes its format's tile entry, a CTA a unit, at most the resident CTAs" {
    const abi = @import("abi.zig");
    const M = struct {
        var selected: usize = 0;
        var grid: u32 = 0;
        var threads: u32 = 0;
        var n: usize = 0;
        var w: [15]u64 = undefined;
        fn launch(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            selected = @intFromPtr(f.?);
            grid = gx;
            threads = bx;
            // NVFP4's entries (handles below 40) take 15 arguments with the factors at 4, MXFP8's 14
            const wide: []const usize = if (selected < 40) &.{ 0, 3, 4, 7, 8, 9, 10 } else &.{ 0, 3, 6, 7, 8, 9 };
            n = if (selected < 40) 15 else 14;
            for (0..n) |i| w[i] = if (std.mem.indexOfScalar(usize, wide, i) != null) @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).* else @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*;
            return 0;
        }
    };
    var d: driver.Driver = undefined;
    d.api.cuLaunchKernel = M.launch;
    const s: Stream = .{ .d = &d, .handle = null };
    var f4: Fast = .{ .fns = undefined, .resident = .{ 600, 900, 900 } };
    var f8: Fast = .{ .fns = undefined, .resident = .{ 250, 250, 250 } };
    for (&f4.fns, &f8.fns, 0..) |*a, *b, i| {
        a.* = .{ .d = &d, .handle = @ptrFromInt(31 + i) };
        b.* = .{ .d = &d, .handle = @ptrFromInt(41 + i) };
    }
    const plan: Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };
    const in_up: Rows = .{ .x = 10, .stride = 2304, .slots = 8 };
    const in_down: Rows = .{ .x = 11, .stride = 1152 };
    const mini: Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 1152, .dims = 2304, .experts = 128, .caps = .{ 4, 25 } };
    // one decode row: 8 items; gate-up 8 x 36 = 288 units, down 8 x 72 = 576 (each a CTA, resident allowing)
    const cases = [_]struct { f: *const Fast, epi: Epi, scale: ?u64, want: usize, grid: u32, kg: u64, nb: u64 }{
        .{ .f = &f4, .epi = .up, .scale = 40, .want = 31, .grid = 288, .kg = 72, .nb = 36 },
        .{ .f = &f4, .epi = .down_f32, .scale = 50, .want = 32, .grid = 576, .kg = 36, .nb = 72 },
        .{ .f = &f4, .epi = .down_bf16, .scale = 50, .want = 33, .grid = 576, .kg = 36, .nb = 72 },
        .{ .f = &f8, .epi = .up, .scale = null, .want = 41, .grid = 250, .kg = 72, .nb = 36 },
        .{ .f = &f8, .epi = .down_f32, .scale = null, .want = 42, .grid = 250, .kg = 36, .nb = 72 },
    };
    for (cases) |c| {
        const up = c.epi == .up;
        try c.f.run(s, c.epi, if (up) in_up else in_down, mini, plan, 110, 8, -1, c.scale);
        try std.testing.expectEqual(c.want, M.selected);
        try std.testing.expectEqual(c.grid, M.grid);
        try std.testing.expectEqual(@as(u32, 128), M.threads);
        try std.testing.expectEqual(@as(u64, if (up) 8 else 0), M.w[2]); // slots
        try std.testing.expectEqual(@as(u64, if (up) 20 else 30), M.w[3]);
        const o: usize = if (c.scale) |v| blk: {
            try std.testing.expectEqual(v, M.w[4]);
            break :blk 1;
        } else 0;
        try std.testing.expectEqual(c.kg, M.w[4 + o]);
        try std.testing.expectEqual(c.nb, M.w[5 + o]);
        try std.testing.expectEqual(@as(u64, 110), M.w[9 + o]);
        try std.testing.expectEqual(@as(u64, if (up) 1152 else 2304), M.w[10 + o]);
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 4))), @as(u32, @truncate(M.w[11 + o])));
    }
    // a verify round's 68 items: 2,448 gate-up units over 600 resident CTAs, each striding on
    try f4.run(s, .up, in_up, mini, plan, 110, 68, -1, 40);
    try std.testing.expectEqual(@as(u32, 600), M.grid);
    try std.testing.expectEqual(@as(usize, 600), f4.grid(.up, mini, 68));
}

test "TF_INKLING2_EXPERTS_FAST row cutoffs: each format's entries take the tile kernel only at the rows it wins" {
    const abi = @import("abi.zig");
    const M = struct {
        var selected: usize = 0;
        fn launch(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            selected = @intFromPtr(f.?);
            return 0;
        }
    };
    // the table: NVFP4 gate-up 1-8 (all rows), downs 1-4; MXFP8 gate-up 1-6, downs 1-3; 0 rows (not said) takes it
    const want = [_]struct { fmt: experts.Format, epi: Epi, last: usize }{
        .{ .fmt = .nvfp4, .epi = .up, .last = std.math.maxInt(usize) },
        .{ .fmt = .nvfp4, .epi = .down_f32, .last = 4 },
        .{ .fmt = .nvfp4, .epi = .down_bf16, .last = 4 },
        .{ .fmt = .mxfp8, .epi = .up, .last = 6 },
        .{ .fmt = .mxfp8, .epi = .down_f32, .last = 3 },
        .{ .fmt = .mxfp8, .epi = .down_bf16, .last = 3 },
    };
    for (want) |w| for (0..17) |r| try std.testing.expectEqual(r <= w.last, Fast.takes(w.fmt, w.epi, r));

    var d: driver.Driver = undefined;
    d.api.cuLaunchKernel = M.launch;
    const s: Stream = .{ .d = &d, .handle = null };
    var f4: Fast = .{ .fns = undefined, .resident = @splat(600) };
    var f8: Fast = .{ .fns = undefined, .resident = @splat(600) };
    var k4: experts.Nvfp4Experts = undefined; // the decode entries (handles 1-7), tile entries 31-33
    k4.split = null;
    k4.warps = 4;
    k4.resident = @splat(96);
    for (&k4.fns, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(1 + i) };
    var k8: Mxfp8Experts = .{ .mod = undefined, .fns = undefined, .resident = @splat(96) }; // 51-58, tile 41-43
    for (&k8.fns, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(51 + i) };
    for (&f4.fns, &f8.fns, 0..) |*a, *b, i| {
        a.* = .{ .d = &d, .handle = @ptrFromInt(31 + i) };
        b.* = .{ .d = &d, .handle = @ptrFromInt(41 + i) };
    }
    k4.fast = f4;
    k8.fast = f8;
    const plan: Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };
    const l4: Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 1152, .dims = 2304, .experts = 128, .caps = .{ 4, 25 } };
    var l8 = l4;
    l8.format = .mxfp8;
    for (1..9) |r| {
        const items = cuda_grouped.maxItems(8 * r, 128, 16);
        for (std.enums.values(Epi)) |epi| {
            const in: Rows = if (epi == .up) .{ .x = 10, .stride = 2304, .slots = 8, .rows = r } else .{ .x = 11, .stride = 1152, .rows = r };
            const e = Fast.entry(epi);
            try k4.run(s, epi, in, l4, plan, 110, items, -1);
            const nv: usize = if (epi == .up or r <= 4) 31 + e else 1 + e;
            try std.testing.expectEqual(nv, M.selected);
            try k8.run(s, false, epi, in, l8, plan, 110, items, -1);
            const last: usize = if (epi == .up) 6 else 3;
            try std.testing.expectEqual(if (r <= last) 41 + e else 51 + e, M.selected);
        }
    }
}

test {
    _ = @import("experts_mx_test.zig"); // dispatch, arguments and refusals on a mock launcher
}
