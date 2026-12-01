//! Inkling 2's glue launchers without a GPU: Mini's and Small's shapes launch, the rest are refused by name.
const std = @import("std");
const cuda = @import("cuda");
const ops = @import("ops.zig");
const loop = @import("loop.zig");
const t = std.testing;

const Fake = struct {
    const Call = struct { f: usize, grid: [3]u32, block: u32 };
    var count: usize = 0;
    var grid: [3]u32 = undefined;
    var calls: [8]Call = undefined;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        grid = .{ gx, gy, gz };
        calls[count % calls.len] = .{ .f = @intFromPtr(f), .grid = grid, .block = bx };
        count += 1;
        return 0;
    }
    fn last() Call {
        return calls[(count - 1) % calls.len];
    }
};

fn handle(f: cuda.Function) usize {
    return @intFromPtr(f.handle);
}

fn kernels(d: *const cuda.Driver) ops.Kernels {
    var k: ops.Kernels = undefined;
    k.mod = .{ .d = d, .handle = null };
    k.rows_mod = .{ .d = d, .handle = null };
    const info = @typeInfo(ops.Kernels).@"struct";
    inline for (info.field_names, info.field_types, 1..) |name, ty, i| {
        if (ty == cuda.Function) @field(k, name) = .{ .d = d, .handle = @ptrFromInt(i) };
        if (ty == [2]cuda.Function) @field(k, name) = .{ .{ .d = d, .handle = @ptrFromInt(100 + i) }, .{ .d = d, .handle = @ptrFromInt(200 + i) } };
    }
    return k;
}

test "inkling2 ops: Mini's widths launch (hidden 2,304, 8 key heads, 128 experts) as Small's do" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const k = kernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    Fake.count = 0;
    for ([_]i32{ 2304, 4608 }) |c| try ops.mix(&k, s, .{ .partial = 0, .query = 0, .out = 0, .n_blocks = 8, .partial_bf16 = 1, .nq = 3, .rows = 1, .c = c, .eps = 1e-6 });
    for ([_][2]usize{ .{ 128, 8 }, .{ 384, 8 } }) |e| try ops.topk(&k, s, 0, 0, 0, 0, 16, e[0], e[1], 8);
    for ([_][2]i32{ .{ 512, 4 }, .{ 1024, 8 } }) |w| try ops.conv(&k, s, .{ .x = 0, .state = 0, .w = 0, .dyn = 1, .heads = w[1], .c = w[0], .rows = 4, .mode = 0 }, 1);
    try t.expectEqual(@as(usize, 6), Fake.count);
    try t.expectEqual([3]u32{ 8, 1, 1 }, Fake.grid); // Mini's k/v conv: 1,024 columns in blocks of 128
}

test "inkling2 ops: widths, routers and dynamic taps the kernels cannot hold are refused by name, nothing launched" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const k = kernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    Fake.count = 0;
    for ([_]i32{ 0, 2300, 5248, -128 }) |c| try t.expectError(error.Inkling2MixWidth, ops.mix(&k, s, .{ .partial = 0, .query = 0, .out = 0, .n_blocks = 1, .partial_bf16 = 1, .nq = 1, .rows = 1, .c = c, .eps = 1e-6 }));
    for ([_][2]usize{ .{ 4097, 8 }, .{ 128, 33 }, .{ 128, 0 }, .{ 4, 8 }, .{ 0, 0 } }) |e| try t.expectError(error.Inkling2RouterShape, ops.topk(&k, s, 0, 0, 0, 0, 1, e[0], e[1], 8));
    for ([_][2]i32{ .{ 1024, 0 }, .{ 1024, 3 }, .{ 1020, 8 } }) |w| try t.expectError(error.Inkling2ConvHeads, ops.conv(&k, s, .{ .x = 0, .state = 0, .w = 0, .dyn = 1, .heads = w[1], .c = w[0], .rows = 1, .mode = 0 }, 1));
    try t.expectEqual(@as(usize, 0), Fake.count);
    // static taps read no heads: any width launches
    try ops.conv(&k, s, .{ .x = 0, .state = 0, .w = 0, .heads = 3, .c = 1000, .rows = 1, .mode = 0 }, 1);
    try t.expectEqual(@as(usize, 1), Fake.count);
}

fn loopKernels(d: *const cuda.Driver) loop.Kernels {
    var k: loop.Kernels = undefined;
    k.mod = .{ .d = d, .handle = null };
    k.tiled = true;
    const info = @typeInfo(loop.Kernels).@"struct";
    inline for (info.field_names, info.field_types, 1..) |name, ty, i| {
        if (ty == cuda.Function) @field(k, name) = .{ .d = d, .handle = @ptrFromInt(i) };
        if (ty == [2]cuda.Function) @field(k, name) = .{ .{ .d = d, .handle = @ptrFromInt(100 + i) }, .{ .d = d, .handle = @ptrFromInt(200 + i) } };
    }
    return k;
}

fn fakeDriver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    return d;
}

test "inkling2 ops: TF_INKLING2_FAST_MIX runs a mix in one pass a row, C / 8 threads; off or unaligned, the bit-exact kernel" {
    const d = fakeDriver();
    const k = kernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    defer ops.fast_mix.forced = null;
    const m: ops.MixArgs = .{ .blocks = @splat(0x1000), .partial = 0x2000, .query = 0x3000, .norm = @splat(0x4000), .out = 0x5000, .n_blocks = 8, .partial_bf16 = 1, .nq = 3, .rows = 3, .c = 2304, .eps = 1e-6 };
    ops.fast_mix.forced = true;
    try ops.mix(&k, s, m);
    try t.expectEqual(Fake.Call{ .f = handle(k.mix_fast), .grid = .{ 3, 1, 1 }, .block = 288 }, Fake.last());
    var small = m;
    small.c = 4608;
    try ops.mix(&k, s, small);
    try t.expectEqual(@as(u32, 576), Fake.last().block); // Small: 18 warps
    var odd = m;
    odd.partial = 0x2008; // an 8-byte-aligned plane: no 16-byte loads
    try ops.mix(&k, s, odd);
    try t.expectEqual(Fake.Call{ .f = handle(k.mix_rows), .grid = .{ 3, 1, 1 }, .block = 512 }, Fake.last());
    ops.fast_mix.forced = false;
    try ops.mix(&k, s, m);
    try t.expectEqual(handle(k.mix_rows), Fake.last().f);
    try t.expectEqual(@as(u32, 288), ops.mixFastThreads(2304));
    try t.expectEqual(@as(u32, 64), ops.mixFastThreads(384)); // 48 threads: a partly idle second warp
}

test "inkling2 ops: TF_INKLING2_FAST_ROUTER gives each of the 128 experts its own block for 1..8 rows" {
    const d = fakeDriver();
    const k = kernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    defer ops.fast_router.forced = null;
    ops.fast_router.forced = true;
    for (1..9) |rows| {
        try ops.rowdot(&k, s, 0x100, 0x200, 0x300, rows, 128, 2304, false, true);
        try t.expectEqual(Fake.Call{ .f = handle(k.rowdot_fast[0]), .grid = .{ 128, 1, 1 }, .block = 32 }, Fake.last());
    }
    try ops.rowdot(&k, s, 0x100, 0x200, 0x300, 2, 384, 4608, false, true); // Small: 18 chunks a lane
    try t.expectEqual(Fake.Call{ .f = handle(k.rowdot_fast[1]), .grid = .{ 384, 1, 1 }, .block = 32 }, Fake.last());
    try ops.rowdot(&k, s, 0x100, 0x200, 0x300, 9, 128, 2304, false, true); // past 8 rows: the warp-an-output kernel
    try t.expectEqual(Fake.Call{ .f = handle(k.rowdot), .grid = .{ 9, 16, 1 }, .block = 256 }, Fake.last());
    try ops.rowdot(&k, s, 0x100, 0x208, 0x300, 1, 128, 2304, false, true); // unaligned weights
    try t.expectEqual(handle(k.rowdot), Fake.last().f);
    try ops.rowdot(&k, s, 0x100, 0x200, 0x300, 64, 128, 2304, false, true); // prompt rows keep their tiles
    try t.expectEqual(handle(k.rowdot_tiles), Fake.last().f);
    ops.fast_router.forced = false;
    try ops.rowdot(&k, s, 0x100, 0x200, 0x300, 1, 128, 2304, false, true);
    try t.expectEqual(Fake.Call{ .f = handle(k.rowdot), .grid = .{ 1, 16, 1 }, .block = 256 }, Fake.last());
}

test "inkling2 loop: TF_INKLING2_FAST_MIX takes the message and input mixes, every layer's at once too" {
    const d = fakeDriver();
    const k = loopKernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    defer ops.fast_mix.forced = null;
    ops.fast_mix.forced = true;
    var a: loop.MixArgs = .{ .partial = 0x1000, .out = 0x2000, .out_stride = 2304, .n_blocks = 1, .partial_f32 = 0, .nq = 4, .rows = 1, .h = 2304, .eps = 1e-6, .scale = 1 };
    a.blocks[0] = 0x3000;
    a.query = .{ 0x4000, 0x5000, 0x5000 + 2304 * 4, 0x4000 + 2304 * 4 };
    try loop.mix(&k, s, a);
    try t.expectEqual(Fake.Call{ .f = handle(k.mix_fast), .grid = .{ 1, 1, 1 }, .block = 288 }, Fake.last());
    try loop.mixLayers(&k, s, a, 12, 2 * 2304 * 4, 4 * 2304);
    try t.expectEqual(Fake.Call{ .f = handle(k.mix_layers_fast), .grid = .{ 1, 12, 1 }, .block = 288 }, Fake.last());
    try loop.mixLayers(&k, s, a, 12, 2 * 2304 * 4 + 4, 4 * 2304); // a query step off 16 bytes
    try t.expectEqual(Fake.Call{ .f = handle(k.mix_layers), .grid = .{ 1, 12, 1 }, .block = 256 }, Fake.last());
    var wide = a;
    wide.h = 4608; // past the fast kernels' 384 threads
    try loop.mix(&k, s, wide);
    try t.expectEqual(handle(k.mix), Fake.last().f);
    ops.fast_mix.forced = false;
    try loop.mix(&k, s, a);
    try t.expectEqual(Fake.Call{ .f = handle(k.mix), .grid = .{ 1, 1, 1 }, .block = 256 }, Fake.last());
}

test "inkling2 loop: TF_INKLING2_FAST_CTL spreads 1..8 rows' gates over 192 or 96 down blocks and 216 output tiles" {
    const d = fakeDriver();
    const k = loopKernels(&d);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    defer ops.fast_ctl.forced = null;
    ops.fast_ctl.forced = true;
    var g: loop.GateArgs = .{ .ys = 0x1000, .msg = 0x2000, .msg_stride = 2304, .down = 0x3000, .out = 0x4000, .out_stride = 2304, .rows = 1, .h_dim = 2304, .rank = 64, .eps_unit = 1e-6, .eps = 1e-6 };
    for (0..3) |i| {
        g.h[i] = 0x10000 + i * 0x1000;
        g.slot[i] = @intCast(i);
        g.down_w[i] = 0x20000 + i * 0x1000;
        g.forget[i] = 0x30000 + i * 0x1000;
        g.gain[i] = 0x40000 + i * 0x1000;
        g.norm[i] = 0x50000 + i * 0x1000;
    }
    Fake.count = 0;
    try loop.gates(&k, s, g, 3);
    try t.expectEqual(@as(usize, 3), Fake.count);
    try t.expectEqual(Fake.Call{ .f = handle(k.gate_down_fast[0]), .grid = .{ 64, 3, 1 }, .block = 256 }, Fake.calls[0]);
    try t.expectEqual(Fake.Call{ .f = handle(k.gate_lin_fast), .grid = .{ 72, 3, 1 }, .block = 256 }, Fake.calls[1]);
    try t.expectEqual(Fake.Call{ .f = handle(k.gate_mix_fast), .grid = .{ 1, 3, 1 }, .block = 288 }, Fake.calls[2]);
    g.rows = 8;
    Fake.count = 0;
    try loop.gates(&k, s, g, 1);
    try t.expectEqual(Fake.Call{ .f = handle(k.gate_down_fast[1]), .grid = .{ 32, 1, 1 }, .block = 256 }, Fake.calls[0]);
    try t.expectEqual(Fake.Call{ .f = handle(k.gate_mix_fast), .grid = .{ 8, 1, 1 }, .block = 288 }, Fake.calls[2]);
    // past 8 rows, another rank, or a misaligned plane: the bit-exact kernels
    for ([_]struct { rows: i32, rank: i32, out: u64 }{ .{ .rows = 9, .rank = 64, .out = 0x4000 }, .{ .rows = 1, .rank = 32, .out = 0x4000 }, .{ .rows = 1, .rank = 64, .out = 0x4002 } }) |c| {
        var o = g;
        o.rows = c.rows;
        o.rank = c.rank;
        o.out = c.out;
        Fake.count = 0;
        try loop.gates(&k, s, o, 3);
        try t.expectEqual(handle(k.gate_down), Fake.calls[0].f);
        try t.expectEqual(handle(k.gate_mix), Fake.calls[2].f);
    }
    // the shape refusals still come first
    var bad = g;
    bad.ys = 0;
    try t.expectError(error.Inkling2LoopShape, loop.gates(&k, s, bad, 3));
    ops.fast_ctl.forced = false;
    Fake.count = 0;
    try loop.gates(&k, s, g, 3);
    try t.expectEqual(handle(k.gate_down), Fake.calls[0].f);
}
