//! One NVFP4 decode grid over compatible projections, retaining each member's existing tile and K-slice arithmetic.
const std = @import("std");
const q = @import("qmmf.zig");
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
pub const Many = struct { w: q.Weight, out: u64 };
pub const Part = extern struct { codes: u64, scales: u64, out: u64, scale: f32, n: i32, npad: i32, tiles: i32 };
pub const Parts = extern struct { p: [4]Part, count: i32 };
pub const symbols = [6][:0]const u8{ "tf_qmmf_many16", "tf_qmmf_many16c", "tf_qmmf_many32", "tf_qmmf_many32c", "tf_qmmf_many64", "tf_qmmf_many64c" };
pub const fp4_half_symbols = [2][:0]const u8{ "tf_qmmf_many16_fp4_h", "tf_qmmf_many16c_fp4_h" };
pub const mxfp8_symbols = [4][:0]const u8{ "tf_qmmf_many16_mxfp8", "tf_qmmf_many16c_mxfp8", "tf_qmmf_many16_mxfp8_h", "tf_qmmf_many16c_mxfp8_h" };
pub const bf16_symbols = [4][:0]const u8{ "tf_qmmf_many16_bf16_q", "tf_qmmf_many16c_bf16_q", "tf_qmmf_many16_bf16_h", "tf_qmmf_many16c_bf16_h" };
comptime {
    std.debug.assert(@sizeOf(Part) == 40 and @sizeOf(Parts) == 168);
}

pub fn tiles(rows: usize, n: usize) usize {
    const bm = q.bucket(rows);
    return (rows + bm - 1) / bm * ((n + 63) / 64);
}

/// The kernel's running-prefix map, with no ownership assigned beyond the final member tile.
pub fn locate(counts: []const usize, block: usize) ?struct { part: usize, tile: usize } {
    var local = block;
    for (counts, 0..) |count, i| {
        if (local < count) return .{ .part = i, .tile = local };
        local -= count;
    }
    return null;
}

fn bf16Cols(l: q.Lane, parts: []const Many, sk: usize) usize {
    if (l.quarter_below == 0) return 32;
    var blocks32: usize = 0;
    for (parts) |part| blocks32 += (part.w.n + 31) / 32;
    return if (blocks32 * sk < l.quarter_below) 16 else 32;
}

pub fn eligible(l: q.Lane, rows: usize, parts: []const Many) bool {
    if (rows == 0 or rows > 128 or parts.len < 2 or parts.len > 4) return false;
    const first = parts[0].w;
    const sk = q.slices(first);
    const mode_ok = first.mode == .fp4 or ((first.mode == .bf16 or first.mode == .mxfp8) and rows <= 16);
    if (!mode_ok or first.k == 0 or first.k % 64 != 0) return false;
    if (sk == 0 or sk > 8 or sk & (sk - 1) != 0 or first.k / 64 % sk != 0 or (sk > 1 and !l.clusters)) return false;
    for (parts, 0..) |part, i| {
        const w = part.w;
        if (w.mode != first.mode or w.k != first.k or q.slices(w) != sk or w.n == 0 or w.npad < w.n or w.npad % 128 != 0) return false;
        for (parts[0..i]) |before| {
            const end = @as(u128, part.out) + @as(u128, rows) * w.n * 2;
            const before_end = @as(u128, before.out) + @as(u128, rows) * before.w.n * 2;
            if (part.out < before_end and before.out < end) return false;
        }
    }
    return true;
}

/// Decode only; incompatible members keep their separate launches and reuse scratch in stream order.
pub fn matmulMany(l: q.Lane, s: Stream, x: u64, ldx: usize, rows: usize, parts: []const Many, scratch: u64) !void {
    if (l.skinny) |sk_const| if (sk_const.enable_na128 and x % 16 == 0) {
        var all_ok = true;
        for (parts) |part| {
            if (!@import("qmmf_skinny.zig").eligible(rows, part.w, ldx)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            var sk = sk_const;
            sk.pdl = l.pdl;
            for (parts) |part| try sk.matmul(s, x, ldx, rows, part.w, part.out, .bf16, scratch);
            return;
        }
    };
    if (!eligible(l, rows, parts)) {
        for (parts) |part| try l.matmulOut(s, x, ldx, rows, part.w, part.out, .bf16, scratch);
        return;
    }
    const w = parts[0].w;
    const p = q.planFor(rows, w, l.clusters);
    const bm: usize = p.bm;
    const row_tiles = (rows + bm - 1) / bm;
    var descriptors: Parts = std.mem.zeroes(Parts);
    var total: usize = 0;
    if (w.mode == .bf16) {
        const cols = bf16Cols(l, parts, p.sk);
        const quarter = cols == 16;
        for (parts, 0..) |part, i| {
            const count = row_tiles * ((part.w.n + cols - 1) / cols);
            descriptors.p[i] = .{ .codes = part.w.codes, .scales = 0, .out = part.out, .scale = part.w.scale, .n = @intCast(part.w.n), .npad = @intCast(part.w.npad), .tiles = @intCast(count) };
            total += count;
        }
        descriptors.count = @intCast(parts.len);
        const band = @max(1, @min(row_tiles, (12 << 20) / (bm * w.k * 2)));
        var args: launch.Args = .{};
        args.add(x);
        args.add(descriptors);
        for ([_]usize{ rows, w.k, p.sk, if (rows == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
        const idx: usize = (if (quarter) @as(usize, 0) else 2) + @intFromBool(p.cluster);
        try launch.launch(l.many_bf16[idx], .{
            .grid = .{ .x = @intCast(total), .z = p.sk },
            .block = .{ .x = if (quarter) @import("qmmf_quarter.zig").threads else 128 },
            .shared = if (quarter) @import("qmmf_quarter.zig").shared else q.halfShared(.bf16),
            .cluster = if (p.cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
            .pdl = l.pdl,
        }, s, &args);
        return;
    }
    if (w.mode == .mxfp8) {
        var blocks64: usize = 0;
        for (parts) |part| blocks64 += (part.w.n + 63) / 64;
        const half = l.half_below != 0 and blocks64 * p.sk < l.half_below;
        const cols: usize = if (half) 32 else 64;
        for (parts, 0..) |part, i| {
            const count = row_tiles * ((part.w.n + cols - 1) / cols);
            descriptors.p[i] = .{ .codes = part.w.codes, .scales = part.w.scales, .out = part.out, .scale = part.w.scale, .n = @intCast(part.w.n), .npad = @intCast(part.w.npad), .tiles = @intCast(count) };
            total += count;
        }
        descriptors.count = @intCast(parts.len);
        const band = @max(1, @min(row_tiles, (12 << 20) / (bm * w.k * 2)));
        var args: launch.Args = .{};
        args.add(x);
        args.add(descriptors);
        for ([_]usize{ rows, w.k, p.sk, if (rows == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
        const idx: usize = (if (half) @as(usize, 2) else 0) + @intFromBool(p.cluster);
        try launch.launch(l.many_mxfp8[idx], .{
            .grid = .{ .x = @intCast(total), .z = p.sk },
            .block = .{ .x = 128 },
            .shared = if (half) q.halfShared(.mxfp8) else q.sharedBytes(.mxfp8, 16),
            .cluster = if (p.cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
            .pdl = l.pdl,
        }, s, &args);
        return;
    }
    var blocks64: usize = 0;
    for (parts) |part| blocks64 += (part.w.n + 63) / 64;
    const fp4_half = bm == 16 and l.half_below != 0 and blocks64 * p.sk < l.half_below;
    const fp4_cols: usize = if (fp4_half) 32 else 64;
    for (parts, 0..) |part, i| {
        const count = row_tiles * ((part.w.n + fp4_cols - 1) / fp4_cols);
        descriptors.p[i] = .{ .codes = part.w.codes, .scales = part.w.scales, .out = part.out, .scale = part.w.scale, .n = @intCast(part.w.n), .npad = @intCast(part.w.npad), .tiles = @intCast(count) };
        total += count;
    }
    descriptors.count = @intCast(parts.len);
    const band = @max(1, @min(row_tiles, (12 << 20) / (bm * w.k * 2)));
    var args: launch.Args = .{};
    args.add(x);
    args.add(descriptors);
    for ([_]usize{ rows, w.k, p.sk, if (rows == 1) w.k else ldx, band }) |v| args.add(@as(i32, @intCast(v)));
    const tile: usize = if (bm == 16) 0 else if (bm == 32) 1 else 2;
    const f = if (fp4_half) l.many_fp4_half[@intFromBool(p.cluster)] else l.many[tile * 2 + @intFromBool(p.cluster)];
    try launch.launch(f, .{
        .grid = .{ .x = @intCast(total), .z = p.sk },
        .block = .{ .x = 128 },
        .shared = if (fp4_half) q.halfShared(.fp4) else q.sharedBytes(.fp4, p.bm),
        .cluster = if (p.cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
        .pdl = l.pdl,
    }, s, &args);
}

test "qmmf many: every uneven member tile maps exactly once at every decode row tile" {
    for ([_]usize{ 1, 2, 8, 16, 17, 32, 64, 65, 128 }) |rows| {
        const ns = [_]usize{ 1, 65, 127, 2047 };
        var counts: [4]usize = undefined;
        for (&counts, ns) |*count, n| count.* = tiles(rows, n);
        for (1..5) |parts| {
            var seen: [4][64]bool = @splat(@splat(false));
            var total: usize = 0;
            for (counts[0..parts]) |count| total += count;
            for (0..total) |block| {
                const mapped = locate(counts[0..parts], block).?;
                try std.testing.expect(mapped.part < parts and mapped.tile < counts[mapped.part]);
                try std.testing.expect(!seen[mapped.part][mapped.tile]);
                seen[mapped.part][mapped.tile] = true;
            }
            for (counts[0..parts], 0..) |count, part| for (seen[part][0..count]) |visited| try std.testing.expect(visited);
            try std.testing.expect(locate(counts[0..parts], total) == null);
        }
    }
}

test "qmmf many: incompatible modes K slices and output aliases retain separate-launch eligibility" {
    var lane: q.Lane = undefined;
    lane.clusters = true;
    const w: q.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .n = 129, .k = 4096, .npad = 256, .sk = 4 };
    var parts = [_]Many{ .{ .w = w, .out = 0x10000 }, .{ .w = w, .out = 0x20000 } };
    try std.testing.expect(eligible(lane, 16, &parts));
    parts[1].w.mode = .bf16;
    try std.testing.expect(!eligible(lane, 16, &parts));
    parts[1].w = w;
    parts[1].w.k = 2048;
    try std.testing.expect(!eligible(lane, 16, &parts));
    parts[1].w = w;
    parts[1].w.sk = 2;
    try std.testing.expect(!eligible(lane, 16, &parts));
    parts[1].w = w;
    parts[1].out = parts[0].out + 2;
    try std.testing.expect(!eligible(lane, 16, &parts));
    parts[1].out = 0x20000;
    lane.clusters = false;
    try std.testing.expect(!eligible(lane, 16, &parts));
    try std.testing.expect(!eligible(lane, 129, &parts));
}

test "qmmf many: compatible members launch once and incompatible members call matmulOut separately" {
    const abi = @import("abi.zig");
    const Mock = struct {
        var calls: usize = 0;
        var grouped: usize = 0;
        var count: i32 = 0;
        var grid: u32 = 0;
        fn launch(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            grid = gx;
            if (@intFromPtr(f.?) >= 100) {
                grouped += 1;
                count = @as(*const Parts, @ptrCast(@alignCast(args.?[1].?))).*.count;
            }
            return 0;
        }
    };
    var driver: @import("driver.zig").Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launch;
    const stream: Stream = .{ .d = &driver, .handle = null };
    const old: @import("module.zig").Function = .{ .d = &driver, .handle = @ptrFromInt(7) };
    var lane: q.Lane = undefined;
    lane.clusters = false;
    lane.pdl = false;
    lane.skinny = null;
    lane.half_below = 0;
    for (&lane.fns) |*set| set.* = @splat(old);
    for (&lane.many, 0..) |*function, i| function.* = .{ .d = &driver, .handle = @ptrFromInt(100 + i) };
    const w: q.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .n = 129, .k = 512, .npad = 256, .sk = 1 };
    var parts = [_]Many{ .{ .w = w, .out = 0x10000 }, .{ .w = w, .out = 0x20000 } };
    parts[1].w.n = 65;
    Mock.calls = 0;
    Mock.grouped = 0;
    try lane.matmulMany(stream, 0x1000, 512, 8, &parts, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
    try std.testing.expectEqual(@as(usize, 1), Mock.grouped);
    try std.testing.expectEqual(@as(i32, 2), Mock.count);
    try std.testing.expectEqual(@as(u32, 5), Mock.grid);
    parts[1].w.k = 1024;
    Mock.calls = 0;
    Mock.grouped = 0;
    try lane.matmulMany(stream, 0x1000, 512, 8, &parts, 0);
    try std.testing.expectEqual(@as(usize, 2), Mock.calls);
    try std.testing.expectEqual(@as(usize, 0), Mock.grouped);
}

test "qmmf many: MXFP8 and FP4-half decode tiles dispatch with expected grid, shared bytes, and PDL" {
    const abi = @import("abi.zig");
    const Mock = struct {
        var id: usize = 0;
        var gx: u32 = 0;
        var smem: u32 = 0;
        var pdl_seen: bool = false;
        fn launchPlain(f: abi.Function, gx_: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            id = @intFromPtr(f.?);
            gx = gx_;
            smem = sm;
            pdl_seen = false;
            return 0;
        }
        fn launchEx(cfg: *const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            id = @intFromPtr(f.?);
            gx = cfg.grid_x;
            smem = cfg.shared_bytes;
            pdl_seen = false;
            if (cfg.attrs) |attrs| for (0..cfg.num_attrs) |i| {
                if (attrs[i].id == .programmatic_stream_serialization and attrs[i].value.int == 1) pdl_seen = true;
            };
            return 0;
        }
    };
    var driver: @import("driver.zig").Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launchPlain;
    driver.api.cuLaunchKernelEx = Mock.launchEx;
    const stream: Stream = .{ .d = &driver, .handle = null };
    var lane: q.Lane = undefined;
    lane.clusters = true;
    lane.pdl = true;
    lane.skinny = null;
    lane.half_below = 340;
    for (&lane.many, 0..) |*f, i| f.* = .{ .d = &driver, .handle = @ptrFromInt(100 + i) };
    for (&lane.many_fp4_half, 0..) |*f, i| f.* = .{ .d = &driver, .handle = @ptrFromInt(200 + i) };
    for (&lane.many_mxfp8, 0..) |*f, i| f.* = .{ .d = &driver, .handle = @ptrFromInt(300 + i) };

    // Shared gate + up (N=512, K=2048 -> SK=4) in FP4 takes 32-col half tile (32 tiles x 4 slices = 128 CTAs) with PDL.
    const w_fp4: q.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .n = 512, .k = 2048, .npad = 512 };
    const fp4_parts = [_]Many{ .{ .w = w_fp4, .out = 0x10000 }, .{ .w = w_fp4, .out = 0x20000 } };
    try lane.matmulMany(stream, 0x1000, 2048, 8, &fp4_parts, 0);
    try std.testing.expectEqual(@as(usize, 201), Mock.id); // clustered fp4_half
    try std.testing.expectEqual(@as(u32, 32), Mock.gx);
    try std.testing.expectEqual(q.halfShared(.fp4), Mock.smem);
    try std.testing.expect(Mock.pdl_seen);

    // Same shape in MXFP8 takes 32-col half tile with PDL.
    const w_mx: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 512, .k = 2048, .npad = 512 };
    const mx_parts = [_]Many{ .{ .w = w_mx, .out = 0x10000 }, .{ .w = w_mx, .out = 0x20000 } };
    try lane.matmulMany(stream, 0x1000, 2048, 8, &mx_parts, 0);
    try std.testing.expectEqual(@as(usize, 303), Mock.id); // clustered mxfp8_half
    try std.testing.expectEqual(@as(u32, 32), Mock.gx);
    try std.testing.expectEqual(q.halfShared(.mxfp8), Mock.smem);
    try std.testing.expect(Mock.pdl_seen);

    // When half_below is 0, MXFP8 uses 64-col tile (16 tiles).
    lane.half_below = 0;
    try lane.matmulMany(stream, 0x1000, 2048, 8, &mx_parts, 0);
    try std.testing.expectEqual(@as(usize, 301), Mock.id); // clustered mxfp8 64-col
    try std.testing.expectEqual(@as(u32, 16), Mock.gx);
    try std.testing.expectEqual(q.sharedBytes(.mxfp8, 16), Mock.smem);
    try std.testing.expect(Mock.pdl_seen);
}
