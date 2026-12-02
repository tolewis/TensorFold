//! Inkling 2 Mini's routed experts on Intel Xe2 (Level Zero): the host side of kernels/xpu/inkling2/experts.cl.
//! NVFP4 (layers 0 to 19) and MXFP8 (layers 20 to 23) expert weights decode in registers, activations are BF16,
//! every sum is FP32. A decode call gathers the routes of 1 to 16 rows; a prompt call groups the routes by expert.
//! Mirrors metal/experts.zig: the same call shapes and the same device buffers, with raw device addresses.
const std = @import("std");
const xpu = @import("xpu");

pub const hidden: u32 = 2304;
pub const intermediate: u32 = 1152;
pub const expert_count: u32 = 128;
pub const top_k: u32 = 8;

var fault_ptr: ?*anyopaque = null;
/// When set, the decode gather launches this many routes instead of every slot.
var owned_routes: ?u32 = null;
/// The last one-row count, kept after the launch override is cleared.
pub var last_kept: i32 = -1;

pub fn setOwnedRoutes(n: ?u32) void {
    if (n) |k| last_kept = @intCast(k);
    owned_routes = n;
}

fn faultWord() ?*anyopaque {
    return fault_ptr;
}

pub fn faultHits() ?*anyopaque {
    return fault_ptr;
}

pub fn armFault(r: *xpu.rt.Runtime) !void {
    if (fault_ptr != null) return;
    const buf = try r.alloc(4);
    var zero = [_]u8{ 0, 0, 0, 0 };
    try r.upload(buf, &zero);
    // `zero` is on this frame's stack: wait for the copy before the return
    try r.sync();
    fault_ptr = buf.ptr;
}

/// The kernels' reduction split: one decode work-group holds this many sub-groups, each over a slice of k
/// (INK2_KS_NV_GU, INK2_KS_NV_DOWN, INK2_KS_MX_GU and INK2_KS_MX_DOWN in the source).
pub const decode_subgroups = struct {
    pub const nvfp4_gu: u32 = 3;
    pub const nvfp4_down: u32 = 3;
    pub const mxfp8_gu: u32 = 4;
    pub const mxfp8_down: u32 = 4;
};
/// The most routes of one expert in one prompt item (INK2_RUN in the source).
pub const run_routes: u32 = 32;
/// The most experts the plan kernel counts (INK2_MAX_EXPERTS in the source).
pub const max_experts: u32 = 512;

/// The factored decode kernels the `XPU_NVFP4_FAST` switch picks: 0 keeps the baseline kernels. 1 is the BF16
/// nibble-to-DPAS variant and 2 the packed FP16 one (experts_fast.cl). 3 is the nGEN kernel pair
/// (zig/tools/xpu/ink2_nvfp4_ngen.hpp). Only the one-row NVFP4 decode path takes them.
pub fn nvfp4FastMode() u8 {
    const v = std.c.getenv("XPU_NVFP4_FAST") orelse return 0;
    const s = std.mem.span(v);
    if (std.mem.eql(u8, s, "1")) return 1;
    if (std.mem.eql(u8, s, "2")) return 2;
    if (std.mem.eql(u8, s, "3")) return 3;
    return 0;
}

/// WP-3B-2: `XPU_NVFP4_MR=1` with `XPU_NVFP4_FAST=3` sends a 2 to 8 row NVFP4 decode call to the grouped nGEN pair
/// (`tf_ink2_nvfp4_{gu,down}_ngen_mr`). Off by default; one row keeps the one-row nGEN pair either way.
pub fn nvfp4Mr() bool {
    const v = std.c.getenv("XPU_NVFP4_MR") orelse return false;
    const s = std.mem.span(v);
    return std.mem.eql(u8, s, "1");
}

/// WP-2B: `XPU_COMBINE_FAST=1` takes the slot-order combine of combine_fast.cl (256 GRF, no nested sort). 0 keeps
/// experts.cl's combine unchanged. One row only, like the rest of the decode path.
pub fn combineFastOn() bool {
    const v = std.c.getenv("XPU_COMBINE_FAST") orelse return false;
    const s = std.mem.span(v);
    return s.len > 0 and s[0] == '1';
}

/// The nGEN decode kernels, one a zebin, and the work-group they are built for (3 sub-groups of 16). `gu_mr` and
/// `down_mr` take 2 to 8 rows and one more argument, the route count.
pub const NgenOp = enum(u2) {
    gu,
    down,
    gu_mr,
    down_mr,

    pub fn symbol(op: NgenOp) [:0]const u8 {
        return switch (op) {
            .gu => "tf_ink2_nvfp4_gu_ngen",
            .down => "tf_ink2_nvfp4_down_ngen",
            .gu_mr => "tf_ink2_nvfp4_gu_ngen_mr",
            .down_mr => "tf_ink2_nvfp4_down_ngen_mr",
        };
    }

    pub fn threads(_: NgenOp) [3]u32 {
        return .{ 16 * 3, 1, 1 };
    }
};

/// The shapes the nGEN kernels take: k in whole chunks of 128, and every 32x16 multiply operand (k / 2, the route,
/// the expert) under 2^16. The lane's row offset `row * k / 2` must fit 32 bits.
pub fn ngenFits(c: Call, is_gu: bool) bool {
    if (c.format != .nvfp4 or c.rows != 1 or c.k % 128 != 0 or c.k / 2 >= 1 << 16) return false;
    if (routes(c) >= 1 << 16 or c.experts >= 1 << 16) return false;
    if (is_gu and routes(c) > c.topk) return false; // gu reads X row 0: one token's routes only
    const rows_total: u64 = if (is_gu) 2 * @as(u64, c.n) else c.n;
    return rows_total * (c.k / 2) < 1 << 32;
}

/// The most routes the grouped nGEN kernels read (their route list is 4 registers of 16).
pub const ngen_mr_max_routes: u32 = 64;

/// The shapes the grouped nGEN kernels take: 2 to 8 rows, at most 64 routes, and the one-row kernels' k, expert and
/// offset limits. The route count is the launch's grid height and the kernels' last argument.
pub fn ngenMrFits(c: Call, is_gu: bool) bool {
    if (c.format != .nvfp4 or c.rows < 2 or c.rows > 8 or c.k % 128 != 0 or c.k / 2 >= 1 << 16) return false;
    const r = routes(c);
    if (r == 0 or r > ngen_mr_max_routes or c.experts >= 1 << 16) return false;
    const rows_total: u64 = if (is_gu) 2 * @as(u64, c.n) else c.n;
    return rows_total * (c.k / 2) < 1 << 32;
}

/// The factored kernels' names, and the work-group they are built for (INK2_FAST_KS sub-groups of 16).
pub const FastOp = enum(u2) {
    nvfp4_gu_bf16,
    nvfp4_down_bf16,
    nvfp4_gu_fp16,
    nvfp4_down_fp16,

    pub fn threads(_: FastOp) [3]u32 {
        return .{ 16 * 3, 1, 1 };
    }
};

pub const Format = enum {
    nvfp4,
    mxfp8,

    pub fn block(f: Format) u32 {
        return if (f == .nvfp4) 16 else 32;
    }
    pub fn codeBytes(f: Format, k: u32) u32 {
        return if (f == .nvfp4) k / 2 else k;
    }
};

pub const Call = struct {
    rows: u32,
    k: u32,
    n: u32,
    experts: u32 = expert_count,
    topk: u32 = top_k,
    format: Format,
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0 or c.experts == 0 or c.topk == 0 or c.topk > c.experts)
        return error.BadExpertShape;
    if (c.experts > max_experts) return error.BadExpertShape;
    if (c.k % c.format.block() != 0) return error.BadExpertBlock;
}

/// The routes alone (the combine and the plan have no weight block).
pub fn checkRoutes(c: Call) !void {
    if (c.rows == 0 or c.n == 0 or c.experts == 0 or c.topk == 0 or c.topk > c.experts or c.experts > max_experts)
        return error.BadExpertShape;
}

pub fn formatForLayer(layer: u32) !Format {
    if (layer < 20) return .nvfp4;
    if (layer < 24) return .mxfp8;
    return error.BadExpertLayer;
}

/// The routes of a call: one per (row, slot).
pub fn routes(c: Call) u32 {
    return owned_routes orelse c.rows * c.topk;
}

/// The most prompt items the plan can list: every expert's last run is short, the others hold `run_routes` each.
pub fn maxItems(c: Call) u32 {
    const r = routes(c);
    return @min(r, c.experts + r / run_routes);
}

pub const Op = enum {
    nvfp4_gu,
    nvfp4_down,
    mxfp8_gu,
    mxfp8_down,
    nvfp4_quantize,
    mxfp8_quantize,
    combine,
    combine_f32,
    plan,
    nvfp4_gu_prompt,
    nvfp4_down_prompt,
    mxfp8_gu_prompt,
    mxfp8_down_prompt,

    /// The kernel's name without the image's prefix.
    pub fn name(o: Op) []const u8 {
        return @tagName(o);
    }

    /// The work-group the kernel is built for: its reqd_work_group_size.
    pub fn threads(o: Op) [3]u32 {
        return switch (o) {
            .nvfp4_gu => .{ 16 * decode_subgroups.nvfp4_gu, 1, 1 },
            .nvfp4_down => .{ 16 * decode_subgroups.nvfp4_down, 1, 1 },
            .mxfp8_gu => .{ 16 * decode_subgroups.mxfp8_gu, 1, 1 },
            .mxfp8_down => .{ 16 * decode_subgroups.mxfp8_down, 1, 1 },
            .nvfp4_quantize, .mxfp8_quantize, .plan => .{ 256, 1, 1 },
            .combine, .combine_f32 => .{ 64, 1, 1 },
            .nvfp4_gu_prompt, .nvfp4_down_prompt, .mxfp8_gu_prompt, .mxfp8_down_prompt => .{ 16, 1, 1 },
        };
    }
};

pub const default_prefix = "tf_ink2_";

/// A device address, as the launcher takes it.
pub const Ptr = ?*anyopaque;

pub const Kernels = struct {
    k: [std.enums.values(Op).len]?xpu.Kernel = @splat(null),
    /// The factored decode kernels of the `experts_fast` image, when it was loaded: `XPU_NVFP4_FAST` 1 and 2 pick them.
    fast: [std.enums.values(FastOp).len]?xpu.Kernel = @splat(null),
    /// The nGEN decode kernels, when their two modules were loaded: `XPU_NVFP4_FAST` 3 picks them.
    ngen: [std.enums.values(NgenOp).len]?xpu.Kernel = @splat(null),
    /// WP-2B: the slot-order combine pair of the `combine_fast` image (bf16 and f32), when `XPU_COMBINE_FAST=1`.
    combine_fast: [2]?xpu.Kernel = .{ null, null },
    /// WP-3B-1: the same image's down epilogue (`tf_ink2_down_epilogue_fast`), the convolution in registers.
    down_epi_fast: ?xpu.Kernel = null,
    /// The kernels of `module` named `<prefix><op>`; `only` loads one (a control image holds one a prefix).
    pub fn load(module: *xpu.Module, prefix: []const u8, only: ?Op) !Kernels {
        var out: Kernels = .{};
        errdefer out.deinit();
        for (std.enums.values(Op)) |op| {
            if (only) |o| if (o != op) continue;
            var buf: [96]u8 = undefined;
            const sym = try std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ prefix, op.name() }, 0);
            out.k[@intFromEnum(op)] = try module.kernel(sym, op.threads());
        }
        return out;
    }

    /// The four factored decode kernels of an `experts_fast` module. Call it after `load` for a one-row NVFP4 decode.
    pub fn loadFast(self: *Kernels, module: *xpu.Module, prefix: []const u8) !void {
        errdefer self.deinitFast();
        inline for (std.enums.values(FastOp)) |op| {
            var buf: [96]u8 = undefined;
            const sym = try std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ prefix, @tagName(op) }, 0);
            self.fast[@intFromEnum(op)] = try module.kernel(sym, op.threads());
        }
    }

    /// WP-2B: the two combine kernels of a `combine_fast` module (64 threads, sub-group 16). Call it after `load`.
    pub fn loadCombineFast(self: *Kernels, module: *xpu.Module) !void {
        errdefer self.deinitCombineFast();
        self.combine_fast[0] = try module.kernel("tf_ink2_combine_fast", .{ 64, 1, 1 });
        self.combine_fast[1] = try module.kernel("tf_ink2_combine_f32_fast", .{ 64, 1, 1 });
        self.down_epi_fast = try module.kernel("tf_ink2_down_epilogue_fast", .{ 64, 1, 1 });
    }

    fn deinitCombineFast(self: *Kernels) void {
        if (self.down_epi_fast) |*k| {
            k.deinit();
            self.down_epi_fast = null;
        }
        for (&self.combine_fast) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
    }

    /// The two nGEN decode kernels, each in its own module (nGEN writes one kernel a zebin). Call it after `load`.
    pub fn loadNgen(self: *Kernels, gu_module: *xpu.Module, down_module: *xpu.Module) !void {
        errdefer self.deinitNgen();
        self.ngen[@intFromEnum(NgenOp.gu)] = try gu_module.kernel(NgenOp.gu.symbol(), NgenOp.gu.threads());
        self.ngen[@intFromEnum(NgenOp.down)] = try down_module.kernel(NgenOp.down.symbol(), NgenOp.down.threads());
    }

    /// WP-3B-2: the two grouped (2 to 8 row) nGEN decode kernels, each in its own module. Call it after `loadNgen`.
    pub fn loadNgenMr(self: *Kernels, gu_module: *xpu.Module, down_module: *xpu.Module) !void {
        errdefer self.deinitNgen();
        self.ngen[@intFromEnum(NgenOp.gu_mr)] = try gu_module.kernel(NgenOp.gu_mr.symbol(), NgenOp.gu_mr.threads());
        self.ngen[@intFromEnum(NgenOp.down_mr)] = try down_module.kernel(NgenOp.down_mr.symbol(), NgenOp.down_mr.threads());
    }

    pub fn deinit(self: *Kernels) void {
        self.deinitCombineFast();
        self.deinitFast();
        self.deinitNgen();
        for (&self.k) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
    }

    fn deinitFast(self: *Kernels) void {
        for (&self.fast) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
    }

    fn deinitNgen(self: *Kernels) void {
        for (&self.ngen) |*slot| if (slot.*) |*k| {
            k.deinit();
            slot.* = null;
        };
    }

    fn fastKernel(self: *const Kernels, op: FastOp) !xpu.Kernel {
        return self.fast[@intFromEnum(op)] orelse error.KernelNotLoaded;
    }

    fn ngenKernel(self: *const Kernels, is_gu: bool) !xpu.Kernel {
        return self.ngen[@intFromEnum(if (is_gu) NgenOp.gu else NgenOp.down)] orelse error.KernelNotLoaded;
    }

    fn ngenMrKernel(self: *const Kernels, is_gu: bool) !xpu.Kernel {
        return self.ngen[@intFromEnum(if (is_gu) NgenOp.gu_mr else NgenOp.down_mr)] orelse error.KernelNotLoaded;
    }

    /// The grouped nGEN kernel a 2 to 8 row NVFP4 call takes, or null: `XPU_NVFP4_FAST=3` and `XPU_NVFP4_MR=1` both
    /// set, a shape `ngenMrFits` takes, and the kernel loaded.
    fn mrFor(self: *const Kernels, c: Call, is_gu: bool) ?xpu.Kernel {
        if (c.rows < 2 or nvfp4FastMode() != 3 or !nvfp4Mr() or !ngenMrFits(c, is_gu)) return null;
        return self.ngen[@intFromEnum(if (is_gu) NgenOp.gu_mr else NgenOp.down_mr)];
    }

    /// One grouped nGEN launch: grid (tiles, routes), the one-row arguments and the route count.
    fn dispatchMr(k: xpu.Kernel, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call, is_gu: bool) !void {
        return xpu.launch.dispatch(k, s, .{ tiles(c, is_gu), routes(c), 1 }, .{ x, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts, routes(c) });
    }

    /// The factored kernel a one-row NVFP4 call takes, or null for the baseline: the switch off, more than one row,
    /// a shape the nGEN kernels do not take (mode 3), or the image not loaded.
    fn fastFor(self: *const Kernels, c: Call, is_gu: bool) ?xpu.Kernel {
        const mode = nvfp4FastMode();
        if (mode == 0 or c.rows != 1) return null;
        if (mode == 3) return if (ngenFits(c, is_gu)) self.ngen[@intFromEnum(if (is_gu) NgenOp.gu else NgenOp.down)] else null;
        const op: FastOp = if (mode == 1) (if (is_gu) .nvfp4_gu_bf16 else .nvfp4_down_bf16) else (if (is_gu) .nvfp4_gu_fp16 else .nvfp4_down_fp16);
        return self.fast[@intFromEnum(op)];
    }

    fn get(self: *const Kernels, op: Op) !xpu.Kernel {
        return self.k[@intFromEnum(op)] orelse error.KernelNotLoaded;
    }

    fn tiles(c: Call, is_gu: bool) u32 {
        const total = if (is_gu) 2 * c.n else c.n;
        return (total + 15) / 16;
    }

    pub const xe_cores: u32 = 32;

    /// One-row decode grid. `full` is the flattened group count. `x_full` is one route's tile count.
    pub const GridFill = struct {
        tiles: u32,
        routes: u32,
        groups: u32,
        tail: u32,
        full: bool,
        x_tail: u32,
        x_full: bool,
    };

    pub fn gridFill(tile_count: u32, route_count: u32) GridFill {
        const groups = tile_count * route_count;
        const rem = groups % xe_cores;
        const xrem = tile_count % xe_cores;
        return .{
            .tiles = tile_count,
            .routes = route_count,
            .groups = groups,
            .tail = if (rem == 0) xe_cores else rem,
            .full = rem == 0,
            .x_tail = if (xrem == 0) xe_cores else xrem,
            .x_full = xrem == 0,
        };
    }

    fn ptrOff(p: Ptr, off: usize) Ptr {
        return @ptrFromInt(@intFromPtr(p.?) + off);
    }

    /// Split a >8-row NVFP4 decode call into <=8-row grouped nGEN chunks (5+4 for 9 rows, else 8 + rem) so
    /// concurrent multi-stream batches up to 32 rows stay on the fast nGEN kernels instead of falling back to OpenCL.
    fn nvfp4Chunk(rem: u32) u32 {
        return if (rem == 9) 5 else @min(@as(u32, 8), rem);
    }

    fn canChunkNgenMr(self: *const Kernels, c: Call, is_gu: bool) bool {
        if (c.rows <= 8 or owned_routes != null or nvfp4FastMode() != 3 or !nvfp4Mr()) return false;
        if (c.format != .nvfp4 or c.k % 128 != 0 or c.k / 2 >= 1 << 16 or c.experts >= 1 << 16) return false;
        if (c.topk > ngen_mr_max_routes / 8) return false;
        const rows_total: u64 = if (is_gu) 2 * @as(u64, c.n) else c.n;
        if (rows_total * (c.k / 2) >= 1 << 32) return false;
        return self.ngen[@intFromEnum(if (is_gu) NgenOp.gu_mr else NgenOp.down_mr)] != null and
            self.ngen[@intFromEnum(if (is_gu) NgenOp.gu else NgenOp.down)] != null;
    }

    /// Packed NVFP4 GU: X [rows,k] BF16, ids [rows,topk] i32, Y [rows*topk,n] BF16 (the activation).
    /// `XPU_NVFP4_FAST` 1, 2 or 3 takes the factored kernels for a one-row call; 0 keeps the baseline.
    pub fn nvfp4Gu(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        if (self.canChunkNgenMr(c, true)) {
            var r0: u32 = 0;
            while (r0 < c.rows) {
                const chunk = nvfp4Chunk(c.rows - r0);
                var sub = c;
                sub.rows = chunk;
                const sx = ptrOff(x, @as(usize, r0) * c.k * 2);
                const sids = ptrOff(ids, @as(usize, r0) * c.topk * 4);
                const sout = ptrOff(out, @as(usize, r0) * c.topk * c.n * 2);
                if (self.mrFor(sub, true)) |k| {
                    try dispatchMr(k, s, sx, w, scales, amax, den, sids, sout, sub, true);
                } else if (self.fastFor(sub, true)) |k| {
                    try xpu.launch.dispatch(k, s, .{ tiles(sub, true), routes(sub), 1 }, .{ sx, w, scales, amax, den, sids, sout, sub.k, sub.n, sub.topk, sub.experts });
                } else try self.nvfp4GuBase(s, sx, w, scales, amax, den, sids, sout, sub);
                r0 += chunk;
            }
            return;
        }
        if (self.mrFor(c, true)) |k| return dispatchMr(k, s, x, w, scales, amax, den, ids, out, c, true);
        if (self.fastFor(c, true)) |k| return xpu.launch.dispatch(k, s, .{ tiles(c, true), routes(c), 1 }, .{ x, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        return self.nvfp4GuBase(s, x, w, scales, amax, den, ids, out, c);
    }

    /// One NVFP4 GU call through a chosen variant, for the bench: 0 baseline, 1 the BF16 kernels, 2 the FP16 ones,
    /// 3 the nGEN one, 4 the grouped nGEN one (2 to 8 rows).
    pub fn nvfp4GuMode(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call, mode: u8) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        if (mode == 4) {
            if (!ngenMrFits(c, true)) return error.BadExpertShape;
            return dispatchMr(try self.ngenMrKernel(true), s, x, w, scales, amax, den, ids, out, c, true);
        }
        if (mode == 3) {
            if (!ngenFits(c, true)) return error.BadExpertShape;
            return xpu.launch.dispatch(try self.ngenKernel(true), s, .{ tiles(c, true), routes(c), 1 }, .{ x, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        }
        if (mode == 1 or mode == 2) {
            if (c.rows != 1) return error.BadExpertShape;
            const op: FastOp = if (mode == 1) .nvfp4_gu_bf16 else .nvfp4_gu_fp16;
            return xpu.launch.dispatch(try self.fastKernel(op), s, .{ tiles(c, true), routes(c), 1 }, .{ x, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        }
        return self.nvfp4GuBase(s, x, w, scales, amax, den, ids, out, c);
    }

    fn nvfp4GuBase(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        try xpu.launch.dispatch(try self.get(.nvfp4_gu), s, .{ tiles(c, true), routes(c), 1 }, .{ x, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts, faultWord() });
    }

    /// Packed MXFP8 GU with UE8M0 scales per row and block of 32.
    pub fn mxfp8Gu(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .mxfp8) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.mxfp8_gu), s, .{ tiles(c, true), routes(c), 1 }, .{ x, w, scales, ids, out, c.k, c.n, c.topk, c.experts });
    }

    /// NVFP4 down: act [rows*topk,k] BF16, Y [rows*topk,n] BF16. The switch takes the factored kernels for one row.
    pub fn nvfp4Down(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        if (self.canChunkNgenMr(c, false)) {
            var r0: u32 = 0;
            while (r0 < c.rows) {
                const chunk = nvfp4Chunk(c.rows - r0);
                var sub = c;
                sub.rows = chunk;
                const sact = ptrOff(act, @as(usize, r0) * c.topk * c.k * 2);
                const sids = ptrOff(ids, @as(usize, r0) * c.topk * 4);
                const sout = ptrOff(out, @as(usize, r0) * c.topk * c.n * 2);
                if (self.mrFor(sub, false)) |k| {
                    try dispatchMr(k, s, sact, w, scales, amax, den, sids, sout, sub, false);
                } else if (self.fastFor(sub, false)) |k| {
                    try xpu.launch.dispatch(k, s, .{ tiles(sub, false), routes(sub), 1 }, .{ sact, w, scales, amax, den, sids, sout, sub.k, sub.n, sub.topk, sub.experts });
                } else try self.nvfp4DownBase(s, sact, w, scales, amax, den, sids, sout, sub);
                r0 += chunk;
            }
            return;
        }
        if (self.mrFor(c, false)) |k| return dispatchMr(k, s, act, w, scales, amax, den, ids, out, c, false);
        if (self.fastFor(c, false)) |k| return xpu.launch.dispatch(k, s, .{ tiles(c, false), routes(c), 1 }, .{ act, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        return self.nvfp4DownBase(s, act, w, scales, amax, den, ids, out, c);
    }

    /// One NVFP4 down call through a chosen variant, for the bench: 0 baseline, 1 the BF16 kernels, 2 the FP16 ones,
    /// 3 the nGEN one, 4 the grouped nGEN one (2 to 8 rows).
    pub fn nvfp4DownMode(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call, mode: u8) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        if (mode == 4) {
            if (!ngenMrFits(c, false)) return error.BadExpertShape;
            return dispatchMr(try self.ngenMrKernel(false), s, act, w, scales, amax, den, ids, out, c, false);
        }
        if (mode == 3) {
            if (!ngenFits(c, false)) return error.BadExpertShape;
            return xpu.launch.dispatch(try self.ngenKernel(false), s, .{ tiles(c, false), routes(c), 1 }, .{ act, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        }
        if (mode == 1 or mode == 2) {
            if (c.rows != 1) return error.BadExpertShape;
            const op: FastOp = if (mode == 1) .nvfp4_down_bf16 else .nvfp4_down_fp16;
            return xpu.launch.dispatch(try self.fastKernel(op), s, .{ tiles(c, false), routes(c), 1 }, .{ act, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts });
        }
        return self.nvfp4DownBase(s, act, w, scales, amax, den, ids, out, c);
    }

    fn nvfp4DownBase(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        try xpu.launch.dispatch(try self.get(.nvfp4_down), s, .{ tiles(c, false), routes(c), 1 }, .{ act, w, scales, amax, den, ids, out, c.k, c.n, c.topk, c.experts, faultWord() });
    }

    pub fn mxfp8Down(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, ids: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .mxfp8) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.mxfp8_down), s, .{ tiles(c, false), routes(c), 1 }, .{ act, w, scales, ids, out, c.k, c.n, c.topk, c.experts });
    }

    /// Decodes `rows` rows of one NVFP4 matrix (the factor of expert 0 of `amax`) to BF16; never an activation quantizer.
    pub fn nvfp4Quantize(self: *const Kernels, s: xpu.Stream, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, out: Ptr, rows: u32, k: u32) !void {
        if (k == 0 or k % 16 != 0 or rows == 0) return error.BadExpertBlock;
        const items = @as(u64, rows) * k;
        try xpu.launch.dispatch(try self.get(.nvfp4_quantize), s, .{ @intCast((items + 255) / 256), 1, 1 }, .{ w, scales, amax, den, out, rows, k });
    }

    pub fn mxfp8Quantize(self: *const Kernels, s: xpu.Stream, w: Ptr, scales: Ptr, out: Ptr, rows: u32, k: u32) !void {
        if (k == 0 or k % 32 != 0 or rows == 0) return error.BadExpertBlock;
        const items = @as(u64, rows) * k;
        try xpu.launch.dispatch(try self.get(.mxfp8_quantize), s, .{ @intCast((items + 255) / 256), 1, 1 }, .{ w, scales, out, rows, k });
    }

    /// Sums each token's route outputs in ascending expert order (slot order on ties) in FP32, rounds once to BF16.
    /// WP-2B (`XPU_COMBINE_FAST=1`): one row takes the slot-order combine_fast kernel; the baseline is untouched at 0.
    pub fn combine(self: *const Kernels, s: xpu.Stream, down: Ptr, ids: Ptr, weights: Ptr, out: Ptr, wide: ?*anyopaque, c: Call) !void {
        try checkRoutes(c);
        if (combineFastOn() and c.rows == 1) if (self.combine_fast[0]) |k|
            return xpu.launch.dispatch(k, s, .{ (c.n + 63) / 64, 1, 1 }, .{ down, ids, weights, out, wide, c.n, c.topk, c.experts });
        try xpu.launch.dispatch(try self.get(.combine), s, .{ (c.n + 63) / 64, c.rows, 1 }, .{ down, ids, weights, out, wide, c.n, c.topk, c.experts });
    }

    /// WP-3B-1 (`XPU_COMBINE_FAST=1`): fuse.cl's `tf_ink2_down_epilogue` with this image's slot-order combine, one
    /// thread a channel across the block's rows, no SLM and no barrier. `n` must be `channels` and `rows` at most eight.
    pub fn downEpilogueFast(self: *const Kernels, s: xpu.Stream, down: Ptr, ids: Ptr, weights: Ptr, history: Ptr, taps: Ptr, conv_w: Ptr, current: Ptr, conv_out: Ptr, partial: Ptr, p: Ptr, n: u32, topk: u32, channels: u32, rows: u32, commit1: u32) !void {
        std.debug.assert(n == channels and rows > 0 and rows <= 8);
        const k = self.down_epi_fast orelse return error.Inkling2NoKernels;
        try xpu.launch.dispatch(k, s, .{ (n + 63) / 64, 1, 1 }, .{ down, ids, weights, history, taps, conv_w, current, conv_out, partial, p, n, topk, channels, rows, commit1 });
    }

    /// Same sum, stored as f32, so a split rank can round once after the cross-rank add.
    pub fn combineF32(self: *const Kernels, s: xpu.Stream, down: Ptr, ids: Ptr, weights: Ptr, out: Ptr, c: Call) !void {
        try checkRoutes(c);
        if (combineFastOn() and c.rows == 1) if (self.combine_fast[1]) |k|
            return xpu.launch.dispatch(k, s, .{ (c.n + 63) / 64, 1, 1 }, .{ down, ids, weights, out, c.n, c.topk, c.experts });
        try xpu.launch.dispatch(try self.get(.combine_f32), s, .{ (c.n + 63) / 64, c.rows, 1 }, .{ down, ids, weights, out, c.n, c.topk, c.experts });
    }

    /// Groups the routes by expert: `members` [rows*topk] i32, `items` [maxItems,3] i32 (expert, first member, count),
    /// `count` one i32. Entries of `items` past `count` stay as they were.
    pub fn plan(self: *const Kernels, s: xpu.Stream, ids: Ptr, members: Ptr, items: Ptr, count: Ptr, c: Call) !void {
        try checkRoutes(c);
        try xpu.launch.dispatch(try self.get(.plan), s, .{ 1, 1, 1 }, .{ ids, members, items, count, routes(c), c.experts, run_routes });
    }

    pub fn nvfp4GuPrompt(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, items: Ptr, count: Ptr, members: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.nvfp4_gu_prompt), s, .{ tiles(c, true), maxItems(c), 1 }, .{ x, w, scales, amax, den, items, count, members, out, c.k, c.n, c.topk });
    }

    pub fn nvfp4DownPrompt(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, amax: Ptr, den: Ptr, items: Ptr, count: Ptr, members: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .nvfp4) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.nvfp4_down_prompt), s, .{ tiles(c, false), maxItems(c), 1 }, .{ act, w, scales, amax, den, items, count, members, out, c.k, c.n, c.topk });
    }

    pub fn mxfp8GuPrompt(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, items: Ptr, count: Ptr, members: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .mxfp8) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.mxfp8_gu_prompt), s, .{ tiles(c, true), maxItems(c), 1 }, .{ x, w, scales, items, count, members, out, c.k, c.n, c.topk });
    }

    pub fn mxfp8DownPrompt(self: *const Kernels, s: xpu.Stream, act: Ptr, w: Ptr, scales: Ptr, items: Ptr, count: Ptr, members: Ptr, out: Ptr, c: Call) !void {
        if (c.format != .mxfp8) return error.WrongExpertFormat;
        try check(c);
        try xpu.launch.dispatch(try self.get(.mxfp8_down_prompt), s, .{ tiles(c, false), maxItems(c), 1 }, .{ act, w, scales, items, count, members, out, c.k, c.n, c.topk });
    }

    /// GU for either format; the NVFP4 globals are required for NVFP4.
    pub fn gu(self: *const Kernels, s: xpu.Stream, x: Ptr, w: Ptr, scales: Ptr, nv_globals: ?struct { amax: Ptr, den: Ptr }, ids: Ptr, out: Ptr, c: Call) !void {
        switch (c.format) {
            .nvfp4 => {
                const g = nv_globals orelse return error.MissingNvfp4Globals;
                return self.nvfp4Gu(s, x, w, scales, g.amax, g.den, ids, out, c);
            },
            .mxfp8 => return self.mxfp8Gu(s, x, w, scales, ids, out, c),
        }
    }
};

/// The grouping the plan kernel makes, on the host: members by expert in route order, items of at most
/// `run_routes` members in expert order. Returns the item count; `items` holds 3 values an item.
pub fn planHost(ids: []const i32, experts: u32, members: []i32, items: []i32) u32 {
    var counts: [max_experts]u32 = @splat(0);
    for (ids) |id| {
        if (id >= 0 and @as(u32, @intCast(id)) < experts) counts[@intCast(id)] += 1;
    }
    var at: u32 = 0;
    var made: u32 = 0;
    for (0..experts) |e| {
        var first: u32 = 0;
        while (first < counts[e]) : (first += run_routes) {
            items[3 * made] = @intCast(e);
            items[3 * made + 1] = @intCast(at + first);
            items[3 * made + 2] = @intCast(@min(run_routes, counts[e] - first));
            made += 1;
        }
        var put = at;
        for (ids, 0..) |id, p| {
            if (id >= 0 and @as(usize, @intCast(id)) == e) {
                members[put] = @intCast(p);
                put += 1;
            }
        }
        at += counts[e];
    }
    return made;
}

test "the host plan groups routes by expert in route order" {
    const ids = [_]i32{ 5, 2, 5, 7, 2, 5 };
    var members: [6]i32 = undefined;
    var items: [3 * 8]i32 = undefined;
    const n = planHost(&ids, 8, &members, &items);
    try std.testing.expectEqual(@as(u32, 3), n);
    try std.testing.expectEqualSlices(i32, &.{ 1, 4, 0, 2, 5, 3 }, &members);
    try std.testing.expectEqualSlices(i32, &.{ 2, 0, 2, 5, 2, 3, 7, 5, 1 }, items[0..9]);
}

test "one-row NVFP4 grids fill 32 cores, but a route's tile tail does not" {
    const gu = Kernels.gridFill(Kernels.tiles(.{ .rows = 1, .k = hidden, .n = intermediate, .format = .nvfp4 }, true), top_k);
    try std.testing.expectEqual(@as(u32, 144), gu.tiles);
    try std.testing.expectEqual(@as(u32, 1152), gu.groups);
    try std.testing.expect(gu.full);
    try std.testing.expectEqual(@as(u32, 16), gu.x_tail);
    try std.testing.expect(!gu.x_full);
    const down = Kernels.gridFill(Kernels.tiles(.{ .rows = 1, .k = intermediate, .n = hidden, .format = .nvfp4 }, false), top_k);
    try std.testing.expectEqual(@as(u32, 144), down.tiles);
    try std.testing.expectEqual(@as(u32, 1152), down.groups);
    try std.testing.expect(down.full);
    try std.testing.expectEqual(@as(u32, 16), down.x_tail);
}

test "the nGEN decode kernels take both one-row model shapes and refuse the others" {
    try std.testing.expect(ngenFits(.{ .rows = 1, .k = hidden, .n = intermediate, .format = .nvfp4 }, true));
    try std.testing.expect(ngenFits(.{ .rows = 1, .k = intermediate, .n = hidden, .format = .nvfp4 }, false));
    try std.testing.expect(!ngenFits(.{ .rows = 2, .k = hidden, .n = intermediate, .format = .nvfp4 }, true));
    try std.testing.expect(!ngenFits(.{ .rows = 1, .k = 64, .n = 8, .format = .nvfp4 }, true));
    try std.testing.expect(!ngenFits(.{ .rows = 1, .k = 1 << 17, .n = 8, .format = .nvfp4 }, false));
    try std.testing.expect(!ngenFits(.{ .rows = 1, .k = hidden, .n = intermediate, .format = .mxfp8 }, true));
}

test "the grouped nGEN decode kernels take 2 to 8 model rows and refuse the others" {
    for ([_]u32{ 2, 4, 8 }) |rows| {
        try std.testing.expect(ngenMrFits(.{ .rows = rows, .k = hidden, .n = intermediate, .format = .nvfp4 }, true));
        try std.testing.expect(ngenMrFits(.{ .rows = rows, .k = intermediate, .n = hidden, .format = .nvfp4 }, false));
    }
    try std.testing.expect(!ngenMrFits(.{ .rows = 1, .k = hidden, .n = intermediate, .format = .nvfp4 }, true));
    try std.testing.expect(!ngenMrFits(.{ .rows = 9, .k = hidden, .n = intermediate, .format = .nvfp4 }, true));
    try std.testing.expect(!ngenMrFits(.{ .rows = 4, .k = hidden, .n = intermediate, .format = .mxfp8 }, true));
    try std.testing.expect(!ngenMrFits(.{ .rows = 4, .k = 64, .n = 8, .format = .nvfp4 }, false));
    try std.testing.expect(!ngenMrFits(.{ .rows = 2, .k = hidden, .n = intermediate, .topk = 40, .experts = 128, .format = .nvfp4 }, true));
    try std.testing.expectEqualStrings("tf_ink2_nvfp4_gu_ngen_mr", NgenOp.gu_mr.symbol());
    try std.testing.expectEqualStrings("tf_ink2_nvfp4_down_ngen_mr", NgenOp.down_mr.symbol());
}

test "calls are checked" {
    try check(.{ .rows = 1, .k = hidden, .n = intermediate, .format = .nvfp4 });
    try std.testing.expectError(error.BadExpertBlock, check(.{ .rows = 1, .k = 40, .n = 8, .format = .mxfp8 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 0, .k = 32, .n = 8, .format = .nvfp4 }));
    try std.testing.expectEqual(@as(u32, 144), maxItems(.{ .rows = 64, .k = 32, .n = 8, .format = .nvfp4 }));
}
