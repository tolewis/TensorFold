//! WP4-D1: load-time MXFP8/NVFP4 re-coding of the target's dense BF16 projections (`TF_FLASHNEXT_DENSE_QUANT=off|mxfp8|nvfp4|mxfp8_attn_nvfp4_ffn|nvfp4_gdn_ffn`).
//! The 35B-A3B NVFP4 checkpoint stores its GDN, attention and shared-expert linears as BF16, so decode streams 2.4x the bytes of a Q4 build.
//! `off` (the default) leaves every BF16 bit alone. Routers, norms, hyper-connections, the LM head and the MTP drafter stay as stored.
//! Formats are the ones `cuda_projection.mxfp8` and `cuda_projection.nvfp4` already take, so the lane matmul needs no new kernel.
//! WP6-6 `nvfp4_gdn_ffn`: shared-expert and GDN whole planes take NVFP4 (each part its own scale), QSA stays MXFP8 to protect the
//! indexer and needle 125k, and the stitched GDN in_proj joins its four parts per the rules in `decodeSplit`.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const dh = @import("cuda_dflash_head.zig");
const projection = @import("cuda_projection.zig");

pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_DENSE_QUANT";

/// How the target's dense projections are held: the setting's accepted words, in order.
pub const Mode = enum { off, mxfp8, nvfp4, mxfp8_attn_nvfp4_ffn, nvfp4_gdn_ffn };

/// One projection's resident format.
pub const Format = enum { mxfp8, nvfp4 };

/// The part of the layer a projection belongs to.
pub const Class = enum { gdn, qsa, shared_expert };

/// A joined part under `nvfp4_gdn_ffn` keeps its mxfp8 per-group scales instead of the shared NVFP4 scale:
/// the tiny row kinds register their own names, and anything at or under 128 rows is always smaller than a shared scale respects.
pub fn isControlPart(name: []const u8, part_n: usize) bool {
    return part_n <= 128 or
        std.mem.indexOf(u8, name, "indexer") != null or
        std.mem.endsWith(u8, name, "_a") or
        std.mem.endsWith(u8, name, "_b") or
        std.mem.endsWith(u8, name, "_ba");
}

pub fn parseMode(raw: ?[]const u8) error{InvalidEnvironment}!Mode {
    const s = raw orelse return .off;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return .off;
    return std.meta.stringToEnum(Mode, t) orelse error.InvalidEnvironment;
}

pub fn modeEnv() error{InvalidEnvironment}!Mode {
    const raw = std.c.getenv(env_flag) orelse return .off;
    return parseMode(std.mem.span(raw));
}

/// The target's layer root; the MTP drafter ("language_model.mtp."), the DFlash2 drafter and the head never match it.
const layer_root = "language_model.model.layers.";

/// Which dense projection the loader's `prefix` names: a stitched GDN or attention group, an output projection, or a shared expert linear.
pub fn classify(prefix: []const u8) ?Class {
    if (!std.mem.startsWith(u8, prefix, layer_root)) return null;
    const rest = prefix[layer_root.len..];
    var at: usize = 0;
    while (at < rest.len and std.ascii.isDigit(rest[at])) at += 1;
    if (at == 0 or at >= rest.len or rest[at] != '.') return null;
    const tail = rest[at..];
    if (std.mem.eql(u8, tail, ".linear_attn") or std.mem.eql(u8, tail, ".linear_attn.out_proj")) return .gdn;
    if (std.mem.eql(u8, tail, ".self_attn") or std.mem.eql(u8, tail, ".self_attn.o_proj")) return .qsa;
    inline for (.{ "gate_proj", "up_proj", "down_proj" }) |name| {
        if (std.mem.eql(u8, tail, ".mlp.shared_expert." ++ name)) return .shared_expert;
    }
    return null;
}

/// The packed lane format a projection of `class` takes under `mode`.
pub fn formatFor(mode: Mode, class: Class) ?Format {
    return switch (mode) {
        .off => null,
        .mxfp8 => .mxfp8,
        .nvfp4 => .nvfp4,
        .mxfp8_attn_nvfp4_ffn => if (class == .shared_expert) .nvfp4 else .mxfp8,
        // WP6-6: FFN to NVFP4, GDN whole planes to NVFP4 each part with its own scale, QSA stays MXFP8 (indexer, needle 125k).
        .nvfp4_gdn_ffn => if (class == .qsa) .mxfp8 else .nvfp4,
    };
}

/// Smallest shape the lane packs: 64-input stages and 64-row tiles. Anything smaller stays BF16.
pub fn eligible(n: usize, k: usize) bool {
    return n >= 64 and k >= 64 and k % 64 == 0;
}

/// The format `prefix` of shape [n, k] is re-coded to, or null when it stays as stored (`off`, another tensor, or too small).
pub fn decide(mode: Mode, prefix: []const u8, n: usize, k: usize) ?Format {
    const class = classify(prefix) orelse return null;
    const format = formatFor(mode, class) orelse return null;
    return if (eligible(n, k)) format else null;
}

/// Bytes a [n, k] projection holds on the device as the lane's BF16 tiles.
pub fn bf16Bytes(n: usize, k: usize) usize {
    return cuda.nvfp4.padded(n) * k * 2;
}

/// Bytes a [n, k] projection holds on the device in `format`: codes plus scale tiles, rows padded to 64.
pub fn residentBytes(format: Format, n: usize, k: usize) usize {
    const npad = cuda.nvfp4.padded(n);
    return switch (format) {
        .mxfp8 => npad * k + npad * k / 32,
        .nvfp4 => npad * k / 2 + npad * k / 16,
    };
}

const max_workers: usize = 8;
/// Elements a worker must have before a thread pays for itself.
const grain: usize = 1 << 18;

fn workersFor(n: usize, k: usize) usize {
    const cpus = @min(max_workers, std.Thread.getCpuCount() catch 1);
    return std.math.clamp(n * k / grain, 1, @max(1, @min(cpus, n)));
}

const Job = struct {
    raw: []const u8,
    r0: usize,
    r1: usize,
    k: usize,
    gs: f32 = 1.0,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    top: f32 = 0.0,
};

fn maxJob(j: *Job) void {
    dh.maxAbsSlice(j.raw, j.r0, j.r1, j.k, &j.top);
}

fn nvfp4Job(j: *Job) void {
    dh.encodeNvfp4Slice(j.raw, j.r0, j.r1, j.k, j.gs, j.codes, j.scales);
}

fn mxfp8Job(j: *Job) void {
    dh.encodeMxfp8Slice(j.raw, j.r0, j.r1, j.k, j.codes, j.scales);
}

/// Run every job once: the rest on threads (inline if a thread will not start), the first on the caller.
fn run(comptime f: fn (*Job) void, jobs: []Job) void {
    var threads: [max_workers]std.Thread = undefined;
    var spawned: usize = 0;
    for (jobs[1..]) |*j| {
        if (std.Thread.spawn(.{}, f, .{j})) |th| {
            threads[spawned] = th;
            spawned += 1;
        } else |_| f(j);
    }
    f(&jobs[0]);
    for (threads[0..spawned]) |th| th.join();
}

fn split(raw: []const u8, n: usize, k: usize, workers: usize, jobs: *[max_workers]Job) []Job {
    const w = std.math.clamp(workers, 1, @min(max_workers, n));
    const chunk = (n + w - 1) / w;
    var count: usize = 0;
    var r0: usize = 0;
    while (r0 < n) : (r0 += chunk) {
        jobs[count] = .{ .raw = raw, .r0 = r0, .r1 = @min(n, r0 + chunk), .k = k };
        count += 1;
    }
    return jobs[0..count];
}

/// BF16 `[n, k]` as MXFP8, rows striped over `workers` threads; the bytes equal `cuda_dflash_head.encodeMxfp8` for any worker count.
pub fn encodeMxfp8(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize, workers: usize) !dh.Mxfp8Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * k);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 32));
    errdefer gpa.free(scales);
    var storage: [max_workers]Job = undefined;
    const jobs = split(raw_bf16, n, k, workers, &storage);
    // the slice encoders index by absolute row: each job gets the whole buffers and writes only its rows
    for (jobs) |*j| {
        j.codes = codes;
        j.scales = scales;
    }
    run(mxfp8Job, jobs);
    return .{ .codes = codes, .scales = scales };
}

/// BF16 `[n, k]` as NVFP4 with one tensor scale (amax / (448 * 6)); the bytes equal `cuda_dflash_head.encodeNvfp4` for any worker count.
pub fn encodeNvfp4(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize, workers: usize) !dh.Nvfp4Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * (k / 2));
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 16));
    errdefer gpa.free(scales);
    var storage: [max_workers]Job = undefined;
    const jobs = split(raw_bf16, n, k, workers, &storage);
    run(maxJob, jobs);
    var top: f32 = 0.0;
    for (jobs) |j| top = @max(top, j.top);
    const gs: f32 = if (top > 0.0 and std.math.isFinite(top)) top / (448.0 * 6.0) else 1.0;
    for (jobs) |*j| {
        j.gs = gs;
        j.codes = codes;
        j.scales = scales;
    }
    run(nvfp4Job, jobs);
    return .{ .codes = codes, .scales = scales, .global_scale = gs };
}

/// WP6-6: pack the four `in_proj_qkv/z/b/a` parts under `nvfp4_gdn_ffn` with per-part scales, instead of
/// concatenating them under one global scale: control parts (a/b, tiny rows) keep mxfp8 per-group scales,
/// data parts (qkv, z) each carry their own NVFP4 global scale (that part's amax / (448 * 6)).
/// `rows` holds each part's row count and `bytes` the flat concatenated BF16 rows, like `loadStitchedPacked` builds.
pub fn decodeSplit(gpa: std.mem.Allocator, driver: ?*const cuda.Driver, rows: []const usize, bytes: []const u8, k: usize, names: []const []const u8) !?projection.Projection {
    if (rows.len == 0 or rows.len != names.len or names.len > 6 or k == 0 or k % 64 != 0) return error.UnexpectedTensor;
    var total: usize = 0;
    for (rows) |n| {
        if (n == 0) return error.UnexpectedTensor;
        total = try std.math.add(usize, total, n);
    }
    if (bytes.len != try std.math.mul(usize, total, k) * 2) return error.UnexpectedTensor;
    if (!eligible(total, k)) return null;
    const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    var p = projection.Projection{ .w = zero, .s = zero, .b = zero, .n = total, .k = k, .native = null, .parts = undefined, .parts_len = 0, .affine8 = null };
    // the sentinel native.n == 0 keeps isSplitParts true, so laneParts routes each part's own weight
    p.native = .{ .mode = .fp4, .codes = 0, .scales = 0, .scale = 1.0, .n = 0, .k = @intCast(k), .npad = 0, .act = 0, .sk = 0 };
    errdefer if (driver != null) p.free();
    var at: usize = 0;
    var i: usize = 0;
    while (i < rows.len) {
        if (p.parts_len >= p.parts.len) return error.UnexpectedTensor;
        const control = isControlPart(names[i], rows[i]);
        // Coalesce contiguous control parts (e.g. in_proj_b[32] + in_proj_a[32] -> one 64-row MXFP8 tile).
        // MXFP8 has per-32-element group scales so concatenating rows is bit-exact and avoids an extra launch.
        var part_n: usize = rows[i];
        i += 1;
        if (control) {
            while (i < rows.len and isControlPart(names[i], rows[i])) : (i += 1) {
                part_n += rows[i];
            }
        }
        const raw = bytes[at..][0 .. part_n * k * 2];
        const npad = cuda.nvfp4.padded(part_n);
        if (driver == null) {
            p.parts[p.parts_len] = .{
                .w = zero,
                .s = zero,
                .weight = if (control) cuda.mxfp8.weight(0, 0, part_n, k) else cuda.nvfp4.weight(0, 0, 1.0, part_n, k),
            };
            p.parts_len += 1;
            at += part_n * k * 2;
            continue;
        }
        if (control) {
            var enc = try encodeMxfp8(gpa, raw, part_n, k, workersFor(part_n, k));
            defer enc.deinit(gpa);
            const codes = try gpa.alloc(u8, npad * k);
            defer gpa.free(codes);
            const scales = try gpa.alloc(u8, npad * k / 32);
            defer gpa.free(scales);
            cuda.mxfp8.packCodes(codes, enc.codes, part_n, k);
            cuda.mxfp8.packScales(scales, enc.scales, part_n, k);
            var w = try cuda.DeviceBuffer.fromHost(driver.?, codes);
            errdefer w.free();
            const s = try cuda.DeviceBuffer.fromHost(driver.?, scales);
            p.parts[p.parts_len] = .{ .w = w, .s = s, .weight = cuda.mxfp8.weight(w.ptr, s.ptr, part_n, k) };
            p.parts_len += 1;
            _ = tensors_n.fetchAdd(1, .monotonic);
            _ = from_n.fetchAdd(part_n * k * 2, .monotonic);
            _ = to_n.fetchAdd(npad * k + npad * k / 32, .monotonic);
        } else {
            var enc = try encodeNvfp4(gpa, raw, part_n, k, workersFor(part_n, k)); // per-part global scale from this part's amax
            defer enc.deinit(gpa);
            const words = try gpa.alloc(u32, npad / 64 * (k / 64) * 512);
            defer gpa.free(words);
            const scales = try gpa.alloc(u8, npad * (k / 16));
            defer gpa.free(scales);
            cuda.nvfp4.packWords(words, enc.codes, part_n, k);
            cuda.nvfp4.packScales(scales, enc.scales, part_n, k);
            var w = try cuda.DeviceBuffer.fromHost(driver.?, std.mem.sliceAsBytes(words));
            errdefer w.free();
            const s = try cuda.DeviceBuffer.fromHost(driver.?, scales);
            p.parts[p.parts_len] = .{ .w = w, .s = s, .weight = cuda.nvfp4.weight(w.ptr, s.ptr, enc.global_scale, part_n, k) };
            p.parts_len += 1;
            _ = tensors_n.fetchAdd(1, .monotonic);
            _ = from_n.fetchAdd(part_n * k * 2, .monotonic);
            _ = to_n.fetchAdd(npad * (k / 2) + npad * (k / 16), .monotonic);
        }
        at += part_n * k * 2;
    }
    return p;
}

/// What the load re-coded and what it left, for the one startup line.
pub const Tally = struct {
    tensors: u64 = 0,
    from_bytes: u64 = 0,
    to_bytes: u64 = 0,
    kept_tensors: u64 = 0,
    kept_bytes: u64 = 0,
};

var tensors_n = std.atomic.Value(u64).init(0);
var from_n = std.atomic.Value(u64).init(0);
var to_n = std.atomic.Value(u64).init(0);
var kept_n = std.atomic.Value(u64).init(0);
var kept_bytes_n = std.atomic.Value(u64).init(0);
var logged = std.atomic.Value(bool).init(false);

pub fn tally() Tally {
    return .{
        .tensors = tensors_n.load(.monotonic),
        .from_bytes = from_n.load(.monotonic),
        .to_bytes = to_n.load(.monotonic),
        .kept_tensors = kept_n.load(.monotonic),
        .kept_bytes = kept_bytes_n.load(.monotonic),
    };
}

/// Forget the counts and the logged flag (tests; a server reload).
pub fn reset() void {
    for ([_]*std.atomic.Value(u64){ &tensors_n, &from_n, &to_n, &kept_n, &kept_bytes_n }) |c| c.store(0, .monotonic);
    logged.store(false, .monotonic);
}

/// Log what the load re-coded, once; silent under `off` or when nothing matched.
pub fn logOnce() void {
    const mode = modeEnv() catch return;
    if (mode == .off) return;
    const t = tally();
    if (t.tensors + t.kept_tensors == 0) return;
    if (logged.swap(true, .acq_rel)) return;
    const saved = t.from_bytes -| t.to_bytes;
    std.log.info("flashnext: TF_FLASHNEXT_DENSE_QUANT={s} re-coded {d} dense projections: {d} MiB BF16 -> {d} MiB, saved {d} MiB of VRAM; {d} projections ({d} MiB) left BF16 (n < 64 or k not a multiple of 64)", .{ @tagName(mode), t.tensors, t.from_bytes >> 20, t.to_bytes >> 20, saved >> 20, t.kept_tensors, t.kept_bytes >> 20 });
}

/// The projection `t` (BF16 `[n, k]`, loaded as `prefix`) re-coded and uploaded as TF_FLASHNEXT_DENSE_QUANT says, or null to load it as stored.
pub fn recode(gpa: std.mem.Allocator, driver: *const cuda.Driver, prefix: []const u8, t: core.safetensors.Tensor) !?projection.Projection {
    const mode = try modeEnv();
    if (mode == .off or t.rank != 2 or t.dtype != .bf16) return null;
    const class = classify(prefix) orelse return null;
    const format = formatFor(mode, class) orelse return null;
    const n = t.dim(0);
    const k = t.dim(1);
    if (n == 0 or k == 0 or t.bytes.len != n * k * 2) return null;
    if (!eligible(n, k)) {
        _ = kept_n.fetchAdd(1, .monotonic);
        _ = kept_bytes_n.fetchAdd(bf16Bytes(n, k), .monotonic);
        return null;
    }
    const workers = workersFor(n, k);
    var p: projection.Projection = switch (format) {
        .mxfp8 => blk: {
            var enc = try encodeMxfp8(gpa, t.bytes, n, k, workers);
            defer enc.deinit(gpa);
            break :blk try projection.mxfp8(
                gpa,
                driver,
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 32, 1, 1, 1 }, .bytes = enc.scales },
            );
        },
        .nvfp4 => blk: {
            var enc = try encodeNvfp4(gpa, t.bytes, n, k, workers);
            defer enc.deinit(gpa);
            break :blk try projection.nvfp4(
                gpa,
                driver,
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / 16, 1, 1, 1 }, .bytes = enc.scales },
                enc.global_scale,
            );
        },
    };
    errdefer p.free();
    _ = tensors_n.fetchAdd(1, .monotonic);
    _ = from_n.fetchAdd(bf16Bytes(n, k), .monotonic);
    _ = to_n.fetchAdd(p.w.len + p.s.len, .monotonic);
    return p;
}
