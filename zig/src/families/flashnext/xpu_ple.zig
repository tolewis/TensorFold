//! Layer 1's Per-Layer N-Gram Embedding (PLE) table for XPU: host RAM mmap + multi-threaded gather.
const std = @import("std");
const core = @import("core");
const host_pool = @import("host_pool.zig");

comptime {
    @setEvalBranchQuota(100_000);
}

const golden: u64 = 0x9E3779B97F4A7C15;
const mix1: u64 = 0xBF58476D1CE4E5B9;
const mix2: u64 = 0x94D049BB133111EB;
const prime_step: u64 = 10007;
pub const max_n: usize = 8;
pub const max_heads: usize = 64;
pub const max_shards: usize = 128;
pub const layer: usize = 1;

const Tensor = core.safetensors.Tensor;
const toBf16 = core.bf16_round.bits;

fn f32FromBf16(b: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, b[2 * i ..][0..2], .little)) << 16);
}

const NibV = @Vector(8, f32);
/// The WP-K14f software-prefetch distance used by fill() to hide random 4-KiB DRAM misses across the 12 GiB mmap.
pub const pf_dist: usize = 4;

inline fn nibbleVec(word: u32) NibV {
    return .{
        @as(f32, @floatFromInt(word & 0xF)),
        @as(f32, @floatFromInt((word >> 4) & 0xF)),
        @as(f32, @floatFromInt((word >> 8) & 0xF)),
        @as(f32, @floatFromInt((word >> 12) & 0xF)),
        @as(f32, @floatFromInt((word >> 16) & 0xF)),
        @as(f32, @floatFromInt((word >> 20) & 0xF)),
        @as(f32, @floatFromInt((word >> 24) & 0xF)),
        @as(f32, @floatFromInt((word >> 28) & 0xF)),
    };
}

/// Dequantize one MLX affine 4-bit group-32 row (`token`) of width `dims` into `out` (bf16 bits), folding `w_scale`.
pub fn dequantRow(weight: []const u8, scales: []const u8, biases: []const u8, dims: usize, token: usize, w_scale: f32, out: []u16) !void {
    if (dims == 0 or dims % 32 != 0 or out.len != dims) return error.UnexpectedTensor;
    const groups = dims / 32;
    const words = dims / 8;
    const woff = token * words * 4;
    const soff = token * groups * 2;
    if (woff + words * 4 > weight.len or soff + groups * 2 > scales.len or soff + groups * 2 > biases.len) return error.UnexpectedTensor;
    for (0..groups) |g| {
        const scale = f32FromBf16(scales[soff..], g);
        const bias = f32FromBf16(biases[soff..], g);
        const svec: NibV = @splat(scale);
        const bvec: NibV = @splat(bias);
        for (0..4) |i| {
            const word = std.mem.readInt(u32, weight[woff + (g * 4 + i) * 4 ..][0..4], .little);
            const raw = nibbleVec(word) * svec + bvec;
            const dst = g * 32 + i * 8;
            if (w_scale == 1.0) {
                const b8 = toBf16Vec8(raw);
                inline for (0..8) |j| out[dst + j] = b8[j];
            } else {
                inline for (0..8) |j| {
                    const rb = toBf16(raw[j]);
                    out[dst + j] = toBf16(@as(f32, @bitCast(@as(u32, rb) << 16)) * w_scale);
                }
            }
        }
    }
}

/// Eight f32 values rounded to bf16 bits at once: the same arithmetic as `core.bf16_round.bits`, so it is
/// bit-exact (ties to even, NaN stays NaN with the top payload bit, overflow reaches Inf).
pub fn toBf16Vec8(v: @Vector(8, f32)) [8]u16 {
    const u: @Vector(8, u32) = @bitCast(v);
    const rounded = (u +% @as(@Vector(8, u32), @splat(0x7FFF)) +% ((u >> @as(@Vector(8, u32), @splat(16))) & @as(@Vector(8, u32), @splat(1)))) >> @splat(16);
    const nan_val = (u >> @as(@Vector(8, u32), @splat(16))) | @as(@Vector(8, u32), @splat(0x0040));
    const nan_mask = (u & @as(@Vector(8, u32), @splat(0x7FFFFFFF))) > @as(@Vector(8, u32), @splat(0x7F800000));
    const res: @Vector(8, u16) = @truncate(@select(u32, nan_mask, nan_val, rounded));
    var out: [8]u16 = undefined;
    inline for (0..8) |j| out[j] = res[j];
    return out;
}

/// Two rounds going the other way: software-prefetch hint bytes for the locators three reads ahead.
pub fn locateFast(h: Hash, row: i64) !struct { shard: usize, local: usize } {
    return try h.locate(row);
}

pub const Hash = struct {
    n: usize,
    per: usize,
    heads: usize,
    eos: i64,
    dh: usize,
    shards: usize,
    sizes: [max_heads]i64 = undefined,
    offsets: [max_heads]i64 = undefined,
    mult: [max_n]i64 = undefined,
    starts: [max_shards + 1]i64 = undefined,

    pub fn init(args: struct {
        vocab: u64,
        ngram: usize,
        per: usize,
        base: u64,
        divisor: u64,
        shards: usize,
        seed: u64,
        eos: i64,
        ple_dim: usize,
        ple_index: usize,
    }) !Hash {
        if (args.ngram < 2 or args.ngram > max_n or args.per == 0 or args.shards == 0 or args.shards > max_shards) return error.UnexpectedTensor;
        if (args.base < 2 or args.divisor == 0) return error.UnexpectedTensor;
        const heads = (args.ngram - 1) * args.per;
        if (heads > max_heads or args.ple_dim == 0 or args.ple_dim % heads != 0) return error.UnexpectedTensor;
        var h = Hash{ .n = args.ngram, .per = args.per, .heads = heads, .eos = args.eos, .dh = args.ple_dim / heads, .shards = args.shards };
        var total: i64 = 0;
        for (0..heads) |head| {
            const size: i64 = @intCast(nthPrimeAfter(args.base - 1, args.ple_index * heads + head + 1));
            h.sizes[head] = size;
            h.offsets[head] = total;
            total += size;
        }
        const divisor: i64 = @intCast(args.divisor);
        const shard_n: i64 = @intCast(args.shards);
        const padded = divCeil(total, divisor) * divisor;
        const base: i64 = @divFloor(padded, shard_n);
        const extra: usize = @intCast(@mod(padded, shard_n));
        var acc: i64 = 0;
        for (0..args.shards) |i| {
            h.starts[i] = acc;
            acc += base + @as(i64, @intFromBool(i < extra));
        }
        h.starts[args.shards] = acc;
        const half: u64 = @max(1, (((@as(u64, 1) << 63) - 1) / @max(args.vocab, 1)) / 2);
        const seed = args.seed +% prime_step *% @as(u64, @intCast(args.ple_index));
        for (0..args.ngram) |i| {
            const mixed = splitmix64(seed +% golden *% @as(u64, @intCast(i + 1)));
            h.mult[i] = @intCast(2 * (mixed % half) + 1);
        }
        return h;
    }

    pub fn locate(h: Hash, row: i64) !struct { shard: usize, local: usize } {
        if (row < 0 or row >= h.starts[h.shards]) return error.UnexpectedTensor;
        var lo: usize = 0;
        var hi = h.shards;
        while (lo + 1 < hi) {
            const mid = (lo + hi) / 2;
            if (h.starts[mid] <= row) lo = mid else hi = mid;
        }
        return .{ .shard = lo, .local = @intCast(row - h.starts[lo]) };
    }
};

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% mix1;
    v = (v ^ (v >> 27)) *% mix2;
    return v ^ (v >> 31);
}

fn isPrime(value: u64) bool {
    comptime {
        @setEvalBranchQuota(10_000);
    }
    if (value < 2) return false;
    if (value % 2 == 0) return value == 2;
    var d: u64 = 3;
    // Two branches per div pass, so the comptime evaluator stays inside the branch quota.
    while (d <= value / d) : (d += 2) if (value % d == 0) return false;
    return true;
}

fn nthPrimeAfter(start: u64, count: usize) u64 {
    var prime = start;
    for (0..count) |_| {
        prime += 1;
        while (!isPrime(prime)) prime += 1;
    }
    return prime;
}

fn divCeil(a: i64, b: i64) i64 {
    return @divFloor(a + b - 1, b);
}

pub fn lastIds(h: Hash, history: []const i64, token: i64, out: []i64) !void {
    if (history.len != h.n - 1 or out.len != h.heads) return error.UnexpectedTensor;
    var seq: [max_n]i64 = undefined;
    for (history, 0..) |v, i| seq[i] = v;
    seq[history.len] = token;
    const width = h.n;
    var eos_at: [max_n]i64 = undefined;
    for (0..width) |i| eos_at[i] = if (seq[i] == h.eos) @intCast(i) else -1;
    var acc: [max_n]i64 = undefined;
    acc[0] = eos_at[0];
    for (1..width) |i| acc[i] = @max(acc[i - 1], eos_at[i]);
    var before: [max_n]i64 = undefined;
    before[0] = -1;
    for (1..width) |i| before[i] = acc[i - 1];
    var shifted: [max_n]i64 = undefined;
    const pos: i64 = @intCast(width - 1);
    const in_segment = pos - (before[width - 1] + 1);
    for (0..h.n) |shift| {
        const source = pos - @as(i64, @intCast(shift));
        const taken = seq[@intCast(@max(source, 0))];
        const keep = in_segment >= @as(i64, @intCast(shift)) and source >= 0;
        shifted[shift] = if (keep) taken else h.eos;
    }
    var at: usize = 0;
    var ngram: usize = 2;
    while (ngram <= h.n) : (ngram += 1) {
        var mixed = shifted[0] *% h.mult[0];
        for (1..ngram) |p| mixed = mixed ^ (shifted[p] *% h.mult[p]);
        for (0..h.per) |_| {
            out[at] = @mod(mixed, h.sizes[at]) + h.offsets[at];
            at += 1;
        }
    }
}

pub const Open = struct {
    file: core.safetensors.File,
    io: std.Io,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Open {
        return .{ .file = try core.safetensors.File.open(gpa, io, path), .io = io };
    }

    pub fn close(self: *Open) void {
        self.file.close(self.io);
    }

    pub fn tensor(self: *const Open, name: []const u8, dtype: core.safetensors.DType) !Tensor {
        const t = self.file.get(name) orelse return error.MissingTensor;
        if (t.dtype != dtype) return error.UnexpectedTensor;
        return t;
    }
};

fn partNameFor(buf: []u8, shard: usize, nested: bool, part: []const u8, modelopt: bool) ![]const u8 {
    const prefix = if (modelopt) "model.language_model" else "language_model.model";
    return if (nested)
        std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.{s}", .{ prefix, layer, shard, part })
    else
        std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ prefix, layer, shard, part });
}

fn findOpen(opened: []Open, path: []const u8) ?*Open {
    for (opened) |*o| if (std.mem.eql(u8, o.file.path, path)) return o;
    return null;
}

fn readScale(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, name: []const u8) !f32 {
    const file = wm.get(name) orelse return 1.0;
    const path = try std.fs.path.join(gpa, &.{ dir, file.string });
    defer gpa.free(path);
    var opened = try Open.load(gpa, io, path);
    defer opened.close();
    const t = opened.file.get(name) orelse return error.MissingTensor;
    if (t.numel() != 1) return error.UnexpectedTensor;
    return switch (t.dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little)),
        .f64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, t.bytes[0..8], .little)))),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[0..2], .little)) << 16),
        else => error.UnexpectedTensor,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    if (v != .integer or v.integer < 0) return error.UnexpectedTensor;
    return @intCast(v.integer);
}

fn optU64(o: std.json.ObjectMap, name: []const u8, default: u64) !u64 {
    const v = o.get(name) orelse return default;
    if (v == .null) return default;
    return jsonU64(v);
}

pub const NgramSpec = struct {
    vocab: u64,
    ngram: usize,
    per: usize,
    base: u64,
    divisor: u64,
    shards: usize,
    seed: u64,
    eos: i64,
    ple_dim: usize,
    ple_index: usize,
};

pub fn readSpec(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !NgramSpec {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
    const layers = try jsonU64(text.get("num_hidden_layers") orelse return error.MissingTensor);
    if (layers <= layer) return error.UnexpectedTensor;
    const hidden = try jsonU64(text.get("hidden_size") orelse return error.MissingTensor);
    const ids = text.get("ple_layer_ids") orelse return error.MissingTensor;
    if (ids != .array) return error.UnexpectedTensor;
    var seen: [512]bool = @splat(false);
    var ple_index: usize = 0;
    var found = false;
    for (ids.array.items) |item| {
        const id = try jsonU64(item);
        if (id == 0 or id > layers or id > seen.len) return error.UnexpectedTensor;
        if (id == layer + 1) found = true;
        if (!seen[id - 1] and id - 1 < layer) ple_index += 1;
        seen[id - 1] = true;
    }
    if (!found) return error.UnexpectedTensor;
    const eos: i64 = if (text.get("eos_token_id")) |v| blk: {
        if (v == .null) break :blk 0;
        if (v == .array) {
            if (v.array.items.len == 0) return error.UnexpectedTensor;
            break :blk @intCast(try jsonU64(v.array.items[0]));
        }
        break :blk @intCast(try jsonU64(v));
    } else 0;
    return .{
        .vocab = try jsonU64(text.get("vocab_size") orelse return error.MissingTensor),
        .ngram = @intCast(try optU64(text, "ngram_size", 3)),
        .per = @intCast(try optU64(text, "heads_per_ngram", 8)),
        .base = try optU64(text, "ngram_vocab_size_base", 20_000_000),
        .divisor = try optU64(text, "make_ngram_vocab_size_divisible_by", 128),
        .shards = @intCast(try optU64(text, "split_ngram_parts", 128)),
        .seed = try optU64(text, "seed", 1234),
        .eos = eos,
        .ple_dim = @intCast(try optU64(text, "ple_embed_dim", hidden)),
        .ple_index = ple_index,
    };
}

fn hostRamAvailableBytes(io: std.Io, gpa: std.mem.Allocator) u64 {
    if (@import("builtin").os.tag != .linux) return 0;
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/meminfo", gpa, .limited(64 << 10)) catch return 0;
    defer gpa.free(text);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var tok = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            const kb = std.fmt.parseInt(u64, tok.next() orelse return 0, 10) catch return 0;
            return kb * 1024;
        }
    }
    return 0;
}

/// WP-K14f: compute the n-gram IDs for a token run deterministically, without touching history: same IDs as
/// `rows` produces (per-token `lastIds` over the advanced window), so the async worker never mutates `history`
/// and the caller advances it synchronously with the exact same result.
pub fn computeIds(h: Hash, history: []const i64, tokens: []const u32, out_ids: []i64) !void {
    const heads = h.heads;
    const hlen = history.len;
    if (hlen != h.n - 1 or out_ids.len != tokens.len * heads) return error.UnexpectedTensor;
    var win: [max_n]i64 = undefined;
    @memcpy(win[0..hlen], history);
    for (tokens, 0..) |token, t| {
        try lastIds(h, win[0..hlen], @intCast(token), out_ids[t * heads ..][0..heads]);
        for (0..hlen - 1) |i| win[i] = win[i + 1];
        win[hlen - 1] = @intCast(token);
    }
}

/// WP-K14f: same IDs as `rows`, but advances `history` in place exactly as `rows` does (bit-identical):
/// per-token `lastIds` over the rolled window, then the window's tail back into `history`. Lets the
/// worker own its own ids copy while the caller advances shared state with the same result.
pub fn computeIdsAndAdvance(h: Hash, history: []i64, tokens: []const u32, out_ids: []i64) !void {
    const heads = h.heads;
    const hlen = history.len;
    if (hlen != h.n - 1 or out_ids.len != tokens.len * heads) return error.UnexpectedTensor;
    var win: [max_n]i64 = undefined;
    @memcpy(win[0..hlen], history);
    for (tokens, 0..) |token, t| {
        try lastIds(h, win[0..hlen], @intCast(token), out_ids[t * heads ..][0..heads]);
        for (0..hlen - 1) |i| win[i] = win[i + 1];
        win[hlen - 1] = @intCast(token);
    }
    @memcpy(history, win[0..hlen]);
}

pub const Ngram = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    hash: Hash,
    scale: f32,
    files: std.ArrayList(Open) = .empty,
    w: [max_shards][]const u8 = undefined,
    s: [max_shards][]const u8 = undefined,
    b: [max_shards][]const u8 = undefined,
    pool: ?*host_pool.Pool = null,
    warmer: ?std.Thread = null,
    total_bytes: usize = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) !Ngram {
        const cfg = try readSpec(gpa, io, model_dir);
        var g: Ngram = .{
            .gpa = gpa,
            .io = io,
            .hash = try Hash.init(.{
                .vocab = cfg.vocab,
                .ngram = cfg.ngram,
                .per = cfg.per,
                .base = cfg.base,
                .divisor = cfg.divisor,
                .shards = cfg.shards,
                .seed = cfg.seed,
                .eos = cfg.eos,
                .ple_dim = cfg.ple_dim,
                .ple_index = cfg.ple_index,
            }),
            .scale = 1.0,
        };
        errdefer g.deinit();
        const index_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
        defer gpa.free(index_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 26));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        const wm = try core.safetensors.index.weightMap(parsed.value);
        g.scale = try readScale(gpa, io, model_dir, wm, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
        const dh = g.hash.dh;
        var key: [180]u8 = undefined;
        for (0..g.hash.shards) |shard| {
            var nested = false;
            const mapped = if (wm.get(try partNameFor(&key, shard, false, "weight", false))) |v|
                v.string
            else blk: {
                nested = true;
                break :blk (wm.get(try partNameFor(&key, shard, true, "weight", false)) orelse return error.MissingTensor).string;
            };
            const path = try std.fs.path.join(gpa, &.{ model_dir, mapped });
            defer gpa.free(path);
            const file = findOpen(g.files.items, path) orelse file: {
                var o = try Open.load(gpa, io, path);
                errdefer o.close();
                if (@import("builtin").os.tag != .windows) {
                    std.posix.madvise(o.file.map.memory.ptr, o.file.map.memory.len, std.posix.MADV.RANDOM) catch {};
                }
                try g.files.append(gpa, o);
                break :file &g.files.items[g.files.items.len - 1];
            };
            const w = try file.tensor(try partNameFor(&key, shard, nested, "weight", false), .u32);
            const sc = try file.tensor(try partNameFor(&key, shard, nested, "scales", false), .bf16);
            const bias = try file.tensor(try partNameFor(&key, shard, nested, "biases", false), .bf16);
            const expected_rows: usize = @intCast(g.hash.starts[shard + 1] - g.hash.starts[shard]);
            if (!w.is(.u32, &.{ expected_rows, dh / 8 }) or
                !sc.is(.bf16, &.{ expected_rows, dh / 32 }) or
                !bias.is(.bf16, &.{ expected_rows, dh / 32 })) return error.UnexpectedTensor;
            g.w[shard] = w.bytes;
            g.s[shard] = sc.bytes;
            g.b[shard] = bias.bytes;
            g.total_bytes += w.bytes.len + sc.bytes.len + bias.bytes.len;
        }
        g.pool = try host_pool.Pool.create(gpa, io);
        return g;
    }

    pub fn deinit(g: *Ngram) void {
        g.waitWarm();
        if (g.pool) |p| p.destroy();
        for (g.files.items) |*o| o.close();
        g.files.deinit(g.gpa);
    }

    /// Release host mmap files after shards are uploaded to GPU VRAM (keeps `hash`, `scale`, `pool`).
    pub fn releaseHostMmap(g: *Ngram) void {
        g.waitWarm();
        for (g.files.items) |*o| o.close();
        g.files.clearRetainingCapacity();
        for (0..g.hash.shards) |s| {
            g.w[s] = &.{};
            g.s[s] = &.{};
            g.b[s] = &.{};
        }
    }

    pub fn width(g: *const Ngram) usize {
        return g.hash.heads * g.hash.dh;
    }

    /// Warm the n-gram table into host RAM page cache (default on when >= 42 GiB is free, or XPU_FLASHNEXT_WARM=1).
    pub fn warm(g: *Ngram) void {
        if (@import("builtin").os.tag != .linux) return;
        const explicit: ?bool = @import("sys").environment.read(?bool, "XPU_FLASHNEXT_WARM", null) catch null;
        const on = explicit orelse (hostRamAvailableBytes(g.io, g.gpa) >= (42 << 30));
        if (!on) return;
        g.warmer = std.Thread.spawn(.{}, warmMain, .{g.*}) catch null;
    }

    pub fn waitWarm(g: *Ngram) void {
        if (g.warmer) |t| t.join();
        g.warmer = null;
    }

    fn warmMain(g: Ngram) void {
        var bytes: usize = 0;
        for (0..g.hash.shards) |shard| {
            bytes += advise(g.w[shard]) + advise(g.s[shard]) + advise(g.b[shard]);
        }
        std.log.info("flashnext-xpu: {d:.1} GiB PLE n-gram table warmed into host RAM page cache", .{@as(f64, @floatFromInt(bytes)) / (1 << 30)});
    }

    fn advise(bytes: []const u8) usize {
        if (bytes.len == 0) return 0;
        const page = std.heap.pageSize();
        const step = 128 << 10;
        const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
        const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        var at = lo;
        while (at < hi) : (at += step) _ = std.os.linux.madvise(@ptrFromInt(at), @min(step, hi - at), std.os.linux.MADV.WILLNEED);
        return bytes.len;
    }

    pub fn fill(g: *const Ngram, ids: []const i64, out: []u16, lo: usize, hi: usize) !void {
        const dh = g.hash.dh;
        for (lo..hi) |i| {
            const loc = try g.hash.locate(ids[i]);
            // WP-K14f: prefetch the next lookup's first cache lines: the gather walks a 12 GiB
            // random-ish access pattern, and constant-distance hints cut the DRAM miss stalls.
            if (i + pf_dist < hi) {
                const plocs = try g.hash.locate(ids[i + pf_dist]);
                @prefetch(&g.w[plocs.shard][plocs.local * (dh / 8) * 4], .{ .rw = .read, .locality = 0, .cache = .data });
                @prefetch(&g.s[plocs.shard][plocs.local * (dh / 32) * 2], .{ .rw = .read, .locality = 0, .cache = .data });
                @prefetch(&g.b[plocs.shard][plocs.local * (dh / 32) * 2], .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const row = out[i * dh ..][0..dh];
            try dequantRow(g.w[loc.shard], g.s[loc.shard], g.b[loc.shard], dh, loc.local, g.scale, row);
        }
    }

    const Split = struct {
        g: *const Ngram,
        ids: []const i64,
        out: []u16,
        per: usize,

        fn part(ctx: *const anyopaque, i: usize) anyerror!void {
            const s: *const Split = @ptrCast(@alignCast(ctx));
            const lo = @min(s.ids.len, i * s.per);
            try s.g.fill(s.ids, s.out, lo, @min(s.ids.len, lo + s.per));
        }
    };

    pub const exp07_max_entries: usize = 1024;

    const Entry = struct { shard: usize, local: usize, off: usize };

    /// exp07: walk shard range `[s_lo, s_hi)` of shard-sorted `entries`, dequantizing each unique
    /// `(shard, local)` once with `pf_dist` prefetch and memcpy-ing to duplicate destination slots.
    fn walkShards(g: *const Ngram, sorted: []const Entry, bucket: []const usize, out: []u16, s_lo: usize, s_hi: usize) !usize {
        const dh = g.hash.dh;
        const lo = bucket[s_lo];
        const hi = bucket[s_hi];
        var unique: usize = 0;
        var i = lo;
        while (i < hi) {
            const e = sorted[i];
            if (i + pf_dist < hi) {
                const pf = sorted[i + pf_dist];
                @prefetch(&g.w[pf.shard][pf.local * (dh / 8) * 4], .{ .rw = .read, .locality = 0, .cache = .data });
                @prefetch(&g.s[pf.shard][pf.local * (dh / 32) * 2], .{ .rw = .read, .locality = 0, .cache = .data });
                @prefetch(&g.b[pf.shard][pf.local * (dh / 32) * 2], .{ .rw = .read, .locality = 0, .cache = .data });
            }
            const row = out[e.off..][0..dh];
            try dequantRow(g.w[e.shard], g.s[e.shard], g.b[e.shard], dh, e.local, g.scale, row);
            var j = i + 1;
            while (j < hi and sorted[j].shard == e.shard and sorted[j].local == e.local) : (j += 1) {
                @memcpy(out[sorted[j].off..][0..dh], row);
            }
            unique += 1;
            i = j;
        }
        return unique;
    }

    /// exp07: zero-heap shard-sorted deduplicated PLE gather for `ids.len <= exp07_max_entries`
    /// (`R <= 16`, `heads <= 64`). Counting-sorts entries into `128` shard buckets, insertion-sorts
    /// each bucket by `local`, and partitions shard buckets across `g.pool` when `items >= 16`
    /// (`n_threads = min(max_parts, items / 8)`) so duplicates stay within one thread's shard range
    /// while overlapping host-RAM PLE fetches across `R = 2..16`. Returns the unique `(shard, local)` count.
    pub fn fillSortDedup(g: *const Ngram, ids: []const i64, out: []u16) !usize {
        const dh = g.hash.dh;
        const items = ids.len;
        if (out.len < items * dh) return error.UnexpectedTensor;
        if (items > exp07_max_entries) return error.TooManyEntries;
        if (items == 0) return 0;

        var entries: [exp07_max_entries]Entry = undefined;
        var shard_counts: [max_shards]usize = @splat(0);
        for (0..items) |i| {
            const loc = try g.hash.locate(ids[i]);
            entries[i] = .{ .shard = loc.shard, .local = loc.local, .off = i * dh };
            shard_counts[loc.shard] += 1;
        }

        var bucket: [max_shards + 1]usize = undefined;
        var at: usize = 0;
        for (0..max_shards) |s| {
            bucket[s] = at;
            at += shard_counts[s];
        }
        bucket[max_shards] = at;

        var entries_sorted: [exp07_max_entries]Entry = undefined;
        var cursor: [max_shards]usize = @splat(0);
        for (entries[0..items]) |e| {
            const dst = bucket[e.shard] + cursor[e.shard];
            entries_sorted[dst] = e;
            cursor[e.shard] += 1;
        }
        for (0..max_shards) |s| {
            const start = bucket[s];
            const end = bucket[s + 1];
            if (end <= start + 1) continue;
            var i = start + 1;
            while (i < end) : (i += 1) {
                const cur = entries_sorted[i];
                var j = i;
                while (j > start and entries_sorted[j - 1].local > cur.local) : (j -= 1) {
                    entries_sorted[j] = entries_sorted[j - 1];
                }
                entries_sorted[j] = cur;
            }
        }

        const n_threads = @min(host_pool.max_parts, items / 8);
        if (n_threads > 1 and g.pool != null) {
            var bounds: [host_pool.max_parts + 1]usize = undefined;
            bounds[0] = 0;
            var s_cur: usize = 0;
            for (1..n_threads) |t| {
                const target = t * items / n_threads;
                while (s_cur < max_shards and bucket[s_cur] < target) : (s_cur += 1) {}
                bounds[t] = s_cur;
            }
            bounds[n_threads] = max_shards;
            var uniques: [host_pool.max_parts]usize = @splat(0);
            const PoolTask = struct {
                g: *const Ngram,
                sorted: []const Entry,
                bucket: []const usize,
                out: []u16,
                bounds: []const usize,
                uniques: []usize,

                fn part(ctx: *const anyopaque, idx: usize) anyerror!void {
                    const self: *const @This() = @ptrCast(@alignCast(ctx));
                    self.uniques[idx] = try self.g.walkShards(self.sorted, self.bucket, self.out, self.bounds[idx], self.bounds[idx + 1]);
                }
            };
            const task: PoolTask = .{
                .g = g,
                .sorted = entries_sorted[0..items],
                .bucket = &bucket,
                .out = out,
                .bounds = bounds[0 .. n_threads + 1],
                .uniques = uniques[0..n_threads],
            };
            try g.pool.?.run(n_threads, .{ .ctx = &task, .run = PoolTask.part });
            var total_unique: usize = 0;
            for (uniques[0..n_threads]) |u| total_unique += u;
            return total_unique;
        }
        return g.walkShards(entries_sorted[0..items], &bucket, out, 0, max_shards);
    }

    /// Gather `[tokens.len, 2560]` bf16 PLE embeddings from host RAM/mmap and advance `history`.
    pub fn rows(g: *const Ngram, history: []i64, tokens: []const u32, out: []u16) !void {
        const heads = g.hash.heads;
        const w = g.width();
        if (history.len != g.hash.n - 1 or out.len != tokens.len * w) return error.UnexpectedTensor;
        const items = tokens.len * heads;
        var stack_ids: [exp07_max_entries]i64 = undefined;
        const heap_ids: ?[]i64 = if (items <= exp07_max_entries) null else try g.gpa.alloc(i64, items);
        defer if (heap_ids) |buf| g.gpa.free(buf);
        const ids: []i64 = if (heap_ids) |buf| buf else stack_ids[0..items];
        var hist: [max_n]i64 = undefined;
        @memcpy(hist[0..history.len], history);
        for (tokens, 0..) |token, t| {
            try lastIds(g.hash, hist[0..history.len], @intCast(token), ids[t * heads ..][0..heads]);
            for (0..history.len - 1) |i| hist[i] = hist[i + 1];
            hist[history.len - 1] = token;
        }
        if (items <= exp07_max_entries) {
            _ = try g.fillSortDedup(ids, out);
        } else {
            const n_threads = @min(host_pool.max_parts, items / 4);
            if (n_threads <= 1 or g.pool == null) {
                try g.fill(ids, out, 0, items);
            } else {
                const split: Split = .{ .g = g, .ids = ids, .out = out, .per = (items + n_threads - 1) / n_threads };
                try g.pool.?.run(n_threads, .{ .ctx = &split, .run = Split.part });
            }
        }
        @memcpy(history, hist[0..history.len]);
    }

    /// Compute n-gram PLE hash IDs for each tree node along its ancestor chain (falling back to `history`
    /// above root 0) without mutating `history`.
    pub fn treeIds(h: Hash, history: []const i64, tokens: []const u32, parents: []const i8, out_ids: []i64) !void {
        const heads = h.heads;
        const hlen = h.n - 1;
        if (history.len != hlen or parents.len != tokens.len or out_ids.len != tokens.len * heads) {
            return error.UnexpectedTensor;
        }
        var node_hist: [max_n]i64 = undefined;
        for (0..tokens.len) |t| {
            // Walk up `hlen` ancestors from `t`; reverse into `node_hist[0..hlen]`.
            var anc: i8 = parents[t];
            var fill_i: usize = hlen;
            var h_from_end: usize = 0;
            while (fill_i > 0) {
                fill_i -= 1;
                if (anc >= 0) {
                    const a: usize = @intCast(anc);
                    node_hist[fill_i] = @intCast(tokens[a]);
                    anc = parents[a];
                } else {
                    node_hist[fill_i] = history[hlen - 1 - h_from_end];
                    h_from_end += 1;
                }
            }
            try lastIds(h, node_hist[0..hlen], @intCast(tokens[t]), out_ids[t * heads ..][0..heads]);
        }
    }

    /// Gather `[tokens.len, 2560]` bf16 PLE embeddings for a tree without mutating `history`.
    pub fn rowsTree(g: *const Ngram, history: []const i64, tokens: []const u32, parents: []const i8, out: []u16) !void {
        const heads = g.hash.heads;
        const w = g.width();
        if (history.len != g.hash.n - 1 or parents.len != tokens.len or out.len != tokens.len * w) {
            return error.UnexpectedTensor;
        }
        const items = tokens.len * heads;
        var stack_ids: [exp07_max_entries]i64 = undefined;
        const heap_ids: ?[]i64 = if (items <= exp07_max_entries) null else try g.gpa.alloc(i64, items);
        defer if (heap_ids) |buf| g.gpa.free(buf);
        const ids: []i64 = if (heap_ids) |buf| buf else stack_ids[0..items];
        try treeIds(g.hash, history, tokens, parents, ids);
        if (items <= exp07_max_entries) {
            _ = try g.fillSortDedup(ids, out);
            return;
        }
        const n_threads = @min(host_pool.max_parts, items / 4);
        if (n_threads <= 1 or g.pool == null) {
            try g.fill(ids, out, 0, items);
        } else {
            const split: Split = .{ .g = g, .ids = ids, .out = out, .per = (items + n_threads - 1) / n_threads };
            try g.pool.?.run(n_threads, .{ .ctx = &split, .run = Split.part });
        }
    }

    /// WP-K14f: gather host PLE rows for precomputed IDs with caller-supplied scratch (no heap allocation),
    /// matching rows' thread count via the shared pool so a worker's gather runs in parallel.
    pub fn fillIds(g: *const Ngram, ids: []const i64, out: []u16) !void {
        const dh = g.hash.dh;
        if (out.len < ids.len * dh) return error.UnexpectedTensor;
        if (ids.len <= exp07_max_entries) {
            _ = try g.fillSortDedup(ids, out);
            return;
        }
        const n_threads = @min(host_pool.max_parts, ids.len / 4);
        if (n_threads <= 1 or g.pool == null) {
            try g.fill(ids, out, 0, ids.len);
            return;
        }
        const split: Split = .{ .g = g, .ids = ids, .out = out, .per = (ids.len + n_threads - 1) / n_threads };
        try g.pool.?.run(n_threads, .{ .ctx = &split, .run = Split.part });
    }
};
