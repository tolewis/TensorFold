//! TF_DS_LOOP_ADAPTER: a sushi-dsv41-loop-v1 bundle (loop.json, entry.safetensors, core/ and coda/ adapters) on one
//! TP2 rank. Unset: nothing here runs and nothing is allocated (I0). Spec: r2b-v075 wiring spec sections 2.1 to 2.5.
//!
//!   bundle dir/loop.json                  format, core [24, 36), coda [36 .. 39], passes, entry_rank, lora_rank, shas
//!   bundle dir/entry.safetensors          entry.p{q}.{a [2 D, er], b [er, D], gs [hc, D], gm [hc, D]}, q = 1 .. passes-1
//!   bundle dir/{core,coda}/adapter.safetensors + adapter_config.json
//!                                         blocks.L.{attn.linears.{wq_a,wkv,wq_b,wo_a.g0..g7,wo_b},
//!                                         ffn.shared_experts.{w1,w3,w2}}.lora_{a [in, r], b [r, out]}, fp32
//!
//! The load (in this order, each failure a named error): loop.json and both adapter_config.json against the config
//! (error.LoopBundleShape), the three files' sha256 against loop.json's (error.LoopBundleSha), every tensor by name
//! and shape (error.LoopTensor), this rank's slices into one host buffer (wq_b B by columns, wo_a by group, wo_b A by
//! rows, the shared w1 / w3 B by columns and w2 A by rows: the weights' own TP2 split), the decode wo_a A_rot
//! (H_128 diag(1 / suh) A a 128-row block, so o @ A = xh @ A_rot on rot_many's fp16 rows), zero detection (a site
//! with B all 0 is skipped: +0 everywhere; a slot with gs and gm all 0 is one copy of the anchor), then one device
//! piece from the model's arena and the dsv41_loop kernels.
//!
//! v2 (format sushi-dsv41-loop-v2) adds optional tensors, each absent one the v1 behaviour: loop.pass_delta /
//! loop.rem_delta [passes] (per-pass scales), loop.mixer.p{p}.{a [D, r], b [r, D], g [hc, D], dk [hc, D]},
//! blocks.L.ffn.gate.router_lora.{a [D, r], b [r, E]} and blocks.L.ffn.gate.router_bias [passes, E], read from
//! entry.safetensors or gates.safetensors.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const Config = config.Config;
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const loop_kernels = @import("loop_kernels.zig");

/// A load refusal's reason (warn under test: the refusal tests check the error, and a logged err fails a Zig test).
fn logErr(comptime fmt: []const u8, args: anytype) void {
    if (@import("builtin").is_test) std.log.warn(fmt, args) else std.log.err(fmt, args);
}

pub const format_v1 = "sushi-dsv41-loop-v1";
pub const format_v2 = "sushi-dsv41-loop-v2";
pub const core_lo: u16 = 24;
pub const core_hi: u16 = 36;
pub const coda_lo: u16 = 36;
pub const coda_hi: u16 = 40;
/// loop.json "passes" the loader takes (entries 1 .. passes - 1).
pub const max_passes = 4;
pub const max_lora_rank = loop_kernels.max_lora_rank;
pub const max_entry_rank = loop_kernels.max_entry_rank;
/// wo_a groups a rank holds at TP2.
pub const max_local_groups = 4;
/// The 8 sites of a v1 adapter (adapter_config.json "targets", in any order).
pub const v1_targets = [_][]const u8{ "shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b" };

pub const Mode = enum(u32) { full = 0, anchor_only = 1, think_only = 2 };
pub const CdRef = enum(u32) { prev = 0, first = 1 };

/// The switches (spec 4.1), the same on every rank.
pub const Settings = struct {
    dir: []const u8, // TF_DS_LOOP_ADAPTER
    depth: u8 = 2, // TF_DS_LOOP_DEPTH (DESIGN.md DSV41_LOOP_DEPTH=2)
    mode: Mode = .full, // TF_DS_LOOP_MODE
    omega: f32 = 0, // TF_DS_LOOP_CD_OMEGA (0: LoopCD off)
    cd_ref: CdRef = .prev, // TF_DS_LOOP_CD_REF
    scale: ?f32 = null, // TF_DS_LOOP_SCALE; null: adapter_config alpha / rank

    /// The switches from their texts (null: the default); error.BadLoopSetting on any that does not parse.
    pub fn parse(dir: []const u8, depth: ?[]const u8, mode: ?[]const u8, omega: ?[]const u8, cd_ref: ?[]const u8, scale: ?[]const u8) error{BadLoopSetting}!Settings {
        var s: Settings = .{ .dir = dir };
        if (dir.len == 0) return error.BadLoopSetting;
        if (depth) |t| {
            s.depth = std.fmt.parseInt(u8, t, 10) catch return error.BadLoopSetting;
            if (s.depth == 0 or s.depth > max_passes) return error.BadLoopSetting;
        }
        if (mode) |t| s.mode = std.meta.stringToEnum(Mode, t) orelse return error.BadLoopSetting;
        if (omega) |t| s.omega = finite(t) catch return error.BadLoopSetting;
        if (cd_ref) |t| s.cd_ref = std.meta.stringToEnum(CdRef, t) orelse return error.BadLoopSetting;
        if (scale) |t| s.scale = finite(t) catch return error.BadLoopSetting;
        return s;
    }

    fn finite(t: []const u8) !f32 {
        const v = try std.fmt.parseFloat(f32, t);
        if (!std.math.isFinite(v)) return error.NotFinite;
        return v;
    }

    /// TF_DS_LOOP_ADAPTER and the other TF_DS_LOOP_* variables; null when the adapter is unset or empty.
    pub fn fromEnv() error{BadLoopSetting}!?Settings {
        const dir = env("TF_DS_LOOP_ADAPTER") orelse return null;
        if (dir.len == 0) return null;
        return try parse(dir, env("TF_DS_LOOP_DEPTH"), env("TF_DS_LOOP_MODE"), env("TF_DS_LOOP_CD_OMEGA"), env("TF_DS_LOOP_CD_REF"), env("TF_DS_LOOP_SCALE"));
    }

    fn env(name: [:0]const u8) ?[]const u8 {
        const v = std.c.getenv(name) orelse return null;
        return std.mem.span(v);
    }
};

/// One site of one layer, this rank's part, fp32 on the device. a: A [k, r] row-major; b: B [r, n] (row stride ldb);
/// a_rot: the decode wo_a's A_rot [k, r] (0 elsewhere). zero: B all 0 in the bundle (the site is skipped).
pub const Lora = struct {
    a: u64 = 0,
    b: u64 = 0,
    a_rot: u64 = 0,
    k: u32 = 0,
    n: u32 = 0,
    r: u32 = 0,
    ldb: u32 = 0,
    zero: bool = false,

    /// The site as loop_kernels.loraAdd takes it, on plain inputs.
    pub fn site(l: Lora) loop_kernels.Site {
        return .{ .a = l.a, .b = l.b, .k = l.k, .n = l.n, .r = l.r, .ldb = l.ldb };
    }

    /// The decode wo_a site on rot_many's rotated fp16 rows (A_rot in place of A).
    pub fn siteRot(l: Lora) loop_kernels.Site {
        return .{ .a = l.a_rot, .b = l.b, .k = l.k, .n = l.n, .r = l.r, .ldb = l.ldb };
    }
};

pub const LayerLoras = struct {
    wq_a: Lora,
    wkv: Lora,
    wq_b: Lora,
    wo_a: [max_local_groups]Lora, // this rank's groups rank * groups .. + groups
    groups: u32,
    wo_b: Lora,
    sh_w1: Lora,
    sh_w3: Lora,
    sh_w2: Lora,
    shared_zero: bool, // sh_w1, sh_w3 and sh_w2 all zero: no mask_slot, no separate shared path (G0 bit-exact)
    // v2 hooks: null in v1
    router: ?Lora = null, // router_lora A [D, r] B [r, E], replicated
    router_bias: ?u64 = null, // fp32 [passes, E]: gate_b + router_bias[p] a pass (route()'s bias on pass p)
};

/// One entry slot (p1, p2, ...): A fp32 [2 D, r] (a_na: its anchor half, rows D .. 2 D), B [r, D], gs / gm [hc, D].
pub const Entry = struct {
    a: u64 = 0,
    b: u64 = 0,
    gm: u64 = 0,
    gs: u64 = 0,
    a_na: u64 = 0,
    r: u32 = 0,
    zero: bool = false, // gs and gm all 0: the anchor bitwise (one copy)
    zero_anchor: bool = false, // gm all 0: anchor_only's entry is the anchor (math_ops.anchor_only)

    pub fn args(e: Entry, mode: Mode) loop_kernels.EntryArgs {
        return .{ .a = e.a, .b = e.b, .gs = e.gs, .gm = e.gm, .r = e.r, .zero = if (mode == .anchor_only) e.zero_anchor else e.zero };
    }
};

/// The v2 cross-pass mixer of pass p: A [D, r], B [r, D], g / dk [hc, D].
pub const Mixer = struct {
    a: u64 = 0,
    b: u64 = 0,
    g: u64 = 0,
    dk: u64 = 0,
    r: u32 = 0,
    zero: bool = false, // g and dk all 0: x unchanged (the launch skipped, G0 bit-exact)

    pub fn args(m: Mixer) loop_kernels.MixerArgs {
        return .{ .a = m.a, .b = m.b, .g = m.g, .dk = m.dk, .r = m.r };
    }
};

pub const Loop = struct {
    s: Settings,
    passes: u8, // loop.json "passes"
    core_lo: u16 = core_lo,
    core_hi: u16 = core_hi,
    coda_lo: u16 = coda_lo,
    coda_hi: u16 = coda_hi,
    rank: u16, // entry_rank
    lora_r: u16,
    scale: f32, // the resolved scale: TF_DS_LOOP_SCALE or alpha / rank
    control: bool = false, // loop.json control: the coda LoRA on at T = 1 too
    v2: bool = false,
    layers: [40]?LayerLoras = @splat(null), // set for 24 .. 39
    entry: [max_passes - 1]Entry = @splat(.{}), // slot q - 1 for entry.p{q}
    shared: [40]?weights.SharedLinears = @splat(null), // the separate shared path's linears, 24 .. 39 (2.1.5)
    pass_delta: [max_passes]f32 = @splat(0), // v2
    rem_delta: [max_passes]f32 = @splat(0), // v2
    mixer: [max_passes]?Mixer = @splat(null), // v2: mixer[p] at the entry of pass p
    sha32: u32, // the handshake word: the first 4 bytes of sha256(entry_sha ‖ core_sha ‖ coda_sha), big-endian
    mod: cuda.Module,
    k: loop_kernels.Kernels,
    bytes: usize, // device bytes of the adapter's tensors (one arena piece)

    /// Entry slot of pass p >= 1: min(p, passes - 1) (DESIGN's clamp), as an index into `entry`.
    pub fn slot(lp: *const Loop, p: usize) usize {
        return @min(p, lp.passes - 1) - 1;
    }

    pub fn entryFor(lp: *const Loop, p: usize) Entry {
        return lp.entry[lp.slot(p)];
    }

    /// The LoRA scale of pass p in a round of T passes: scale (1 + pass_delta[p] + rem_delta[T - 1 - p]) (v1: scale).
    pub fn passScale(lp: *const Loop, t: usize, p: usize) f32 {
        return passScaleOf(lp.scale, lp.pass_delta, lp.rem_delta, t, p);
    }

    /// Whether layer li's LoRA sites run on pass `pass` of a round of T passes: the core on passes >= 1 (anchor
    /// only: its one pass), the coda when T > 1 (anchor only and control: always).
    pub fn on(lp: *const Loop, li: usize, pass: usize, t: usize) bool {
        return onRule(lp.s.mode, lp.control, li, pass, t);
    }

    pub fn deinit(lp: *Loop, gpa: std.mem.Allocator) void {
        lp.mod.unload();
        gpa.destroy(lp);
    }
};

pub fn passScaleOf(scale: f32, pd: [max_passes]f32, rd: [max_passes]f32, t: usize, p: usize) f32 {
    if (t == 0 or p >= t or t > max_passes) return scale;
    return scale * (1 + pd[p] + rd[t - 1 - p]);
}

pub fn onRule(mode: Mode, control: bool, li: usize, pass: usize, t: usize) bool {
    const ao = mode == .anchor_only;
    if (li >= core_lo and li < core_hi) return pass >= 1 or ao;
    if (li >= coda_lo and li < coda_hi) return t > 1 or ao or control;
    return false;
}

// ---- safetensors ---------------------------------------------------------------------------------------------------

pub const Tensor = struct { dtype: []const u8, shape: [4]usize = @splat(0), rank: usize = 0, begin: usize, end: usize };

/// A safetensors file in memory: an 8-byte little-endian header length, the JSON header, then the data.
pub const Safetensors = struct {
    data: []const u8,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,

    /// `a` keeps the names (an arena: nothing here frees); `bytes` must outlive the result.
    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Safetensors {
        if (bytes.len < 8) return error.LoopTensor;
        const n = std.mem.readInt(u64, bytes[0..8], .little);
        if (n > bytes.len - 8) return error.LoopTensor;
        const head = bytes[8..][0..@intCast(n)];
        var st: Safetensors = .{ .data = bytes[8 + head.len ..] };
        const h = std.json.parseFromSliceLeaky(std.json.Value, a, head, .{}) catch return error.LoopTensor;
        if (h != .object) return error.LoopTensor;
        var it = h.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            const v = kv.value_ptr.*;
            if (v != .object) return error.LoopTensor;
            const dt = v.object.get("dtype") orelse return error.LoopTensor;
            const shape = v.object.get("shape") orelse return error.LoopTensor;
            const offs = v.object.get("data_offsets") orelse return error.LoopTensor;
            if (dt != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.LoopTensor;
            if (shape.array.items.len > 4) return error.LoopTensor;
            var t: Tensor = .{ .dtype = dt.string, .rank = shape.array.items.len, .begin = 0, .end = 0 };
            for (shape.array.items, 0..) |x, i| {
                if (x != .integer or x.integer < 0) return error.LoopTensor;
                t.shape[i] = @intCast(x.integer);
            }
            for (offs.array.items) |x| if (x != .integer or x.integer < 0) return error.LoopTensor;
            t.begin = @intCast(offs.array.items[0].integer);
            t.end = @intCast(offs.array.items[1].integer);
            if (t.begin > t.end or t.end > st.data.len) return error.LoopTensor;
            try st.map.put(a, kv.key_ptr.*, t);
        }
        return st;
    }

    pub fn count(st: *const Safetensors) usize {
        return st.map.count();
    }

    pub fn has(st: *const Safetensors, key: []const u8) bool {
        return st.map.contains(key);
    }

    /// The little-endian f32 bytes of `key`, which must be F32 of exactly `shape` (error.LoopTensor, logged).
    pub fn f32s(st: *const Safetensors, key: []const u8, shape: []const usize) ![]const u8 {
        const t = st.map.get(key) orelse {
            logErr("loop bundle: no tensor {s}", .{key});
            return error.LoopTensor;
        };
        var ok = std.mem.eql(u8, t.dtype, "F32") and t.rank == shape.len;
        var elems: usize = 1;
        if (ok) for (shape, 0..) |s, i| {
            ok = ok and t.shape[i] == s;
            elems *= s;
        };
        if (!ok or t.end - t.begin != elems * 4) {
            logErr("loop bundle: {s} is {s} {any}, not F32 {any}", .{ key, t.dtype, t.shape[0..t.rank], shape });
            return error.LoopTensor;
        }
        return st.data[t.begin..t.end];
    }

    /// The rows of an optional tensor's first dimension (null when absent).
    pub fn dims(st: *const Safetensors, key: []const u8) ?Tensor {
        return st.map.get(key);
    }
};

fn at(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

fn allZero(bytes: []const u8) bool {
    for (0..bytes.len / 4) |i| if (at(bytes, i) != 0) return false;
    return true;
}

// ---- loop.json and adapter_config.json -----------------------------------------------------------------------------

pub const Meta = struct {
    v2: bool,
    passes: u8,
    entry_rank: u32,
    lora_rank: u32,
    lora_scale: f32,
    control: bool,
    entry_sha: [32]u8,
    core_sha: [32]u8,
    coda_sha: [32]u8,
    gates_sha: ?[32]u8 = null,
};

fn shapeErr(comptime fmt: []const u8, args: anytype) error{LoopBundleShape} {
    logErr("loop bundle: " ++ fmt, args);
    return error.LoopBundleShape;
}

fn get(o: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return o.get(key) orelse shapeErr("no \"{s}\"", .{key});
}

fn uint(o: std.json.ObjectMap, key: []const u8) !u64 {
    const v = try get(o, key);
    if (v != .integer or v.integer < 0) return shapeErr("\"{s}\" is not a count", .{key});
    return @intCast(v.integer);
}

fn num(o: std.json.ObjectMap, key: []const u8) !f64 {
    return switch (try get(o, key)) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => shapeErr("\"{s}\" is not a number", .{key}),
    };
}

fn str(o: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = try get(o, key);
    if (v != .string) return shapeErr("\"{s}\" is not a string", .{key});
    return v.string;
}

fn sha(o: std.json.ObjectMap, key: []const u8) ![32]u8 {
    const t = try str(o, key);
    var out: [32]u8 = undefined;
    if (t.len != 64) return shapeErr("\"{s}\" is not a sha256", .{key});
    _ = std.fmt.hexToBytes(&out, t) catch return shapeErr("\"{s}\" is not a sha256", .{key});
    return out;
}

/// The layer list [lo, hi) exactly, in order.
fn layerList(v: std.json.Value, lo: usize, hi: usize) bool {
    if (v != .array or v.array.items.len != hi - lo) return false;
    for (v.array.items, lo..) |x, want| if (x != .integer or x.integer != @as(i64, @intCast(want))) return false;
    return true;
}

/// The 8 v1 sites, each once, in any order.
fn targetsOk(v: std.json.Value) bool {
    if (v != .array or v.array.items.len != v1_targets.len) return false;
    for (v1_targets) |t| {
        var n: usize = 0;
        for (v.array.items) |x| {
            if (x != .string) return false;
            if (std.mem.eql(u8, x.string, t)) n += 1;
        }
        if (n != 1) return false;
    }
    return true;
}

/// loop.json against the config: the format, hidden, hc, the core [24, 36), the coda [36 .. 39], the passes.
pub fn parseMeta(a: std.mem.Allocator, text: []const u8, c: Config) !Meta {
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return shapeErr("loop.json is not JSON", .{});
    if (h != .object) return shapeErr("loop.json is not an object", .{});
    const o = h.object;
    const format = try str(o, "format");
    const v2 = std.mem.eql(u8, format, format_v2);
    if (!v2 and !std.mem.eql(u8, format, format_v1)) return shapeErr("format {s}, not {s} or {s}", .{ format, format_v1, format_v2 });
    if (try uint(o, "hidden") != c.hidden or try uint(o, "hc_mult") != c.hc) return shapeErr("hidden / hc_mult differ from the checkpoint's {d} / {d}", .{ c.hidden, c.hc });
    // core is the half-open pair [24, 36]; coda the list 36 .. 39
    const cv = try get(o, "core");
    const core_ok = cv == .array and cv.array.items.len == 2 and cv.array.items[0] == .integer and cv.array.items[1] == .integer and
        cv.array.items[0].integer == core_lo and cv.array.items[1].integer == core_hi;
    if (!core_ok) return shapeErr("core is not [{d}, {d}]", .{ core_lo, core_hi });
    if (!layerList(try get(o, "coda"), coda_lo, coda_hi)) return shapeErr("coda is not [{d} .. {d}]", .{ coda_lo, coda_hi - 1 });
    const passes = try uint(o, "passes");
    if (passes < 2 or passes > max_passes) return shapeErr("passes {d} is not 2 .. {d}", .{ passes, max_passes });
    const er = try uint(o, "entry_rank");
    if (er == 0 or er > max_entry_rank) return shapeErr("entry_rank {d} is not 1 .. {d}", .{ er, max_entry_rank });
    const lr = try uint(o, "lora_rank");
    if (lr == 0 or lr > max_lora_rank) return shapeErr("lora_rank {d} is not 1 .. {d}", .{ lr, max_lora_rank });
    const control = if (o.get("control")) |v| v == .bool and v.bool else false;
    const ads = try get(o, "adapters");
    if (ads != .object) return shapeErr("\"adapters\" is not an object", .{});
    const core = try get(ads.object, "core");
    const coda = try get(ads.object, "coda");
    if (core != .object or coda != .object) return shapeErr("adapters.core / coda are not objects", .{});
    if (!layerList(try get(core.object, "layers"), core_lo, core_hi)) return shapeErr("adapters.core.layers is not {d} .. {d}", .{ core_lo, core_hi - 1 });
    if (!layerList(try get(coda.object, "layers"), coda_lo, coda_hi)) return shapeErr("adapters.coda.layers is not {d} .. {d}", .{ coda_lo, coda_hi - 1 });
    if (!targetsOk(try get(core.object, "targets")) or !targetsOk(try get(coda.object, "targets"))) return shapeErr("adapter targets are not the 8 v1 sites", .{});
    var m: Meta = .{
        .v2 = v2,
        .passes = @intCast(passes),
        .entry_rank = @intCast(er),
        .lora_rank = @intCast(lr),
        .lora_scale = @floatCast(try num(o, "lora_scale")),
        .control = control,
        .entry_sha = try sha(o, "entry_sha256"),
        .core_sha = try sha(core.object, "adapter_sha256"),
        .coda_sha = try sha(coda.object, "adapter_sha256"),
    };
    if (o.get("gates_sha256") != null) m.gates_sha = try sha(o, "gates_sha256");
    return m;
}

/// An adapter_config.json: rank, alpha / rank, the layers, the 8 sites, 8 wo_a groups and its sha. Returns alpha / rank.
pub fn parseAdapterConfig(a: std.mem.Allocator, text: []const u8, lo: usize, hi: usize, rank: u32, file_sha: [32]u8) !f32 {
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return shapeErr("adapter_config.json is not JSON", .{});
    if (h != .object) return shapeErr("adapter_config.json is not an object", .{});
    const o = h.object;
    const r = try uint(o, "rank");
    if (r != rank) return shapeErr("adapter rank {d} is not loop.json's lora_rank {d}", .{ r, rank });
    if (!layerList(try get(o, "adapter_layers"), lo, hi)) return shapeErr("adapter_layers is not {d} .. {d}", .{ lo, hi - 1 });
    if (!targetsOk(try get(o, "targets"))) return shapeErr("adapter targets are not the 8 v1 sites", .{});
    if (try uint(o, "wo_a_groups") != 8) return shapeErr("wo_a_groups is not 8", .{});
    if (o.get("adapter_sha256") != null and !std.mem.eql(u8, &(try sha(o, "adapter_sha256")), &file_sha)) {
        logErr("loop bundle: adapter_config.json's adapter_sha256 is not its adapter.safetensors'", .{});
        return error.LoopBundleSha;
    }
    const alpha = try num(o, "alpha");
    return @floatCast(alpha / @as(f64, @floatFromInt(r)));
}

// ---- the bundle in host memory -------------------------------------------------------------------------------------

pub const Bundle = struct {
    arena: std.heap.ArenaAllocator,
    meta: Meta,
    alpha_scale: f32, // alpha / rank (both adapters agree)
    entry: Safetensors,
    core: Safetensors,
    coda: Safetensors,
    gates: ?Safetensors = null, // v2's gates.safetensors when present
    sha: [3][32]u8, // entry, core, coda as measured
    sha32: u32,

    pub fn deinit(b: *Bundle) void {
        b.arena.deinit();
        b.* = undefined;
    }

    /// The adapter file of layer li (core 24 .. 35, coda 36 .. 39).
    pub fn adapterOf(b: *const Bundle, li: usize) *const Safetensors {
        return if (li < core_hi) &b.core else &b.coda;
    }

    /// An optional v2 tensor: entry.safetensors first, then gates.safetensors.
    fn optional(b: *const Bundle, key: []const u8) ?*const Safetensors {
        if (b.entry.has(key)) return &b.entry;
        if (b.gates) |*g| if (g.has(key)) return g;
        return null;
    }
};

pub fn sha32Of(entry_sha: [32]u8, core_sha: [32]u8, coda_sha: [32]u8) u32 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&entry_sha);
    h.update(&core_sha);
    h.update(&coda_sha);
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.mem.readInt(u32, out[0..4], .big);
}

fn checkSha(what: []const u8, got: [32]u8, want: [32]u8) !void {
    if (std.mem.eql(u8, &got, &want)) return;
    logErr("loop bundle: {s} has sha256 {s}, loop.json says {s}", .{ what, &std.fmt.bytesToHex(got, .lower), &std.fmt.bytesToHex(want, .lower) });
    return error.LoopBundleSha;
}

/// Reads and checks the bundle at `dir` (steps 1 to 4): the files stay in the bundle's arena (about 140 MB).
pub fn readBundle(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: Config) !Bundle {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const read = struct {
        fn f(al: std.mem.Allocator, i: std.Io, d: []const u8, name: []const u8) ![]u8 {
            const path = try std.fs.path.join(al, &.{ d, name });
            return std.Io.Dir.cwd().readFileAlloc(i, path, al, .limited(1 << 31)) catch |e| {
                logErr("loop bundle: cannot read {s} ({t})", .{ path, e });
                return e;
            };
        }
    }.f;
    _ = cwd;
    const meta = try parseMeta(a, try read(a, io, dir, "loop.json"), c);
    const files = [3][]const u8{ "entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors" };
    var bytes: [3][]u8 = undefined;
    var shas: [3][32]u8 = undefined;
    for (files, 0..) |name, i| {
        bytes[i] = try read(a, io, dir, name);
        std.crypto.hash.sha2.Sha256.hash(bytes[i], &shas[i], .{});
    }
    try checkSha("entry.safetensors", shas[0], meta.entry_sha);
    try checkSha("core/adapter.safetensors", shas[1], meta.core_sha);
    try checkSha("coda/adapter.safetensors", shas[2], meta.coda_sha);
    const s_core = try parseAdapterConfig(a, try read(a, io, dir, "core/adapter_config.json"), core_lo, core_hi, meta.lora_rank, shas[1]);
    const s_coda = try parseAdapterConfig(a, try read(a, io, dir, "coda/adapter_config.json"), coda_lo, coda_hi, meta.lora_rank, shas[2]);
    if (s_core != s_coda) return shapeErr("core alpha / rank {d} differs from coda's {d}", .{ s_core, s_coda });
    var b: Bundle = .{
        .arena = undefined,
        .meta = meta,
        .alpha_scale = s_core,
        .entry = try Safetensors.parse(a, bytes[0]),
        .core = try Safetensors.parse(a, bytes[1]),
        .coda = try Safetensors.parse(a, bytes[2]),
        .sha = shas,
        .sha32 = sha32Of(shas[0], shas[1], shas[2]),
    };
    if (meta.v2) {
        const path = try std.fs.path.join(a, &.{ dir, "gates.safetensors" });
        if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 31))) |g| {
            var gs: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(g, &gs, .{});
            if (meta.gates_sha) |want| try checkSha("gates.safetensors", gs, want);
            b.gates = try Safetensors.parse(a, g);
        } else |e| if (e != error.FileNotFound) return e;
    }
    b.arena = arena;
    return b;
}

// ---- this rank's tensors in one host buffer ------------------------------------------------------------------------

/// fp32 pieces, each 256-byte aligned; offsets in floats (never 0: the first 64 floats are a guard, so 0 means none).
const Builder = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(f32) = .empty,
    floats: usize = 0, // the pieces' floats without padding

    fn init(gpa: std.mem.Allocator) !Builder {
        var b: Builder = .{ .gpa = gpa };
        try b.buf.appendNTimes(gpa, 0, 64);
        return b;
    }

    fn piece(b: *Builder, n: usize) !u64 {
        const at_ = std.mem.alignForward(usize, b.buf.items.len, 64);
        try b.buf.appendNTimes(b.gpa, 0, at_ + n - b.buf.items.len);
        b.floats += n;
        return at_;
    }

    fn slice(b: *Builder, off: u64, n: usize) []f32 {
        return b.buf.items[@intCast(off)..][0..n];
    }

    /// The f32 bytes' [r0, r1) rows and [c0, c1) columns of a row-major [*, cols] tensor, as a new piece.
    fn copy(b: *Builder, src: []const u8, cols: usize, r0: usize, r1: usize, c0: usize, c1: usize) !u64 {
        const w = c1 - c0;
        const off = try b.piece((r1 - r0) * w);
        const dst = b.slice(off, (r1 - r0) * w);
        for (r0..r1) |r| for (c0..c1) |cc| {
            dst[(r - r0) * w + cc - c0] = at(src, r * cols + cc);
        };
        return off;
    }
};

/// A_rot [k, r] = H_128 diag(1 / suh) A a 128-row block (H the Sylvester Hadamard / sqrt(128)), in f64, rounded to
/// f32 once. error.LoopSuhZero on a zero sign.
pub fn aRot(dst: []f32, A: []const f32, suh: []const f16, k: usize, r: usize) !void {
    if (k % 128 != 0 or suh.len != k or A.len != k * r or dst.len != k * r) return error.LoopShape;
    for (suh) |s| if (@as(f32, @floatCast(s)) == 0) return error.LoopSuhZero;
    var v: [128]f64 = undefined;
    const scale = 1.0 / @sqrt(128.0);
    for (0..k / 128) |blk| for (0..r) |j| {
        for (0..128) |i| v[i] = @as(f64, A[(blk * 128 + i) * r + j]) / @as(f64, @floatCast(suh[blk * 128 + i]));
        fwht(&v);
        for (0..128) |i| dst[(blk * 128 + i) * r + j] = @floatCast(v[i] * scale);
    };
}

/// Unnormalized Walsh-Hadamard transform in natural (Sylvester) order: y[i] = sum_k (-1)^popcount(i & k) x[k].
fn fwht(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * h) for (i..i + h) |j| {
            const x = v[j];
            const y = v[j + h];
            v[j] = x + y;
            v[j + h] = x - y;
        };
    }
}

/// This rank's tensors staged in host memory: pointers in the structs are float offsets into `buf` (load() rebases
/// them onto the device piece).
pub const Staged = struct {
    buf: []f32,
    floats: usize,
    layers: [40]?LayerLoras = @splat(null),
    entry: [max_passes - 1]Entry = @splat(.{}),
    mixer: [max_passes]?Mixer = @splat(null),
    pass_delta: [max_passes]f32 = @splat(0),
    rem_delta: [max_passes]f32 = @splat(0),

    pub fn deinit(s: *Staged, gpa: std.mem.Allocator) void {
        gpa.free(s.buf);
        s.* = undefined;
    }

    pub fn floatsAt(s: *const Staged, off: u64, n: usize) []const f32 {
        return s.buf[@intCast(off)..][0..n];
    }
};

/// The sites' (A rows, B columns) and their slices on rank `rk` of `world` (spec 2.1's table; null: all).
const SiteShape = struct { name: []const u8, k: usize, n: usize, a_rows: ?[2]usize = null, b_cols: ?[2]usize = null };

fn stageSite(bd: *Builder, st: *const Safetensors, li: usize, sh: SiteShape, r: usize) !Lora {
    var kb: [160]u8 = undefined;
    const ka = try std.fmt.bufPrint(&kb, "blocks.{d}.{s}.lora_a", .{ li, sh.name });
    const A = try st.f32s(ka, &.{ sh.k, r });
    var kb2: [160]u8 = undefined;
    const kbn = try std.fmt.bufPrint(&kb2, "blocks.{d}.{s}.lora_b", .{ li, sh.name });
    const B = try st.f32s(kbn, &.{ r, sh.n });
    const ar = sh.a_rows orelse [2]usize{ 0, sh.k };
    const bc = sh.b_cols orelse [2]usize{ 0, sh.n };
    const nl = bc[1] - bc[0];
    return .{
        .a = try bd.copy(A, r, ar[0], ar[1], 0, r),
        .b = try bd.copy(B, sh.n, 0, r, bc[0], bc[1]),
        .k = @intCast(ar[1] - ar[0]),
        .n = @intCast(nl),
        .r = @intCast(r),
        .ldb = @intCast(nl),
        .zero = allZero(B),
    };
}

/// Steps 5, 6 and 8 on the host: this rank's slices, the decode wo_a A_rot from each local group's suh
/// (suh[li - 24][g], fp16 [4096]), the entry slots and the v2 tensors.
pub fn stage(gpa: std.mem.Allocator, b: *const Bundle, c: Config, rank: u32, world: u32, suh: []const [max_local_groups][]const f16) !Staged {
    if (world == 0 or rank >= world or c.o_groups % world != 0 or c.o_groups / world > max_local_groups or c.heads % world != 0 or c.expert_width % world != 0)
        return error.LoopNeedsTP2;
    if (suh.len != coda_hi - core_lo) return error.LoopShape;
    var bd = try Builder.init(gpa);
    errdefer bd.buf.deinit(gpa);
    var out: Staged = .{ .buf = &.{}, .floats = 0 };
    const r: usize = b.meta.lora_rank;
    const D = c.hidden;
    const gl = c.o_groups / world;
    const hq = c.heads / world * c.head_dim; // wq_b's columns a rank
    const gk = c.heads / c.o_groups * c.head_dim; // wo_a's input a group (4096)
    const ow = c.expert_width / world; // the shared expert's intermediate a rank
    const rk: usize = rank;
    // the entry slots first (replicated)
    const er: usize = b.meta.entry_rank;
    for (1..b.meta.passes) |q| {
        var nb: [4][64]u8 = undefined;
        const ea = try b.entry.f32s(try std.fmt.bufPrint(&nb[0], "entry.p{d}.a", .{q}), &.{ 2 * D, er });
        const eb = try b.entry.f32s(try std.fmt.bufPrint(&nb[1], "entry.p{d}.b", .{q}), &.{ er, D });
        const gs = try b.entry.f32s(try std.fmt.bufPrint(&nb[2], "entry.p{d}.gs", .{q}), &.{ c.hc, D });
        const gm = try b.entry.f32s(try std.fmt.bufPrint(&nb[3], "entry.p{d}.gm", .{q}), &.{ c.hc, D });
        const a_off = try bd.copy(ea, er, 0, 2 * D, 0, er);
        out.entry[q - 1] = .{
            .a = a_off,
            .b = try bd.copy(eb, D, 0, er, 0, D),
            .gs = try bd.copy(gs, D, 0, c.hc, 0, D),
            .gm = try bd.copy(gm, D, 0, c.hc, 0, D),
            .a_na = a_off + D * er,
            .r = @intCast(er),
            .zero = allZero(gs) and allZero(gm),
            .zero_anchor = allZero(gm),
        };
    }
    for (core_lo..coda_hi) |li| {
        const st = b.adapterOf(li);
        var lay: LayerLoras = undefined;
        lay.wq_a = try stageSite(&bd, st, li, .{ .name = "attn.linears.wq_a", .k = D, .n = c.q_lora }, r);
        lay.wkv = try stageSite(&bd, st, li, .{ .name = "attn.linears.wkv", .k = D, .n = c.head_dim }, r);
        lay.wq_b = try stageSite(&bd, st, li, .{ .name = "attn.linears.wq_b", .k = c.q_lora, .n = c.heads * c.head_dim, .b_cols = .{ rk * hq, (rk + 1) * hq } }, r);
        lay.groups = @intCast(gl);
        lay.wo_a = @splat(.{});
        for (0..gl) |g| {
            var nb: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "attn.linears.wo_a.g{d}", .{rk * gl + g});
            var l = try stageSite(&bd, st, li, .{ .name = name, .k = gk, .n = c.o_lora }, r);
            const sg = suh[li - core_lo][g];
            if (sg.len != gk) return error.LoopShape;
            l.a_rot = try bd.piece(gk * r);
            try aRot(bd.slice(l.a_rot, gk * r), bd.slice(l.a, gk * r), sg, gk, r);
            lay.wo_a[g] = l;
        }
        lay.wo_b = try stageSite(&bd, st, li, .{ .name = "attn.linears.wo_b", .k = c.o_groups * c.o_lora, .n = D, .a_rows = .{ rk * gl * c.o_lora, (rk + 1) * gl * c.o_lora } }, r);
        lay.sh_w1 = try stageSite(&bd, st, li, .{ .name = "ffn.shared_experts.w1", .k = D, .n = c.expert_width, .b_cols = .{ rk * ow, (rk + 1) * ow } }, r);
        lay.sh_w3 = try stageSite(&bd, st, li, .{ .name = "ffn.shared_experts.w3", .k = D, .n = c.expert_width, .b_cols = .{ rk * ow, (rk + 1) * ow } }, r);
        lay.sh_w2 = try stageSite(&bd, st, li, .{ .name = "ffn.shared_experts.w2", .k = c.expert_width, .n = D, .a_rows = .{ rk * ow, (rk + 1) * ow } }, r);
        lay.shared_zero = lay.sh_w1.zero and lay.sh_w3.zero and lay.sh_w2.zero;
        lay.router = null;
        lay.router_bias = null;
        if (b.meta.v2) {
            var nb: [3][96]u8 = undefined;
            const ka = try std.fmt.bufPrint(&nb[0], "blocks.{d}.ffn.gate.router_lora.a", .{li});
            const kbk = try std.fmt.bufPrint(&nb[1], "blocks.{d}.ffn.gate.router_lora.b", .{li});
            if (st.dims(ka)) |t| {
                const rr = t.shape[1];
                if (t.rank != 2 or rr == 0 or rr > max_lora_rank) return error.LoopTensor;
                const A = try st.f32s(ka, &.{ D, rr });
                const B = try st.f32s(kbk, &.{ rr, c.experts });
                lay.router = .{ .a = try bd.copy(A, rr, 0, D, 0, rr), .b = try bd.copy(B, c.experts, 0, rr, 0, c.experts), .k = @intCast(D), .n = @intCast(c.experts), .r = @intCast(rr), .ldb = @intCast(c.experts), .zero = allZero(B) };
            }
            const kbias = try std.fmt.bufPrint(&nb[2], "blocks.{d}.ffn.gate.router_bias", .{li});
            if (st.has(kbias)) {
                const bias = try st.f32s(kbias, &.{ b.meta.passes, c.experts });
                // (all zero: gate_b itself, no pointer swap: G0 bit-exact)
                if (!allZero(bias)) lay.router_bias = try bd.copy(bias, c.experts, 0, b.meta.passes, 0, c.experts); // load() adds gate_b
            }
        }
        out.layers[li] = lay;
    }
    if (b.meta.v2) {
        const P = b.meta.passes;
        for ([_][]const u8{ "loop.pass_delta", "loop.rem_delta" }, 0..) |key, i| if (b.optional(key)) |st| {
            const v = try st.f32s(key, &.{P});
            const dst = if (i == 0) &out.pass_delta else &out.rem_delta;
            for (0..P) |p| dst[p] = at(v, p);
        };
        for (1..P) |p| {
            var nb: [4][48]u8 = undefined;
            const ka = try std.fmt.bufPrint(&nb[0], "loop.mixer.p{d}.a", .{p});
            const st = b.optional(ka) orelse continue;
            const t = st.dims(ka).?;
            const rr = t.shape[1];
            if (t.rank != 2 or rr == 0 or rr > max_lora_rank) return error.LoopTensor;
            const A = try st.f32s(ka, &.{ D, rr });
            const B = try st.f32s(try std.fmt.bufPrint(&nb[1], "loop.mixer.p{d}.b", .{p}), &.{ rr, D });
            const g = try st.f32s(try std.fmt.bufPrint(&nb[2], "loop.mixer.p{d}.g", .{p}), &.{ c.hc, D });
            const dk = try st.f32s(try std.fmt.bufPrint(&nb[3], "loop.mixer.p{d}.dk", .{p}), &.{ c.hc, D });
            out.mixer[p] = .{ .a = try bd.copy(A, rr, 0, D, 0, rr), .b = try bd.copy(B, D, 0, rr, 0, D), .g = try bd.copy(g, D, 0, c.hc, 0, D), .dk = try bd.copy(dk, D, 0, c.hc, 0, D), .r = @intCast(rr), .zero = allZero(g) and allZero(dk) };
        }
    }
    out.floats = bd.floats;
    out.buf = try bd.buf.toOwnedSlice(gpa);
    return out;
}

fn rebase(off: u64, base: u64) u64 {
    return if (off == 0) 0 else base + off * 4;
}

/// The staged mixer with its offsets made device pointers. Keeps r and zero (M1: a lost zero ran the mixer on a zero bundle).
fn rebaseMixer(x: Mixer, base: u64) Mixer {
    var m = x;
    m.a = rebase(x.a, base);
    m.b = rebase(x.b, base);
    m.g = rebase(x.g, base);
    m.dk = rebase(x.dk, base);
    return m;
}

fn rebaseLora(l: *Lora, base: u64) void {
    l.a = rebase(l.a, base);
    l.b = rebase(l.b, base);
    l.a_rot = rebase(l.a_rot, base);
}

/// Loads the bundle onto this rank: the checks, the slices, A_rot from the weights' wo_a suh, the v2 router bias added
/// to the weights' gate_b, one device piece from `arena`, the shared expert linears from `w` (Weights.loadWith's
/// want_shared) and the dsv41_loop module. The result is gpa's (Loop.deinit); its device memory is the arena's.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, arena: *prompt.Arena, stream: cuda.Stream, c: Config, s: Settings, rank: u32, world: u32, w: *const weights.Weights) !*Loop {
    var b = try readBundle(gpa, io, s.dir, c);
    defer b.deinit();
    if (s.depth == 0 or s.depth > b.meta.passes) {
        logErr("TF_DS_LOOP_DEPTH={d}: the bundle has {d} passes", .{ s.depth, b.meta.passes });
        return error.LoopDepth;
    }
    if (w.layers.len < coda_hi) return error.LoopShape;
    // the decode wo_a suh of every local group (fp16 [4096]), one copy each
    const nl: usize = coda_hi - core_lo;
    const suh = try gpa.alloc([max_local_groups][]const f16, nl);
    defer gpa.free(suh);
    const suh_host = try gpa.alloc(f16, nl * max_local_groups * 4096);
    defer gpa.free(suh_host);
    for (0..nl) |i| {
        const lay = w.layers[core_lo + i];
        for (0..max_local_groups) |g| {
            const dst = suh_host[(i * max_local_groups + g) * 4096 ..][0..4096];
            suh[i][g] = dst[0..0];
            if (g >= lay.groups) continue;
            if (lay.wo_a[g].k != 4096) return error.LoopShape;
            try d.check(d.api.cuMemcpyDtoH_v2(dst.ptr, lay.wo_a[g].suh, 4096 * 2), "cuMemcpyDtoH");
            suh[i][g] = dst;
        }
    }
    var st = try stage(gpa, &b, c, rank, world, suh);
    defer st.deinit(gpa);
    // v2 router bias: gate_b + bias[p] a pass, in the staged piece
    for (core_lo..coda_hi) |li| if (st.layers[li]) |lay| if (lay.router_bias) |off| {
        var gb: [512]f32 = undefined;
        if (c.experts > gb.len) return error.LoopShape;
        try d.check(d.api.cuMemcpyDtoH_v2(&gb, w.layers[li].gate_b, c.experts * 4), "cuMemcpyDtoH");
        for (0..b.meta.passes) |p| for (0..c.experts) |e| {
            st.buf[@as(usize, @intCast(off)) + p * c.experts + e] += gb[e];
        };
    };
    const bytes = st.buf.len * 4;
    const base = try arena.take(bytes);
    try d.check(d.api.cuMemcpyHtoD_v2(base, st.buf.ptr, bytes), "cuMemcpyHtoD");
    _ = stream;
    const lp = try gpa.create(Loop);
    errdefer gpa.destroy(lp);
    var mod = try loop_kernels.loadModule(d);
    errdefer mod.unload();
    lp.* = .{
        .s = s,
        .passes = b.meta.passes,
        .rank = @intCast(b.meta.entry_rank),
        .lora_r = @intCast(b.meta.lora_rank),
        .scale = s.scale orelse b.alpha_scale,
        .control = b.meta.control,
        .v2 = b.meta.v2,
        .sha32 = b.sha32,
        .mod = mod,
        .k = try loop_kernels.Kernels.load(mod),
        .bytes = bytes,
        .pass_delta = st.pass_delta,
        .rem_delta = st.rem_delta,
    };
    for (&lp.entry, st.entry) |*e, se| {
        e.* = se;
        e.a = rebase(se.a, base);
        e.b = rebase(se.b, base);
        e.gs = rebase(se.gs, base);
        e.gm = rebase(se.gm, base);
        e.a_na = rebase(se.a_na, base);
    }
    for (&lp.mixer, st.mixer) |*m, sm| if (sm) |x| {
        m.* = rebaseMixer(x, base);
    };
    var shared_needed: usize = 0;
    for (core_lo..coda_hi) |li| {
        var lay = st.layers[li].?;
        for ([_]*Lora{ &lay.wq_a, &lay.wkv, &lay.wq_b, &lay.wo_b, &lay.sh_w1, &lay.sh_w3, &lay.sh_w2 }) |l| rebaseLora(l, base);
        for (lay.wo_a[0..lay.groups]) |*l| rebaseLora(l, base);
        if (lay.router) |*l| rebaseLora(l, base);
        if (lay.router_bias) |*off| off.* = rebase(off.*, base);
        lp.layers[li] = lay;
        if (!lay.shared_zero) {
            shared_needed += 1;
            if (li >= w.shared.len or w.shared[li] == null) {
                logErr("TF_DS_LOOP_ADAPTER: layer {d}'s shared expert LoRA needs the shared linears (weights.LoadOptions.want_shared)", .{li});
                return error.LoopSharedLinears;
            }
        }
        if (li < w.shared.len) lp.shared[li] = w.shared[li];
    }
    std.log.info("TF_DS_LOOP_ADAPTER {s}: {s}, passes {d}, depth {d}, mode {t}, rank {d} (entry {d}), scale {d}, sha {x:0>8}; {d} bytes on rank {d} (+{d} bytes of shared linears), {d} layers with a shared path", .{
        s.dir, if (b.meta.v2) format_v2 else format_v1, b.meta.passes, s.depth, s.mode, b.meta.lora_rank, b.meta.entry_rank, lp.scale, b.sha32, bytes, rank, w.shared_bytes, shared_needed,
    });
    return lp;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

const test_bundle = "/tmp/ds41-loop-research/r5a-bundle/adapters/r5a-000300";

fn testConfig(a: std.mem.Allocator) !Config {
    var why: config.Why = .{};
    return config.parse(a, config.test_config, &why);
}

/// A safetensors file of F32 tensors (name, shape, values) for the tests.
fn writeSafetensors(a: std.mem.Allocator, names: []const []const u8, shapes: []const []const usize, values: []const []const f32) ![]u8 {
    var head: std.ArrayList(u8) = .empty;
    try head.append(a, '{');
    var off: usize = 0;
    for (names, shapes, values, 0..) |n, sh, v, i| {
        if (i > 0) try head.append(a, ',');
        try head.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{n});
        for (sh, 0..) |x, j| try head.print(a, "{s}{d}", .{ if (j > 0) "," else "", x });
        try head.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + v.len * 4 });
        off += v.len * 4;
    }
    try head.append(a, '}');
    var out: std.ArrayList(u8) = .empty;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.items.len, .little);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, head.items);
    for (values) |v| for (v) |x| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(x), .little);
        try out.appendSlice(a, &b);
    };
    return out.items;
}

test "loop settings: defaults, every switch, refusals" {
    const s = try Settings.parse("/b", null, null, null, null, null);
    try std.testing.expectEqual(@as(u8, 2), s.depth);
    try std.testing.expectEqual(Mode.full, s.mode);
    try std.testing.expectEqual(@as(f32, 0), s.omega);
    try std.testing.expectEqual(CdRef.prev, s.cd_ref);
    try std.testing.expectEqual(@as(?f32, null), s.scale);
    const t = try Settings.parse("/b", "3", "think_only", "0.3", "first", "1.5");
    try std.testing.expectEqual(@as(u8, 3), t.depth);
    try std.testing.expectEqual(Mode.think_only, t.mode);
    try std.testing.expectEqual(@as(f32, 0.3), t.omega);
    try std.testing.expectEqual(CdRef.first, t.cd_ref);
    try std.testing.expectEqual(@as(?f32, 1.5), t.scale);
    try std.testing.expectEqual(Mode.anchor_only, (try Settings.parse("/b", null, "anchor_only", null, null, null)).mode);
    for ([_][6]?[]const u8{
        .{ "", null, null, null, null, null },
        .{ "/b", "0", null, null, null, null },
        .{ "/b", "5", null, null, null, null },
        .{ "/b", "two", null, null, null, null },
        .{ "/b", null, "loop", null, null, null },
        .{ "/b", null, null, "x", null, null },
        .{ "/b", null, null, "inf", null, null },
        .{ "/b", null, null, null, "last", null },
        .{ "/b", null, null, null, null, "nan" },
    }) |v| try std.testing.expectError(error.BadLoopSetting, Settings.parse(v[0].?, v[1], v[2], v[3], v[4], v[5]));
}

test "loop rules: entry slot clamp, pass scale, which layers run LoRA on which pass" {
    // slot(p) = min(p, passes - 1) - 1
    var lp: Loop = undefined;
    lp.passes = 3;
    try std.testing.expectEqual(@as(usize, 0), lp.slot(1));
    try std.testing.expectEqual(@as(usize, 1), lp.slot(2));
    try std.testing.expectEqual(@as(usize, 1), lp.slot(3)); // depth past the trained passes: the last slot
    // v1: scale every pass; v2: scale (1 + pass_delta[p] + rem_delta[T - 1 - p])
    const z: [max_passes]f32 = @splat(0);
    try std.testing.expectEqual(@as(f32, 2), passScaleOf(2, z, z, 2, 1));
    const pd: [max_passes]f32 = .{ 0, 0.5, 0.25, 0 };
    const rd: [max_passes]f32 = .{ 0.125, 0, 0, 0 };
    try std.testing.expectEqual(@as(f32, 2 * (1 + 0.5 + 0.125)), passScaleOf(2, pd, rd, 2, 1));
    try std.testing.expectEqual(@as(f32, 2 * (1 + 0.25 + 0.125)), passScaleOf(2, pd, rd, 3, 2));
    // core 24 .. 35 on passes >= 1; coda 36 .. 39 when T > 1; anchor only: both on its one pass; below 24: never
    try std.testing.expect(!onRule(.full, false, 24, 0, 2));
    try std.testing.expect(onRule(.full, false, 24, 1, 2));
    try std.testing.expect(onRule(.full, false, 35, 1, 2));
    try std.testing.expect(!onRule(.full, false, 36, 0, 1));
    try std.testing.expect(onRule(.full, false, 39, 0, 2));
    try std.testing.expect(onRule(.full, true, 39, 0, 1)); // control: the coda at T = 1 too
    try std.testing.expect(onRule(.anchor_only, false, 24, 0, 1));
    try std.testing.expect(onRule(.anchor_only, false, 36, 0, 1));
    try std.testing.expect(!onRule(.full, false, 23, 1, 2));
    try std.testing.expect(!onRule(.think_only, false, 30, 0, 1));
}

test "safetensors: round trip, shapes and dtypes checked, missing keys named" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try writeSafetensors(a, &.{ "x.lora_a", "x.lora_b" }, &.{ &.{ 3, 2 }, &.{ 2, 4 } }, &.{ &.{ 1, 2, 3, 4, 5, 6 }, &.{ 0, 0, 0, -0.0, 0, 0, 0, 0 } });
    const st = try Safetensors.parse(a, bytes);
    try std.testing.expectEqual(@as(usize, 2), st.count());
    const A = try st.f32s("x.lora_a", &.{ 3, 2 });
    try std.testing.expectEqual(@as(f32, 4), at(A, 3));
    try std.testing.expect(allZero(try st.f32s("x.lora_b", &.{ 2, 4 }))); // -0 counts as zero (adds +0 bits-free)
    try std.testing.expect(!allZero(A));
    try std.testing.expectError(error.LoopTensor, st.f32s("x.lora_a", &.{ 2, 3 }));
    try std.testing.expectError(error.LoopTensor, st.f32s("x.lora_a", &.{6}));
    try std.testing.expectError(error.LoopTensor, st.f32s("y.lora_a", &.{ 3, 2 }));
    // a header longer than the file, an offset past the data
    var bad = try a.dupe(u8, bytes);
    std.mem.writeInt(u64, bad[0..8], bytes.len, .little);
    try std.testing.expectError(error.LoopTensor, Safetensors.parse(a, bad));
    try std.testing.expectError(error.LoopTensor, Safetensors.parse(a, bytes[0 .. bytes.len - 4]));
}

test "loop.json: the r5a shape passes, other formats, cores and ranks are refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try testConfig(a);
    const good =
        \\{"format": "sushi-dsv41-loop-v1", "core": [24, 36], "coda": [36, 37, 38, 39], "passes": 3,
        \\ "entry_rank": 128, "hidden": 5120, "hc_mult": 4, "lora_rank": 16, "lora_scale": 2.0, "control": false,
        \\ "entry_sha256": "70ff56c95a45de6434b079bccc87eb3eee0c307b599d73e5568a344af8b8a4fe",
        \\ "adapters": {"core": {"layers": [24,25,26,27,28,29,30,31,32,33,34,35],
        \\   "adapter_sha256": "5118b7375c766ea66c1459e105b52d486d4a52c4a925fbeded68e8373ebd2c45",
        \\   "targets": ["shexp_w1","shexp_w2","shexp_w3","wkv","wo_a","wo_b","wq_a","wq_b"]},
        \\  "coda": {"layers": [36,37,38,39],
        \\   "adapter_sha256": "7515059ce1c5923f16a37031cbb6488cbe87f327d5e52e0aa511cdb697db539c",
        \\   "targets": ["wq_b","wq_a","wo_b","wo_a","wkv","shexp_w3","shexp_w2","shexp_w1"]}}}
    ;
    const m = try parseMeta(a, good, c);
    try std.testing.expect(!m.v2);
    try std.testing.expectEqual(@as(u8, 3), m.passes);
    try std.testing.expectEqual(@as(u32, 128), m.entry_rank);
    try std.testing.expectEqual(@as(u32, 16), m.lora_rank);
    try std.testing.expectEqual(@as(u8, 0x70), m.entry_sha[0]);
    try std.testing.expectEqual(@as(u8, 0x9c), m.coda_sha[31]);
    const v2 = try std.mem.replaceOwned(u8, a, good, "loop-v1", "loop-v2");
    try std.testing.expect((try parseMeta(a, v2, c)).v2);
    for ([_][2][]const u8{
        .{ "loop-v1", "loop-v9" },
        .{ "[24, 36]", "[24, 35]" },
        .{ "[36, 37, 38, 39]", "[36, 37, 38]" },
        .{ "\"passes\": 3", "\"passes\": 5" },
        .{ "\"lora_rank\": 16", "\"lora_rank\": 64" },
        .{ "\"hc_mult\": 4", "\"hc_mult\": 2" },
        .{ "\"shexp_w1\"]}}}", "\"shexp_w9\"]}}}" },
        .{ "\"entry_rank\": 128", "\"entry_rank\": 256" },
    }) |sub| {
        const bad = try std.mem.replaceOwned(u8, a, good, sub[0], sub[1]);
        try std.testing.expect(!std.mem.eql(u8, bad, good));
        try std.testing.expectError(error.LoopBundleShape, parseMeta(a, bad, c));
    }
    // adapter_config: rank, layers, the sha against the file's
    const cfg =
        \\{"rank": 16, "alpha": 32.0, "adapter_layers": [36,37,38,39], "wo_a_groups": 8,
        \\ "targets": ["shexp_w1","shexp_w2","shexp_w3","wkv","wo_a","wo_b","wq_a","wq_b"],
        \\ "adapter_sha256": "7515059ce1c5923f16a37031cbb6488cbe87f327d5e52e0aa511cdb697db539c"}
    ;
    try std.testing.expectEqual(@as(f32, 2), try parseAdapterConfig(a, cfg, 36, 40, 16, m.coda_sha));
    try std.testing.expectError(error.LoopBundleShape, parseAdapterConfig(a, cfg, 36, 40, 32, m.coda_sha));
    try std.testing.expectError(error.LoopBundleShape, parseAdapterConfig(a, cfg, 24, 36, 16, m.coda_sha));
    try std.testing.expectError(error.LoopBundleSha, parseAdapterConfig(a, cfg, 36, 40, 16, m.core_sha));
}

test "A_rot: xh @ A_rot = o @ A for xh = (o * suh) @ H_128 a block; a zero sign refused" {
    const a = std.testing.allocator;
    const K = 512;
    const r = 16;
    var prng: std.Random.DefaultPrng = .init(41);
    const rnd = prng.random();
    const A = try a.alloc(f32, K * r);
    defer a.free(A);
    const Ar = try a.alloc(f32, K * r);
    defer a.free(Ar);
    const suh = try a.alloc(f16, K);
    defer a.free(suh);
    for (A) |*x| x.* = @floatCast(rnd.floatNorm(f64) * 0.02);
    for (suh) |*x| x.* = @floatCast((if (rnd.boolean()) @as(f64, -1) else 1) * (0.5 + 1.5 * rnd.float(f64)));
    try aRot(Ar, A, suh, K, r);
    // H_128 symmetric and orthonormal: a direct O(128^2) product on the first block's column 0 too
    {
        var want: f64 = 0;
        for (0..128) |k| {
            const sign: f64 = if (@popCount(@as(u8, @intCast(5 & k))) & 1 == 1) -1 else 1;
            want += sign * @as(f64, A[k * r]) / @as(f64, @floatCast(suh[k]));
        }
        want /= @sqrt(128.0);
        try std.testing.expectApproxEqRel(want, @as(f64, Ar[5 * r]), 1e-6);
    }
    var o: [K]f64 = undefined;
    var xh: [K]f64 = undefined;
    for (0..3) |_| {
        for (&o) |*x| x.* = rnd.floatNorm(f64);
        var blk: [128]f64 = undefined;
        for (0..K / 128) |b| {
            for (0..128) |i| blk[i] = o[b * 128 + i] * @as(f64, @floatCast(suh[b * 128 + i]));
            fwht(&blk);
            for (0..128) |i| xh[b * 128 + i] = blk[i] / @sqrt(128.0);
        }
        for (0..r) |j| {
            var want: f64 = 0;
            var got: f64 = 0;
            var mag: f64 = 0;
            for (0..K) |k| {
                want += o[k] * A[k * r + j];
                got += xh[k] * Ar[k * r + j];
                mag += @abs(o[k] * A[k * r + j]);
            }
            try std.testing.expect(@abs(got - want) <= 1e-6 * mag);
        }
    }
    suh[77] = 0;
    try std.testing.expectError(error.LoopSuhZero, aRot(Ar, A, suh, K, r));
}

test "T1: r5a-000300 parses: 360 / 120 / 8 tensors, shas, scale 2, both ranks' slices, A_rot, entry not zero" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    std.Io.Dir.cwd().access(io, test_bundle ++ "/loop.json", .{}) catch return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const c = try testConfig(arena.allocator());
    var b = try readBundle(a, io, test_bundle, c);
    defer b.deinit();
    try std.testing.expectEqual(@as(usize, 360), b.core.count());
    try std.testing.expectEqual(@as(usize, 120), b.coda.count());
    try std.testing.expectEqual(@as(usize, 8), b.entry.count());
    try std.testing.expectEqual(@as(f32, 2), b.alpha_scale);
    try std.testing.expectEqual(@as(f32, 2), b.meta.lora_scale);
    try std.testing.expectEqual(@as(u8, 3), b.meta.passes);
    try std.testing.expectEqualStrings("70ff56c95a45de6434b079bccc87eb3eee0c307b599d73e5568a344af8b8a4fe", &std.fmt.bytesToHex(b.sha[0], .lower));
    try std.testing.expectEqual(sha32Of(b.sha[0], b.sha[1], b.sha[2]), b.sha32);
    // suh = 1 everywhere: A_rot = H_128 A a block
    const nl: usize = coda_hi - core_lo;
    const ones = try a.alloc(f16, 4096);
    defer a.free(ones);
    @memset(ones, 1);
    const suh = try a.alloc([max_local_groups][]const f16, nl);
    defer a.free(suh);
    for (suh) |*s| s.* = @splat(ones);
    const D = c.hidden;
    for ([_]u32{ 0, 1 }) |rk| {
        var st = try stage(a, &b, c, rk, 2, suh);
        defer st.deinit(a);
        // the pieces: 16 layers x 1,513,472 floats + 2 entry slots x 2,007,040 (spec 2.1's table)
        try std.testing.expectEqual(@as(usize, 16 * 1_513_472 + 2 * 2_007_040), st.floats);
        for (0..2) |q| {
            try std.testing.expect(!st.entry[q].zero);
            try std.testing.expectEqual(@as(u32, 128), st.entry[q].r);
            try std.testing.expectEqual(st.entry[q].a + D * 128, st.entry[q].a_na);
        }
        for ([_]usize{ 24, 31, 36, 39 }) |li| {
            const lay = st.layers[li].?;
            const src = b.adapterOf(li);
            var kb: [96]u8 = undefined;
            try std.testing.expect(!lay.shared_zero);
            try std.testing.expectEqual(@as(u32, 4), lay.groups);
            // wq_b B: columns rk * 16384 ..
            const qb = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wq_b.lora_b", .{li}), &.{ 16, 32768 });
            try std.testing.expectEqual(@as(u32, 16384), lay.wq_b.n);
            for ([_]usize{ 0, 7, 15 }) |j| for ([_]usize{ 0, 1, 9999, 16383 }) |col| {
                try std.testing.expectEqual(at(qb, j * 32768 + rk * 16384 + col), st.floatsAt(lay.wq_b.b, 16 * 16384)[j * 16384 + col]);
            };
            // wo_a: groups rk * 4 + g, A and B whole, A_rot = H A
            for (0..4) |g| {
                const ga = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_a.g{d}.lora_a", .{ li, rk * 4 + g }), &.{ 4096, 16 });
                const gb = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_a.g{d}.lora_b", .{ li, rk * 4 + g }), &.{ 16, 1024 });
                const l = lay.wo_a[g];
                try std.testing.expectEqual(@as(u32, 4096), l.k);
                try std.testing.expectEqual(at(ga, 4095 * 16 + 3), st.floatsAt(l.a, 4096 * 16)[4095 * 16 + 3]);
                try std.testing.expectEqual(at(gb, 5 * 1024 + 1000), st.floatsAt(l.b, 16 * 1024)[5 * 1024 + 1000]);
                var want: f64 = 0; // A_rot row 130 (block 1, i 2), column 4
                for (0..128) |kk| {
                    const sign: f64 = if (@popCount(@as(u8, @intCast(2 & kk))) & 1 == 1) -1 else 1;
                    want += sign * at(ga, (128 + kk) * 16 + 4);
                }
                want /= @sqrt(128.0);
                try std.testing.expectApproxEqAbs(want, @as(f64, st.floatsAt(l.a_rot, 4096 * 16)[130 * 16 + 4]), 1e-7);
            }
            // wo_b A: rows rk * 4096 ..; B whole
            const wa = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_b.lora_a", .{li}), &.{ 8192, 16 });
            try std.testing.expectEqual(@as(u32, 4096), lay.wo_b.k);
            try std.testing.expectEqual(at(wa, (rk * 4096 + 17) * 16 + 9), st.floatsAt(lay.wo_b.a, 4096 * 16)[17 * 16 + 9]);
            // the shared expert: w1 / w3 B columns rk * 1152 .., w2 A rows rk * 1152 ..
            const b1 = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w1.lora_b", .{li}), &.{ 16, 2304 });
            const b3 = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w3.lora_b", .{li}), &.{ 16, 2304 });
            const a2 = try src.f32s(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w2.lora_a", .{li}), &.{ 2304, 16 });
            try std.testing.expectEqual(@as(u32, 1152), lay.sh_w1.n);
            try std.testing.expectEqual(@as(u32, 1152), lay.sh_w2.k);
            for ([_]usize{ 0, 1151 }) |col| {
                try std.testing.expectEqual(at(b1, 3 * 2304 + rk * 1152 + col), st.floatsAt(lay.sh_w1.b, 16 * 1152)[3 * 1152 + col]);
                try std.testing.expectEqual(at(b3, 15 * 2304 + rk * 1152 + col), st.floatsAt(lay.sh_w3.b, 16 * 1152)[15 * 1152 + col]);
                try std.testing.expectEqual(at(a2, (rk * 1152 + col) * 16 + 2), st.floatsAt(lay.sh_w2.a, 1152 * 16)[col * 16 + 2]);
            }
            // replicated sites whole
            try std.testing.expectEqual(@as(u32, 5120), lay.wq_a.k);
            try std.testing.expectEqual(@as(u32, 1280), lay.wq_a.n);
            try std.testing.expectEqual(@as(u32, 512), lay.wkv.n);
            try std.testing.expect(!lay.wq_a.zero and !lay.wkv.zero and !lay.wo_b.zero);
        }
    }
}

test "zero detection: a zero-B bundle's sites and slots are zero (G0's skips), on synthetic tensors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // one site with B zero, one with B nonzero; an entry slot with gs = gm = 0 and one with gm only nonzero
    const st = try Safetensors.parse(a, try writeSafetensors(a, &.{ "blocks.24.s.lora_a", "blocks.24.s.lora_b", "blocks.25.s.lora_a", "blocks.25.s.lora_b" }, &.{ &.{ 4, 2 }, &.{ 2, 6 }, &.{ 4, 2 }, &.{ 2, 6 } }, &.{
        &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-30 },
    }));
    var bd = try Builder.init(std.testing.allocator);
    defer bd.buf.deinit(std.testing.allocator);
    const z = try stageSite(&bd, &st, 24, .{ .name = "s", .k = 4, .n = 6, .b_cols = .{ 3, 6 } }, 2);
    const nz = try stageSite(&bd, &st, 25, .{ .name = "s", .k = 4, .n = 6, .a_rows = .{ 2, 4 } }, 2);
    try std.testing.expect(z.zero);
    try std.testing.expect(!nz.zero); // the whole B, not this rank's columns, decides (both ranks skip alike)
    try std.testing.expectEqual(@as(u32, 3), z.n);
    try std.testing.expectEqual(@as(u32, 3), z.ldb);
    try std.testing.expectEqual(@as(u32, 2), nz.k);
    try std.testing.expectEqual(@as(f32, 5), bd.slice(nz.a, 4)[0]); // rows 2 .. 4 of A
    try std.testing.expect(z.a != 0 and z.b != 0); // offsets never 0 (0: none)
    try std.testing.expectEqual(@as(u64, 0), z.a % 64);
    const e: Entry = .{ .zero = true, .zero_anchor = true };
    try std.testing.expect(e.args(.full).zero and e.args(.anchor_only).zero);
    const g: Entry = .{ .zero = false, .zero_anchor = true };
    try std.testing.expect(!g.args(.full).zero and g.args(.anchor_only).zero);
}

test "M1: a zero v2 mixer stays zero after the load's rebase; offsets become pointers" {
    const z: Mixer = .{ .a = 16, .b = 32, .g = 48, .dk = 64, .r = 8, .zero = true };
    const m = rebaseMixer(z, 0x1000);
    try std.testing.expect(m.zero);
    try std.testing.expectEqual(@as(u32, 8), m.r);
    try std.testing.expectEqual(@as(u64, 0x1000 + 16 * 4), m.a);
    try std.testing.expectEqual(@as(u64, 0x1000 + 64 * 4), m.dk);
    try std.testing.expect(!rebaseMixer(.{ .a = 16, .r = 8 }, 0x1000).zero);
    try std.testing.expectEqual(@as(u64, 0), rebaseMixer(.{}, 0x1000).g); // 0: none
}

test "synthetic bundle round trip: read from disk, shas checked, a changed byte refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const c = try testConfig(aa);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "core");
    try tmp.dir.createDirPath(io, "coda");
    // tiny stand-ins: readBundle checks files and metadata; stage checks the tensor shapes
    const entry_b = try writeSafetensors(aa, &.{"entry.p1.gs"}, &.{&.{ 2, 2 }}, &.{&.{ 0, 0, 0, 0 }});
    const core_b = try writeSafetensors(aa, &.{"blocks.24.attn.linears.wq_a.lora_b"}, &.{&.{ 1, 3 }}, &.{&.{ 1, 2, 3 }});
    const coda_b = try writeSafetensors(aa, &.{"blocks.36.attn.linears.wq_a.lora_b"}, &.{&.{ 1, 2 }}, &.{&.{ 4, 5 }});
    var shas: [3][32]u8 = undefined;
    for ([_][]const u8{ entry_b, core_b, coda_b }, 0..) |bytes, i| std.crypto.hash.sha2.Sha256.hash(bytes, &shas[i], .{});
    const hex = [3][64]u8{ std.fmt.bytesToHex(shas[0], .lower), std.fmt.bytesToHex(shas[1], .lower), std.fmt.bytesToHex(shas[2], .lower) };
    const targets = "[\"shexp_w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]";
    const loop_json = try std.fmt.allocPrint(aa,
        \\{{"format": "sushi-dsv41-loop-v1", "core": [24, 36], "coda": [36, 37, 38, 39], "passes": 3, "entry_rank": 128,
        \\ "hidden": 5120, "hc_mult": 4, "lora_rank": 16, "lora_scale": 2.0, "entry_sha256": "{s}",
        \\ "adapters": {{"core": {{"layers": [24,25,26,27,28,29,30,31,32,33,34,35], "adapter_sha256": "{s}", "targets": {s}}},
        \\  "coda": {{"layers": [36,37,38,39], "adapter_sha256": "{s}", "targets": {s}}}}}}}
    , .{ &hex[0], &hex[1], targets, &hex[2], targets });
    const cfg_core = try std.fmt.allocPrint(aa, "{{\"rank\": 16, \"alpha\": 32, \"adapter_layers\": [24,25,26,27,28,29,30,31,32,33,34,35], \"wo_a_groups\": 8, \"targets\": {s}}}", .{targets});
    const cfg_coda = try std.fmt.allocPrint(aa, "{{\"rank\": 16, \"alpha\": 32, \"adapter_layers\": [36,37,38,39], \"wo_a_groups\": 8, \"targets\": {s}, \"adapter_sha256\": \"{s}\"}}", .{ targets, &hex[2] });
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data = loop_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry.safetensors", .data = entry_b });
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter.safetensors", .data = core_b });
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter.safetensors", .data = coda_b });
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter_config.json", .data = cfg_core });
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter_config.json", .data = cfg_coda });
    const dir = try std.fs.path.join(aa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    {
        var b = try readBundle(a, io, dir, c);
        defer b.deinit();
        try std.testing.expectEqual(@as(f32, 2), b.alpha_scale);
        try std.testing.expectEqual(sha32Of(shas[0], shas[1], shas[2]), b.sha32);
        try std.testing.expectEqualSlices(u8, &shas[1], &b.sha[1]);
        try std.testing.expectEqual(@as(usize, 1), b.core.count());
        try std.testing.expectEqual(@as(f32, 2), at(try b.core.f32s("blocks.24.attn.linears.wq_a.lora_b", &.{ 1, 3 }), 1));
        try std.testing.expectEqual(@as(f32, 5), at(try b.adapterOf(39).f32s("blocks.36.attn.linears.wq_a.lora_b", &.{ 1, 2 }), 1));
        try std.testing.expect(b.adapterOf(35) == &b.core);
        // the r5a shapes are not here: stage refuses by name
        const suh = try a.alloc([max_local_groups][]const f16, coda_hi - core_lo);
        defer a.free(suh);
        try std.testing.expectError(error.LoopTensor, stage(a, &b, c, 0, 2, suh));
        try std.testing.expectError(error.LoopNeedsTP2, stage(a, &b, c, 0, 3, suh));
    }
    // one changed value in the coda adapter: its sha no longer matches loop.json's
    const changed = try aa.dupe(u8, coda_b);
    changed[changed.len - 1] ^= 1;
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter.safetensors", .data = changed });
    try std.testing.expectError(error.LoopBundleSha, readBundle(a, io, dir, c));
    // a missing file: the read error, logged with its path
    try tmp.dir.deleteFile(io, "coda/adapter.safetensors");
    try std.testing.expectError(error.FileNotFound, readBundle(a, io, dir, c));
}
