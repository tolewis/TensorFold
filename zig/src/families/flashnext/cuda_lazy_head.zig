//! WP-3B certified Q8-row lazy lm_head host contract (pure-std):
//!   - Load-time multi-threaded symmetric per-row INT8 quantizer (`wq` [V, 2048] i8, `scale` [V] f32, `err` [V] f32)
//!   - Exact FP64 residual L2 norm bound (`||w - scale*q||_2 * 1.005 + 5e-4`)
//!   - BF16-rounded tie-break + certified pruning CPU oracle mirroring `flashnext_lazy_head.cu`
const std = @import("std");

pub const dim: u32 = 2048;
pub const max_rows: u32 = 16;
/// On sm_120, Q8xQ8 __dp4a lazy head beats BF16 Tensor Core qmmf up to 8 rows (1..8); above 8 rows qmmf wins.
pub const max_dispatch_rows: u32 = 8;
pub const max_cand: u32 = 4096;
pub const scan_grid: u32 = 680; // 4 x 170 SMs on sm_120
pub const scan_block: u32 = 256; // 8 warps per block
pub const scan_warps: u32 = scan_grid * (scan_block / 32); // 5440 warps
pub const default_vocab: u32 = 248320;

pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_LAZY_HEAD";
pub const tc_env_flag: [:0]const u8 = "TF_FLASHNEXT_LAZY_HEAD_TC";
pub const pinned_sync_env_flag: [:0]const u8 = "TF_FLASHNEXT_LAZY_PINNED_SYNC";
pub const fatbin_symbol: [:0]const u8 = "flashnext_lazy_head";
pub const default_enabled: bool = false;
pub const default_tc_enabled: bool = false;

pub const prep_symbol: [:0]const u8 = "fn_lazy_head_prep";
pub const scan_symbol: [:0]const u8 = "fn_lazy_head_scan_q8";
pub const scan_tc_symbol: [:0]const u8 = "fn_lazy_head_scan_q8_tc";
pub const rescore_symbol: [:0]const u8 = "fn_lazy_head_rescore_bf16";
pub const fallback_symbol: [:0]const u8 = "fn_lazy_head_fallback_bf16";
pub const fallback_finish_symbol: [:0]const u8 = "fn_lazy_head_fallback_finish";
pub const draft_logits_symbol: [:0]const u8 = "fn_lazy_head_draft_logits_q8";

pub fn enabled(flag: ?[]const u8) bool {
    const s = flag orelse return default_enabled;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn enabledEnv() bool {
    const raw = std.c.getenv(env_flag) orelse return default_enabled;
    return enabled(std.mem.span(raw));
}

pub fn tcEnabled(flag: ?[]const u8) bool {
    const s = flag orelse return default_tc_enabled;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn tcEnabledEnv() bool {
    const raw = std.c.getenv(tc_env_flag) orelse return default_tc_enabled;
    return tcEnabled(std.mem.span(raw));
}

/// WP6-4: lazy lm_head argmax readback copies out_id+out_val with one async copy into pinned
/// host memory plus one event synchronize instead of blocking cuMemcpyDtoH with driver sync overhead.
pub const default_pinned_sync_enabled: bool = false;

pub fn pinnedSyncEnabled(flag: ?[]const u8) bool {
    const s = flag orelse return default_pinned_sync_enabled;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn pinnedSyncEnabledEnv() bool {
    const raw = std.c.getenv(pinned_sync_env_flag) orelse return default_pinned_sync_enabled;
    return pinnedSyncEnabled(std.mem.sliceTo(raw, 0));
}

/// Pinned staging covers both out_id and out_val: one async copy of rows * 8 bytes each.
pub fn pinnedSyncBytesPerRow(comptime rows: u32) usize {
    return @as(usize, rows) * (@as(comptime_int, @sizeOf(u32)) + @as(comptime_int, @sizeOf(f32)));
}

/// The LazyHead scratch's out_id + out_val region: max rows each, contiguous in the struct.
pub const pinnedSyncBytes: usize = 2 * max_rows * 4;

/// Bytes of the out_id array alone (64): out_val begins exactly there, contiguous with it.
pub fn pinnedSyncIdBytes() usize {
    return max_rows * 4;
}

test "WP6-4: TF_FLASHNEXT_LAZY_PINNED_SYNC defaults OFF and reads 1/true as on" {
    try std.testing.expectEqual(default_pinned_sync_enabled, false);
    try std.testing.expectEqual(false, pinnedSyncEnabled(null));
    try std.testing.expectEqual(true, pinnedSyncEnabled("1"));
    try std.testing.expectEqual(true, pinnedSyncEnabled("true"));
    try std.testing.expectEqual(false, pinnedSyncEnabled("0"));
    try std.testing.expectEqual(false, pinnedSyncEnabled("maybe"));
}

test "WP6-4: pinned staging covers out_id and out_val contiguously (one async copy)" {
    try std.testing.expectEqual(@as(usize, 8), pinnedSyncBytesPerRow(1));
    try std.testing.expectEqual(@as(usize, 128), pinnedSyncBytesPerRow(max_rows));
    try std.testing.expectEqual(@as(usize, 128), pinnedSyncBytes);
    try std.testing.expectEqual(@offsetOf(LazyHeadScratch, "out_val"), @offsetOf(LazyHeadScratch, "out_id") + max_rows * 4);
}

/// Effective verify-row dispatch cap: 16 rows when INT8 Tensor-Core scan is opted in, else 8 rows.
pub fn maxDispatchRows() u32 {
    return if (tcEnabledEnv()) max_rows else max_dispatch_rows;
}

/// Device scratch mirroring LazyHeadScratch in flashnext_lazy_head.cu byte-for-byte (590,720 B).
pub const LazyHeadScratch = extern struct {
    x_nonfinite: [max_rows]u32,
    x_norm: [max_rows]f32,
    g_best_lb: [max_rows]u32,
    g_best_sq: [max_rows]u64,
    fallback_best: [max_rows]u64,
    cand_cnt: [max_rows]u32,
    fallback_flag: [max_rows]u32,
    out_id: [max_rows]u32,
    out_val: [max_rows]f32,
    cand_ids: [max_rows * max_cand]u32,
    cand_ub: [max_rows * max_cand]f32,
    x_scale_hi: [max_rows]f32,
    x_scale_lo: [max_rows]f32,
    x_err: [max_rows]f32,
    xq_hi: [max_rows * (dim / 4)]u32,
    xq_lo: [max_rows * (dim / 4)]u32,
};

pub const scratch_bytes: usize = @sizeOf(LazyHeadScratch);
pub const wq_bytes_per_row: usize = dim; // 2,048 B/row (int8)
pub const scale_bytes_per_row: usize = 4; // 4 B/row (f32)
pub const err_bytes_per_row: usize = 4; // 4 B/row (f32)

pub fn wqBytes(v: u32) usize {
    return @as(usize, v) * wq_bytes_per_row;
}

pub fn scaleBytes(v: u32) usize {
    return @as(usize, v) * scale_bytes_per_row;
}

pub fn errBytes(v: u32) usize {
    return @as(usize, v) * err_bytes_per_row;
}

pub fn scanSmem(rows: u32) u32 {
    return rows * dim * 2;
}

pub fn draftSmem(rows: u32) u32 {
    return rows * dim * 2;
}

pub inline fn bf16ToFloat(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// RTNE BF16 rounding matching `__bfloat162float(__float2bfloat16_rn(s))`.
pub inline fn bf16Round(s: f32) f32 {
    const u: u32 = @bitCast(s);
    if ((u & 0x7F800000) == 0x7F800000) return s;
    const lsb = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @bitCast(rounded & 0xFFFF0000);
}

pub inline fn bf16Slack(val: f32) f32 {
    return 0.008 * @abs(val) + 1.0e-3;
}

/// 1-to-1 mirror of packOffset() in flashnext_lazy_head.cu and cuda.qmmf.packBf16 in qmmf.zig.
pub inline fn packLoadOffset(row: u32, col: u32, k: u32) usize {
    const kg: usize = @as(usize, k >> 6);
    const tg: usize = @as(usize, row >> 6) * kg + @as(usize, col >> 6);
    const jj: usize = @as(usize, (row >> 3) & 7);
    const lane: usize = @as(usize, ((row & 7) << 2) | ((col >> 1) & 3));
    const kt: usize = @as(usize, (col >> 4) & 3);
    const e: usize = @as(usize, (col & 1) | (((col >> 3) & 1) << 1));
    return tg * 4096 + jj * 512 + kt * 128 + lane * 4 + e;
}

pub fn npad(v: u32) u32 {
    return ((v + 127) / 128) * 128;
}

pub const Proxy = struct {
    wq: []i8, // [V * D] int8
    scale: []f32, // [V] f32
    err: []f32, // [V] f32 certified residual L2 bound ||w - w_q||_2
    wnorm: []f32, // [V] f32 certified quantized row L2 norm ||w_q||_2

    pub fn deinit(self: *Proxy, gpa: std.mem.Allocator) void {
        gpa.free(self.wq);
        gpa.free(self.scale);
        gpa.free(self.err);
        gpa.free(self.wnorm);
        self.* = undefined;
    }
};

fn quantizeSlice(raw_bf16: []const u8, v0: usize, v1: usize, d: usize, wq: []i8, scale: []f32, err: []f32, wnorm: []f32) void {
    for (v0..v1) |vi| {
        const row_bytes = raw_bf16[vi * d * 2 ..][0 .. d * 2];
        const qrow = wq[vi * d ..][0..d];
        var max_abs: f32 = 0.0;
        for (0..d) |j| {
            const val = bf16ToFloat(std.mem.readInt(u16, row_bytes[j * 2 ..][0..2], .little));
            if (std.math.isFinite(val)) max_abs = @max(max_abs, @abs(val));
        }
        const sc: f32 = if (max_abs > 0.0) max_abs / 127.0 else 0.0;
        const inv: f32 = if (sc > 0.0 and std.math.isFinite(sc)) 1.0 / sc else 0.0;
        scale[vi] = sc;

        var err_sq: f64 = 0.0;
        var wq_sq: f64 = 0.0;
        for (0..d) |j| {
            const val = bf16ToFloat(std.mem.readInt(u16, row_bytes[j * 2 ..][0..2], .little));
            const q: i8 = if (inv > 0.0 and std.math.isFinite(val)) blk: {
                const qf = std.math.clamp(@round(val * inv), -127.0, 127.0);
                break :blk @intFromFloat(qf);
            } else 0;
            qrow[j] = q;
            const wqv = @as(f64, sc) * @as(f64, @floatFromInt(q));
            const diff = @as(f64, val) - wqv;
            err_sq += diff * diff;
            wq_sq += wqv * wqv;
        }
        err[vi] = @as(f32, @floatCast(@sqrt(err_sq) * 1.005 + 5.0e-4));
        wnorm[vi] = @as(f32, @floatCast(@sqrt(wq_sq) * 1.005 + 1.0e-5));
    }
}

/// Build Q8-row proxy buffers from raw little-endian BF16 weight bytes `[v, d]` across up to 8 CPU threads.
pub fn buildProxyBytes(gpa: std.mem.Allocator, raw_bf16: []const u8, v: u32, d: u32) !Proxy {
    if (d == 0 or d % 16 != 0) return error.InvalidShape;
    const expected_bytes = @as(usize, v) * @as(usize, d) * 2;
    if (raw_bf16.len != expected_bytes) return error.InvalidShape;
    const wq = try gpa.alloc(i8, @as(usize, v) * @as(usize, d));
    errdefer gpa.free(wq);
    const scale = try gpa.alloc(f32, @as(usize, v));
    errdefer gpa.free(scale);
    const err = try gpa.alloc(f32, @as(usize, v));
    errdefer gpa.free(err);
    const wnorm = try gpa.alloc(f32, @as(usize, v));
    errdefer gpa.free(wnorm);

    const max_threads: usize = 8;
    const cpu_n: usize = @min(max_threads, std.Thread.getCpuCount() catch 1);
    const workers: usize = if (v >= 4096 and cpu_n > 1) cpu_n else 1;
    if (workers == 1) {
        quantizeSlice(raw_bf16, 0, v, d, wq, scale, err, wnorm);
    } else {
        var threads: [max_threads]std.Thread = undefined;
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        const chunk: usize = (@as(usize, v) + workers - 1) / workers;
        for (0..workers) |wi| {
            const v0 = wi * chunk;
            if (v0 >= v) break;
            const v1 = @min(@as(usize, v), v0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, quantizeSlice, .{ raw_bf16, v0, v1, d, wq, scale, err, wnorm });
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
    }
    return .{ .wq = wq, .scale = scale, .err = err, .wnorm = wnorm };
}

pub fn proxyDot(proxy: *const Proxy, v: u32, x_bf16: []const u16, d: u32) f32 {
    const qrow = proxy.wq[@as(usize, v) * d ..][0..d];
    var dot: f32 = 0.0;
    for (0..d) |j| {
        dot = @mulAdd(f32, @as(f32, @floatFromInt(qrow[j])), bf16ToFloat(x_bf16[j]), dot);
    }
    return dot * proxy.scale[v];
}

pub fn exactDot(raw_bf16: []const u8, v: u32, x_bf16: []const u16, d: u32) f32 {
    const row = raw_bf16[@as(usize, v) * d * 2 ..][0 .. @as(usize, d) * 2];
    var s: f32 = 0.0;
    for (0..d) |j| {
        const w = bf16ToFloat(std.mem.readInt(u16, row[j * 2 ..][0..2], .little));
        s = @mulAdd(f32, w, bf16ToFloat(x_bf16[j]), s);
    }
    return s;
}

pub const CpuArgmaxResult = struct {
    id: u32,
    val: f32,
    candidates: u32,
    fallback: bool,
};

/// CPU reference mirroring `fn_lazy_head_{prep,scan_q8,rescore_bf16,fallback_bf16}` with BF16 tie-breaking.
pub fn cpuCertifiedArgmax(
    gpa: std.mem.Allocator,
    raw_bf16: []const u8,
    proxy: *const Proxy,
    x_bf16: []const u16,
    v_count: u32,
    d: u32,
    cand_cap: u32,
) !CpuArgmaxResult {
    var sq: f32 = 0.0;
    for (x_bf16[0..d]) |xb| {
        const xf = bf16ToFloat(xb);
        if (!std.math.isFinite(xf)) return .{ .id = 0, .val = std.math.nan(f32), .candidates = 0, .fallback = true };
        sq = @mulAdd(f32, xf, xf, sq);
    }
    const x_norm = @sqrt(sq);
    if (!std.math.isFinite(x_norm)) return .{ .id = 0, .val = std.math.nan(f32), .candidates = 0, .fallback = true };

    var best_lb: f32 = -std.math.inf(f32);
    var best_sq: f32 = -std.math.inf(f32);
    var v_star: u32 = 0;

    var cand_ids: std.ArrayListUnmanaged(u32) = .empty;
    defer cand_ids.deinit(gpa);
    var cand_ubs: std.ArrayListUnmanaged(f32) = .empty;
    defer cand_ubs.deinit(gpa);
    var total_cand: u32 = 0;

    for (0..v_count) |vi| {
        const v: u32 = @intCast(vi);
        const s_q = proxyDot(proxy, v, x_bf16, d);
        const m = proxy.err[v] * x_norm;
        const lb = s_q - m;
        const ub = s_q + m;
        if (lb > best_lb) best_lb = lb;
        if (s_q > best_sq or (s_q == best_sq and v < v_star)) {
            best_sq = s_q;
            v_star = v;
        }
        const thresh = best_lb - bf16Slack(best_lb);
        if (!(ub < thresh)) {
            total_cand += 1;
            if (cand_ids.items.len < cand_cap) {
                try cand_ids.append(gpa, v);
                try cand_ubs.append(gpa, ub);
            }
        }
    }

    if (total_cand == 0 or total_cand > cand_cap) {
        var best_bf: f32 = -std.math.inf(f32);
        var best_id: u32 = 0;
        for (0..v_count) |vi| {
            const v: u32 = @intCast(vi);
            const sb = bf16Round(exactDot(raw_bf16, v, x_bf16, d));
            if (sb > best_bf or (sb == best_bf and v < best_id)) {
                best_bf = sb;
                best_id = v;
            }
        }
        return .{ .id = best_id, .val = best_bf, .candidates = total_cand, .fallback = true };
    }

    const star_f32 = exactDot(raw_bf16, v_star, x_bf16, d);
    const prune_thresh = star_f32 - bf16Slack(star_f32);
    var best_bf: f32 = bf16Round(star_f32);
    var best_id: u32 = v_star;

    for (cand_ids.items, cand_ubs.items) |v, ub| {
        if (ub < prune_thresh) continue;
        const sb = bf16Round(exactDot(raw_bf16, v, x_bf16, d));
        if (sb > best_bf or (sb == best_bf and v < best_id)) {
            best_bf = sb;
            best_id = v;
        }
    }
    return .{ .id = best_id, .val = best_bf, .candidates = total_cand, .fallback = false };
}
