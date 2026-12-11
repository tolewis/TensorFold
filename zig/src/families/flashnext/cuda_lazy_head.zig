//! WP-2B1 lazy lm_head host contract (pure-std): load-time Q4-G32 asymmetric quantizer, exact FP64
//! residual-norm bound computer, packBf16 element-lookup mirror, LazyHeadScratch ABI mirror, and
//! 3-stage CPU reference oracle. Gated behind TF_FLASHNEXT_LAZY_HEAD=1 (default OFF).
const std = @import("std");

pub const dim: u32 = 2048; // D
pub const groups: u32 = 64; // G = D / 32
pub const group_size: u32 = 32; // elements per quantization group
pub const max_rows: u32 = 16; // plain c=1..16, DFlash2 c=1 (8) and c=2 (16), draft (7)
pub const max_cand: u32 = 4096; // fail-closed overflow threshold
pub const scan_grid: u32 = 680; // 4 x 170 SMs on sm_120
pub const scan_block: u32 = 256; // 8 warps per block
pub const scan_warps: u32 = scan_grid * (scan_block / 32); // 5440 contiguous row slices
pub const default_vocab: u32 = 248320; // Qwen4-35B-A3B V

pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_LAZY_HEAD";
pub const fatbin_symbol: [:0]const u8 = "flashnext_lazy_head";
pub const default_enabled: bool = false;

pub const prep_symbol: [:0]const u8 = "fn_lazy_head_prep";
pub const scan_symbol: [:0]const u8 = "fn_lazy_head_scan_q4";
pub const rescore_symbol: [:0]const u8 = "fn_lazy_head_rescore_bf16";
pub const fallback_symbol: [:0]const u8 = "fn_lazy_head_fallback_bf16";
pub const draft_logits_symbol: [:0]const u8 = "fn_lazy_head_draft_logits_q4";

/// Env flag parser: "1" / "true" enables; unset, blank, "0", "false", or other strings leave it off.
pub fn enabled(flag: ?[]const u8) bool {
    const s = flag orelse return default_enabled;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

/// Live process env check for TF_FLASHNEXT_LAZY_HEAD.
pub fn enabledEnv() bool {
    const raw = std.c.getenv(env_flag) orelse return default_enabled;
    return enabled(std.mem.span(raw));
}

/// Device scratch mirroring LazyHeadScratch in flashnext_lazy_head.cu byte-for-byte.
pub const LazyHeadScratch = extern struct {
    x_nonfinite: [max_rows]u32,
    x_norm: [max_rows]f32,
    g_best_lb: [max_rows]u32,
    g_best_sq: [max_rows]u64,
    cand_cnt: [max_rows]u32,
    fallback_flag: [max_rows]u32,
    out_id: [max_rows]u32,
    out_val: [max_rows]f32,
    x_sum: [max_rows * groups]f32,
    cand_ids: [max_rows * max_cand]u32,
    cand_ub: [max_rows * max_cand]f32,
};

pub const scratch_bytes: usize = @sizeOf(LazyHeadScratch);
pub const wq_bytes_per_row: usize = groups * 16; // 1,024 B/row
pub const sz_bytes_per_row: usize = groups * 4; // 256 B/row
pub const err_bytes_per_row: usize = 4; // 4 B/row

pub fn wqBytes(v: u32) usize {
    return @as(usize, v) * wq_bytes_per_row;
}

pub fn szBytes(v: u32) usize {
    return @as(usize, v) * sz_bytes_per_row;
}

pub fn errBytes(v: u32) usize {
    return @as(usize, v) * err_bytes_per_row;
}

/// Dynamic shared memory for fn_lazy_head_scan_q4: rows * D * 2 B.
pub fn scanSmem(rows: u32) u32 {
    return rows * dim * 2;
}

/// Dynamic shared memory for fn_lazy_head_draft_logits_q4: rows * (D * 2 + G * 4) B.
pub fn draftSmem(rows: u32) u32 {
    return rows * (dim * 2 + groups * 4);
}

/// BF16 bits -> exact f32.
pub inline fn bf16ToFloat(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact IEEE-754 binary16 conversion (RTNE) via Zig native f16.
pub inline fn toHalf(f: f32) u16 {
    return @bitCast(@as(f16, @floatCast(f)));
}

/// Exact IEEE-754 binary16 -> f32.
pub inline fn fromHalf(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

/// Pack half2(scale, zero) matching CUDA half2 little-endian layout (low 16b = scale, high 16b = zero).
pub inline fn packHalf2(scale: u16, zero: u16) u32 {
    return (@as(u32, zero) << 16) | @as(u32, scale);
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

/// Padded row count for qmmf.packBf16 (multiple of 128).
pub fn npad(v: u32) u32 {
    return ((v + 127) / 128) * 128;
}

pub const Proxy = struct {
    wq: []u32, // [V * 64 * 4] u32 (uint4 per group)
    sz: []u32, // [V * 64] u32 (half2(scale, zero) per group)
    err: []f32, // [V] f32 certified residual L2 bound

    pub fn deinit(self: *Proxy, gpa: std.mem.Allocator) void {
        gpa.free(self.wq);
        gpa.free(self.sz);
        gpa.free(self.err);
        self.* = undefined;
    }
};

/// Quantize a contiguous slice of vocab rows `[v0, v1)` from little-endian BF16 bytes `[V, D]`.
fn quantizeSlice(raw_bf16: []const u8, v0: usize, v1: usize, d: usize, wq: []u32, sz: []u32, err: []f32) void {
    const g_count = d / group_size;
    for (v0..v1) |vi| {
        const row_bytes = raw_bf16[vi * d * 2 ..][0 .. d * 2];
        var err_sq: f64 = 0.0;
        for (0..g_count) |gi| {
            var wf: [group_size]f32 = undefined;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            const g_off = gi * group_size * 2;
            for (0..group_size) |j| {
                const bits = std.mem.readInt(u16, row_bytes[g_off + j * 2 ..][0..2], .little);
                const val = bf16ToFloat(bits);
                wf[j] = val;
                if (val < lo) lo = val;
                if (val > hi) hi = val;
            }
            const zero_h: u16 = toHalf(lo);
            const zero_f: f32 = fromHalf(zero_h);
            const span: f32 = hi - lo;
            const scale_h: u16 = if (span > 0.0 and std.math.isFinite(span)) toHalf(span / 15.0) else 0;
            const scale_f: f32 = fromHalf(scale_h);
            sz[vi * g_count + gi] = packHalf2(scale_h, zero_h);

            const inv_scale: f32 = if (scale_f > 0.0 and std.math.isFinite(scale_f)) 1.0 / scale_f else 0.0;
            var bytes: [16]u8 = undefined;
            for (0..16) |b| {
                const w0 = wf[2 * b];
                const w1 = wf[2 * b + 1];
                const q0: u8 = if (inv_scale > 0.0) blk: {
                    const qf = @round((w0 - zero_f) * inv_scale);
                    const c = std.math.clamp(qf, 0.0, 15.0);
                    break :blk @intFromFloat(c);
                } else 0;
                const q1: u8 = if (inv_scale > 0.0) blk: {
                    const qf = @round((w1 - zero_f) * inv_scale);
                    const c = std.math.clamp(qf, 0.0, 15.0);
                    break :blk @intFromFloat(c);
                } else 0;
                bytes[b] = (q1 << 4) | q0;
                const wh0: f64 = @as(f64, zero_f) + @as(f64, scale_f) * @as(f64, @floatFromInt(q0));
                const wh1: f64 = @as(f64, zero_f) + @as(f64, scale_f) * @as(f64, @floatFromInt(q1));
                const r0 = @as(f64, w0) - wh0;
                const r1 = @as(f64, w1) - wh1;
                err_sq += r0 * r0 + r1 * r1;
            }
            const dst = wq[(vi * g_count + gi) * 4 ..][0..4];
            for (0..4) |wi| {
                dst[wi] = std.mem.readInt(u32, bytes[wi * 4 ..][0..4], .little);
            }
        }
        // Certified residual bound with 0.5% + 5e-4 margin covering FP32 dot/FMA rounding differences.
        err[vi] = @as(f32, @floatCast(@sqrt(err_sq) * 1.005 + 5e-4));
    }
}

/// Build Q4-G32 proxy buffers from raw little-endian BF16 weight bytes `[v, d]` (parallelized across CPU cores).
pub fn buildProxyBytes(gpa: std.mem.Allocator, raw_bf16: []const u8, v: u32, d: u32) !Proxy {
    if (d == 0 or d % group_size != 0) return error.InvalidShape;
    const expected_bytes = @as(usize, v) * @as(usize, d) * 2;
    if (raw_bf16.len != expected_bytes) return error.InvalidShape;
    const g_count: usize = d / group_size;
    const wq = try gpa.alloc(u32, @as(usize, v) * g_count * 4);
    errdefer gpa.free(wq);
    const sz = try gpa.alloc(u32, @as(usize, v) * g_count);
    errdefer gpa.free(sz);
    const err = try gpa.alloc(f32, @as(usize, v));
    errdefer gpa.free(err);

    const max_threads: usize = 8;
    const cpu_n: usize = @min(max_threads, std.Thread.getCpuCount() catch 1);
    const workers: usize = if (v >= 4096 and cpu_n > 1) cpu_n else 1;
    if (workers == 1) {
        quantizeSlice(raw_bf16, 0, v, d, wq, sz, err);
        return .{ .wq = wq, .sz = sz, .err = err };
    }
    var handles: [max_threads]?std.Thread = @splat(null);
    const per = (@as(usize, v) + workers - 1) / workers;
    for (0..workers) |t| {
        const v0 = @min(@as(usize, v), t * per);
        const v1 = @min(@as(usize, v), v0 + per);
        if (v0 >= v1) continue;
        handles[t] = std.Thread.spawn(.{}, quantizeSlice, .{ raw_bf16, v0, v1, @as(usize, d), wq, sz, err }) catch blk: {
            quantizeSlice(raw_bf16, v0, v1, d, wq, sz, err);
            break :blk null;
        };
    }
    for (handles[0..workers]) |h| if (h) |th| th.join();
    return .{ .wq = wq, .sz = sz, .err = err };
}

/// Build Q4-G32 proxy from a host-endian u16 BF16 slice `[v * d]`.
pub fn buildProxy(gpa: std.mem.Allocator, w: []const u16, v: u32, d: u32) !Proxy {
    return buildProxyBytes(gpa, std.mem.sliceAsBytes(w), v, d);
}

/// Factored proxy dot matching fn_lazy_head_scan_q4: sum_g (z_g * sum_j x_j + s_g * sum_j q_j * x_j).
pub fn proxyDot(sz_group: []const u32, wq_group: []const u32, x_row: []const f32) f32 {
    var acc: f32 = 0.0;
    for (sz_group, 0..) |sw, gi| {
        const scale = fromHalf(@truncate(sw));
        const zero = fromHalf(@truncate(sw >> 16));
        const qw = wq_group[gi * 4 ..][0..4];
        var xsum: f32 = 0.0;
        var dot: f32 = 0.0;
        for (qw, 0..) |word_in, wi| {
            var word = word_in;
            for (0..8) |j| {
                const xval = x_row[gi * group_size + wi * 8 + j];
                xsum += xval;
                dot = @mulAdd(f32, @as(f32, @floatFromInt(word & 0xf)), xval, dot);
                word >>= 4;
            }
        }
        acc = @mulAdd(f32, zero, xsum, @mulAdd(f32, scale, dot, acc));
    }
    return acc;
}

/// Exact BF16 dot for row `w_row` against `x_row`.
pub fn exactRowDot(w_row: []const u16, x_row: []const f32) f32 {
    var s: f32 = 0.0;
    for (w_row, 0..) |val, k| s = @mulAdd(f32, bf16ToFloat(val), x_row[k], s);
    return s;
}

/// Brute-force exact BF16 argmax with lower-ID tie-breaking.
pub fn argmaxExact(w: []const u16, x_row: []const f32, v: u32, d: u32) u32 {
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..v) |vi| {
        const s = exactRowDot(w[vi * d ..][0..d], x_row);
        if (s > best_val or (s == best_val and vi < best_id)) {
            best_val = s;
            best_id = @intCast(vi);
        }
    }
    return best_id;
}

pub fn xNorm(x_row: []const f32) f32 {
    var s: f32 = 0.0;
    for (x_row) |val| s = @mulAdd(f32, val, val, s);
    return @sqrt(s);
}

pub fn isNonfinite(x_row: []const f32) bool {
    for (x_row) |v| if (!std.math.isFinite(v)) return true;
    return false;
}

pub const Result = struct {
    id: u32,
    val: f32,
    fallback: bool,
    cand_count: usize = 0,
};

/// 3-stage CPU oracle mirroring prep -> scan_q4 -> rescore_bf16 -> fallback_bf16.
/// `err_override` replaces `proxy.err[v]` for planted negative-control testing.
pub fn pipeline(gpa: std.mem.Allocator, w: []const u16, x_row: []const f32, v: u32, d: u32, proxy: Proxy, err_override: ?f32) !Result {
    if (v == 0 or d == 0) return .{ .id = 0, .val = -std.math.inf(f32), .fallback = true };
    if (isNonfinite(x_row)) return .{ .id = 0, .val = std.math.nan(f32), .fallback = true };
    const norm = xNorm(x_row);
    if (!std.math.isFinite(norm)) return .{ .id = 0, .val = std.math.nan(f32), .fallback = true };

    const g_count = d / group_size;
    var best_lb: f32 = -std.math.inf(f32);
    var best_sq: f32 = -std.math.inf(f32);
    var star_id: u32 = 0;
    var cand_ids: std.ArrayListUnmanaged(u32) = .empty;
    defer cand_ids.deinit(gpa);
    var cand_ubs: std.ArrayListUnmanaged(f32) = .empty;
    defer cand_ubs.deinit(gpa);
    var overflow = false;

    for (0..v) |vi| {
        const sq = proxyDot(
            proxy.sz[vi * g_count ..][0..g_count],
            proxy.wq[vi * g_count * 4 ..][0 .. g_count * 4],
            x_row,
        );
        const m = (err_override orelse proxy.err[vi]) * norm;
        const lb = sq - m;
        const ub = sq + m;
        if (!std.math.isFinite(sq) or !std.math.isFinite(m) or !std.math.isFinite(lb) or !std.math.isFinite(ub)) {
            overflow = true;
            break;
        }
        if (lb > best_lb) best_lb = lb;
        if (sq > best_sq or (sq == best_sq and vi < star_id)) {
            best_sq = sq;
            star_id = @intCast(vi);
        }
        if (!(ub < best_lb)) {
            if (cand_ids.items.len < max_cand) {
                try cand_ids.append(gpa, @intCast(vi));
                try cand_ubs.append(gpa, ub);
            } else {
                overflow = true;
            }
        }
    }

    if (overflow or cand_ids.items.len == 0) {
        const exact_id = argmaxExact(w, x_row, v, d);
        const exact_val = exactRowDot(w[@as(usize, exact_id) * d ..][0..d], x_row);
        return .{ .id = exact_id, .val = exact_val, .fallback = true, .cand_count = cand_ids.items.len };
    }

    // Step A: exact top-1 pivot.
    var best_id: u32 = star_id;
    var best_val: f32 = exactRowDot(w[@as(usize, star_id) * d ..][0..d], x_row);
    // Step B: certified filter + exact rescore.
    for (cand_ids.items, cand_ubs.items) |vi, ub| {
        if (ub < best_val) continue;
        const s = exactRowDot(w[@as(usize, vi) * d ..][0..d], x_row);
        if (!std.math.isFinite(s)) return .{ .id = 0, .val = std.math.nan(f32), .fallback = true };
        if (s > best_val or (s == best_val and vi < best_id)) {
            best_val = s;
            best_id = vi;
        }
    }
    return .{ .id = best_id, .val = best_val, .fallback = false, .cand_count = cand_ids.items.len };
}
