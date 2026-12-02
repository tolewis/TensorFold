//! TF_DS_LOOP_ADAPTER's launches (loop.cu): each one a fixed grid from the shapes alone, no host synchronization and
//! no allocation, so a CUDA graph can hold them. The scratch they write (z, stats) is the caller's (WP-L2's LoopRound).
//!
//!   loraAdd      one LoRA site: out (bf16 / fp16 rounded once, fp32 added) += scale mask (x @ A) @ B   (2 launches)
//!   rotAddF16    the wo_b input after the decode wo_a site: xb += rot(du), wo_b's suh and H_128     (1 launch)
//!   entry        WorkspaceEntry on [R, hc, D] streams (3 launches; a zero slot: one copy of the anchor)
//!   entryMixer   the v2 cross-pass mixer (3 launches)
//!   loopCd       LoopCD-Hidden (1 launch; omega 0 in place: none)
//!   addMaskedBf16, selectRowsBf16, sharedAct, maskSlot, addScaledF32: the glue of 2.3 / 2.4 (1 launch each)
//!
//! A mask is fp32 [R] row flags (0: the row is untouched bit for bit), or 0 for every row on.
const std = @import("std");
const cuda = @import("cuda");

pub const threads = 256;
/// k values a split of a LoRA site's down GEMV, and of the entry's (multiples of loop.cu's KC = 64).
pub const lora_kc = 128;
pub const entry_kc = 256;
/// The largest LoRA rank the site kernels take (lora_up_add's z cache), and the entry's.
pub const max_lora_rank = 32;
pub const max_entry_rank = 128;

/// Element types of the kernels' dtype arguments (loop.cu Dt).
pub const Dt = enum(c_int) { bf16 = 0, f16 = 1, f32 = 2 };

/// loop.cu EntryMode.
pub const EntryMode = enum(c_int) { full = 0, anchor_only = 1, mixer = 2 };

/// One LoRA site's device tensors as the kernels read them: A fp32 [k, r] row-major, B fp32 [r, *] with row stride ldb
/// (n of its columns used here).
pub const Site = struct { a: u64, b: u64, k: u32, n: u32, r: u32, ldb: u32 };

/// The down GEMV's thread layout (loop.cu down()): rpad = 1 << rlog >= r lanes, 1 << kplog k phases, 1 << rglog groups
/// of 8 rows (rlog + kplog + rglog = 8, 256 threads); splits of kc k values on grid.x, row blocks on grid.y.
pub const DownPlan = struct { rlog: u5, kplog: u5, rglog: u5, kc: u32, splits: u32, row_blocks: u32 };

/// As few row groups as hold `rows` (at most 16: loop.cu stages 128 rows), the k phases the rest of the block.
pub fn planDown(r: u32, rows: u32, k: u32, kc: u32) DownPlan {
    var p: DownPlan = .{ .rlog = 0, .kplog = 0, .rglog = 0, .kc = kc, .splits = 0, .row_blocks = 0 };
    while ((@as(u32, 1) << p.rlog) < r) p.rlog += 1;
    const need = (rows + 7) / 8;
    while ((@as(u32, 1) << p.rglog) < need and p.rglog < 4 and p.rlog + p.rglog < 8) p.rglog += 1;
    p.kplog = 8 - p.rlog - p.rglog;
    p.splits = (k + kc - 1) / kc;
    const block_rows = @as(u32, 8) << p.rglog;
    p.row_blocks = (rows + block_rows - 1) / block_rows;
    return p;
}

/// fp32 values of a LoRA site's z scratch at `rows` rows: one partial a k split.
pub fn loraZFloats(rows: usize, k: usize, r: usize) usize {
    return (k + lora_kc - 1) / lora_kc * rows * r;
}

/// fp32 values of the entry's z scratch at M = R hc stream rows (the 2 D inputs of the full entry).
pub fn entryZFloats(m: usize, d: usize, r: usize) usize {
    return (2 * d + entry_kc - 1) / entry_kc * m * r;
}

/// Every kernel of the dsv41_loop image.
pub const Kernels = struct {
    lora_down: [3]cuda.Function,
    lora_up_add: [3]cuda.Function,
    entry_stats: cuda.Function,
    entry_down: cuda.Function,
    entry_out: cuda.Function,
    entry_mixer_out: cuda.Function,
    cd: cuda.Function,
    rot_add_f16: cuda.Function,
    add_masked_bf16: cuda.Function,
    select_rows_bf16: cuda.Function,
    shared_act: cuda.Function,
    mask_slot: cuda.Function,
    add_scaled_f32: cuda.Function,

    pub const names = [_][:0]const u8{
        "dsv41_loop_lora_down_bf16",   "dsv41_loop_lora_down_f16",    "dsv41_loop_lora_down_f32",
        "dsv41_loop_lora_up_add_bf16", "dsv41_loop_lora_up_add_f16",  "dsv41_loop_lora_up_add_f32",
        "dsv41_loop_entry_stats",      "dsv41_loop_entry_down",       "dsv41_loop_entry_out",
        "dsv41_loop_entry_mixer_out",  "dsv41_loop_cd",               "dsv41_loop_rot_add_f16",
        "dsv41_loop_add_masked_bf16",  "dsv41_loop_select_rows_bf16", "dsv41_loop_shared_act",
        "dsv41_loop_mask_slot",        "dsv41_loop_add_scaled_f32",
    };

    pub fn load(m: cuda.Module) cuda.Error!Kernels {
        var k: Kernels = undefined;
        for (0..3) |i| {
            k.lora_down[i] = try m.function(names[i]);
            k.lora_up_add[i] = try m.function(names[3 + i]);
        }
        k.entry_stats = try m.function(names[6]);
        k.entry_down = try m.function(names[7]);
        k.entry_out = try m.function(names[8]);
        k.entry_mixer_out = try m.function(names[9]);
        k.cd = try m.function(names[10]);
        k.rot_add_f16 = try m.function(names[11]);
        k.add_masked_bf16 = try m.function(names[12]);
        k.select_rows_bf16 = try m.function(names[13]);
        k.shared_act = try m.function(names[14]);
        k.mask_slot = try m.function(names[15]);
        k.add_scaled_f32 = try m.function(names[16]);
        return k;
    }
};

/// The dsv41_loop module: cuModuleLoadData of the embedded fatbin (error.NoLoopKernels in a host-only build).
pub fn loadModule(d: *const cuda.Driver) !cuda.Module {
    if (!cuda.kernels.available) return error.NoLoopKernels;
    return cuda.Module.load(d, cuda.kernels.dsv41_loop);
}

fn ci(v: anytype) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn go(f: cuda.Function, gx: u32, gy: u32, block: u32, s: cuda.Stream, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = block } }, s, a);
}

/// One LoRA site on `rows` rows: z (loraZFloats(rows, site.k, site.r) fp32) = x @ A by k splits, then out[row, :n]
/// (row stride ldo) += scale mask[row] (z @ B), rounded as lora_round: trainer (bf16 / fp16: out = round(out +
/// round(d)); fp32: out += d). x: [rows, k] of x_dt, row stride ldx (elements).
pub fn loraAdd(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, x_dt: Dt, site: Site, out: u64, ldo: usize, out_dt: Dt, scale: f32, mask: u64, rows: usize, z: u64) !void {
    if (rows == 0) return;
    if (site.r == 0 or site.r > max_lora_rank) return error.LoopRank;
    const p = planDown(site.r, @intCast(rows), site.k, lora_kc);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(ci(ldx));
    a.add(site.a);
    a.add(ci(site.k));
    a.add(ci(site.r));
    a.add(ci(p.rlog));
    a.add(ci(p.kplog));
    a.add(ci(p.kc));
    a.add(mask);
    a.add(ci(rows));
    a.add(z);
    try go(k.lora_down[@intCast(@backingInt(x_dt))], p.splits, p.row_blocks, threads, s, &a);
    var b: cuda.Args = .{};
    b.add(z);
    b.add(ci(p.splits));
    b.add(site.b);
    b.add(ci(site.ldb));
    b.add(ci(site.n));
    b.add(ci(site.r));
    b.add(out);
    b.add(ci(ldo));
    b.add(scale);
    b.add(mask);
    b.add(ci(rows));
    try go(k.lora_up_add[@intCast(@backingInt(out_dt))], @intCast(rows), cdiv(site.n, threads), threads, s, &b);
}

/// xb[row, off + c] (fp16, row stride ldx) += ((du[row, c] * suh[off + c]) @ H_128) / sqrt(128) for c < cols (a
/// multiple of 128), rounded once; du bf16 with row stride ldd. Rows the mask turns off are not written.
pub fn rotAddF16(k: *const Kernels, s: cuda.Stream, du: u64, ldd: usize, suh: u64, xb: u64, ldx: usize, off: usize, cols: usize, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    if (cols % 128 != 0) return error.LoopShape;
    var a: cuda.Args = .{};
    a.add(du);
    a.add(ci(ldd));
    a.add(suh);
    a.add(xb);
    a.add(ci(ldx));
    a.add(ci(off));
    a.add(ci(cols));
    a.add(ci(rows));
    a.add(mask);
    try go(k.rot_add_f16, @intCast(rows), cdiv(cols, 512), 128, s, &a);
}

/// One entry slot's device tensors: A fp32 [2 D, r], B fp32 [r, D], gs / gm fp32 [hc, D]; zero: gs and gm all 0.
pub const EntryArgs = struct { a: u64, b: u64, gs: u64, gm: u64, r: u32, zero: bool };

/// Entry scratch: st fp32 [R hc, 4], z fp32 entryZFloats(R hc, D, r).
pub const EntryScratch = struct { st: u64, z: u64 };

/// WorkspaceEntry: out [R, hc, D] bf16 = entry(anchor, state) a stream row (row stride ld for all three; out may be
/// state, not anchor). anchor_only: (anchor, anchor) with gs 0 and A's state half 0. A zero slot: out = anchor, one
/// device copy (DESIGN's short-circuit, bitwise). Rows the mask turns off: out = anchor bitwise.
pub fn entry(k: *const Kernels, s: cuda.Stream, e: EntryArgs, mode: EntryMode, anchor: u64, state: u64, out: u64, ld: usize, d: usize, hc: usize, R: usize, mask: u64, sc: EntryScratch) !void {
    if (R == 0) return;
    if (mode == .mixer) return error.LoopShape;
    if (e.zero) {
        if (out != anchor) try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(out, anchor, R * hc * ld * 2, s.handle), "cuMemcpyDtoDAsync");
        return;
    }
    if (e.r == 0 or e.r > max_entry_rank) return error.LoopRank;
    const M = R * hc;
    const st = if (mode == .anchor_only) anchor else state;
    var a: cuda.Args = .{};
    a.add(anchor);
    a.add(st);
    a.add(ci(ld));
    a.add(ci(d));
    a.add(sc.st);
    try go(k.entry_stats, @intCast(M), 1, threads, s, &a);
    const p = planDown(e.r, @intCast(M), @intCast(2 * d), entry_kc);
    var b: cuda.Args = .{};
    b.add(anchor);
    b.add(st);
    b.add(ci(ld));
    b.add(sc.st);
    b.add(e.a);
    b.add(ci(d));
    b.add(ci(e.r));
    b.add(ci(p.rlog));
    b.add(ci(p.kplog));
    b.add(ci(p.kc));
    b.add(@backingInt(mode));
    b.add(mask);
    b.add(ci(hc));
    b.add(ci(M));
    b.add(sc.z);
    try go(k.entry_down, p.splits, p.row_blocks, threads, s, &b);
    var o: cuda.Args = .{};
    o.add(anchor);
    o.add(st);
    o.add(ci(ld));
    o.add(sc.st);
    o.add(sc.z);
    o.add(ci(p.splits));
    o.add(e.b);
    o.add(e.gs);
    o.add(e.gm);
    o.add(ci(d));
    o.add(ci(e.r));
    o.add(@backingInt(mode));
    o.add(mask);
    o.add(ci(hc));
    o.add(ci(M));
    o.add(out);
    o.add(ci(ld));
    try go(k.entry_out, @intCast(M), cdiv(d, threads), threads, s, &o);
}

/// One v2 mixer's device tensors: A fp32 [D, r], B fp32 [r, D], g / dk fp32 [hc, D].
pub const MixerArgs = struct { a: u64, b: u64, g: u64, dk: u64, r: u32 };

/// The v2 cross-pass mixer, in place: x = bf16(x + dk x + g ((rmsnorm(m_prev) @ A) @ B)) a stream row (row stride ld
/// for both). Rows the mask turns off are not written.
pub fn entryMixer(k: *const Kernels, s: cuda.Stream, mx: MixerArgs, x: u64, m_prev: u64, ld: usize, d: usize, hc: usize, R: usize, mask: u64, sc: EntryScratch) !void {
    if (R == 0) return;
    if (mx.r == 0 or mx.r > max_lora_rank) return error.LoopRank;
    const M = R * hc;
    var a: cuda.Args = .{};
    a.add(m_prev);
    a.add(m_prev);
    a.add(ci(ld));
    a.add(ci(d));
    a.add(sc.st);
    try go(k.entry_stats, @intCast(M), 1, threads, s, &a);
    const p = planDown(mx.r, @intCast(M), @intCast(d), entry_kc);
    var b: cuda.Args = .{};
    b.add(m_prev);
    b.add(m_prev);
    b.add(ci(ld));
    b.add(sc.st);
    b.add(mx.a);
    b.add(ci(d));
    b.add(ci(mx.r));
    b.add(ci(p.rlog));
    b.add(ci(p.kplog));
    b.add(ci(p.kc));
    b.add(@backingInt(EntryMode.mixer));
    b.add(mask);
    b.add(ci(hc));
    b.add(ci(M));
    b.add(sc.z);
    try go(k.entry_down, p.splits, p.row_blocks, threads, s, &b);
    var o: cuda.Args = .{};
    o.add(x);
    o.add(ci(ld));
    o.add(sc.z);
    o.add(ci(p.splits));
    o.add(mx.b);
    o.add(mx.g);
    o.add(mx.dk);
    o.add(ci(d));
    o.add(ci(mx.r));
    o.add(mask);
    o.add(ci(hc));
    o.add(ci(M));
    try go(k.entry_mixer_out, @intCast(M), cdiv(d, threads), threads, s, &o);
}

/// LoopCD-Hidden: out = bf16(pushed (rms(f) / rms(pushed))), pushed = f + omega (f - ref), a stream row (row stride ld
/// for all three; out may be f). Rows the mask turns off: out = f bitwise. omega 0 in place issues no launch.
pub fn loopCd(k: *const Kernels, s: cuda.Stream, f: u64, ref: u64, ld: usize, omega: f32, d: usize, hc: usize, R: usize, mask: u64, out: u64) !void {
    if (R == 0) return;
    if (omega == 0 and out == f) return;
    var a: cuda.Args = .{};
    a.add(f);
    a.add(ref);
    a.add(ci(ld));
    a.add(omega);
    a.add(ci(d));
    a.add(mask);
    a.add(ci(hc));
    a.add(out);
    a.add(ci(ld));
    try go(k.cd, @intCast(R * hc), 1, threads, s, &a);
}

/// dst[row, :n] = bf16(dst + src) on the rows the mask keeps on (row strides ldd, lds).
pub fn addMaskedBf16(k: *const Kernels, s: cuda.Stream, dst: u64, ldd: usize, src: u64, lds: usize, n: usize, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(ci(ldd));
    a.add(src);
    a.add(ci(lds));
    a.add(ci(n));
    a.add(ci(rows));
    a.add(mask);
    try go(k.add_masked_bf16, @intCast(rows), cdiv(n, threads), threads, s, &a);
}

/// dst[row] = mask[row] != 0 ? a[row] : b[row], bit for bit (bf16 [rows, n], row stride ld for all three).
pub fn selectRowsBf16(k: *const Kernels, s: cuda.Stream, dst: u64, a_rows: u64, b_rows: u64, ld: usize, n: usize, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(a_rows);
    a.add(b_rows);
    a.add(ci(ld));
    a.add(ci(n));
    a.add(ci(rows));
    a.add(mask);
    try go(k.select_rows_bf16, @intCast(rows), cdiv(n, threads), threads, s, &a);
}

/// The shared expert's act (exl3_experts' ACT_F32): h = silu(min(g + dg, lim)) clamp(u + du, -lim, lim), g / u / dg /
/// du fp32 [rows, n] with row stride ld (dg, du may be 0), h of out_dt with row stride ldh; rows turned off write 0.
pub fn sharedAct(k: *const Kernels, s: cuda.Stream, g: u64, u: u64, dg: u64, du: u64, ld: usize, lim: f32, h: u64, ldh: usize, out_dt: Dt, n: usize, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(g);
    a.add(u);
    a.add(dg);
    a.add(du);
    a.add(ci(ld));
    a.add(lim);
    a.add(h);
    a.add(ci(ldh));
    a.add(@backingInt(out_dt));
    a.add(ci(n));
    a.add(ci(rows));
    a.add(mask);
    try go(k.shared_act, @intCast(rows), cdiv(n, threads), threads, s, &a);
}

/// wsh[row] = mw[row, slot]; mw[row, slot] = 0 on the rows the mask keeps on (mw fp32 [rows, sl]).
pub fn maskSlot(k: *const Kernels, s: cuda.Stream, mw: u64, sl: usize, slot: usize, wsh: u64, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(mw);
    a.add(ci(sl));
    a.add(ci(slot));
    a.add(wsh);
    a.add(ci(rows));
    a.add(mask);
    try go(k.mask_slot, cdiv(rows, threads), 1, threads, s, &a);
}

/// pm[row, :n] += mask[row] wsh[row] y[row, :n] on the rows the mask keeps on (fp32, row strides ldp, ldy).
pub fn addScaledF32(k: *const Kernels, s: cuda.Stream, pm: u64, ldp: usize, y: u64, ldy: usize, wsh: u64, n: usize, rows: usize, mask: u64) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(pm);
    a.add(ci(ldp));
    a.add(y);
    a.add(ci(ldy));
    a.add(wsh);
    a.add(ci(n));
    a.add(ci(rows));
    a.add(mask);
    try go(k.add_scaled_f32, @intCast(rows), cdiv(n, threads), threads, s, &a);
}

test "loop down plan: 256 threads, the rows held, the splits" {
    // decode: r 16, one row: 16 lanes, 16 k phases, one row group; 5120 k in 40 splits of 128
    const p1 = planDown(16, 1, 5120, lora_kc);
    try std.testing.expectEqual(@as(u5, 4), p1.rlog);
    try std.testing.expectEqual(@as(u5, 0), p1.rglog);
    try std.testing.expectEqual(@as(u5, 4), p1.kplog);
    try std.testing.expectEqual(@as(u32, 40), p1.splits);
    try std.testing.expectEqual(@as(u32, 1), p1.row_blocks);
    // 24 rows: 4 groups (32 rows), one block
    const p24 = planDown(16, 24, 1280, lora_kc);
    try std.testing.expectEqual(@as(u5, 2), p24.rglog);
    try std.testing.expectEqual(@as(u32, 1), p24.row_blocks);
    try std.testing.expectEqual(@as(u32, 10), p24.splits);
    // prefill after the replay cut: 129 rows at r 32: 8 groups (64 rows), 3 blocks; r 16: 16 groups, 2 blocks
    const p129 = planDown(32, 129, 4096, lora_kc);
    try std.testing.expectEqual(@as(u5, 3), p129.rglog);
    try std.testing.expectEqual(@as(u5, 0), p129.kplog);
    try std.testing.expectEqual(@as(u32, 3), p129.row_blocks);
    try std.testing.expectEqual(@as(u32, 2), planDown(16, 129, 4096, lora_kc).row_blocks);
    // the entry: r 128, 96 stream rows (R 24): 2 groups of 8, 6 blocks, 10240 k in 40 splits
    const pe = planDown(128, 96, 10240, entry_kc);
    try std.testing.expectEqual(@as(u5, 7), pe.rlog);
    try std.testing.expectEqual(@as(u5, 1), pe.rglog);
    try std.testing.expectEqual(@as(u5, 0), pe.kplog);
    try std.testing.expectEqual(@as(u32, 6), pe.row_blocks);
    try std.testing.expectEqual(@as(u32, 40), pe.splits);
    // every plan: 256 threads, rows covered, at most 128 staged rows
    for ([_]u32{ 1, 2, 4, 8, 16, 32, 128 }) |r| for ([_]u32{ 1, 3, 7, 8, 9, 24, 96, 129, 516 }) |rows| {
        const p = planDown(r, rows, 5120, lora_kc);
        try std.testing.expectEqual(@as(u32, 8), @as(u32, p.rlog) + p.kplog + p.rglog);
        try std.testing.expect((@as(u32, 1) << p.rlog) >= r);
        try std.testing.expect((@as(u32, 8) << p.rglog) <= 128);
        try std.testing.expect(p.row_blocks * (@as(u32, 8) << p.rglog) >= rows);
    };
    // scratch: 40 splits x 129 rows x 32 at most for a site; the entry at R 24
    try std.testing.expectEqual(@as(usize, 40 * 129 * 32), loraZFloats(129, 5120, 32));
    try std.testing.expectEqual(@as(usize, 40 * 96 * 128), entryZFloats(96, 5120, 128));
}

test "loop kernel names: one each, loop.cu's extern C symbols" {
    try std.testing.expectEqual(@as(usize, 17), Kernels.names.len);
    for (Kernels.names, 0..) |a, i| {
        try std.testing.expect(std.mem.startsWith(u8, a, "dsv41_loop_"));
        for (Kernels.names[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a, b));
    }
}
