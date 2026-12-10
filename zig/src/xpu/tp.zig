//! Multi-GPU Level Zero P2P collectives (TP=1, 2, 4) on Intel Xe2 using cross-device events and a 4-slot P2P ring.
const std = @import("std");
const ze = @import("ze");

pub const MAX_TP = 4;
pub const RING_SLOTS = 4;
pub const MAX_PIPE_STEPS = 256; // 64 layers * 2 collectives = 128 steps per forward; 256 leaves ample headroom
/// Threshold above which 2-shot P2P ReduceScatter + DMA AllGather replaces 1-shot P2P AllReduce.
pub const RS_THRESHOLD_BYTES: usize = 512 * 1024;
/// XPU_TP_SPIN=1: the most floats one tp2_allreduce_f32_spin call reduces (TP_SPIN_MAX_N4 * 4 in tp.cl): 48 rows of
/// up to 2560 (35B D=2048 and 125B D=2560), so every decode and verify call, and the XPU_MULTISLOT=1 shared verify pass
/// of up to 48 rows (6 streams of 8). Bigger calls (prompt chunks) keep the event path. The kernels take the row count
/// and the slot stride as arguments, so only the receive buffers grow (2 x 480 KiB a rank each).
pub const SPIN_MAX_ROWS: usize = 48;
pub const SPIN_MAX_F32: usize = SPIN_MAX_ROWS * 2560;
/// u32 words of a rank's spin flag buffer (each word on its own 64-byte cache line, stride 16 u32):
/// - 0: f32-spin arrival flag (also barrierSpin)
/// - 16: f32-spin epoch (also barrierSpin)
/// - 64..831: per-row arrival flags of the fused HC+norm spin (64 + r * 16, r = 0..47)
/// - 832..1599: per-row epochs of the fused HC+norm spin (832 + r * 16, r = 0..47)
pub const SPIN_FLAG_AT: usize = 0;
pub const SPIN_EPOCH_AT: usize = 16;
pub const SPIN_CTA_STRIDE: usize = 32;
pub const SPIN_ROW_FLAG_BASE: usize = 64;
pub const SPIN_ROW_EPOCH_BASE: usize = SPIN_ROW_FLAG_BASE + SPIN_MAX_ROWS * 16;
pub const SPIN_FLAG_WORDS: usize = SPIN_ROW_EPOCH_BASE + SPIN_MAX_ROWS * 16;
pub const SPIN_WG: usize = 256;
pub const SPIN_HC_NORM_WG: usize = 256;
pub const SPIN_MAX_CTAS: usize = 1;
pub const SPIN_HC_NORM_MAX_CTAS: usize = SPIN_MAX_ROWS;

/// Single-CTA WG=256 for tp2_allreduce_f32_spin (zero multi-Xe-core barrier overhead on R=1..48).
pub fn spinCtas(_: usize) usize {
    return 1;
}

/// One WG=256 CTA per row for tp2_allreduce_hc_norm_spin (parallel across Xe-cores for R=2..48).
pub fn spinHcNormCtas(rows: usize) usize {
    return rows;
}

/// Rows owned per CTA of tp2_allreduce_hc_norm_spin (1 row per CTA).
pub fn spinHcNormRowsPerCta(_: usize, _: usize) usize {
    return 1;
}

/// True when an AllReduce of `count_f32` floats runs on the spin kernel: spin mode is on, TP=2, and the call fits.
pub fn spinEligible(spin_mode: bool, tp: usize, count_f32: usize) bool {
    return spin_mode and tp == 2 and count_f32 > 0 and count_f32 <= SPIN_MAX_F32 and count_f32 % 4 == 0;
}

/// True when a fused TP=2 spin AllReduce + HC writeback + RMSNorm call is eligible.
pub fn spinHcNormEligibleArgs(spin_mode: bool, tp: usize, rows: usize, dims: usize) bool {
    return spin_mode and tp == 2 and rows >= 1 and rows <= SPIN_MAX_ROWS and (dims == 2048 or dims == 2560) and rows * dims <= SPIN_MAX_F32;
}

/// The receive slot of epoch `ep` (tp.cl: `ep & 1`).
pub fn spinSlot(ep: u32) u32 {
    return ep & 1;
}

/// The spin loop's exit test in tp.cl: the peer's flag has reached `ep` (wrap-safe signed difference).
pub fn spinArrived(flag: u32, ep: u32) bool {
    return @as(i32, @bitCast(flag -% ep)) >= 0;
}

/// The rank-ordered sum of tp2_allreduce_f32_spin: rank 0 adds peer to its own, rank 1 its own to rank 0's.
pub fn spinSum(rank: usize, mine: f32, peer: f32) f32 {
    return if (rank == 0) mine + peer else peer + mine;
}

/// XPU_TP_SP_HC=1|2: the row slice a TP=2 rank owns in a sequence-parallel HC sublayer. Rank 0 owns rows
/// [0, ceil(rows / 2)), rank 1 the rest, so odd row counts give rank 0 the extra row.
pub const SpSlice = struct { row0: usize, n: usize };

/// The rows of rank `rk` (0 or 1) of a `rows`-row TP=2 sequence-parallel HC sublayer.
pub fn spSlice(rows: usize, rk: usize) SpSlice {
    const r0_rows = (rows + 1) / 2;
    return if (rk == 0) .{ .row0 = 0, .n = r0_rows } else .{ .row0 = r0_rows, .n = rows - r0_rows };
}

/// Element layout of a TP=2 posted-write ReduceScatter of `rows` x `dims`: sender rank r pushes `push_n[r]` elements
/// from element `src_at[r]` of its send slot (the peer's slice) to the start of the peer's rs_buf slot; rank r's own
/// partial of its slice starts at element `mine_at[r]` of its send slot.
pub const RsPlan = struct { src_at: [2]usize, push_n: [2]usize, mine_at: [2]usize };

pub fn rsPlan(rows: usize, dims: usize) RsPlan {
    const sl0 = spSlice(rows, 0);
    const sl1 = spSlice(rows, 1);
    return .{
        .src_at = .{ sl1.row0 * dims, 0 },
        .push_n = .{ sl1.n * dims, sl0.n * dims },
        .mine_at = .{ 0, sl1.row0 * dims },
    };
}

/// Pointers of a TP=2 posted-write ReduceScatter: per rank, its own FP32 partial of its slice (`mine`, inside its
/// send slot) and the peer's partial of the same rows (`peer`, its receive slot; FP32 or BF16), both local.
pub const RsSlices = struct { slot: usize, mine: [2]*anyopaque, peer: [2]*anyopaque };

pub const Kernels = struct {
    ar2_f16: ze.H,
    ar4_f16: ze.H,
    rs2_f16: ze.H,
    rs4_f16: ze.H,
    ar2_bf16: ze.H,
    ar4_bf16: ze.H,
    ar2_f32: ze.H,
    ar4_f32: ze.H,
    rs4_f32: ze.H,
    push_bf16: ze.H, // tp2_push_f32_to_bf16 (XPU_TP_SP_HC=2)
};

pub const TpComm = struct {
    tp: usize,
    max_bytes: usize,
    rs_cap: usize = 0, // bytes of each rs_buf slot
    send_buf: [MAX_TP][RING_SLOTS]*anyopaque = undefined,
    rs_buf: [MAX_TP][RING_SLOTS]*anyopaque = undefined,
    k: [MAX_TP]Kernels = undefined,
    // [step * 2 * MAX_TP + kind * MAX_TP + rank], kind 0 = send ready, kind 1 = rs ready
    events: [MAX_PIPE_STEPS * 2 * MAX_TP]ze.H = @splat(null),
    step: usize = 0,
    mods: [MAX_TP]ze.H = @splat(null),
    // XPU_TP_SPIN=1 (enableSpin): peer-store AllReduce with device epoch flags and no Level Zero events
    spin_mode: bool = false,
    spin_used: bool = false,
    spin_k: [MAX_TP]ze.H = @splat(null),
    spin_hc_norm_k: [MAX_TP]ze.H = @splat(null),
    recv_buf: [MAX_TP]*anyopaque = undefined, // [2][SPIN_MAX_F32] f32, written by the peer (tp2_allreduce_f32_spin)
    hc_recv_buf: [MAX_TP]*anyopaque = undefined, // [2][SPIN_MAX_F32] f32, written by the peer (tp2_allreduce_hc_norm_spin)
    flag_buf: [MAX_TP]*anyopaque = undefined, // [SPIN_FLAG_WORDS] u32, the flag written by the peer
    spin_err: []u32 = &.{}, // host USM [MAX_TP * 16] u32: rank r's watchdog word at r * 16

    pub fn init(gpus: []ze.Gpu, tp_bin: []const u8, max_bytes: usize) !TpComm {
        if (gpus.len != 1 and gpus.len != 2 and gpus.len != 4) return error.InvalidTpDegree;
        var c: TpComm = .{
            .tp = gpus.len,
            .max_bytes = (max_bytes + 4095) / 4096 * 4096,
        };
        if (c.tp == 1) return c;

        const rs_cap = (c.max_bytes / c.tp + 4095) / 4096 * 4096;
        c.rs_cap = rs_cap;
        for (gpus, 0..) |*g, r| {
            for (0..RING_SLOTS) |s| {
                c.send_buf[r][s] = try g.deviceAllocUncompressed(c.max_bytes);
                c.rs_buf[r][s] = try g.deviceAllocUncompressed(rs_cap);
            }
            const m = try g.module(tp_bin);
            c.mods[r] = m;
            c.k[r] = .{
                .ar2_f16 = try loadK(g, m, "tp2_allreduce_f16"),
                .ar4_f16 = try loadK(g, m, "tp4_allreduce_f16"),
                .rs2_f16 = try loadK(g, m, "tp2_rs_f16"),
                .rs4_f16 = try loadK(g, m, "tp4_rs_f16"),
                .ar2_bf16 = try loadK(g, m, "tp2_allreduce_bf16"),
                .ar4_bf16 = try loadK(g, m, "tp4_allreduce_bf16"),
                .ar2_f32 = try loadK(g, m, "tp2_allreduce_f32"),
                .ar4_f32 = try loadK(g, m, "tp4_allreduce_f32"),
                .rs4_f32 = try loadK(g, m, "tp4_rs_f32"),
                .push_bf16 = try loadK(g, m, "tp2_push_f32_to_bf16"),
            };
        }
        // Make all ring buffers P2P-resident on every peer device in the shared context.
        for (gpus) |*g_dst| {
            for (0..c.tp) |r_src| {
                for (0..RING_SLOTS) |s| {
                    try g_dst.makeResident(c.send_buf[r_src][s], c.max_bytes);
                    try g_dst.makeResident(c.rs_buf[r_src][s], rs_cap);
                }
            }
        }
        try ze.Gpu.sharedEvents(gpus, c.events[0 .. MAX_PIPE_STEPS * 2 * c.tp]);
        return c;
    }

    fn loadK(g: *ze.Gpu, m: ze.H, name: [*:0]const u8) !ze.H {
        return loadKSize(g, m, name, 256);
    }

    fn loadKSize(g: *ze.Gpu, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
        const k = try g.kernel(m, name);
        try ze.check(g.api.zeKernelSetGroupSize(k, wg, 1, 1));
        try g.indirect(k);
        return k;
    }

    /// XPU_TP_SPIN=1 on TP=2: allocates the uncompressed receive slots and flags of each rank (zeroed, resident on
    /// both GPUs) and loads tp2_allreduce_f32_spin. Other TP degrees keep the event path (spin_mode stays false).
    pub fn enableSpin(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (c.tp != 2 or c.spin_mode) return;
        const recv_bytes = 2 * SPIN_MAX_F32 * 4;
        const flag_bytes = SPIN_FLAG_WORDS * 4;
        const err_bytes = MAX_TP * 16 * 4;
        const err_ptr: [*]u32 = @ptrCast(@alignCast(try gpus[0].hostAlloc(err_bytes)));
        c.spin_err = err_ptr[0 .. MAX_TP * 16];
        @memset(c.spin_err, 0);
        for (gpus, 0..) |*g, r| {
            c.recv_buf[r] = try g.deviceAllocUncompressed(recv_bytes);
            c.hc_recv_buf[r] = try g.deviceAllocUncompressed(recv_bytes);
            c.flag_buf[r] = try g.deviceAllocUncompressed(flag_bytes);
            c.spin_k[r] = try loadK(g, c.mods[r], "tp2_allreduce_f32_spin");
            c.spin_hc_norm_k[r] = try loadK(g, c.mods[r], "tp2_allreduce_hc_norm_spin");
        }
        for (gpus) |*g_dst| {
            for (0..c.tp) |r_src| {
                try g_dst.makeResident(c.recv_buf[r_src], recv_bytes);
                try g_dst.makeResident(c.hc_recv_buf[r_src], recv_bytes);
                try g_dst.makeResident(c.flag_buf[r_src], flag_bytes);
            }
        }
        // epochs and flags start at 0 on both ranks before the first call
        var zeros: [SPIN_FLAG_WORDS]u32 = @splat(0);
        for (gpus, lists, 0..) |*g, l, r| {
            try ze.check(g.api.zeCommandListAppendMemoryCopy(l, c.flag_buf[r], &zeros, flag_bytes, null, 0, null));
            try ze.check(g.api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)));
        }
        c.spin_mode = true;
    }

    /// True when a recorded command list can replay this TpComm's decode and verify AllReduces (no host-reset events).
    pub fn isGraphSafe(c: *const TpComm) bool {
        return c.tp == 1 or c.spin_mode;
    }

    /// True when a recorded regular command list can safely execute `count_f32`-wide collectives without L0 events.
    pub fn isGraphSafeFor(c: *const TpComm, count_f32: usize) bool {
        return c.tp == 1 or spinEligible(c.spin_mode, c.tp, count_f32);
    }

    /// Zero-byte event-free cross-GPU release/acquire barrier (reuses tp2_allreduce_f32_spin with n4=0) so recorded
    /// TP=2 command lists synchronize before rank 0 P2P-gathers shard_logits, with zero L0 events or host resets.
    pub fn barrierSpin(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (!c.spin_mode or c.tp != 2) return error.ZeFailed;
        var dummy: [MAX_TP]*anyopaque = undefined;
        for (0..2) |r| dummy[r] = c.send_buf[r][0];
        try c.spinAllReduceF32(gpus, lists, dummy, dummy[0..2], 0);
    }

    /// Checks and clears the spin watchdog error words after a regular-queue replay completes.
    pub fn checkSpinErr(c: *TpComm) !void {
        if (!c.spin_mode) return;
        for (0..c.tp) |r| if (c.spin_err[r * 16] != 0) {
            std.log.err("XPU_TP_SPIN: rank {d} waited past the watchdog for its peer; the AllReduce result is invalid", .{r});
            c.spin_err[r * 16] = 0;
            return error.TpSpinTimeout;
        };
    }

    fn flagWord(c: *const TpComm, r: usize, at: usize) *anyopaque {
        return @ptrFromInt(@intFromPtr(c.flag_buf[r]) + at * 4);
    }

    /// Queues tp2_allreduce_f32_spin on both ranks: no events, the epoch lives on the device (WG=256, 1 CTA).
    fn spinAllReduceF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src: [MAX_TP]*anyopaque, dst: []const *anyopaque, count_f32: usize) !void {
        const n4: i32 = @intCast(count_f32 / 4);
        const slot_n4: i32 = @intCast(SPIN_MAX_F32 / 4);
        const one: ze.GroupCount = .{ .x = 1 };
        for (0..2) |r| {
            const g = &gpus[r];
            const k = c.spin_k[r];
            const peer = 1 - r;
            try g.arg(k, 0, src[r]);
            try g.arg(k, 1, c.recv_buf[peer]);
            try g.arg(k, 2, c.recv_buf[r]);
            try g.arg(k, 3, c.flagWord(peer, SPIN_FLAG_AT));
            try g.arg(k, 4, c.flagWord(r, SPIN_FLAG_AT));
            try g.arg(k, 5, c.flagWord(r, SPIN_EPOCH_AT));
            try g.arg(k, 6, @as(*anyopaque, @ptrCast(&c.spin_err[r * 16])));
            try g.arg(k, 7, dst[r]);
            try g.arg(k, 8, n4);
            try g.arg(k, 9, slot_n4);
            try g.arg(k, 10, @as(i32, @intCast(r)));
            try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &one, null, 0, null));
        }
        c.spin_used = true;
    }

    /// True when this TpComm can run the fused TP=2 spin AllReduce + HC writeback + RMSNorm kernel.
    pub fn spinHcNormEligible(c: *const TpComm, rows: usize, dims: usize) bool {
        return spinHcNormEligibleArgs(c.spin_mode, c.tp, rows, dims);
    }

    /// Queues tp2_allreduce_hc_norm_spin on both ranks: event-free P2P spin AllReduce fused with 4-stream HC
    /// writeback into `h_ptrs[r]` and stream RMSNorm into `norm_ptrs[r]`.
    pub fn allReduceHcNormSpin(
        c: *TpComm,
        gpus: []ze.Gpu,
        lists: []const ze.H,
        src_opt: ?[]const *anyopaque,
        h_ptrs: []const *anyopaque,
        inj_ptrs: []const *anyopaque,
        scale_ptrs: []const *anyopaque,
        norm_ptrs: []const *anyopaque,
        eps: f32,
        rows: usize,
        dims: usize,
    ) !void {
        if (!c.spinHcNormEligible(rows, dims)) return error.InvalidAllReduceSize;
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;
        const slot_n4: i32 = @intCast(SPIN_MAX_F32 / 4);
        const d_i: i32 = @intCast(dims);
        const groups: ze.GroupCount = .{ .x = @intCast(rows) };
        for (0..2) |r| {
            const g = &gpus[r];
            const k = c.spin_hc_norm_k[r];
            const peer = 1 - r;
            const src_r = if (src_opt) |so| so[r] else c.send_buf[r][slot];
            try g.arg(k, 0, src_r);
            try g.arg(k, 1, c.hc_recv_buf[peer]);
            try g.arg(k, 2, c.hc_recv_buf[r]);
            try g.arg(k, 3, c.flagWord(peer, SPIN_ROW_FLAG_BASE));
            try g.arg(k, 4, c.flagWord(r, SPIN_ROW_FLAG_BASE));
            try g.arg(k, 5, c.flagWord(r, SPIN_ROW_EPOCH_BASE));
            try g.arg(k, 6, @as(*anyopaque, @ptrCast(&c.spin_err[r * 16])));
            try g.arg(k, 7, h_ptrs[r]);
            try g.arg(k, 8, inj_ptrs[r]);
            try g.arg(k, 9, scale_ptrs[r]);
            try g.arg(k, 10, norm_ptrs[r]);
            try g.arg(k, 11, eps);
            try g.arg(k, 12, d_i);
            try g.arg(k, 13, slot_n4);
            try g.arg(k, 14, @as(i32, @intCast(r)));
            try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 0, null));
        }
        c.spin_used = true;
    }

    /// Rank `r`'s current P2P send buffer so the preceding GEMM can write directly into it without an extra copy.
    pub fn currentSendBuf(c: *const TpComm, r: usize) *anyopaque {
        return c.send_buf[r][c.step % RING_SLOTS];
    }

    fn readyEv(c: *TpComm, s: usize, r: usize) ze.H {
        return c.events[(s * 2 + 0) * c.tp + r];
    }

    fn rsEv(c: *TpComm, s: usize, r: usize) ze.H {
        return c.events[(s * 2 + 1) * c.tp + r];
    }

    /// Synchronizes all `gpus` command lists and resets all consumed pipeline events on the host.
    pub fn syncAll(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        for (gpus, lists) |*g, l| {
            try ze.check(g.api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)));
        }
        if (c.tp > 1 and c.step > 0) {
            const total_evs = c.step * 2 * c.tp;
            for (c.events[0..total_evs]) |ev| {
                try ze.check(gpus[0].api.zeEventHostReset(ev));
            }
            c.step = 0;
        }
        if (c.spin_used) {
            c.spin_used = false;
            for (0..c.tp) |r| if (c.spin_err[r * 16] != 0) {
                std.log.err("XPU_TP_SPIN: rank {d} waited past the watchdog for its peer; the AllReduce result is invalid", .{r});
                c.spin_err[r * 16] = 0;
                return error.TpSpinTimeout;
            };
        }
    }

    /// True when a TP=2 sequence-parallel HC pass of `rows` x `dims` fits the ring: the larger slice's FP32 partial
    /// fits one rs_buf slot and the whole FP32 partial one send slot.
    pub fn spFits(c: *const TpComm, rows: usize, dims: usize) bool {
        if (c.tp != 2 or rows < 2) return false;
        const big = spSlice(rows, 0).n;
        return big * dims * 4 <= c.rs_cap and rows * dims * 4 <= c.max_bytes and dims % 4 == 0;
    }

    /// The next pipeline step (syncing all ranks first when the event ring is full).
    fn nextStep(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !usize {
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const s = c.step;
        c.step += 1;
        return s;
    }

    /// Each rank waits on the peer's event of step `s` (both signaled first by the caller).
    fn crossWait(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, s: usize) !void {
        for (0..2) |r| {
            var ev = [1]ze.H{c.readyEv(s, 1 - r)};
            try ze.check(gpus[r].api.zeCommandListAppendWaitOnEvents(lists[r], 1, &ev));
        }
    }

    /// XPU_TP_SP_HC: a two-event TP=2 barrier. Rank r signals its event and waits on the peer's, so neither list
    /// runs past this point before the other reaches it.
    pub fn barrierEvents(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H) !void {
        if (c.tp != 2) return error.InvalidTpDegree;
        const s = try c.nextStep(gpus, lists);
        for (0..2) |r| try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], c.readyEv(s, r)));
        try c.crossWait(gpus, lists, s);
    }

    /// XPU_TP_SP_HC=1: TP=2 FP32 ReduceScatter by posted P2P writes. Precondition: rank r's full [rows, dims] FP32
    /// partial sits in `currentSendBuf(r)`. Each rank copies the peer's slice of its partial into the peer's rs_buf
    /// slot (a PCIe write, full duplex) and waits on the peer's copy. Returns the slot and, per rank, its own partial
    /// of its slice (`mine`) and the peer's (`peer`), both in local VRAM.
    pub fn reduceScatterPushF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, rows: usize, dims: usize) !RsSlices {
        if (!c.spFits(rows, dims)) return error.InvalidAllReduceSize;
        const s = try c.nextStep(gpus, lists);
        const slot = s % RING_SLOTS;
        const pl = rsPlan(rows, dims);
        // rank 0 writes its partial of rank 1's rows, rank 1 its partial of rank 0's rows
        for (0..2) |r| {
            try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], c.rs_buf[1 - r][slot], offPtr(c.send_buf[r][slot], pl.src_at[r] * 4), pl.push_n[r] * 4, c.readyEv(s, r), 0, null));
        }
        try c.crossWait(gpus, lists, s);
        return c.rsSlices(slot, pl);
    }

    /// XPU_TP_SP_HC=2: reduceScatterPushF32 with the pushed half rounded to BF16 locally into the upper half of
    /// `rs_buf[r][slot]` (tp2_push_f32_to_bf16, full local HBM speed) and then pushed over PCIe by hardware DMA into
    /// the lower half of the peer's `rs_buf[1-r][slot]` (half the PCIe bytes, disjoint halves of `rs_buf`). `peer`
    /// holds BF16, `mine` FP32.
    pub fn reduceScatterPushBf16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, rows: usize, dims: usize) !RsSlices {
        if (!c.spFits(rows, dims)) return error.InvalidAllReduceSize;
        const s = try c.nextStep(gpus, lists);
        const slot = s % RING_SLOTS;
        const pl = rsPlan(rows, dims);
        const half = c.rs_cap / 2;
        if (pl.push_n[0] * 2 > half or pl.push_n[1] * 2 > half) return error.InvalidAllReduceSize;
        for (0..2) |r| {
            const g = &gpus[r];
            const k = c.k[r].push_bf16;
            const n4: u32 = @intCast(pl.push_n[r] / 4);
            const local_bf16 = offPtr(c.rs_buf[r][slot], half);
            try g.arg(k, 0, offPtr(c.send_buf[r][slot], pl.src_at[r] * 4));
            try g.arg(k, 1, local_bf16);
            try g.arg(k, 2, @as(i32, @intCast(n4)));
            const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
            try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 0, null));
            try ze.check(g.api.zeCommandListAppendMemoryCopy(lists[r], c.rs_buf[1 - r][slot], local_bf16, pl.push_n[r] * 2, c.readyEv(s, r), 0, null));
        }
        try c.crossWait(gpus, lists, s);
        return c.rsSlices(slot, pl);
    }

    fn rsSlices(c: *const TpComm, slot: usize, pl: RsPlan) RsSlices {
        return .{
            .slot = slot,
            .mine = .{ offPtr(c.send_buf[0][slot], pl.mine_at[0] * 4), offPtr(c.send_buf[1][slot], pl.mine_at[1] * 4) },
            .peer = .{ c.rs_buf[0][slot], c.rs_buf[1][slot] },
        };
    }

    /// XPU_TP_SP_HC: TP=2 BF16 AllGather by posted P2P writes into `bufs` ([rows, dims] BF16 on each rank,
    /// uncompressed and resident on the peer). Precondition: rank 0 wrote rows [0, ceil(rows / 2)) of bufs[0] and
    /// rank 1 the rest of bufs[1]. Each rank copies its slice into the peer's buffer and waits on the peer's copy.
    /// Every call follows the entry barrierEvents or a reduceScatterPush*, which wait on both ranks having finished
    /// the previous reader of `bufs`, so no peer write races a reader.
    pub fn allGatherBf16Direct(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, bufs: []const *anyopaque, rows: usize, dims: usize) !void {
        if (c.tp != 2 or rows < 2) return error.InvalidAllReduceSize;
        const s = try c.nextStep(gpus, lists);
        for (0..2) |r| {
            const sl = spSlice(rows, r);
            const at = sl.row0 * dims * 2;
            try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], offPtr(bufs[1 - r], at), offPtr(bufs[r], at), sl.n * dims * 2, c.readyEv(s, r), 0, null));
        }
        try c.crossWait(gpus, lists, s);
    }

    /// XPU_TP_SP_HC: copies `bytes` (<= rs_cap) from rank 1's `src_rk1` into rank 0's rs_buf staging slot for this
    /// step, signals rank 0, and returns the rank-0 pointer so rank 0 can read it immediately on lists[0].
    pub fn pushToRank0(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, bytes: usize) !*anyopaque {
        if (c.tp != 2 or bytes > c.rs_cap) return error.InvalidAllReduceSize;
        const s = try c.nextStep(gpus, lists);
        const stage = c.rs_buf[0][s % RING_SLOTS];
        try ze.check(gpus[1].api.zeCommandListAppendMemoryCopy(lists[1], stage, src_rk1, bytes, c.readyEv(s, 1), 0, null));
        var ev = [1]ze.H{c.readyEv(s, 1)};
        try ze.check(gpus[0].api.zeCommandListAppendWaitOnEvents(lists[0], 1, &ev));
        return stage;
    }

    /// XPU_TP_SP_HC: copies `bytes` (one BF16 row) from rank 1's `src_rk1` to each of rank 0's `dsts_rk0`. Rank 1
    /// writes it into rank 0's rs_buf slot of this step (uncompressed and resident, so the P2P write is safe whatever
    /// the destinations' compression), rank 0 waits on it and copies it locally.
    pub fn broadcastRowBf16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, dsts_rk0: []const *anyopaque, bytes: usize) !void {
        const stage = try c.pushToRank0(gpus, lists, src_rk1, bytes);
        for (dsts_rk0) |dst| try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst, stage, bytes, null, 0, null));
    }

    /// Queues an async cross-GPU FP16 AllReduce from `src_opt` (or `currentSendBuf(r)` if null) into `dst[r]`.
    pub fn allReduceF16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_opt: ?[]const *anyopaque, dst: []const *anyopaque, count_f16: usize) !void {
        if (c.tp == 1) {
            if (src_opt) |src| if (src[0] != dst[0]) {
                try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst[0], src[0], count_f16 * 2, null, 0, null));
            };
            return;
        }
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const bytes = count_f16 * 2;
        if (bytes > c.max_bytes or count_f16 % 4 != 0) return error.InvalidAllReduceSize;

        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;

        var waits: [MAX_TP]ze.H = undefined;
        for (0..c.tp) |r| {
            const sb = c.send_buf[r][slot];
            if (src_opt) |src| if (src[r] != sb) {
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], sb, src[r], bytes, null, 0, null));
            };
            const ev = c.readyEv(s, r);
            try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], ev));
            waits[r] = ev;
        }

        const n4: u32 = @intCast(count_f16 / 4);
        const use_rs = bytes > RS_THRESHOLD_BYTES and (n4 % @as(u32, @intCast(c.tp)) == 0);

        if (!use_rs) {
            const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
            for (0..c.tp) |r| {
                const g = &gpus[r];
                if (c.tp == 2) {
                    const k = c.k[r].ar2_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, dst[r]);
                    try g.arg(k, 3, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 2, &waits));
                } else {
                    const k = c.k[r].ar4_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.send_buf[2][slot]);
                    try g.arg(k, 3, c.send_buf[3][slot]);
                    try g.arg(k, 4, dst[r]);
                    try g.arg(k, 5, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 4, &waits));
                }
            }
        } else {
            const slice_n4: u32 = n4 / @as(u32, @intCast(c.tp));
            const slice_bytes: usize = @as(usize, slice_n4) * 8;
            const groups: ze.GroupCount = .{ .x = (slice_n4 + 255) / 256 };
            var rs_waits: [MAX_TP]ze.H = undefined;
            for (0..c.tp) |r| {
                const g = &gpus[r];
                const off4: i32 = @intCast(@as(u32, @intCast(r)) * slice_n4);
                const rev = c.rsEv(s, r);
                rs_waits[r] = rev;
                if (c.tp == 2) {
                    const k = c.k[r].rs2_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.rs_buf[r][slot]);
                    try g.arg(k, 3, off4);
                    try g.arg(k, 4, @as(i32, @intCast(slice_n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 2, &waits));
                } else {
                    const k = c.k[r].rs4_f16;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.send_buf[2][slot]);
                    try g.arg(k, 3, c.send_buf[3][slot]);
                    try g.arg(k, 4, c.rs_buf[r][slot]);
                    try g.arg(k, 5, off4);
                    try g.arg(k, 6, @as(i32, @intCast(slice_n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 4, &waits));
                }
            }
            for (0..c.tp) |r| {
                try ze.check(gpus[r].api.zeCommandListAppendWaitOnEvents(lists[r], @intCast(c.tp), &rs_waits));
                for (0..c.tp) |src_r| {
                    const dst_slice: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + src_r * slice_bytes);
                    try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], dst_slice, c.rs_buf[src_r][slot], slice_bytes, null, 0, null));
                }
            }
        }
    }

    /// Queues an asynchronous cross-GPU deterministic BF16 AllReduce (used by XPU_PLE_VRAM=1 for rows > 16).
    pub fn allReduceBf16(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_opt: ?[]const *anyopaque, dst: []const *anyopaque, count_bf16: usize) !void {
        if (c.tp == 1) {
            if (src_opt) |src| if (src[0] != dst[0]) {
                try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst[0], src[0], count_bf16 * 2, null, 0, null));
            };
            return;
        }
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const bytes = count_bf16 * 2;
        if (bytes > c.max_bytes or count_bf16 % 4 != 0) return error.InvalidAllReduceSize;

        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;

        var waits: [MAX_TP]ze.H = undefined;
        for (0..c.tp) |r| {
            const sb = c.send_buf[r][slot];
            if (src_opt) |src| if (src[r] != sb) {
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], sb, src[r], bytes, null, 0, null));
            };
            const ev = c.readyEv(s, r);
            try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], ev));
            waits[r] = ev;
        }

        const n4: u32 = @intCast(count_bf16 / 4);
        const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
        for (0..c.tp) |r| {
            const g = &gpus[r];
            if (c.tp == 2) {
                const k = c.k[r].ar2_bf16;
                try g.arg(k, 0, c.send_buf[0][slot]);
                try g.arg(k, 1, c.send_buf[1][slot]);
                try g.arg(k, 2, dst[r]);
                try g.arg(k, 3, @as(i32, @intCast(n4)));
                try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 2, &waits));
            } else {
                const k = c.k[r].ar4_bf16;
                try g.arg(k, 0, c.send_buf[0][slot]);
                try g.arg(k, 1, c.send_buf[1][slot]);
                try g.arg(k, 2, c.send_buf[2][slot]);
                try g.arg(k, 3, c.send_buf[3][slot]);
                try g.arg(k, 4, dst[r]);
                try g.arg(k, 5, @as(i32, @intCast(n4)));
                try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 4, &waits));
            }
        }
    }

    /// Queues an asynchronous cross-GPU deterministic FP32 AllReduce (used by FlashNext / FP32 partials).
    pub fn allReduceF32(c: *TpComm, gpus: []ze.Gpu, lists: []const ze.H, src_opt: ?[]const *anyopaque, dst: []const *anyopaque, count_f32: usize) !void {
        if (c.tp == 1) {
            if (src_opt) |src| if (src[0] != dst[0]) {
                try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst[0], src[0], count_f32 * 4, null, 0, null));
            };
            return;
        }
        if (c.step >= MAX_PIPE_STEPS) try c.syncAll(gpus, lists);
        const bytes = count_f32 * 4;
        if (bytes > c.max_bytes or count_f32 % 4 != 0) return error.InvalidAllReduceSize;

        const s = c.step;
        const slot = s % RING_SLOTS;
        c.step += 1;

        if (spinEligible(c.spin_mode, c.tp, count_f32)) {
            var src: [MAX_TP]*anyopaque = undefined;
            for (0..c.tp) |r| src[r] = if (src_opt) |so| so[r] else c.send_buf[r][slot];
            return c.spinAllReduceF32(gpus, lists, src, dst, count_f32);
        }

        var waits: [MAX_TP]ze.H = undefined;
        for (0..c.tp) |r| {
            const sb = c.send_buf[r][slot];
            if (src_opt) |src| if (src[r] != sb) {
                try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], sb, src[r], bytes, null, 0, null));
            };
            const ev = c.readyEv(s, r);
            try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], ev));
            waits[r] = ev;
        }

        const n4: u32 = @intCast(count_f32 / 4);
        const use_rs = c.tp == 4 and bytes > RS_THRESHOLD_BYTES and (n4 % 4 == 0);
        if (!use_rs) {
            const groups: ze.GroupCount = .{ .x = (n4 + 255) / 256 };
            for (0..c.tp) |r| {
                const g = &gpus[r];
                if (c.tp == 2) {
                    const k = c.k[r].ar2_f32;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, dst[r]);
                    try g.arg(k, 3, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 2, &waits));
                } else {
                    const k = c.k[r].ar4_f32;
                    try g.arg(k, 0, c.send_buf[0][slot]);
                    try g.arg(k, 1, c.send_buf[1][slot]);
                    try g.arg(k, 2, c.send_buf[2][slot]);
                    try g.arg(k, 3, c.send_buf[3][slot]);
                    try g.arg(k, 4, dst[r]);
                    try g.arg(k, 5, @as(i32, @intCast(n4)));
                    try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, null, 4, &waits));
                }
            }
        } else {
            const slice_n4: u32 = n4 / 4;
            const slice_bytes: usize = @as(usize, slice_n4) * 16;
            const groups: ze.GroupCount = .{ .x = (slice_n4 + 255) / 256 };
            var rs_waits: [MAX_TP]ze.H = undefined;
            for (0..4) |r| {
                const g = &gpus[r];
                const off4: i32 = @intCast(@as(u32, @intCast(r)) * slice_n4);
                const rev = c.rsEv(s, r);
                rs_waits[r] = rev;
                const k = c.k[r].rs4_f32;
                try g.arg(k, 0, c.send_buf[0][slot]);
                try g.arg(k, 1, c.send_buf[1][slot]);
                try g.arg(k, 2, c.send_buf[2][slot]);
                try g.arg(k, 3, c.send_buf[3][slot]);
                try g.arg(k, 4, c.rs_buf[r][slot]);
                try g.arg(k, 5, off4);
                try g.arg(k, 6, @as(i32, @intCast(slice_n4)));
                try ze.check(g.api.zeCommandListAppendLaunchKernel(lists[r], k, &groups, rev, 4, &waits));
            }
            for (0..4) |r| {
                try ze.check(gpus[r].api.zeCommandListAppendWaitOnEvents(lists[r], 4, &rs_waits));
                for (0..4) |src_r| {
                    const dst_slice: *anyopaque = @ptrFromInt(@intFromPtr(dst[r]) + src_r * slice_bytes);
                    try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], dst_slice, c.rs_buf[src_r][slot], slice_bytes, null, 0, null));
                }
            }
        }
    }
};

fn offPtr(p: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}
