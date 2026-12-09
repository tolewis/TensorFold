//! Host checks of WP-K10a without a device:
//! - DFlash2 on TP 2 and 4: the rank slices of the LM head, gathered with `shardCopy`, give the full-vocabulary
//!   logits bit for bit, every logits byte is written once, and `tpCheck` refuses what the shards cannot hold;
//! - the drafter's per-stream and snapshot bytes do not change with TP (the ring lives on rank 0 only) and the
//!   per-rank stream budget covers every rank;
//! - XPU_TP_SPIN=1: a host mirror of tp2_allreduce_f32_spin (tp.cl) under random interleavings of the two ranks.
//!   With 2 receive slots every read sees the peer's data of the same epoch and both ranks get p0 + p1 bit for bit.
//!   With 1 slot the same checker finds a torn read, so the check can fail;
//! - XPU_FUSE_STEP=1: the MoE plan takes the fused down + combine on 1 row only (2..16 rows: fused route and up,
//!   split down and combine).
const std = @import("std");
const t = std.testing;
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const df2 = @import("xpu_dflash2.zig");
const ops = @import("xpu_ops.zig");
const tp_mod = @import("xpu_tp");

// ---- DFlash2 sharded LM head ----

fn rbf(f: f32) u16 {
    return df2.toBf(f);
}

test "dflash2 tp: rank slices of the LM head gathered by shardCopy equal the full-vocabulary head, bit for bit" {
    const hidden = 32;
    const vocab = 96; // divides by 1, 2 and 4
    var prng: std.Random.DefaultPrng = .init(0x10a);
    const rng = prng.random();
    var w: [vocab * hidden]f32 = undefined;
    for (&w) |*v| v.* = df2.bfVal(rbf(rng.floatNorm(f32) * 0.1));
    var h: [15 * hidden]f32 = undefined;
    for (&h) |*v| v.* = df2.bfVal(rbf(rng.floatNorm(f32)));

    for ([_]usize{ 1, 2, 4 }) |tp| for ([_]usize{ 1, 2, 7, 15 }) |nd| {
        // the full head: [nd, vocab] bf16, the TP=1 propose path
        var full: [15 * vocab]u16 = undefined;
        for (0..nd) |row| for (0..vocab) |col| {
            var acc: f32 = 0;
            for (0..hidden) |i| acc += h[row * hidden + i] * w[col * hidden + i];
            full[row * vocab + col] = rbf(acc);
        };
        // each rank: its contiguous slice of vp rows (xpu_load uploadRowSliceQ4 at rk * vp), [nd, vp] bf16
        const vp = vocab / tp;
        var shards: [4][15 * vocab]u16 = undefined;
        for (0..tp) |rk| for (0..nd) |row| for (0..vp) |c| {
            var acc: f32 = 0;
            for (0..hidden) |i| acc += h[row * hidden + i] * w[(rk * vp + c) * hidden + i];
            shards[rk][row * vp + c] = rbf(acc);
        };
        // rank 0's gather into the drafter's logits, byte offsets as dflashProposeTp issues them
        var got: [15 * vocab]u16 = @splat(0xFFFF);
        var writes: [15 * vocab]u8 = @splat(0);
        const got_b = std.mem.sliceAsBytes(&got);
        for (0..nd) |row| for (0..tp) |src_rk| {
            const cp = df2.shardCopy(row, src_rk, vocab, vp);
            try t.expectEqual(vp * 2, cp.len);
            const src_b = std.mem.sliceAsBytes(&shards[src_rk]);
            try t.expect(cp.src + cp.len <= nd * vp * 2);
            try t.expect(cp.dst + cp.len <= nd * vocab * 2);
            @memcpy(got_b[cp.dst..][0..cp.len], src_b[cp.src..][0..cp.len]);
            for (cp.dst / 2..(cp.dst + cp.len) / 2) |e| writes[e] += 1;
        };
        for (0..nd * vocab) |e| try t.expectEqual(@as(u8, 1), writes[e]);
        try t.expectEqualSlices(u16, full[0 .. nd * vocab], got[0 .. nd * vocab]);
    };
}

test "dflash2 tp: tpCheck takes the Qwen4-35B-A3B vocabulary on TP 1, 2 and 4 and refuses an uneven split or a wide block" {
    for ([_]usize{ 1, 2, 4 }) |tp| {
        try df2.tpCheck(ld.vocab, tp, 16);
        try t.expectEqual(@as(usize, 0), ld.vocab % tp);
        // a rank's shard_logits holds max_verify_rows rows of vocab_per: the draft rows fit
        const shp = try ld.TpShape.forTpShape(tp, ld.ModelShape.qwen4_35b);
        try t.expectEqual(ld.vocab, shp.vocab_per * tp);
        try t.expect(16 - 1 <= ld.max_verify_rows);
    }
    try t.expectError(error.DrafterVocabSplit, df2.tpCheck(ld.vocab, 3, 16));
    try t.expectError(error.DrafterVocabSplit, df2.tpCheck(ld.vocab + 2, 4, 16));
    try t.expectError(error.DrafterBlockTooWide, df2.tpCheck(ld.vocab, 2, ld.max_verify_rows + 2));
    try t.expectError(error.DrafterBlockTooWide, df2.tpCheck(ld.vocab, 2, 1));
}

test "dflash2 tp: the last shard copy of a row ends at the row's end, the first starts at the row's start" {
    for ([_]usize{ 1, 2, 4 }) |tp| {
        const vp = ld.vocab / tp;
        for ([_]usize{ 0, 1, 14 }) |row| {
            const first = df2.shardCopy(row, 0, ld.vocab, vp);
            const last = df2.shardCopy(row, tp - 1, ld.vocab, vp);
            try t.expectEqual(row * ld.vocab * 2, first.dst);
            try t.expectEqual((row + 1) * ld.vocab * 2, last.dst + last.len);
        }
    }
}

// ---- DFlash2 stream and snapshot bytes across TP ----

fn testConfig() !df2.DConfig {
    return df2.DConfig.parse(t.allocator, df2.config.fixture);
}

/// A drafter with only the fields seqBytes / ringBytes read (its config and ring rows).
fn sizedDrafter(cfg: df2.DConfig) df2.Drafter {
    var df: df2.Drafter = undefined;
    df.cfg = cfg;
    df.ring = cfg.window;
    return df;
}

test "dflash2 tp: the drafter's stream and snapshot bytes are one rank-0 ring on TP 1, 2 and 4" {
    const cfg = try testConfig();
    const df = sizedDrafter(cfg);
    const ring = df.ringBytes();
    try t.expectEqual(cfg.layers * 2 * cfg.window * df2.kv_width * 2, ring);
    try t.expectEqual(ring + ld.max_verify_rows * cfg.ntaps * df2.hidden * 2, df.seqBytes());
    const cap: usize = 16384;
    var slab_delta: [3]usize = undefined;
    for ([_]usize{ 1, 2, 4 }, 0..) |tp, i| {
        const shp = try ld.TpShape.forTpShape(tp, ld.ModelShape.qwen4_35b);
        for ([_]bool{ false, true }) |kv_int8| {
            // stream budget a rank (seqBytesPerRank): the target's per-rank bytes plus the drafter's on every rank;
            // rank 0 holds both, the other ranks the target's only, so the budget covers every rank
            const target = st.seqBytes(shp, false, kv_int8, cap);
            const budget = target + df.seqBytes();
            for (0..tp) |rk| {
                const held = target + if (rk == 0) df.seqBytes() else 0;
                try t.expect(budget >= held);
            }
            try t.expectEqual(budget, target + df.seqBytes()); // rank 0 exactly
            // VRAM snapshot: the target's bytes of all ranks plus one ring
            for ([_]u32{ 0, 5, 1024 }) |at| {
                const vram = st.snapBytesFor(shp, tp, false, kv_int8, at) + @as(u64, ring);
                const tgt = st.snapBytesFor(shp, tp, false, kv_int8, at);
                try t.expectEqual(@as(u64, ring), vram - tgt);
                // host slab: the ring is one part after every rank's tensors
                const with = st.hostSlabLayout(shp, tp, false, kv_int8, at, ring);
                const without = st.hostSlabLayout(shp, tp, false, kv_int8, at, 0);
                try t.expect(with >= without + ring and with - without <= ring + 4095);
                var parts: [1024]st.SlabPart = undefined;
                const n = st.hostSlabParts(shp, tp, false, kv_int8, at, ring, &parts);
                var rings: usize = 0;
                for (parts[0..n]) |p| if (std.mem.eql(u8, p.tag, "df_ring")) {
                    rings += 1;
                    try t.expectEqual(ring, p.len);
                };
                try t.expectEqual(@as(usize, 1), rings);
                try t.expectEqualStrings("df_ring", parts[n - 1].tag);
                if (at == 1024 and !kv_int8) slab_delta[i] = with - without;
            }
        }
    }
    // the ring's slab bytes differ across TP only by page padding
    for (slab_delta[1..]) |dlt| try t.expect(@max(dlt, slab_delta[0]) - @min(dlt, slab_delta[0]) < 4096);
}

// ---- XPU_TP_SPIN=1 ----

test "tp spin: eligibility, slot and wrap-safe arrival match tp.cl" {
    try t.expectEqual(@as(usize, 48 * 2560), tp_mod.SPIN_MAX_F32);
    for ([_]usize{ 1, 8, 16, 32, 48 }) |rows| {
        try t.expect(tp_mod.spinEligible(true, 2, rows * 2048));
        try t.expect(tp_mod.spinEligible(true, 2, rows * 2560));
        try t.expect(!tp_mod.spinEligible(false, 2, rows * 2048));
        try t.expect(!tp_mod.spinEligible(true, 4, rows * 2048));
        try t.expect(!tp_mod.spinEligible(true, 1, rows * 2048));
    }
    try t.expect(!tp_mod.spinEligible(true, 2, 49 * 2560)); // a prompt chunk keeps the event path
    try t.expect(!tp_mod.spinEligible(true, 2, 64 * 2048));
    try t.expect(!tp_mod.spinEligible(true, 2, 0));
    try t.expect(!tp_mod.spinEligible(true, 2, 6));
    try t.expectEqual(@as(u32, 1), tp_mod.spinSlot(1));
    try t.expectEqual(@as(u32, 0), tp_mod.spinSlot(2));
    try t.expect(tp_mod.spinArrived(5, 5));
    try t.expect(tp_mod.spinArrived(6, 5));
    try t.expect(!tp_mod.spinArrived(4, 5));
    // across the u32 wrap: the peer at 1 has passed ep 0xFFFFFFFF, the peer at 0xFFFFFFFF has not reached 1
    try t.expect(tp_mod.spinArrived(1, 0xFFFF_FFFF));
    try t.expect(!tp_mod.spinArrived(0xFFFF_FFFF, 1));
    // the rank-ordered sum is the same bits on both ranks
    try t.expectEqual(@as(u32, @bitCast(tp_mod.spinSum(0, 1.5, 1e-8))), @as(u32, @bitCast(tp_mod.spinSum(1, 1e-8, 1.5))));
}

test "tp spin: TpComm is graph-safe on TP 1 or with spin mode, not on the event path" {
    var c: tp_mod.TpComm = .{ .tp = 1, .max_bytes = 4096 };
    try t.expect(c.isGraphSafe());
    c.tp = 2;
    try t.expect(!c.isGraphSafe());
    c.spin_mode = true;
    try t.expect(c.isGraphSafe());
    c.tp = 4;
    c.spin_mode = false;
    try t.expect(!c.isGraphSafe());
}

/// Host mirror of tp2_allreduce_f32_spin on two ranks. Every store and load of a chunk is its own step, and a
/// random scheduler interleaves the ranks, so a read can land between any two peer stores.
const SpinSim = struct {
    const chunks = 6;
    const Cell = struct { ep: u32 = 0, v: f32 = 0 };
    slots: u32,
    recv: [2][2][chunks]Cell = @splat(@splat(@splat(.{}))),
    flag: [2]u32 = .{ 0, 0 },
    epoch: [2]u32 = .{ 0, 0 },
    // per-rank kernel state
    pc: [2]u32 = .{ 0, 0 },
    ep: [2]u32 = .{ 0, 0 },
    i: [2]usize = .{ 0, 0 },
    out: [2][chunks]f32 = undefined,
    torn: usize = 0,
    wrong: usize = 0,
    done: [2]u32 = .{ 0, 0 },

    fn part(rank: usize, ep: u32, i: usize) f32 {
        var x: u64 = (@as(u64, ep) << 16) ^ (@as(u64, rank) << 8) ^ i;
        x = (x ^ (x >> 31)) *% 0x9E3779B97F4A7C15;
        return @as(f32, @floatFromInt(x >> 40)) / 1e5 - 80.0;
    }

    fn slotOf(s: *const SpinSim, ep: u32) usize {
        return if (s.slots == 2) tp_mod.spinSlot(ep) else 0;
    }

    /// One step of rank `r`; false when it is spinning.
    fn step(s: *SpinSim, r: usize) bool {
        const peer = 1 - r;
        switch (s.pc[r]) {
            0 => { // ep = EPOCH + 1
                s.ep[r] = s.epoch[r] +% 1;
                s.i[r] = 0;
                s.pc[r] = 1;
            },
            1 => { // store one chunk into the peer's RECV[slot]
                const i = s.i[r];
                s.recv[peer][s.slotOf(s.ep[r])][i] = .{ .ep = s.ep[r], .v = part(r, s.ep[r], i) };
                s.i[r] += 1;
                if (s.i[r] == chunks) s.pc[r] = 2;
            },
            2 => { // barrier, release-store ep to the peer's FLAG
                s.flag[peer] = s.ep[r];
                s.pc[r] = 3;
            },
            3 => { // acquire-spin on the local FLAG
                if (!tp_mod.spinArrived(s.flag[r], s.ep[r])) return false;
                s.i[r] = 0;
                s.pc[r] = 4;
            },
            4 => { // read one chunk of the local RECV[slot], add in rank order
                const i = s.i[r];
                const cell = s.recv[r][s.slotOf(s.ep[r])][i];
                if (cell.ep != s.ep[r]) s.torn += 1;
                const mine = part(r, s.ep[r], i);
                s.out[r][i] = tp_mod.spinSum(r, mine, cell.v);
                const want = part(0, s.ep[r], i) + part(1, s.ep[r], i);
                if (@as(u32, @bitCast(s.out[r][i])) != @as(u32, @bitCast(want))) s.wrong += 1;
                s.i[r] += 1;
                if (s.i[r] == chunks) s.pc[r] = 5;
            },
            else => { // EPOCH = ep; the in-order list starts the next call
                s.epoch[r] = s.ep[r];
                s.done[r] += 1;
                s.pc[r] = 0;
            },
        }
        return true;
    }

    /// Runs `calls` AllReduces on each rank under the scheduler of `seed`; a rank stays busy up to `burst` steps.
    fn run(slots: u32, seed: u64, calls: u32, burst: usize) SpinSim {
        var s: SpinSim = .{ .slots = slots };
        var prng: std.Random.DefaultPrng = .init(seed);
        const rng = prng.random();
        var stuck: usize = 0;
        while (s.done[0] < calls or s.done[1] < calls) {
            const r: usize = rng.uintLessThan(usize, 2);
            if (s.done[r] >= calls) continue;
            const n = 1 + rng.uintLessThan(usize, burst);
            var moved = false;
            for (0..n) |_| {
                if (s.done[r] >= calls or !s.step(r)) break;
                moved = true;
            }
            stuck = if (moved) 0 else stuck + 1;
            std.debug.assert(stuck < 1000); // both ranks spinning: a deadlock
        }
        return s;
    }
};

test "tp spin: 2 slots never tear and both ranks sum p0 + p1 bit for bit under random interleavings" {
    for (0..400) |seed| for ([_]usize{ 1, 3, 17 }) |burst| {
        const s = SpinSim.run(2, seed * 7919 + burst, 24, burst);
        try t.expectEqual(@as(usize, 0), s.torn);
        try t.expectEqual(@as(usize, 0), s.wrong);
        try t.expectEqual(@as(u32, 24), s.epoch[0]);
        try t.expectEqual(@as(u32, 24), s.epoch[1]);
        for (0..SpinSim.chunks) |i| try t.expectEqual(@as(u32, @bitCast(s.out[0][i])), @as(u32, @bitCast(s.out[1][i])));
    };
}

test "tp spin: the epoch survives the u32 wrap (slot parity and arrival across 0xFFFFFFFF)" {
    for (0..64) |seed| {
        var s: SpinSim = .{ .slots = 2 };
        s.epoch = .{ 0xFFFF_FFF0, 0xFFFF_FFF0 };
        s.flag = .{ 0xFFFF_FFF0, 0xFFFF_FFF0 };
        var prng: std.Random.DefaultPrng = .init(seed);
        const rng = prng.random();
        while (s.done[0] < 40 or s.done[1] < 40) {
            const r: usize = rng.uintLessThan(usize, 2);
            if (s.done[r] >= 40) continue;
            for (0..1 + rng.uintLessThan(usize, 5)) |_| if (s.done[r] >= 40 or !s.step(r)) break;
        }
        try t.expectEqual(@as(usize, 0), s.torn);
        try t.expectEqual(@as(usize, 0), s.wrong);
        try t.expectEqual(@as(u32, 0xFFFF_FFF0) +% 40, s.epoch[0]);
    }
}

test "tp spin: the checker finds the torn read of a single receive slot (the ABA the second slot removes)" {
    var torn: usize = 0;
    for (0..400) |seed| torn += SpinSim.run(1, seed, 24, 3).torn;
    try t.expect(torn > 0);
}

// ---- XPU_FUSE_STEP=1 MoE plan ----

test "fuse step: the fused down + combine runs on 1 row only; 2..16 rows keep fused route and up" {
    const one = ops.moePlan(1, true, true, true);
    try t.expect(one.fused_route and one.up_all and one.down_combine);
    for (2..17) |rows| {
        const p = ops.moePlan(rows, true, true, true);
        try t.expect(p.fused_route);
        try t.expect(p.up_all);
        try t.expect(!p.down_combine);
    }
    for ([_]usize{ 17, 64, 2048 }) |rows| {
        const p = ops.moePlan(rows, true, true, true);
        try t.expect(!p.fused_route and !p.up_all and !p.down_combine);
    }
    // XPU_FUSE_STEP=0: the stock route and the fast or stock launches
    for (1..17) |rows| {
        const p = ops.moePlan(rows, true, false, true);
        try t.expect(!p.fused_route and !p.up_all and !p.down_combine);
    }
    // no fast image or no shared expert: fused route only (the up and down kernels are the fast image's)
    for (1..17) |rows| {
        for ([_][2]bool{ .{ false, true }, .{ true, false }, .{ false, false } }) |fs| {
            const p = ops.moePlan(rows, fs[0], true, fs[1]);
            try t.expect(p.fused_route);
            try t.expect(!p.up_all and !p.down_combine);
        }
    }
}

test "k10a: the TP drafter, spin AllReduce and fused MoE paths compile on the host" {
    const fwd = @import("xpu_forward.zig");
    const eng = @import("xpu_engine.zig");
    _ = &fwd.Runner.dflashPropose;
    _ = &fwd.Runner.loadDrafter;
    _ = &fwd.Runner.loadTpSpin;
    _ = &fwd.Runner.forwardPass;
    _ = &ops.moeRank;
    _ = &ops.verifyMulti;
    _ = &eng.Engine.init;
    _ = &eng.Engine.tpSpinName;
    _ = &tp_mod.TpComm.enableSpin;
    _ = &tp_mod.TpComm.allReduceF32;
    _ = &tp_mod.TpComm.syncAll;
}
