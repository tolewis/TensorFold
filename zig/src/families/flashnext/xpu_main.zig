//! Standalone CLI runner and verifier for Qwen3.8 Flash Next (qwen4_exp) on Intel Xe2 GPUs (TP={1,2,4} + PLE + MTP).
const std = @import("std");
const lanes = @import("lanes");
const eng = @import("xpu_engine.zig");
const ddtree = @import("xpu_ddtree.zig");
const Engine = eng.Engine;

const gpa = std.heap.c_allocator;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 3) {
        std.debug.print("usage: xpu-flashnext MODEL_DIR (--bench=N | IDS_FILE) [STEPS]\n", .{});
        return;
    }
    const steps: usize = @max(if (argv.len > 3) try std.fmt.parseInt(usize, argv[3], 10) else 32, 1);
    const env = @import("sys").environment;
    try env.checkScope(.xpu, env.Process{});
    const tp: usize = try env.read(u32, "XPU_TP", 4);
    const ctx: usize = try env.read(usize, "XPU_CTX", 16384);
    const want_mtp: bool = try env.read(bool, "XPU_MTP", true);
    const verify_test: bool = try env.read(bool, "XPU_VERIFY_TEST", false);
    const chunk: u32 = try env.read(u32, "XPU_CHUNK", @intCast(eng.ld.default_solo_rows));
    const mtp_depth: u32 = try env.read(u32, "XPU_MTP_DEPTH", 6);
    const mtp_conf: f64 = try env.read(f64, "XPU_MTP_CONF", -0.4);
    const kv_int8: bool = try env.read(bool, "XPU_KV_INT8", false);
    const host_cache: bool = try env.read(bool, "XPU_HOST_CACHE", false);
    const host_cache_fast: bool = try env.read(bool, "XPU_HOST_CACHE_FAST", false);
    const fast_q4: bool = try env.read(bool, "XPU_FAST_Q4", false);
    const fast_ctrl: bool = try env.read(bool, "XPU_FAST_CTRL", false);
    const fuse_step: bool = try env.read(bool, "XPU_FUSE_STEP", false);
    const verify_fuse: bool = try env.read(bool, "XPU_VERIFY_FUSE", false);
    const moe_xmx: bool = try env.read(bool, "XPU_MOE_XMX_DPAS", false);
    const fast_prefill: u32 = try env.read(u32, "XPU_FAST_PREFILL", 0);
    const gdn_chunk: bool = try env.read(bool, "XPU_GDN_CHUNK", false);
    const pf_gdn4: bool = try env.read(bool, "XPU_PF_GDN4", false);
    const prefill_v2: bool = try env.read(bool, "XPU_PREFILL_V2", false);
    const attn_prefill: bool = try env.read(bool, "XPU_ATTN_PREFILL", false);
    const pf_qsa4: u32 = try env.read(u32, "XPU_PF_QSA4", 0);
    const hc_pf_hc4: bool = try env.read(bool, "XPU_PF_HC4", false);
    const pf_qmm4: u32 = try env.read(u32, "XPU_PF_QMM4", 0);
    const pf_moe4: u32 = try env.read(u32, "XPU_PF_MOE4", 0);
    const tp_spin: bool = try env.read(bool, "XPU_TP_SPIN", false);
    const tp_hc_fuse: bool = try env.read(bool, "XPU_TP_HC_FUSE", false);
    const pf_hc_q8: bool = try env.read(bool, "XPU_PF_HC_Q8", false);
    const tp_sp_hc: u32 = try env.read(u32, "XPU_TP_SP_HC", 0);
    const ple_vram: bool = try env.read(bool, "XPU_PLE_VRAM", false);
    const ple_async: bool = try env.read(bool, "XPU_PLE_ASYNC", false);
    const moe_ishard: bool = try env.read(bool, "XPU_MOE_ISHARD", false);
    const l0_graph: bool = try env.read(bool, "XPU_L0_GRAPH", false);
    const multislot: bool = try env.read(bool, "XPU_MULTISLOT", false);
    const drafter: ?[]const u8 = try env.path("XPU_DRAFTER", @import("sys").getenv("XPU_DRAFTER"));
    const tap_mixed = (try env.read(u32, "XPU_DFLASH2_TAP_MODE", 1)) == 1;
    const df2_fast: bool = try env.read(bool, "XPU_DF2_FAST", false);
    const df2_shortlist: bool = try env.read(bool, "XPU_DF2_SHORTLIST", false);
    const df2_tp_topk: bool = try env.read(bool, "XPU_DF2_TP_TOPK", false);
    const df2_xmx_attn: bool = try env.read(bool, "XPU_DF2_XMX_ATTN", false);
    const df2_async: bool = try env.read(bool, "XPU_DF2_ASYNC", false);
    const df2_packed: bool = try env.read(bool, "XPU_DF2_PACKED", false);
    const lazy_head: bool = try env.read(bool, "XPU_LAZY_HEAD", false);
    const moe_cutoff: u32 = try env.read(u32, "XPU_MOE_CUTOFF", 0);
    const ddtree_on: bool = try env.read(bool, "XPU_DDTREE", false);
    const ddtree_nodes: u32 = try env.read(u32, "XPU_DDTREE_NODES", 15);
    const ddtree_temp: f64 = try env.read(f64, "XPU_DDTREE_TEMP", 1.0);
    const ddtree_cut: f64 = try env.read(f64, "XPU_DDTREE_CUT", 0.05);
    const root_copies: bool = try env.read(bool, "XPU_ROOT_COPIES", false);
    const copy_match: i64 = try env.read(i64, "XPU_COPY_MATCH", if (root_copies) 4 else 8);
    var bench_lens: std.ArrayList(usize) = .empty;
    defer bench_lens.deinit(gpa);
    var file_ids: std.ArrayList(u32) = .empty;
    defer file_ids.deinit(gpa);
    if (std.mem.startsWith(u8, argv[2], "--bench=")) {
        var bit = std.mem.tokenizeScalar(u8, argv[2][8..], ',');
        while (bit.next()) |part| try bench_lens.append(gpa, try std.fmt.parseInt(usize, part, 10));
    } else {
        const text = try std.Io.Dir.cwd().readFileAlloc(io, argv[2], gpa, .limited(16 << 20));
        defer gpa.free(text);
        var it = std.mem.tokenizeAny(u8, text, " \t\r\n,[]");
        while (it.next()) |w| try file_ids.append(gpa, try std.fmt.parseInt(u32, w, 10));
    }

    const e = try Engine.init(gpa, io, argv[1], .{
        .context = ctx,
        .tp = tp,
        .mtp = want_mtp and drafter == null,
        .solo_rows = chunk,
        .mtp_drafts = mtp_depth,
        .mtp_conf = mtp_conf,
        .kv_int8 = kv_int8,
        .host_cache = host_cache,
        .host_cache_fast = host_cache_fast,
        .fast_q4 = fast_q4,
        .fast_ctrl = fast_ctrl,
        .fuse_step = fuse_step,
        .verify_fuse = verify_fuse,
        .moe_xmx = moe_xmx,
        .fast_prefill = fast_prefill,
        .gdn_chunk = gdn_chunk,
        .pf_gdn4 = pf_gdn4,
        .prefill_v2 = prefill_v2,
        .attn_prefill = attn_prefill,
        .pf_qsa4 = pf_qsa4,
        .hc_pf_hc4 = hc_pf_hc4,
        .pf_qmm4 = pf_qmm4,
        .pf_moe4 = pf_moe4,
        .tp_spin = tp_spin,
        .tp_hc_fuse = tp_hc_fuse,
        .pf_hc_q8 = pf_hc_q8,
        .tp_sp_hc = tp_sp_hc,
        .ple_vram = ple_vram,
        .ple_async = ple_async,
        .moe_ishard = moe_ishard,
        .l0_graph = l0_graph,
        .multislot = multislot,
        .drafter = drafter,
        .dflash2_tap_mixed = tap_mixed,
        .df2_fast = df2_fast,
        .df2_shortlist = df2_shortlist,
        .df2_tp_topk = df2_tp_topk,
        .df2_xmx_attn = df2_xmx_attn,
        .df2_async = df2_async,
        .df2_packed = df2_packed,
        .lazy_head = lazy_head,
        .moe_cutoff = moe_cutoff,
        .ddtree = ddtree_on,
        .ddtree_nodes = ddtree_nodes,
        .ddtree_temp = ddtree_temp,
        .ddtree_cut = ddtree_cut,
    });
    defer e.deinit();
    e.r.ngram.waitWarm();

    std.debug.print(
        "loaded {s} (tp={d}, chunk={d}, mtp={}, draft={s}, kv={s}, q4={s}, prefill={s}, ctrl={s}, fuse={s}, moe_xmx={s}, df2_packed={s}, gdn_chunk={s}, prefill_v2={s}, attn_prefill={s}, tp_ar={s}, tp_hc_fuse={s}, pf_hc_q8={s}, tp_sp_hc={s}, ple={s}, moe_shard={s}, l0_graph={s}, cache={s}, root_copies={s}, copy_match={d}, vram/rank={d:.2} GiB, ple_ram={d:.2} GiB) in {d:.1} s\n",
        .{ e.r.shp.ms.name(), tp, e.solo_rows, e.head != null, e.draftName(), if (e.r.kv_int8) "int8" else "bf16", e.q4Name(), e.prefillName(), e.ctrlName(), e.fuseName(), e.moeXmxName(), if (e.df2PackedOn()) "on" else "off", e.gdnChunkName(), e.prefillV2Name(), e.attnPrefillName(), e.tpSpinName(), e.tpHcFuseName(), e.pfHcQ8Name(), e.tpSpHcName(), e.pleName(), e.moeShardName(), e.l0GraphName(), e.cacheName(), if (root_copies) "on" else "off", copy_match, @as(f64, @floatFromInt(e.allocatedBytesPerRank())) / (1 << 30), if (e.r.ple_vram_on) @as(f64, 0.0) else @as(f64, @floatFromInt(e.r.ngram.total_bytes)) / (1 << 30), e.load_seconds },
    );

    if (bench_lens.items.len > 0) {
        var can_sweep = bench_lens.items.len > 1 and !verify_test;
        for (bench_lens.items, 0..) |n, idx| {
            if (n < 64 or n % 64 != 0 or (idx > 0 and n <= bench_lens.items[idx - 1])) can_sweep = false;
        }
        if (can_sweep) {
            try runIncrementalSweep(e, bench_lens.items, steps, root_copies, copy_match);
        } else {
            for (bench_lens.items) |n| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                for (0..n) |i| try ids.append(gpa, @intCast((i * 7919 + 13) % 200000));
                std.debug.print("\n=== Bench prompt_len={d} ===\n", .{n});
                try runOnePrompt(e, ids.items, steps, verify_test, root_copies, copy_match);
            }
        }
    } else {
        try runOnePrompt(e, file_ids.items, steps, verify_test, root_copies, copy_match);
    }
}

fn runIncrementalSweep(e: *Engine, lens: []const usize, steps: usize, root_copies: bool, copy_match: i64) !void {
    const max_n = lens[lens.len - 1];
    const ids = try gpa.alloc(u32, max_n);
    defer gpa.free(ids);
    for (0..max_n) |i| ids[i] = @intCast((i * 7919 + 13) % 200000);

    try e.reset();
    var save_dsts: [eng.ld.max_tp]*anyopaque = undefined;
    for (0..e.r.tp) |rk| save_dsts[rk] = e.r.acts[rk].prompt_streams;

    var prev_n: usize = 0;
    var cum_plain_sec: f64 = 0;
    var cum_mtp_sec: f64 = 0;

    const step_cap: usize = e.solo_rows;
    for (lens, 0..) |target_n, idx| {
        std.debug.print("\n=== Bench prompt_len={d} ===\n", .{target_n});
        e.draftPromptLen(target_n);
        e.r.devs[0].profReset();
        var t = prev_n;
        var span_plain_sec: f64 = 0;
        while (t + step_cap < target_n) {
            const n = @min(step_cap, target_n - t);
            const next_n = @min(step_cap, target_n - (t + n));
            e.r.ple_next_tokens = if (next_n > 16) ids[t + n .. t + n + next_n] else null;
            defer e.r.ple_next_tokens = null;
            const tp0 = eng.nowSec();
            try e.r.forwardPass(ids[t .. t + n], true, .none, if (e.r.has_mtp) save_dsts else null);
            e.m.pos = e.r.cur.pos;
            const dt = eng.nowSec() - tp0;
            cum_plain_sec += dt;
            span_plain_sec += dt;
            if (e.r.has_mtp) {
                const tm0 = eng.nowSec();
                _ = try e.r.forwardMtp(ids[t + 1 .. t + 1 + n], save_dsts, t, false, false);
                cum_mtp_sec += eng.nowSec() - tm0;
            }
            t += n;
        }
        // Final chunk `[t .. target_n]` (<= `e.solo_rows`)
        const tp0 = eng.nowSec();
        try e.r.forwardPass(ids[t..target_n], true, .last, if (e.r.has_mtp) save_dsts else null);
        e.m.pos = e.r.cur.pos;
        const dt_last_plain = eng.nowSec() - tp0;
        span_plain_sec += dt_last_plain;
        e.r.devs[0].profReport("prefill", span_plain_sec * 1e3, 1);

        var dt_last_mtp: f64 = 0;
        if (e.r.has_mtp and t + 1 < target_n) {
            const tm0 = eng.nowSec();
            _ = try e.r.forwardMtp(ids[t + 1 .. target_n], save_dsts, t, false, false);
            dt_last_mtp = eng.nowSec() - tm0;
        }

        const plain_sec = cum_plain_sec + dt_last_plain;
        const full_sec = plain_sec + cum_mtp_sec + dt_last_mtp;
        std.debug.print("prompt: {d} tokens in {d:.3} s ({d:.1} tok/s", .{ target_n, plain_sec, @as(f64, @floatFromInt(target_n)) / plain_sec });
        if (e.r.has_mtp) {
            std.debug.print("; w/ MTP absorb: {d:.3} s, {d:.1} tok/s", .{ full_sec, @as(f64, @floatFromInt(target_n)) / full_sec });
        }
        std.debug.print(")\n", .{});

        e.draftPromptLen(0);
        const first_tok = try e.argmax();
        const ts0 = eng.nowSec();
        const sn = try e.snapSave(@intCast(target_n));
        const save_ms = (eng.nowSec() - ts0) * 1e3;

        var serial: std.ArrayList(u32) = .empty;
        defer serial.deinit(gpa);
        try serial.append(gpa, first_tok);
        e.r.devs[0].profReset();
        const td0 = eng.nowSec();
        for (1..steps) |_| {
            try e.stepRow(serial.items[serial.items.len - 1]);
            try serial.append(gpa, try e.argmax());
        }
        const td1 = eng.nowSec();
        e.r.devs[0].profReport("plain", (td1 - td0) * 1e3, steps);
        std.debug.print("decode (plain): {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ steps - 1, td1 - td0, @as(f64, @floatFromInt(steps - 1)) / (td1 - td0) });
        std.debug.print("tokens:", .{});
        for (serial.items) |tok| std.debug.print(" {d}", .{tok});
        std.debug.print("\n", .{});

        if (e.head != null) {
            const tr0 = eng.nowSec();
            try e.snapRestore(sn);
            const restore_ms = (eng.nowSec() - tr0) * 1e3;
            if (sn.host_slab) |sl| {
                std.debug.print("snap: {d:.1} MiB save={d:.1} ms restore={d:.1} ms\n", .{ @as(f64, @floatFromInt(sl.len)) / (1 << 20), save_ms, restore_ms });
            }
            try runMtpFromReady(e, ids[0..target_n], first_tok, serial.items, root_copies, copy_match);
        }

        if (idx + 1 < lens.len) {
            try e.snapRestore(sn);
            e.snapDrop(sn);
            if (e.r.has_mtp) {
                var st: [eng.ld.max_tp]*anyopaque = undefined;
                for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].last_streams;
                const tm0 = eng.nowSec();
                _ = try e.r.forwardMtp(ids[target_n .. target_n + 1], st, target_n - 1, false, false);
                cum_mtp_sec += eng.nowSec() - tm0;
            }
            cum_plain_sec = plain_sec;
            cum_mtp_sec += dt_last_mtp;
            prev_n = target_n;
        } else {
            e.snapDrop(sn);
        }
    }
}

fn prefillPlain(e: *Engine, prompt_ids: []const u32) !void {
    const step: usize = e.solo_rows;
    e.draftPromptLen(prompt_ids.len);
    defer e.draftPromptLen(0);
    var t: usize = 0;
    while (t < prompt_ids.len) {
        const n = @min(step, prompt_ids.len - t);
        const last = (t + n == prompt_ids.len);
        const next_n = @min(step, prompt_ids.len - (t + n));
        e.r.ple_next_tokens = if (next_n > 16) prompt_ids[t + n .. t + n + next_n] else null;
        defer e.r.ple_next_tokens = null;
        try e.r.forwardPass(prompt_ids[t .. t + n], true, if (last) .last else .none, null);
        e.m.pos = e.r.cur.pos;
        t += n;
    }
}

fn runOnePrompt(e: *Engine, prompt_ids: []const u32, steps: usize, verify_test: bool, root_copies: bool, copy_match: i64) !void {
    // 1. Plain prefill + serial greedy decode
    try e.reset();
    e.r.devs[0].profReset();
    const t0 = eng.nowSec();
    try prefillPlain(e, prompt_ids);
    const t1 = eng.nowSec();
    e.r.devs[0].profReport("prefill", (t1 - t0) * 1e3, 1);

    var serial: std.ArrayList(u32) = .empty;
    defer serial.deinit(gpa);
    try serial.append(gpa, try e.argmax());
    e.r.devs[0].profReset();
    const t1b = eng.nowSec();
    for (1..steps) |_| {
        try e.stepRow(serial.items[serial.items.len - 1]);
        try serial.append(gpa, try e.argmax());
    }
    const t2 = eng.nowSec();
    e.r.devs[0].profReport("plain", (t2 - t1b) * 1e3, steps);

    std.debug.print("prompt: {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ prompt_ids.len, t1 - t0, @as(f64, @floatFromInt(prompt_ids.len)) / (t1 - t0) });
    std.debug.print("decode (plain): {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ steps - 1, t2 - t1, @as(f64, @floatFromInt(steps - 1)) / (t2 - t1) });
    std.debug.print("tokens:", .{});
    for (serial.items) |tok| std.debug.print(" {d}", .{tok});
    std.debug.print("\n", .{});

    // 2. Optional stand-in verify rollback exactness check (perfect & all-wrong 8-row windows)
    if (verify_test) {
        try runVerifyTest(e, prompt_ids, serial.items);
    }

    // 3. Real MTP / DFlash2 speculative decode benchmark & bit-exactness check vs serial
    if (e.head != null or e.r.df != null) {
        try runMtpBench(e, prompt_ids, serial.items, root_copies, copy_match);
    }
}

fn runVerifyTest(e: *Engine, prompt: []const u32, serial: []const u32) !void {
    for ([_]bool{ true, false }) |perfect| {
        try e.reset();
        try prefillPlain(e, prompt);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(gpa);
        try got.append(gpa, try e.argmax());
        var rounds: usize = 0;
        while (got.items.len < serial.len) {
            var block: [8]u32 = undefined;
            block[0] = got.items[got.items.len - 1];
            for (1..8) |j| {
                const at = got.items.len - 1 + j;
                block[j] = if (perfect and at < serial.len) serial[at] else 0;
            }
            const cutoff_ok = e.moeCutoffCap() > 0;
            try e.verifyRowsOpts(&block, true, cutoff_ok);
            var g: [8]i32 = undefined;
            try e.rowTokens(&g);
            var live_limit: u32 = 8;
            if (cutoff_ok) {
                if (eng.moe_cutoff.firstCutoffLocalRow(e.lastMoeLiveMask(), 0, 8)) |fc| {
                    live_limit = @intCast(fc);
                }
            }
            var acc: u32 = 0;
            while (acc + 1 < live_limit and @as(u32, @intCast(g[acc])) == block[acc + 1]) acc += 1;
            try e.keepRows(acc + 1);
            for (g[0 .. acc + 1]) |t| try got.append(gpa, @intCast(t));
            rounds += 1;
        }
        const same = std.mem.eql(u32, got.items[0..serial.len], serial);
        std.debug.print("verify test ({s} drafts): {d} rounds, equal to serial: {}\n", .{ if (perfect) "perfect" else "wrong", rounds, same });
        if (!same) return error.VerifyMismatch;
    }
    if (e.ddtreeOn()) {
        // 16-node c=1+1 branching tree verify test: 0->1..7 (wrong spine), branches off 2,1,0, and 0->13->14->15 (serial)
        try e.reset();
        try prefillPlain(e, prompt);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(gpa);
        try got.append(gpa, try e.argmax());
        var rounds: usize = 0;
        const parents = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 1, 10, 0, 0, 13, 14 };
        while (got.items.len < serial.len) {
            var block: [16]u32 = @splat(0);
            block[0] = got.items[got.items.len - 1];
            const at1 = got.items.len;
            if (at1 < serial.len) block[13] = serial[at1];
            if (at1 + 1 < serial.len) block[14] = serial[at1 + 1];
            if (at1 + 2 < serial.len) block[15] = serial[at1 + 2];
            const cutoff_ok = e.moeCutoffCap() > 0;
            try e.verifyTreeOpts(&block, &parents, true, cutoff_ok);
            var g: [16]i32 = undefined;
            try e.rowTokens(&g);
            var picks: [16]u32 = undefined;
            for (0..16) |i| picks[i] = @intCast(g[i]);
            const live_mask: u64 = if (cutoff_ok) e.lastMoeLiveMask() else ~@as(u64, 0);
            const acc = ddtree.treeAcceptMasked(&e.r.cur.win_tree_meta, &block, &picks, serial.len - got.items.len, &.{}, live_mask);
            try e.keepPath(acc.path[0..acc.keep]);
            for (0..acc.keep) |k| try got.append(gpa, acc.emit[k]);
            rounds += 1;
        }
        const same = std.mem.eql(u32, got.items[0..serial.len], serial);
        std.debug.print("verify test (ddtree 16-node branch): {d} rounds, equal to serial: {}\n", .{ rounds, same });
        if (!same) return error.VerifyMismatch;
    }
}

fn runMtpBench(e: *Engine, prompt: []const u32, serial: []const u32, root_copies: bool, copy_match: i64) !void {
    try e.reset();
    try e.prefillSpan(prompt, 0, prompt.len, e.solo_rows);
    var g0: [1]i32 = undefined;
    try e.rowTokens(&g0);
    try runMtpFromReady(e, prompt, @intCast(g0[0]), serial, root_copies, copy_match);
}

fn runMtpFromReady(e: *Engine, prompt: []const u32, first_tok: u32, serial: []const u32, root_copies: bool, copy_match: i64) !void {
    const depth = e.maxDrafts();
    const conf = e.mtp_conf;

    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(gpa);
    try got.append(gpa, first_tok);

    var ctx: std.ArrayList(u32) = .empty;
    defer ctx.deinit(gpa);
    var lookup_opt: ?lanes.SuffixLookup = null;
    defer if (lookup_opt) |*lu| lu.deinit();
    if (root_copies) {
        try ctx.ensureTotalCapacity(gpa, prompt.len + serial.len + 16);
        try ctx.appendSlice(gpa, prompt);
        try ctx.append(gpa, first_tok);
        const ng: u8 = @intCast(@min(@max(copy_match, 1), 8));
        lookup_opt = try lanes.SuffixLookup.init(gpa, .{ .ngram = ng, .min_match = copy_match });
    }

    var drafts: [16]u32 = undefined;
    var parents_draft: [16]i32 = undefined;
    var probs_draft: [16]f64 = undefined;
    var rounds: usize = 0;
    var lookup_hits: usize = 0;
    var df2_calls: usize = 0;
    var root_copy_miss = false;
    var total_drafted: usize = 0;
    var total_accepted: usize = 0;
    var t_draft: f64 = 0;
    var t_verify: f64 = 0;

    // First round drafts from prompt's final row + first token
    var first_round = true;
    var prev_start: u32 = 0;
    var prev_kept: [16]u32 = undefined;
    var prev_kept_n: usize = 0;

    e.r.devs[0].profReset();
    const t0 = eng.nowSec();
    while (got.items.len < serial.len) {
        const d0 = eng.nowSec();
        var used_lookup = false;
        var nd: usize = 0;
        if (lookup_opt) |*lu| if (!root_copy_miss) {
            const span = try lu.proposer().propose(ctx.items, @intCast(depth));
            if (span.len >= 2) {
                nd = @min(span.len, drafts.len);
                @memcpy(drafts[0..nd], span[0..nd]);
                used_lookup = true;
                lookup_hits += 1;
                // Keep neural head synced with depth=0 (zero GPU work for DFlash-2; absorbs kept rows for MTP).
                if (first_round) {
                    first_round = false;
                    _ = try e.draftFirst(got.items[0], 0, &drafts);
                } else {
                    _ = try e.draftKept(prev_kept[0..prev_kept_n], prev_start, 0, &drafts);
                }
            }
        };
        const use_tree = e.ddtreeOn() and !used_lookup;
        if (!used_lookup) {
            df2_calls += 1;
            nd = if (use_tree) blk: {
                if (first_round) {
                    first_round = false;
                    break :blk try e.draftFirstTree(got.items[0], depth, &drafts, &parents_draft, &probs_draft);
                } else {
                    break :blk try e.draftKeptTree(prev_kept[0..prev_kept_n], prev_start, depth, &drafts, &parents_draft, &probs_draft);
                }
            } else if (first_round) blk: {
                first_round = false;
                break :blk try e.draftFirst(got.items[0], depth, &drafts);
            } else try e.draftKept(prev_kept[0..prev_kept_n], prev_start, depth, &drafts);
        }
        const d1 = eng.nowSec();
        t_draft += d1 - d0;

        const win_len = 1 + nd;
        var win: [16]u32 = undefined;
        win[0] = got.items[got.items.len - 1];
        @memcpy(win[1..win_len], drafts[0..nd]);

        prev_start = e.m.pos;
        const v0 = eng.nowSec();
        if (win_len == 1) {
            try e.stepRowOpts(win[0], true);
            const next_tok = try e.argmax();
            prev_kept[0] = next_tok;
            prev_kept_n = 1;
            try got.append(gpa, next_tok);
            if (root_copies) try ctx.append(gpa, next_tok);
            root_copy_miss = false;
        } else if (use_tree) {
            var win_parents: [ddtree.max_nodes]i32 = @splat(-1);
            for (0..nd) |i| win_parents[i + 1] = parents_draft[i];
            const cutoff_ok = e.moeCutoffCap() > 0;
            try e.verifyTreeOpts(win[0..win_len], win_parents[0..win_len], true, cutoff_ok);
            var g: [ddtree.max_nodes]i32 = undefined;
            try e.rowTokens(g[0..win_len]);
            var picks: [ddtree.max_nodes]u32 = undefined;
            for (0..win_len) |i| picks[i] = @intCast(g[i]);
            const live_mask: u64 = if (cutoff_ok) e.lastMoeLiveMask() else ~@as(u64, 0);
            const acc_res = ddtree.treeAcceptMasked(&e.r.cur.win_tree_meta, win[0..win_len], picks[0..win_len], serial.len - got.items.len, &.{}, live_mask);
            try e.keepPath(acc_res.path[0..acc_res.keep]);
            for (0..acc_res.keep) |k| {
                prev_kept[k] = acc_res.emit[k];
                try got.append(gpa, acc_res.emit[k]);
                if (root_copies) try ctx.append(gpa, acc_res.emit[k]);
            }
            prev_kept_n = acc_res.keep;
            total_drafted += nd;
            total_accepted += acc_res.keep - 1;
            root_copy_miss = false;
        } else {
            const cutoff_ok = e.moeCutoffCap() > 0 and !used_lookup;
            try e.verifyRowsOpts(win[0..win_len], true, cutoff_ok);
            var g: [16]i32 = undefined;
            try e.rowTokens(g[0..win_len]);
            var nd_live = nd;
            if (cutoff_ok) {
                if (eng.moe_cutoff.firstCutoffLocalRow(e.lastMoeLiveMask(), 0, win_len)) |fc| {
                    nd_live = @min(nd, fc - 1);
                }
            }
            var acc: usize = 0;
            while (acc < nd_live and @as(u32, @intCast(g[acc])) == drafts[acc]) acc += 1;
            try e.keepRows(@intCast(acc + 1));
            for (0..acc + 1) |k| {
                const tok: u32 = @intCast(g[k]);
                prev_kept[k] = tok;
                try got.append(gpa, tok);
                if (root_copies) try ctx.append(gpa, tok);
            }
            prev_kept_n = acc + 1;
            total_drafted += nd;
            total_accepted += acc;
            root_copy_miss = used_lookup and (acc == 0);
        }
        t_verify += eng.nowSec() - v0;
        rounds += 1;
    }
    const dt = eng.nowSec() - t0;
    e.r.devs[0].profReport("mtp", dt * 1e3, serial.len);
    const gen_n = got.items.len - 1;
    const same = std.mem.eql(u32, got.items[0..serial.len], serial);
    std.debug.print(
        "decode ({s} depth={d}, conf={d:.2}): {d} tokens in {d} rounds ({d:.2} tok/round, accepted {d}/{d}, lookup_hits={d}, df2_calls={d}), {d:.1} tok/s (draft {d:.2} ms + verify {d:.2} ms/round), equal to serial: {}\n",
        .{
            if (e.r.df != null) "DFlash2" else "MTP",
            depth,
            conf,
            gen_n,
            rounds,
            @as(f64, @floatFromInt(gen_n)) / @as(f64, @floatFromInt(rounds)),
            total_accepted,
            total_drafted,
            lookup_hits,
            df2_calls,
            @as(f64, @floatFromInt(gen_n)) / dt,
            t_draft * 1e3 / @as(f64, @floatFromInt(rounds)),
            t_verify * 1e3 / @as(f64, @floatFromInt(rounds)),
            same,
        },
    );
    if (!same) return error.MtpSerialMismatch;
}
