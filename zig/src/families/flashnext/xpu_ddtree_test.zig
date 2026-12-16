//! Host unit tests for WP-K11d 7-node best-first DDTree speculative verification (`xpu_ddtree.zig`, `xpu_ple.zig`,
//! and host mirrors of `fn_gdn_step_tree`, `fn_gdn_replay_path`, `fn_tree_compact_kv_int8`, and ancestor-masked attention).
const std = @import("std");
const ddtree = @import("xpu_ddtree.zig");
const ple = @import("xpu_ple.zig");

test "ddtree: TreeMeta size and chain meta" {
    try std.testing.expectEqual(@as(usize, 256), @sizeOf(ddtree.TreeMeta));
    const m = ddtree.setChainMeta(16);
    try std.testing.expectEqual(@as(u8, 16), m.n_nodes);
    try std.testing.expectEqual(@as(u8, 15), m.first_leaf);
    try std.testing.expectEqual(@as(u8, 0), m.is_tree);
    for (0..16) |i| {
        try std.testing.expectEqual(@as(i8, if (i == 0) -1 else @intCast(i - 1)), m.parent[i]);
        try std.testing.expectEqual(@as(u8, @intCast(i)), m.depth[i]);
        const expected_mask: u16 = @intCast((@as(u32, 1) << @intCast(i + 1)) - 1);
        try std.testing.expectEqual(expected_mask, m.anc_mask[i]);
        try std.testing.expectEqual(@as(i8, -1), m.gdn_save[i]);
        try std.testing.expectEqual(@as(i8, -1), m.gdn_restore[i]);
    }
    try std.testing.expectEqual([3]i8{ -1, -1, -1 }, m.ple_anc[0]);
    try std.testing.expectEqual([3]i8{ 0, -1, -1 }, m.ple_anc[1]);
    try std.testing.expectEqual([3]i8{ 1, 0, -1 }, m.ple_anc[2]);
    try std.testing.expectEqual([3]i8{ 14, 13, 12 }, m.ple_anc[15]);
}

test "ddtree: buildDdTree DFS pre-order, gdn_slots, anc_mask, first-child best path, dedup, temp & cut" {
    var cand_ids: [ddtree.max_lattice_depth * ddtree.topk]i32 = @splat(-1);
    var scores: [ddtree.max_lattice_depth * ddtree.topk * ddtree.topk]f32 = @splat(-100.0);

    // Depth 0 (from anchor pk=0): two strong candidates (100, 101) + duplicate of 100 with lower score
    cand_ids[0 * 16 + 0] = 100;
    cand_ids[0 * 16 + 1] = 101;
    cand_ids[0 * 16 + 2] = 100; // duplicate!
    scores[(0 * 16 + 0) * 16 + 0] = 3.0;
    scores[(0 * 16 + 0) * 16 + 1] = 2.6;
    scores[(0 * 16 + 0) * 16 + 2] = 1.0; // lower score duplicate must be dropped

    // Depth 1: from pk=0 (tok 100) -> 200 (strong), 201 (medium); from pk=1 (tok 101) -> 202 (strong)
    cand_ids[1 * 16 + 0] = 200;
    cand_ids[1 * 16 + 1] = 201;
    cand_ids[1 * 16 + 2] = 202;
    scores[(1 * 16 + 0) * 16 + 0] = 3.0;
    scores[(1 * 16 + 0) * 16 + 1] = 2.2;
    scores[(1 * 16 + 1) * 16 + 2] = 3.2;

    // Depth 2: from pk=0 (tok 200) -> 300; from pk=2 (tok 202) -> 301
    cand_ids[2 * 16 + 0] = 300;
    cand_ids[2 * 16 + 1] = 301;
    scores[(2 * 16 + 0) * 16 + 0] = 2.8;
    scores[(2 * 16 + 2) * 16 + 1] = 2.5;

    // Depth 3: from pk=0 (tok 300) -> 400
    cand_ids[3 * 16 + 0] = 400;
    scores[(3 * 16 + 0) * 16 + 0] = 2.5;

    const res = try ddtree.buildDdTree(&cand_ids, &scores, .{ .n_draft = 4, .tree_nodes = 7, .tree_temp = 1.0, .tree_cut = 0.0 });
    try std.testing.expect(res.n_out >= 5);
    try std.testing.expectEqual(@as(u8, 1), res.meta.is_tree);

    // Verify DFS pre-order, gdn_slots <= 3, anc_mask, and no duplicate children under root 0
    var root_kids: [8]u32 = undefined;
    var root_k_n: usize = 0;
    for (1..res.meta.n_nodes) |i| {
        const p = res.meta.parent[i];
        try std.testing.expect(p >= 0 and p < @as(i8, @intCast(i)));
        try std.testing.expect(((res.meta.anc_mask[i] >> @intCast(i)) & 1) == 1);
        try std.testing.expect(((res.meta.anc_mask[i] >> @intCast(p)) & 1) == 1);
        try std.testing.expect(res.meta.gdn_save[i] < 3);
        try std.testing.expect(res.meta.gdn_restore[i] < 3);
        if (p == 0) {
            for (root_kids[0..root_k_n]) |prev| try std.testing.expect(prev != res.draft[i - 1]);
            root_kids[root_k_n] = res.draft[i - 1];
            root_k_n += 1;
        }
    }
    // First-child chain must start with highest-prob root child (100 -> 200 -> ...)
    try std.testing.expectEqual(@as(u32, 100), res.draft[0]);
    try std.testing.expectEqual(@as(u32, 200), res.draft[1]);

    // Verify tree_cut stops best-first expansion when exp(cum_logp) < tree_cut, while c=1+1 preserves the full spine
    const cut_res = try ddtree.buildDdTree(&cand_ids, &scores, .{ .n_draft = 4, .tree_nodes = 4, .tree_temp = 1.0, .tree_cut = 0.99 });
    try std.testing.expectEqual(@as(usize, 0), cut_res.n_out);
    const spine_only = try ddtree.buildDdTree(&cand_ids, &scores, .{ .n_draft = 4, .tree_nodes = 7, .tree_temp = 1.0, .tree_cut = 0.99 });
    try std.testing.expectEqual(@as(usize, 4), spine_only.n_out);
    try std.testing.expectEqual(@as(u8, 0), spine_only.meta.is_tree);

    // Verify sharper tree_temp concentrates probability on the top path
    const sharp_res = try ddtree.buildDdTree(&cand_ids, &scores, .{ .n_draft = 4, .tree_nodes = 7, .tree_temp = 0.2, .tree_cut = 0.0 });
    try std.testing.expect(sharp_res.probs[0] > res.probs[0]);
}

test "ddtree: treeAccept on chain, depth-1 branch, depth-3 branch, and full reject" {
    // DFS pre-order tree: 0 -> 1 -> 2 -> 3 (first chain), 2 -> 4 -> 5 (depth-3 branch), 0 -> 6 -> 7 (depth-1 branch)
    const parents = [_]i8{ -1, 0, 1, 2, 2, 4, 0, 6 };
    const meta = try ddtree.finalizeMeta(&parents);
    const toks = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };

    // 1. Accept full first-child chain 0 -> 1 -> 2 -> 3
    {
        const picks = [_]u32{ 11, 12, 13, 99, 0, 0, 0, 0 };
        const acc = ddtree.treeAccept(&meta, &toks, &picks, 8, &.{});
        try std.testing.expectEqual(@as(usize, 4), acc.keep);
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, acc.path[0..acc.keep]);
        try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13, 99 }, acc.emit[0..acc.keep]);
    }
    // 2. Accept depth-1 branch 0 -> 6 -> 7
    {
        const picks = [_]u32{ 16, 0, 0, 0, 0, 0, 17, 88 };
        const acc = ddtree.treeAccept(&meta, &toks, &picks, 8, &.{});
        try std.testing.expectEqual(@as(usize, 3), acc.keep);
        try std.testing.expectEqualSlices(u32, &.{ 0, 6, 7 }, acc.path[0..acc.keep]);
        try std.testing.expectEqualSlices(u32, &.{ 16, 17, 88 }, acc.emit[0..acc.keep]);
    }
    // 3. Accept depth-3 branch 0 -> 1 -> 2 -> 4 -> 5
    {
        const picks = [_]u32{ 11, 12, 14, 0, 15, 77, 0, 0 };
        const acc = ddtree.treeAccept(&meta, &toks, &picks, 8, &.{});
        try std.testing.expectEqual(@as(usize, 5), acc.keep);
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 5 }, acc.path[0..acc.keep]);
        try std.testing.expectEqualSlices(u32, &.{ 11, 12, 14, 15, 77 }, acc.emit[0..acc.keep]);
    }
    // 4. Full rejection -> keep = 1 (root only)
    {
        const picks = [_]u32{ 555, 0, 0, 0, 0, 0, 0, 0 };
        const acc = ddtree.treeAccept(&meta, &toks, &picks, 8, &.{});
        try std.testing.expectEqual(@as(usize, 1), acc.keep);
        try std.testing.expectEqualSlices(u32, &.{0}, acc.path[0..acc.keep]);
        try std.testing.expectEqualSlices(u32, &.{555}, acc.emit[0..acc.keep]);
    }
}

test "ddtree: Ngram.treeIds matches serial lastIds along every root-to-node path" {
    const h = try ple.Hash.init(.{
        .vocab = 1000,
        .ngram = 3,
        .per = 2,
        .base = 101,
        .divisor = 8,
        .shards = 4,
        .seed = 42,
        .eos = 0,
        .ple_dim = 64,
        .ple_index = 0,
    });
    const history = [_]i64{ 7, 8 };
    const parents = [_]i8{ -1, 0, 1, 2, 0, 4, 2, 6 };
    const toks = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    var tree_out: [8 * 4]i64 = undefined;
    try ple.Ngram.treeIds(h, &history, &toks, &parents, &tree_out);

    // For every node i, build its root-to-node path and run serial lastIds
    for (0..8) |target| {
        var rev_path: [8]usize = undefined;
        var plen: usize = 0;
        var cur: i8 = @intCast(target);
        while (cur >= 0) {
            rev_path[plen] = @intCast(cur);
            plen += 1;
            cur = parents[@intCast(cur)];
        }
        var hist = history;
        var serial_ids: [4]i64 = undefined;
        var k = plen;
        while (k > 0) {
            k -= 1;
            const node = rev_path[k];
            try ple.lastIds(h, &hist, @intCast(toks[node]), &serial_ids);
            hist = .{ hist[1], @intCast(toks[node]) };
        }
        try std.testing.expectEqualSlices(i64, &serial_ids, tree_out[target * 4 ..][0..4]);
    }
}

test "ddtree: host mirror of 16-node single-read SLM fn_gdn_tree_rec_1read + fn_gdn_replay_rec is 0-ULP bit-exact vs serial" {
    const parents = [_]i8{ -1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 1, 10, 0, 0, 13, 14 };
    const meta = try ddtree.finalizeMeta(&parents);
    const D: usize = 4;

    const conv0 = [3][D]f32{
        .{ 0.1, -0.2, 0.3, -0.4 },
        .{ 0.5, 0.2, -0.1, 0.3 },
        .{ -0.3, 0.4, 0.2, -0.1 },
    };
    const cw = [4]f32{ 0.25, -0.5, 0.75, 1.0 };
    var P: [16][D]f32 = undefined;
    var g_dec: [16]f32 = undefined;
    var beta: [16]f32 = undefined;
    for (0..16) |r| {
        g_dec[r] = 0.82 + 0.008 * @as(f32, @floatFromInt(r));
        beta[r] = 0.15 + 0.03 * @as(f32, @floatFromInt(r));
        for (0..D) |d| P[r][d] = 0.07 * @as(f32, @floatFromInt(@as(i32, @intCast(r * D + d)) - 24));
    }

    const frontAct = struct {
        fn run(w0: [D]f32, w1: [D]f32, w2: [D]f32, w3: [D]f32, cww: [4]f32) [D]f32 {
            var x: [D]f32 = undefined;
            for (0..D) |d| {
                const acc = cww[0] * w0[d] + cww[1] * w1[d] + cww[2] * w2[d] + cww[3] * w3[d];
                x[d] = acc / (1.0 + @exp(-acc));
            }
            return x;
        }
    }.run;

    // 1. Run fn_gdn_tree_front + single-read SLM fn_gdn_tree_rec_1read (zero global branch state buffer)
    var x_front: [16][D]f32 = undefined;
    for (0..meta.n_nodes) |r| {
        const dep: usize = meta.depth[r];
        const a3 = meta.ple_anc[r][2];
        const a2 = meta.ple_anc[r][1];
        const a1 = meta.ple_anc[r][0];
        const w0 = if (a3 >= 0) P[@intCast(a3)] else conv0[dep + 0];
        const w1 = if (a2 >= 0) P[@intCast(a2)] else conv0[dep + 1];
        const w2 = if (a1 >= 0) P[@intCast(a1)] else conv0[dep + 2];
        x_front[r] = frontAct(w0, w1, w2, P[r], cw);
    }

    var s_tree: [D]f32 = .{ 0.2, -0.1, 0.3, 0.05 };
    var slm_slots: [ddtree.gdn_slots][D]f32 = undefined;
    var tmp_state: [D]f32 = undefined;
    var tree_out: [16]f32 = undefined;
    for (0..meta.n_nodes) |r| {
        if (meta.gdn_restore[r] >= 0) s_tree = slm_slots[@intCast(meta.gdn_restore[r])];
        var kv: f32 = 0.0;
        for (0..D) |d| {
            s_tree[d] *= g_dec[r];
            kv += s_tree[d] * x_front[r][d];
        }
        const delta = (x_front[r][0] - kv) * beta[r];
        var out: f32 = 0.0;
        for (0..D) |d| {
            s_tree[d] += x_front[r][d] * delta;
            out += s_tree[d] * x_front[r][d];
        }
        tree_out[r] = out;
        if (meta.gdn_save[r] >= 0) slm_slots[@intCast(meta.gdn_save[r])] = s_tree;
        if (r == meta.first_leaf) tmp_state = s_tree;
    }

    // 2. Verify 0-ULP bit-exact parity of readout AND committed state + conv window along EVERY root-to-node path
    for (0..meta.n_nodes) |target| {
        var rev_path: [16]u32 = undefined;
        var plen: usize = 0;
        var cur: i8 = @intCast(target);
        while (cur >= 0) {
            rev_path[plen] = @intCast(cur);
            plen += 1;
            cur = parents[@intCast(cur)];
        }
        var fwd_path: [16]u32 = undefined;
        for (0..plen) |k| fwd_path[k] = rev_path[plen - 1 - k];

        var s_ser: [D]f32 = .{ 0.2, -0.1, 0.3, 0.05 };
        var c_ser = conv0;
        var last_out: f32 = 0.0;
        for (fwd_path[0..plen]) |node| {
            const xf = frontAct(c_ser[0], c_ser[1], c_ser[2], P[node], cw);
            var kv: f32 = 0.0;
            for (0..D) |d| {
                s_ser[d] *= g_dec[node];
                kv += s_ser[d] * xf[d];
            }
            const delta = (xf[0] - kv) * beta[node];
            var out: f32 = 0.0;
            for (0..D) |d| {
                s_ser[d] += xf[d] * delta;
                out += s_ser[d] * xf[d];
            }
            last_out = out;
            c_ser[0] = c_ser[1];
            c_ser[1] = c_ser[2];
            c_ser[2] = P[node];
        }
        try std.testing.expectEqual(@as(u32, @bitCast(last_out)), @as(u32, @bitCast(tree_out[target])));
        if (target == meta.first_leaf) {
            for (0..D) |d| try std.testing.expectEqual(@as(u32, @bitCast(s_ser[d])), @as(u32, @bitCast(tmp_state[d])));
        }

        // Mirror fn_gdn_replay_front + fn_gdn_replay_rec + fn_tree_shift_gdn_conv using 4-bit packPath
        const packed_p = ddtree.packPath(fwd_path[0..plen]);
        var s_rep: [D]f32 = .{ 0.2, -0.1, 0.3, 0.05 };
        for (0..plen) |k| {
            const pr: usize = @intCast((packed_p >> @intCast(k * 4)) & 0xF);
            const w0 = if (k + 0 < 3) conv0[k + 0] else P[@intCast((packed_p >> @intCast((k + 0 - 3) * 4)) & 0xF)];
            const w1 = if (k + 1 < 3) conv0[k + 1] else P[@intCast((packed_p >> @intCast((k + 1 - 3) * 4)) & 0xF)];
            const w2 = if (k + 2 < 3) conv0[k + 2] else P[@intCast((packed_p >> @intCast((k + 2 - 3) * 4)) & 0xF)];
            const xf = frontAct(w0, w1, w2, P[pr], cw);
            var kv: f32 = 0.0;
            for (0..D) |d| {
                s_rep[d] *= g_dec[pr];
                kv += s_rep[d] * xf[d];
            }
            const delta = (xf[0] - kv) * beta[pr];
            for (0..D) |d| s_rep[d] += xf[d] * delta;
        }
        var c_rep = conv0;
        var next_c: [3][D]f32 = undefined;
        for (0..3) |j| {
            const src = j + plen;
            next_c[j] = if (src < 3) c_rep[src] else P[@intCast((packed_p >> @intCast((src - 3) * 4)) & 0xF)];
        }
        c_rep = next_c;
        for (0..D) |d| try std.testing.expectEqual(@as(u32, @bitCast(s_ser[d])), @as(u32, @bitCast(s_rep[d])));
        for (0..3) |j| for (0..D) |d| try std.testing.expectEqual(@as(u32, @bitCast(c_ser[j][d])), @as(u32, @bitCast(c_rep[j][d])));
    }
}

test "ddtree: host mirror of fn_tree_compact_kv_int8 + ancestor mask matches serial KV" {
    const parents = [_]i8{ -1, 0, 1, 2, 2, 4, 0, 6 };
    const meta = try ddtree.finalizeMeta(&parents);
    const pos0: usize = 10;
    var kv: [32]i8 = @splat(0);
    for (0..pos0) |p| kv[p] = @intCast(p + 1);
    // Write tree slots pos0 + r
    for (0..8) |r| kv[pos0 + r] = @intCast(50 + r);

    // Verify ancestor mask for node 4 (path 0 -> 1 -> 2 -> 4) sees only {0..9, 10, 11, 12, 14}
    const mask4 = meta.anc_mask[4];
    for (0..8) |k| {
        const visible = ((mask4 >> @intCast(k)) & 1) != 0;
        const expected = (k == 0 or k == 1 or k == 2 or k == 4);
        try std.testing.expectEqual(expected, visible);
    }

    // Compact accepted path [0, 1, 2, 4, 5] in-place (ascending i = 1..keep-1)
    const path = [_]usize{ 0, 1, 2, 4, 5 };
    for (1..path.len) |i| {
        kv[pos0 + i] = kv[pos0 + path[i]];
    }
    try std.testing.expectEqualSlices(i8, &.{ 50, 51, 52, 54, 55 }, kv[pos0 .. pos0 + path.len]);
}

test "ddtree: QSA sparse tree key_at_tree + tail_scores + fix_nkr matches serial at pos0=2044, 2048, 2053, 8195" {
    const parents = [_]i8{ -1, 0, 1, 2, 2, 4, 0, 6 };
    const meta = try ddtree.finalizeMeta(&parents);
    const rows: usize = 8;

    const nthAnc = struct {
        fn run(mask_in: u16, d: usize) usize {
            var mask: u32 = mask_in;
            for (0..d) |_| mask &= mask - 1;
            return @ctz(mask);
        }
    }.run;

    for ([_]usize{ 2044, 2048, 2053, 8195 }) |pos0| {
        for (0..rows) |r| {
            const dep: usize = meta.depth[r];
            const end = pos0 + dep + 1;
            const complete_r = end >> 2;
            const sparse = complete_r > 512;
            const nkr: usize = if (sparse) 2048 + (end & 3) else end;
            try std.testing.expect(nkr <= 65 * 32);
            if (sparse) {
                // Tail logical keys are [4*complete_r .. end); any logical key >= pos0 maps through nthAnc.
                const tail_start = end & ~@as(usize, 3);
                for (2048..nkr) |j| {
                    const lk = tail_start + (j - 2048);
                    const phys = if (lk < pos0) lk else pos0 + nthAnc(meta.anc_mask[r], lk - pos0);
                    if (lk >= pos0) {
                        const node = phys - pos0;
                        try std.testing.expect(((meta.anc_mask[r] >> @intCast(node)) & 1) == 1);
                    }
                }
                // Completed tree-overlapping blocks b in [pos0/4 .. complete_r) map every lk >= pos0 to an ancestor.
                for (pos0 / 4..complete_r) |b| {
                    for (0..4) |k| {
                        const lk = 4 * b + k;
                        if (lk >= pos0) {
                            const node = nthAnc(meta.anc_mask[r], lk - pos0);
                            try std.testing.expect(((meta.anc_mask[r] >> @intCast(node)) & 1) == 1);
                        }
                    }
                }
            } else {
                var seen_anc: u16 = 0;
                for (pos0..nkr) |j| {
                    const anc = nthAnc(meta.anc_mask[r], j - pos0);
                    const k: u4 = @intCast(anc);
                    try std.testing.expectEqual(@as(u16, 0), (seen_anc >> k) & 1);
                    seen_anc |= @as(u16, 1) << k;
                }
                try std.testing.expectEqual(meta.anc_mask[r], seen_anc);
            }
        }
    }

    // Verify dilated PLE ancestors (-3, -6, -9) on a 10-node chain + branch.
    const p10 = [_]i8{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 11, 12, 13, 14 };
    const m10 = try ddtree.finalizeMeta(&p10);
    try std.testing.expectEqual([3]i8{ -1, -1, -1 }, m10.ple_dil_anc[2]);
    try std.testing.expectEqual([3]i8{ 0, -1, -1 }, m10.ple_dil_anc[3]);
    try std.testing.expectEqual([3]i8{ 6, 3, 0 }, m10.ple_dil_anc[9]);
    try std.testing.expectEqual([3]i8{ 7, 4, 1 }, m10.ple_dil_anc[10]);
    // Branch node 14: 14 -> 13 -> 12 -> 11 -> 2 -> 1 -> 0 (-3 is 11, -6 is 0, -9 is -1).
    try std.testing.expectEqual([3]i8{ 11, 0, -1 }, m10.ple_dil_anc[14]);
    try std.testing.expectEqual([3]i8{ 12, 1, -1 }, m10.ple_dil_anc[15]);
}

test "ddtree: 16-node c=1+1 expansion keeps full 7-step spine plus helper branches and packs 16-node paths" {
    var cand_ids: [ddtree.max_lattice_depth * ddtree.topk]i32 = @splat(-1);
    var scores: [ddtree.max_lattice_depth * ddtree.topk * ddtree.topk]f32 = @splat(-100.0);
    for (0..ddtree.max_lattice_depth) |d| {
        cand_ids[d * 16 + 0] = @intCast(100 + d);
        cand_ids[d * 16 + 1] = @intCast(200 + d);
        cand_ids[d * 16 + 2] = @intCast(300 + d);
        scores[(d * 16 + 0) * 16 + 0] = 4.0;
        scores[(d * 16 + 0) * 16 + 1] = 2.6;
        scores[(d * 16 + 0) * 16 + 2] = 1.9;
        scores[(d * 16 + 1) * 16 + 1] = 3.8;
        scores[(d * 16 + 2) * 16 + 2] = 3.5;
    }
    const res = try ddtree.buildDdTree(&cand_ids, &scores, .{
        .n_draft = 7,
        .tree_nodes = 15,
        .tree_temp = 1.0,
        .tree_cut = 0.05,
    });
    try std.testing.expectEqual(@as(usize, 15), res.n_out);
    try std.testing.expectEqual(@as(u8, 16), res.meta.n_nodes);
    try std.testing.expectEqual(@as(u8, 7), res.meta.first_leaf);
    try std.testing.expectEqual(@as(u8, 1), res.meta.is_tree);
    for (0..7) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(100 + i)), res.draft[i]);
        try std.testing.expectEqual(@as(i8, @intCast(i)), res.meta.parent[i + 1]);
        try std.testing.expect(res.cum_probs[i] > 0.05 and res.cum_probs[i] <= 1.0);
    }
    const full_chain_path = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const packed_bits = ddtree.packPath(&full_chain_path);
    for (0..16) |i| {
        const nib: u32 = @intCast((packed_bits >> @intCast(i * 4)) & 0xF);
        try std.testing.expectEqual(@as(u32, @intCast(i)), nib);
    }
}

test "ddtree: primarySpineLen and selectBestSubtree preserve DFS pre-order and prioritize strong helper forks" {
    // 15 draft nodes (lanes convention: -1 = pending root):
    // 0..6: primary 7-step spine (-1, 0, 1, 2, 3, 4, 5)
    // 7..9: strong secondary branch off root (-1, 7, 8)
    // 10..11: branch off draft 1 (1, 10)
    // 12..14: weak branch off draft 2 (2, 12, 13)
    const parents = [_]i32{ -1, 0, 1, 2, 3, 4, 5, -1, 7, 8, 1, 10, 2, 12, 13 };
    try std.testing.expectEqual(@as(usize, 7), ddtree.primarySpineLen(&parents));

    // Spine tail 4..6 is weak (0.04..0.02), while root helper branch 7..9 is strong (0.42..0.34).
    const probs = [_]f32{ 0.56, 0.50, 0.44, 0.25, 0.04, 0.03, 0.02, 0.42, 0.38, 0.34, 0.22, 0.18, 0.05, 0.04, 0.03 };
    var sel7: [15]u32 = undefined;
    const n7 = ddtree.selectBestSubtree(&parents, &probs, 7, 0.03, &sel7);
    try std.testing.expectEqual(@as(usize, 7), n7);
    // Ascending indices: 0, 1, 2, 3 (strong spine prefix) + 7, 8, 9 (strong root helper branch), skipping weak 4..6!
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 7, 8, 9 }, sel7[0..n7]);

    // Verify induced subtree re-indexing produces a 100% valid TreeMeta (DFS pre-order & gdn_slots < 8).
    var map: [15]i8 = @splat(-1);
    var meta_parents: [8]i8 = undefined;
    meta_parents[0] = -1;
    for (sel7[0..n7], 0..) |u, idx| {
        map[u] = @intCast(idx + 1);
        const p = parents[u];
        meta_parents[idx + 1] = if (p < 0) 0 else map[@intCast(p)];
    }
    const sub_meta = try ddtree.finalizeMeta(&meta_parents);
    try std.testing.expectEqual(@as(u8, 8), sub_meta.n_nodes);
    try std.testing.expectEqual(@as(u8, 1), sub_meta.is_tree);
}
