//! 16-node (`c = 1 + 1`) best-first DDTree speculative verification for XPU FlashNext (`XPU_DDTREE=1`).
//! - `TreeMeta`: 256-byte packed struct shared byte-for-byte with OpenCL `fn_tree_meta`.
//! - `finalizeMeta` / `setChainMeta`: DFS pre-order validation, 16-bit ancestor masks, GDN save/restore slots, PLE ancestors.
//! - `buildDdTree`: best-first frontier expansion (`<= 15` draft nodes) over the DFlash-2 `[nd, 16, 16]` selector lattice.
//! - `treeAccept`: lossless greedy acceptance along the tree (longest matching root-to-node path, lowest index on ties).
const std = @import("std");

pub const max_lattice_depth: usize = 7;
pub const max_draft: usize = 15;
pub const max_nodes: usize = max_draft + 1;
pub const gdn_slots: usize = 4;
pub const topk: usize = 16;

/// 256-byte packed tree metadata shared byte-for-byte with OpenCL `struct fn_tree_meta`.
pub const TreeMeta = extern struct {
    anc_mask: [max_nodes]u16 = @splat(0), // 0..32: bit k set iff node k is ancestor of i (including self)
    parent: [max_nodes]i8 = @splat(-1), // 32..48: parent[0] = -1, 0 <= parent[i] < i (DFS pre-order)
    depth: [max_nodes]u8 = @splat(0), // 48..64: depth[0] = 0, depth[i] = depth[parent[i]] + 1
    gdn_save: [max_nodes]i8 = @splat(-1), // 64..80: -1 or slot 0..7 to save H after row i (when nchild[i] >= 2)
    gdn_restore: [max_nodes]i8 = @splat(-1), // 80..96: -1 or slot 0..7 to restore H before row i (when parent[i] != i - 1)
    ple_anc: [max_nodes][3]i8 = @splat(.{ -1, -1, -1 }), // 96..144: ancestor row indices for offsets -1, -2, -3 (-1 => tail)
    n_nodes: u8 = 1, // 144
    first_leaf: u8 = 0, // 145: end of first-child chain 0..first_leaf
    is_tree: u8 = 0, // 146: 0 = linear chain, 1 = branching tree
    ple_dil_anc: [max_nodes][3]i8 = @splat(.{ -1, -1, -1 }), // 147..195: dilated ancestors at -3, -6, -9 (-1 => tail)
    _pad: [61]u8 = @splat(0), // 195..256
};

comptime {
    if (@sizeOf(TreeMeta) != 256) @compileError("TreeMeta must be exactly 256 bytes");
}

pub const WalkParams = struct {
    n_draft: usize = max_lattice_depth,
    n_min: usize = 0,
    p_min: f32 = 0.0,
    vocab_limit: u32 = 0,
    tree_temp: f32 = 1.0,
    tree_cut: f32 = 0.0,
    tree_nodes: usize = 0, // 0 -> n_draft; <= max_draft
};

pub const WalkResult = struct {
    meta: TreeMeta = .{},
    n_out: usize = 0,
    draft: [max_draft]u32 = @splat(0), // tokens of nodes 1..n_out (DFS pre-order)
    probs: [max_draft]f32 = @splat(0), // per-edge softmax probability of each node
    cum_probs: [max_draft]f32 = @splat(0), // cumulative root-to-node probability exp(cum_logp) of each node
    chosen_k: [max_draft]u32 = @splat(0), // candidate slot of each node in its lattice row
};

/// Pack up to 16 tree node indices (`0..15`) into 4-bit nibbles of a `u64`.
pub fn packPath(path: []const u32) u64 {
    std.debug.assert(path.len <= max_nodes);
    var bits: u64 = 0;
    for (path, 0..) |p, i| {
        std.debug.assert(p < max_nodes);
        bits |= (@as(u64, p) & 0xF) << @intCast(i * 4);
    }
    return bits;
}

pub const AcceptResult = struct {
    keep: usize, // number of accepted path nodes (1..max_nodes)
    path: [max_nodes]u32 = @splat(0), // accepted node indices in tree (path[0] == 0)
    emit: [max_nodes]u32 = @splat(0), // emitted tokens (emit[0..keep])
};

pub fn ddtreeFirstLeaf(m: *const TreeMeta) u8 {
    const n: usize = m.n_nodes;
    for (0..n) |i| {
        if (!(i + 1 < n and m.parent[i + 1] == @as(i8, @intCast(i)))) {
            return @intCast(i);
        }
    }
    return if (n > 0) @intCast(n - 1) else 0;
}

/// Length of the contiguous primary first-child greedy spine (`parents[i] == i - 1`) in `lanes`-convention
/// draft parents (`-1` = pending anchor row, `0..n-1` = draft node index). Under concurrent load (`c >= 2`),
/// collapsing a DFS pre-order DDTree to `0..primarySpineLen(parents)` yields all `+1` helper branches in O(1)
/// while preserving the primary greedy walk chain.
pub fn primarySpineLen(parents: []const i32) usize {
    var k: usize = 0;
    while (k < parents.len and parents[k] == @as(i32, @intCast(k)) - 1) : (k += 1) {}
    return k;
}

/// Select up to `max_keep` draft nodes (`lanes`-convention `parents`, `-1` = root) maximizing cumulative
/// root-to-node probability `cum_probs` subject to root connectivity (`parent == -1` or `selected[parent]`)
/// and `cum_probs[u] >= min_prob` (after node 0 when `cum_probs[0] >= 0.015`). Writes strictly ascending
/// draft indices into `out_nodes[0..n_sel]`, which mathematically preserves valid DFS pre-order and `gdn_slots < 8`.
pub fn selectBestSubtree(
    parents: []const i32,
    cum_probs: []const f32,
    max_keep: usize,
    min_prob: f32,
    out_nodes: []u32,
) usize {
    const n = @min(parents.len, @min(cum_probs.len, max_draft));
    const cap = @min(max_keep, @min(n, out_nodes.len));
    if (cap == 0 or n == 0) return 0;
    if (cum_probs[0] < 0.015) return 0;

    var selected: [max_draft]bool = @splat(false);
    var count: usize = 0;
    while (count < cap) {
        var best_u: ?usize = null;
        var best_p: f32 = -1.0;
        for (0..n) |u| {
            if (selected[u]) continue;
            const par = parents[u];
            if (par >= @as(i32, @intCast(u))) continue;
            if (par >= 0 and !selected[@intCast(par)]) continue;
            const p = cum_probs[u];
            if (count > 0 and p < min_prob) continue;
            if (best_u == null or p > best_p) {
                best_u = u;
                best_p = p;
            }
        }
        const pick = best_u orelse break;
        selected[pick] = true;
        count += 1;
    }

    var out_n: usize = 0;
    for (0..n) |u| {
        if (selected[u]) {
            out_nodes[out_n] = @intCast(u);
            out_n += 1;
        }
    }
    return out_n;
}

/// Completes and validates `TreeMeta` from `parent[0..n_nodes]` (DFS pre-order).
pub fn finalizeMeta(parents: []const i8) !TreeMeta {
    if (parents.len < 1 or parents.len > max_nodes) return error.InvalidTreeNodeCount;
    if (parents[0] != -1) return error.InvalidTreeRoot;
    const n = parents.len;
    var m: TreeMeta = .{};
    m.n_nodes = @intCast(n);
    m.parent[0] = -1;
    m.depth[0] = 0;
    m.anc_mask[0] = 1;
    var nchild: [max_nodes]u8 = @splat(0);
    var last_child: [max_nodes]i8 = @splat(-1);

    for (1..n) |i| {
        const p_i8 = parents[i];
        if (p_i8 < 0 or p_i8 >= @as(i8, @intCast(i))) return error.InvalidTreeParent;
        const p: usize = @intCast(p_i8);
        if (((m.anc_mask[i - 1] >> @intCast(p)) & 1) == 0) return error.TreeNotDfsPreOrder;
        m.parent[i] = p_i8;
        m.depth[i] = m.depth[p] + 1;
        if (m.depth[i] > max_draft) return error.TreeDepthExceeded;
        m.anc_mask[i] = m.anc_mask[p] | (@as(u16, 1) << @intCast(i));
        nchild[p] += 1;
        last_child[p] = @intCast(i);
    }

    var live: u16 = 0;
    var is_tree: bool = false;
    for (0..n) |i| {
        m.gdn_restore[i] = -1;
        if (i > 0 and m.parent[i] != @as(i8, @intCast(i - 1))) {
            is_tree = true;
            const p: usize = @intCast(m.parent[i]);
            const s = m.gdn_save[p];
            if (s < 0 or s >= @as(i8, @intCast(gdn_slots)) or ((live >> @intCast(s)) & 1) == 0) {
                return error.InvalidTreeGdnSlot;
            }
            m.gdn_restore[i] = s;
            if (last_child[p] == @as(i8, @intCast(i))) {
                live &= ~(@as(u16, 1) << @intCast(s));
            }
        }
        m.gdn_save[i] = -1;
        if (nchild[i] >= 2) {
            var s: usize = 0;
            while (s < gdn_slots and ((live >> @intCast(s)) & 1) != 0) : (s += 1) {}
            if (s >= gdn_slots) return error.TooManyTreeGdnSlots;
            live |= @as(u16, 1) << @intCast(s);
            m.gdn_save[i] = @intCast(s);
        }
    }
    if (live != 0) return error.TreeGdnSlotLeaked;

    for (0..n) |i| {
        var cur: i8 = m.parent[i];
        for (0..3) |off| {
            m.ple_anc[i][off] = cur;
            if (cur >= 0) cur = m.parent[@intCast(cur)];
        }
        var dcur: i8 = @intCast(i);
        for (1..10) |step| {
            if (dcur >= 0) dcur = m.parent[@intCast(dcur)];
            if (step == 3) m.ple_dil_anc[i][0] = dcur;
            if (step == 6) m.ple_dil_anc[i][1] = dcur;
            if (step == 9) m.ple_dil_anc[i][2] = dcur;
        }
    }

    m.is_tree = @intFromBool(is_tree);
    m.first_leaf = ddtreeFirstLeaf(&m);
    return m;
}

/// Converts `i32` parent slice (as used by `lanes.Window.parents`) to `TreeMeta`.
pub fn finalizeMetaI32(parents: []const i32) !TreeMeta {
    if (parents.len < 1 or parents.len > max_nodes) return error.InvalidTreeNodeCount;
    var p8: [max_nodes]i8 = @splat(-1);
    for (parents, 0..) |p, i| {
        if (p < -1 or p >= @as(i32, @intCast(max_nodes))) return error.InvalidTreeParent;
        p8[i] = @intCast(p);
    }
    return finalizeMeta(p8[0..parents.len]);
}

/// Linear chain `TreeMeta` (`parent[i] = i - 1`) for `n_nodes` (`1..max_nodes`).
pub fn setChainMeta(n_nodes: usize) TreeMeta {
    std.debug.assert(n_nodes >= 1 and n_nodes <= max_nodes);
    var parents: [max_nodes]i8 = @splat(-1);
    for (1..n_nodes) |i| parents[i] = @intCast(i - 1);
    return finalizeMeta(parents[0..n_nodes]) catch unreachable;
}

fn idOk(tok: i32, vocab_limit: u32) bool {
    if (tok < 0 or tok == std.math.maxInt(i32)) return false;
    if (vocab_limit > 0 and @as(u32, @intCast(tok)) >= vocab_limit) return false;
    return true;
}

/// Best-first DDTree over the `[n_draft, 16, 16]` DFlash-2 selector lattice.
/// Root = node 0 (anchor, cum_logp 0, lattice slot 0).
/// Nodes are renumbered in DFS pre-order with siblings ordered by descending `cum_logp`,
/// so the first-child chain `0..first_leaf` is the highest-probability path.
pub fn buildDdTree(cand_ids: []const i32, scores: []const f32, params: WalkParams) !WalkResult {
    if (params.n_draft < 1 or params.n_draft > max_lattice_depth) return error.InvalidTreeParams;
    if (params.n_min > max_draft) return error.InvalidTreeParams;
    if (!std.math.isFinite(params.p_min) or params.p_min < 0.0 or params.p_min > 1.0) return error.InvalidTreeParams;
    if (!std.math.isFinite(params.tree_temp) or params.tree_temp <= 0.0) return error.InvalidTreeParams;
    if (!std.math.isFinite(params.tree_cut) or params.tree_cut < 0.0 or params.tree_cut > 1.0) return error.InvalidTreeParams;
    if (params.tree_nodes > max_draft) return error.InvalidTreeParams;
    if (cand_ids.len < params.n_draft * topk) return error.InvalidTreeParams;
    if (scores.len < params.n_draft * topk * topk) return error.InvalidTreeParams;

    const Kids = struct {
        n: usize = 0,
        next: usize = 0,
        k: [topk]usize = @splat(0),
        lp: [topk]f32 = @splat(0),
        pr: [topk]f32 = @splat(0),
    };
    const Node = struct {
        parent: i32 = -1,
        depth: usize = 0,
        k: usize = 0,
        tok: u32 = 0,
        cum: f32 = 0.0,
        prob: f32 = 1.0,
    };

    var nodes: [max_nodes]Node = @splat(.{});
    var kids: [max_nodes]Kids = @splat(.{});
    const temp = params.tree_temp;

    const buildKids = struct {
        fn run(
            u: usize,
            ns: *const [max_nodes]Node,
            ks: *[max_nodes]Kids,
            cids: []const i32,
            sc: []const f32,
            p: WalkParams,
            t: f32,
        ) void {
            var kd: Kids = .{};
            const d = ns[u].depth;
            if (d >= p.n_draft) {
                ks[u] = kd;
                return;
            }
            const rc = cids[d * topk ..][0..topk];
            const rs = sc[(d * topk + ns[u].k) * topk ..][0..topk];
            var use: [topk]bool = @splat(false);
            var best_v: f32 = -std.math.inf(f32);
            var any = false;
            for (0..topk) |k| {
                if (!idOk(rc[k], p.vocab_limit) or !std.math.isFinite(rs[k])) continue;
                var dup: ?usize = null;
                for (0..k) |j| {
                    if (use[j] and rc[j] == rc[k]) {
                        dup = j;
                        break;
                    }
                }
                if (dup) |j| {
                    if (rs[k] > rs[j]) {
                        use[j] = false;
                        use[k] = true;
                    }
                } else {
                    use[k] = true;
                }
                if (!any or rs[k] > best_v) best_v = rs[k];
                any = true;
            }
            if (!any) {
                ks[u] = kd;
                return;
            }
            var sum: f32 = 0.0;
            for (0..topk) |k| {
                if (use[k]) sum += @exp((rs[k] - best_v) / t);
            }
            if (!(sum > 0.0) or !std.math.isFinite(sum)) {
                ks[u] = kd;
                return;
            }
            if (p.p_min > 0.0 and (1.0 / sum) < p.p_min) {
                ks[u] = kd;
                return;
            }
            const log_sum = @log(sum);
            for (0..topk) |k| {
                if (!use[k]) continue;
                const z = (rs[k] - best_v) / t;
                const lp = z - log_sum;
                var at = kd.n;
                while (at > 0 and kd.lp[at - 1] < lp) : (at -= 1) {
                    kd.k[at] = kd.k[at - 1];
                    kd.lp[at] = kd.lp[at - 1];
                    kd.pr[at] = kd.pr[at - 1];
                }
                kd.k[at] = k;
                kd.lp[at] = lp;
                kd.pr[at] = @exp(z) / sum;
                kd.n += 1;
            }
            ks[u] = kd;
        }
    }.run;

    const budget_req: usize = if (params.tree_nodes > 0) params.tree_nodes else params.n_draft;
    const clamped: usize = if (budget_req < max_draft) budget_req else max_draft;
    const budget: usize = 1 + clamped;
    var nn: usize = 1;
    buildKids(0, &nodes, &kids, cand_ids, scores, params, temp);

    // Phase 1 (Lane 0): when budget exceeds n_draft + 1 (c = 1 + 1 wide tree), seed the full greedy primary spine
    // up to n_draft first (matching fn_df2_walk without cumulative-product truncation) so branching never
    // cannibalizes primary greedy walk depth.
    if (clamped > params.n_draft) {
        var tip: usize = 0;
        while (nn < budget and nodes[tip].depth < params.n_draft) {
            var kb = &kids[tip];
            if (kb.next >= kb.n) break;
            const c = nodes[tip].cum + kb.lp[kb.next];
            const k = kb.k[kb.next];
            nodes[nn] = .{
                .parent = @intCast(tip),
                .depth = nodes[tip].depth + 1,
                .k = k,
                .tok = @intCast(cand_ids[nodes[tip].depth * topk + k]),
                .cum = c,
                .prob = kb.pr[kb.next],
            };
            kb.next += 1;
            buildKids(nn, &nodes, &kids, cand_ids, scores, params, temp);
            tip = nn;
            nn += 1;
        }
    }

    const liveSlotsFit = struct {
        // Compute DFS pre-order with candidate node attached to `cand_parent` and verify `<= gdn_slots` live slots.
        fn run(ns: *const [max_nodes]Node, n_cur: usize, cand_parent: i32) bool {
            const total = n_cur + 1;
            var new_of: [max_nodes]usize = undefined;
            var stack: [max_nodes]usize = undefined;
            var p_dfs: [max_nodes]i8 = @splat(-1);
            var sp: usize = 0;
            var no: usize = 0;
            stack[sp] = 0;
            sp += 1;
            while (sp > 0) {
                sp -= 1;
                const u = stack[sp];
                new_of[u] = no;
                const up: i32 = if (u == n_cur) cand_parent else ns[u].parent;
                p_dfs[no] = if (no == 0) -1 else @intCast(new_of[@intCast(up)]);
                no += 1;
                var c_idx: usize = total;
                while (c_idx > 1) {
                    c_idx -= 1;
                    const cp: i32 = if (c_idx == n_cur) cand_parent else ns[c_idx].parent;
                    if (cp == @as(i32, @intCast(u))) {
                        stack[sp] = c_idx;
                        sp += 1;
                    }
                }
            }
            if (finalizeMeta(p_dfs[0..total])) |_| return true else |_| return false;
        }
    }.run;

    // Phase 2 (Lane +1): best-first frontier expansion across all remaining open branch candidates.
    while (nn < budget) {
        var bu: ?usize = null;
        var bc: f32 = 0.0;
        for (0..nn) |u| {
            const kd = kids[u];
            if (kd.next >= kd.n) continue;
            const c = nodes[u].cum + kd.lp[kd.next];
            if (bu == null or c > bc) {
                bu = u;
                bc = c;
            }
        }
        const best_u = bu orelse break;
        if (params.tree_cut > 0.0 and @exp(bc) < params.tree_cut) break;
        var kb = &kids[best_u];
        if (!liveSlotsFit(&nodes, nn, @intCast(best_u))) {
            kb.next = kb.n;
            continue;
        }
        const k = kb.k[kb.next];
        nodes[nn] = .{
            .parent = @intCast(best_u),
            .depth = nodes[best_u].depth + 1,
            .k = k,
            .tok = @intCast(cand_ids[nodes[best_u].depth * topk + k]),
            .cum = bc,
            .prob = kb.pr[kb.next],
        };
        kb.next += 1;
        buildKids(nn, &nodes, &kids, cand_ids, scores, params, temp);
        nn += 1;
    }

    // DFS pre-order; siblings were created best-first, so creation order is sibling order.
    var order: [max_nodes]usize = undefined;
    var new_of: [max_nodes]usize = undefined;
    var stack: [max_nodes]usize = undefined;
    var sp: usize = 0;
    var no: usize = 0;
    stack[sp] = 0;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const u = stack[sp];
        new_of[u] = no;
        order[no] = u;
        no += 1;
        var c: usize = nn;
        while (c > u + 1) {
            c -= 1;
            if (nodes[c].parent == @as(i32, @intCast(u))) {
                stack[sp] = c;
                sp += 1;
            }
        }
    }
    if (no != nn) return error.TreeDfsLostNodes;

    var res: WalkResult = .{};
    var parents: [max_nodes]i8 = @splat(-1);
    for (1..nn) |i| {
        const nd = nodes[order[i]];
        parents[i] = @intCast(new_of[@intCast(nd.parent)]);
        res.draft[i - 1] = nd.tok;
        res.probs[i - 1] = nd.prob;
        res.cum_probs[i - 1] = @exp(nd.cum);
        res.chosen_k[i - 1] = @intCast(nd.k);
    }
    res.n_out = nn - 1;
    if (res.n_out < params.n_min) {
        return .{ .meta = setChainMeta(1), .n_out = 0 };
    }
    res.meta = try finalizeMeta(parents[0..nn]);
    return res;
}

/// Lossless greedy tree acceptance: walks from root 0, accepting the lowest-index child `c`
/// of `cur` whose `tree_tokens[c] == target_picks[cur]`, stopping at `max_new` or `stop_ids`.
pub fn treeAccept(
    meta: *const TreeMeta,
    tree_tokens: []const u32,
    target_picks: []const u32,
    max_new: usize,
    stop_ids: []const u32,
) AcceptResult {
    return treeAcceptMasked(meta, tree_tokens, target_picks, max_new, stop_ids, ~@as(u64, 0));
}

pub fn treeAcceptMasked(
    meta: *const TreeMeta,
    tree_tokens: []const u32,
    target_picks: []const u32,
    max_new: usize,
    stop_ids: []const u32,
    live_mask: u64,
) AcceptResult {
    const n: usize = meta.n_nodes;
    std.debug.assert(n >= 1 and n <= max_nodes);
    std.debug.assert(tree_tokens.len >= n and target_picks.len >= n);
    var out: AcceptResult = .{ .keep = 1 };
    var cur: usize = 0;
    var k: usize = 1;
    out.path[0] = 0;
    while (true) {
        const pred = target_picks[cur];
        if (isStop(pred, stop_ids) or k >= max_new) break;
        var pick: ?usize = null;
        for (cur + 1..n) |c| {
            if (((live_mask >> @intCast(c)) & 1) == 0) continue;
            if (meta.parent[c] == @as(i8, @intCast(cur)) and tree_tokens[c] == pred) {
                pick = c;
                break;
            }
        }
        const next = pick orelse break;
        out.emit[k - 1] = pred;
        cur = next;
        out.path[k] = @intCast(next);
        k += 1;
    }
    out.emit[k - 1] = target_picks[cur];
    out.keep = k;
    return out;
}

fn isStop(tok: u32, stop_ids: []const u32) bool {
    for (stop_ids) |s| if (tok == s) return true;
    return false;
}
