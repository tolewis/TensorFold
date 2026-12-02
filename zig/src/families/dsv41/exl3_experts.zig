//! The routed experts of a prompt chunk (exl3/experts.py routed(), the fast path the served build takes at 64 rows and
//! more, with its switches at their served values: the "mma" prompt kernel, work lists, no shared-dense GEMM): eight
//! launches of the served build's kernels (tensorfold_exl3_experts_v19: experts.cu's cubin and the codebook's
//! experts_cb*.cu cubin), as experts.cpp / experts.cu / experts_grouped.cuh launch them:
//! group_count, group_place, work_list, rot_in, grouped_mma (gate and up, the K splits folded), gateup_epilogue,
//! grouped_rows (down) and down_combine. And of a decode window (fewer rows: _routed_fused, the path routed() takes
//! with DECODE "fused", DECODE_PDL, DECODE_READY and the L2 discards at their served values): three launches,
//! decode_prep (the grouping and gate / up's rotated rows), grouped_cp_kernel for gate / up with their epilogue and
//! grouped_cp_kernel for down with the rows' combine, the last two programmatic dependents.
//! The map: pipeline/EXL3-EXPERTS-LAUNCHES.md.
const std = @import("std");
const cuda = @import("cuda");
const elf = @import("elf.zig");
const weights = @import("weights.zig");

/// experts.py's settings (GLM_GATEUP, GLM_DOWN by default_config; PROMPT_TILES; MMA_KB; EXACT_ROWS; DECODE_STAGES).
pub const exact_rows = 64;
pub const place_threads = 256; // experts.cu PLACE_THREADS
pub const list_threads = 1024; // experts.cu LIST_THREADS
pub const mma_cols = 64; // experts_grouped.cuh MMA_COLS
pub const mma_rows_gu = 64; // work list rows of the mma kernel
pub const rows_rows_d = 32; // work list rows of grouped_rows: 16 * PROMPT_TILES["down"][2]
pub const act_f32 = 1; // ACT_F32
pub const prep_threads = 256; // experts.cu PREP_THREADS
pub const decode_stages = 3; // DECODE_STAGES: each warp's ring of trellis copies in grouped_cp_kernel (its S)

/// A K2 range's template: (8, 8), (2, 10) or (2, 16), as every grouped launcher picks it.
pub fn range(lo: u32, hi: u32) usize {
    if (lo == 8 and hi == 8) return 0;
    if (lo >= 2 and hi <= 10) return 1;
    return 2;
}

/// default_config(K, N): (n tiles, warps, K splits, tiles in flight), GLM's where it divides.
pub fn config(k: usize, n: usize, gateup: bool) ![4]usize {
    const cands = [_][4]usize{ if (gateup) .{ 8, 4, 4, 1 } else .{ 8, 4, 1, 1 }, .{ 8, 4, 2, 1 }, .{ 8, 4, 1, 1 }, .{ 4, 4, 2, 2 }, .{ 4, 4, 1, 2 } };
    for (cands) |c| if (k % (16 * c[2] * c[1]) == 0 and n % (16 * c[0]) == 0) return c;
    return error.NoTileSetting;
}

/// _list_len: a work list's pairs for P member slots over at most maxu places in groups of `rows`.
pub fn listLen(p: usize, maxu: usize, rows: usize) usize {
    return (p + maxu * (rows - 1)) / rows;
}

/// The member lists' stride at R rows with work lists (busiest = R): whole 32-row tiles, at least one.
pub fn memberStride(r: usize) usize {
    const tile = 32;
    return @max(tile, (r + tile - 1) / tile * tile);
}

pub const Kernels = struct {
    base: cuda.Module,
    cb: cuda.Module,
    group_count: cuda.Function,
    group_place: cuda.Function,
    work_list: cuda.Function,
    rot_in: cuda.Function, // <__nv_bfloat16>
    gateup_epilogue: cuda.Function,
    down_combine: cuda.Function,
    decode_prep: cuda.Function, // <__nv_bfloat16>
    mma: [3]?cuda.Function = @splat(null), // grouped_mma_kernel<CB, LO, HI, FOLD true, KB 4> by range()
    rows: [3]?cuda.Function = @splat(null), // grouped_rows_kernel<CB, 8, 4, 1, LO, HI, 2, FOLD false> by range()
    cp: [3][2]?cuda.Function = @splat(@splat(null)), // grouped_cp_kernel<CB, 8, 4, 3, LO, HI, EPI> by range(), EPI - 1
    x3: ?X3gm = null, // TF_DS_X3GM_PREFILL=1: prompt()'s gate / up and down through x3gm (null: the served kernels)

    /// experts.cu's cubin and the codebook's (experts_cb<codebook>.cu); kernels by name (the anonymous namespace's
    /// hash changes with every build) and template arguments.
    pub fn load(d: *const cuda.Driver, base_cubin: []const u8, cb_cubin: []const u8, codebook: u32) !Kernels {
        var base = try cuda.Module.load(d, base_cubin);
        errdefer base.unload();
        var cb = try cuda.Module.load(d, cb_cubin);
        errdefer cb.unload();
        var k: Kernels = .{ .base = base, .cb = cb, .group_count = undefined, .group_place = undefined, .work_list = undefined, .rot_in = undefined, .gateup_epilogue = undefined, .down_combine = undefined, .decode_prep = undefined };
        var found: u7 = 0;
        var names = elf.Symbols.init(base_cubin) orelse return error.BadCubin;
        while (names.next()) |name| {
            const plain = [_]struct { []const u8, u7 }{ .{ "18group_count_kernelE", 1 }, .{ "18group_place_kernelE", 2 }, .{ "16work_list_kernelE", 4 }, .{ "13rot_in_kernelI13__nv_bfloat16E", 8 }, .{ "22gateup_epilogue_kernelE", 16 }, .{ "19down_combine_kernelE", 32 }, .{ "18decode_prep_kernelI13__nv_bfloat16E", 64 } };
            for (plain) |e| {
                if (std.mem.indexOf(u8, name, e[0]) == null) continue;
                const f = try fnByName(base, name);
                switch (e[1]) {
                    1 => k.group_count = f,
                    2 => k.group_place = f,
                    4 => k.work_list = f,
                    8 => k.rot_in = f,
                    16 => k.gateup_epilogue = f,
                    32 => k.down_combine = f,
                    else => k.decode_prep = f,
                }
                found |= e[1];
            }
        }
        if (found != 127) return error.MissingKernel;
        names = elf.Symbols.init(cb_cubin) orelse return error.BadCubin;
        while (names.next()) |name| {
            if (std.mem.indexOf(u8, name, "18grouped_mma_kernelI")) |at| {
                var t: [5]i64 = undefined;
                if (!templateArgs(name[at + "18grouped_mma_kernel".len ..], &t)) continue;
                // <CB, LO, HI, FOLD, KB>
                if (t[0] != codebook or t[3] != 1 or t[4] != 4) continue;
                k.mma[range(@intCast(t[1]), @intCast(t[2]))] = try fnByName(cb, name);
            } else if (std.mem.indexOf(u8, name, "19grouped_rows_kernelI")) |at| {
                var t: [8]i64 = undefined;
                if (!templateArgs(name[at + "19grouped_rows_kernel".len ..], &t)) continue;
                // <CB, NT, W, PF, LO, HI, G, FOLD>
                if (t[0] != codebook or t[1] != 8 or t[2] != 4 or t[3] != 1 or t[6] != 2 or t[7] != 0) continue;
                k.rows[range(@intCast(t[4]), @intCast(t[5]))] = try fnByName(cb, name);
            } else if (std.mem.indexOf(u8, name, "17grouped_cp_kernelI")) |at| {
                var t: [7]i64 = undefined;
                if (!templateArgs(name[at + "17grouped_cp_kernel".len ..], &t)) continue;
                // <CB, NT, W, S, LO, HI, EPI>: grouped_cp_launch's one setting, the gate / up (1) and down (2) epilogues
                if (t[0] != codebook or t[1] != 8 or t[2] != 4 or t[3] != decode_stages or t[6] < 1 or t[6] > 2) continue;
                k.cp[range(@intCast(t[4]), @intCast(t[5]))][@intCast(t[6] - 1)] = try fnByName(cb, name);
            }
        }
        return k;
    }

    pub fn unload(k: *Kernels) void {
        if (k.x3) |*x| x.unload();
        k.base.unload();
        k.cb.unload();
        k.* = undefined;
    }
};

fn fnByName(m: cuda.Module, name: []const u8) !cuda.Function {
    var buf: [512]u8 = undefined;
    return m.function(try std.mem.printSentinel(&buf, "{s}", .{name}, 0));
}

/// The integer and bool template arguments of a mangled kernel name's "I...E" list ("ILi2ELi8ELb1ELi4EE" -> 2, 8, 1,
/// 4); false unless there are exactly out.len of them.
pub fn templateArgs(s: []const u8, out: []i64) bool {
    if (s.len == 0 or s[0] != 'I') return false;
    var i: usize = 1;
    var n: usize = 0;
    while (i < s.len and s[i] == 'L') {
        if (i + 2 >= s.len) return false;
        const kind = s[i + 1];
        const e = std.mem.indexOfScalarPos(u8, s, i + 2, 'E') orelse return false;
        if (n == out.len) return false;
        out[n] = switch (kind) {
            'i', 'b' => std.fmt.parseInt(i64, s[i + 2 .. e], 10) catch return false,
            else => return false,
        };
        n += 1;
        i = e + 1;
    }
    return n == out.len and i < s.len and s[i] == 'E';
}

/// A prompt Scratch (experts.py Scratch(prompt=True)) for up to `rows` rows of `slots` slots, and a chunk's work lists:
/// device addresses the caller allocated with these sizes and initial contents.
pub const Scratch = struct {
    rows: usize,
    slots: usize,
    xg: u64, // fp16 [rows * slots, D], zeros
    xu: u64, // fp16 [rows * slots, D], zeros
    xd: u64, // fp16 [rows * slots, I], zeros
    z: u64, // fp32 [promptZ(D, I) * rows * slots], zeros
    no_y: u64, // fp32 [1], zeros
    ids: u64, // int32 [min(rows * slots, E)], zeros
    count: u64, // int32 [1], zeros
    counts: u64, // int32 [E], zeros
    members: u64, // int32 [min(rows * slots, E) * ceil(rows / 128) * 128], -1
    work_gu: u64, // int32 [listLen(rows * slots, maxu, 64) * 2]
    work_d: u64, // int32 [listLen(rows * slots, maxu, 32) * 2]

    pub fn promptZ(d: usize, i: usize) usize {
        return @max(2 * i + d / 2, d);
    }

    /// Bytes of each buffer, in the field order above (xg .. work_d).
    pub fn sizes(rows: usize, slots: usize, d: usize, i: usize, e: usize) [11]usize {
        const p = rows * slots;
        const maxu = @min(p, e);
        return .{ 2 * p * d, 2 * p * d, 2 * p * i, 4 * promptZ(d, i) * p, 4, 4 * maxu, 4, 4 * e, 4 * maxu * ((rows + 127) / 128 * 128), 8 * listLen(p, maxu, mma_rows_gu), 8 * listLen(p, maxu, rows_rows_d) };
    }
};

fn launch(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: usize, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(block) } }, s, args);
}

fn i32a(a: *cuda.Args, v: usize) void {
    a.add(@as(c_int, @intCast(v)));
}

/// routed(x, pick, wts, ex, s, out, R, limit, ACT_F32) on a prompt chunk (R >= 64): out fp32 [R, D] = each row's slots'
/// expert outputs weighted by wts, summed in slot order. x bf16 [R, D] (row stride x_stride elements), pick int32 and
/// wts fp32 [R, slots] contiguous; every pick an expert id (the shared expert is the last).
pub fn prompt(k: *const Kernels, s: cuda.Stream, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = ex.count;
    const slots = sc.slots;
    if (r < exact_rows or r > sc.rows) return error.NotAPromptChunk;
    if (slots > 32 or i % 128 != 0 or d % 128 != 0) return error.UnsupportedShape;
    const cgu = try config(d, i, true);
    const cd = try config(i, d, false);
    // the served fast path: mma for gate / up (K chains a multiple of MMA_KB), grouped_rows for down
    const chain_gu = (d / 16) / (cgu[1] * cgu[2]);
    if ((d / 16) % (cgu[1] * cgu[2]) != 0 or chain_gu % 4 != 0) return error.UnsupportedShape;
    const chain_d = (i / 16) / (cd[1] * cd[2]);
    if ((i / 16) % (cd[1] * cd[2]) == 0 and chain_d % 4 == 0) return error.UnsupportedShape; // down would take mma
    if (cd[2] != 1) return error.UnsupportedShape;
    const p = r * slots;
    const maxu = @min(p, e);
    const maxm = memberStride(r);
    const n_gu = listLen(p, maxu, mma_rows_gu);
    const n_d = listLen(p, maxu, rows_rows_d);
    if (k.x3) |*x3| if (x3.planFor(ex)) |plan| return x3.prompt(plan, s, ex, sc, x, x_stride, pick, wts, out, r, limit);
    const mma = k.mma[range(ex.k2_gu[0], ex.k2_gu[1])] orelse return error.MissingKernel;
    const down = k.rows[range(ex.k2_d[0], ex.k2_d[1])] orelse return error.MissingKernel;

    var a: cuda.Args = .{};
    a.add(pick);
    a.add(sc.counts);
    i32a(&a, p);
    try launch(k.group_count, s, .{ e, 1, 1 }, place_threads, &a);

    a = .{};
    for ([_]u64{ pick, sc.counts, sc.ids, sc.count, sc.members }) |v| a.add(v);
    for ([_]usize{ p, slots, e, maxm }) |v| i32a(&a, v);
    try launch(k.group_place, s, .{ e, 1, 1 }, place_threads, &a);

    a = .{};
    for ([_]u64{ sc.counts, sc.ids, sc.count }) |v| a.add(v);
    i32a(&a, maxu);
    a.add(sc.work_gu);
    i32a(&a, mma_rows_gu);
    i32a(&a, n_gu);
    a.add(sc.work_d);
    i32a(&a, rows_rows_d);
    i32a(&a, n_d);
    a.add(@as(c_int, -1)); // skip_e: no shared-dense GEMM
    try launch(k.work_list, s, .{ 1, 1, 1 }, list_threads, &a);

    a = .{};
    a.add(x);
    i32a(&a, x_stride);
    for ([_]u64{ pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu }) |v| a.add(v);
    for ([_]usize{ d, slots, e }) |v| i32a(&a, v);
    try launch(k.rot_in, s, .{ p, d / 128, 2 }, 32, &a);

    // gate and up: grid (1, N / 64, pairs x 2 matrices), the K splits summed in the program (FOLD)
    a = .{};
    for ([_]u64{ sc.xg, sc.xu, ex.gate_ptr, ex.up_ptr, ex.gate_k2, ex.up_k2, sc.ids, sc.count, sc.members, sc.z }) |v| a.add(v);
    for ([_]usize{ d, i, p, cgu[2], cgu[1], maxm, slots, n_gu }) |v| i32a(&a, v);
    a.add(sc.work_gu);
    if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);

    a = .{};
    for ([_]u64{ sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, sc.xd }) |v| a.add(v);
    for ([_]usize{ p, i, 1, e }) |v| i32a(&a, v);
    a.add(limit);
    a.add(@as(c_int, act_f32));
    try launch(k.gateup_epilogue, s, .{ p, i / 128, 1 }, 32, &a);

    // down: grid (1, D / 128, pairs), 4 warps, two 16-row member tiles a program, one split
    a = .{};
    for ([_]u64{ sc.xd, sc.xd, ex.down_ptr, ex.down_ptr, ex.down_k2, ex.down_k2, sc.ids, sc.count, sc.members, sc.z }) |v| a.add(v);
    for ([_]usize{ i, d, p, 1, maxm, slots, n_d }) |v| i32a(&a, v);
    a.add(sc.work_d);
    if (n_d > 0) try launch(down, s, .{ 1, d / 128, n_d }, 4 * 32, &a);

    a = .{};
    for ([_]u64{ sc.z, pick, ex.svh_d, sc.no_y, wts, 0, out }) |v| a.add(v);
    for ([_]usize{ p, d, 1, e, slots, 0 }) |v| i32a(&a, v);
    try launch(k.down_combine, s, .{ r, d / 128, 1 }, 32 * slots, &a);
}

/// x3gm's Args (x3gm/x3gm.cuh), passed by value.
pub const GmArgs = extern struct {
    x0: u64 = 0,
    x1: u64 = 0,
    t0: u64 = 0,
    t1: u64 = 0,
    tp0: u64 = 0,
    tp1: u64 = 0,
    k2e: u64 = 0, // int32 [E] each expert's K2
    order: u64 = 0,
    pe: u64 = 0,
    poff: u64 = 0,
    pcnt: u64 = 0,
    npass: u64 = 0,
    ticket: u64 = 0, // null: a static stride over the items
    sv0: u64 = 0,
    sv1: u64 = 0,
    sd: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    K: c_int = 0,
    N: c_int = 0,
    limit: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GmArgs) == 160 and @offsetOf(GmArgs, "k2e") == 48 and @offsetOf(GmArgs, "K") == 144 and @offsetOf(GmArgs, "limit") == 152);
}

/// TF_DS_X3GM_PREFILL=1 (x3gm_prefill.cu): prompt()'s routed experts as five launches, plan, rot, gate / up, down and
/// combine (seven with a K2 10 expert: gate / up and down again for it), in place of the served build's grouped_mma,
/// gateup_epilogue, grouped_rows and down_combine (the grouping and rot_in too). Same inputs, outputs and scratch (xg,
/// xu, xd; z holds down's y); not the served bits: each output is one mma chain over ascending k (grouped_rows sums its
/// warps' K ranges in order). A layer takes it only if gate and up agree expert by expert, every width but 10 is in
/// one of the entries' width sets and the experts of width 10 are one contiguous id range (admit, at load); any other
/// layer, a 2D node's or a parity split's experts take the served kernels.
pub const X3gm = struct {
    module: cuda.Module,
    plan: cuda.Function,
    rot: cuda.Function,
    combine: cuda.Function,
    sets: [set_widths.len]Set,
    w10: Set, // the K2 10 experts' own launches (dsv41_x3gm_gu_w10, dsv41_x3gm_dn_w10)
    tables: cuda.DeviceBuffer, // order [max_pairs], pe / poff / pcnt [passes(max_pairs, max_experts)], npass [1]
    max_pairs: usize,
    max_experts: usize,
    layers: [max_layers]Admitted = undefined,
    n_layers: usize = 0,

    /// Members a pass: 8 * NG of GM_GU0 and GM_DN1, so one plan serves both launches.
    pub const bm = 64;
    /// plan_kernel's limit: E < 512.
    pub const plan_max_experts = 512;
    const max_layers = 128;
    /// The entries' width sets, narrowest first (x3gm_prefill.cu X3GM_ENTRY); K2 10 has its own entries.
    pub const set_widths = [_][]const u32{ &.{4}, &.{6}, &.{ 5, 8 }, &.{ 4, 5, 6, 8 } };
    const set_names = [_][2][:0]const u8{ .{ "dsv41_x3gm_gu_w4", "dsv41_x3gm_dn_w4" }, .{ "dsv41_x3gm_gu_w6", "dsv41_x3gm_dn_w6" }, .{ "dsv41_x3gm_gu_w58", "dsv41_x3gm_dn_w58" }, .{ "dsv41_x3gm_gu_w4568", "dsv41_x3gm_dn_w4568" } };
    pub const wide = 10; // the width of the w10 entries
    const w10_names = [2][:0]const u8{ "dsv41_x3gm_gu_w10", "dsv41_x3gm_dn_w10" };
    /// x3gm.cu's tile tables (MTL, NG, KS, NSA, NGR): GM_GU0 for gate / up (two inputs), GM_DN1 for down.
    pub const gu_tile = [5]u32{ 2, 8, 4, 3, 4 };
    pub const dn_tile = [5]u32{ 1, 8, 4, 4, 8 };
    const threads = 256;
    const plan_sym = "_ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_";
    const rot_sym = "_ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li2EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii";

    pub const Set = struct { gu: cuda.Function, dn: cuda.Function, gu_smem: u32, dn_smem: u32, gu_grid: u32, dn_grid: u32 };

    /// One matrix kind's launches in a layer (gate / up, or down): the width set of every expert but the K2 10 ones,
    /// and those experts' id range [wide_lo, wide_hi) (empty: none) for the w10 entry.
    pub const Part = struct { set: usize, wide_lo: u32 = 0, wide_hi: u32 = 0 };
    /// A layer's x3gm launches: gate / up's widths (gate's table; up's is equal) and down's.
    pub const Plan = struct { gu: Part, dn: Part };
    const Admitted = struct { gate_k2: u64, plan: Plan };

    /// x3gm.cu Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>::SMEM: the ring of NSA stages (member rows, trellis words)
    /// or the epilogue's fp32 tile, the larger.
    pub fn smem(mats: usize, xm: usize, k2: usize, t: [5]u32) usize {
        const mtl, const ng, const ks, const nsa, const ngr = t;
        _ = mtl;
        const a_bytes = xm * (ng * 8) * (ks * 16) * 2;
        const w_bytes = mats * ks * 8 * (4 * k2) * 4;
        const ring = nsa * (a_bytes + w_bytes);
        const epi = mats * (ngr * 8) * 132 * 4;
        return @max(ring, epi);
    }

    /// A width set's dynamic shared memory: its widest width's.
    pub fn setSmem(widths: []const u32, mats: usize, xm: usize, t: [5]u32) usize {
        var most: usize = 0;
        for (widths) |w| most = @max(most, smem(mats, xm, w, t));
        return most;
    }

    /// x3gm.plan's table length: P / bm + E + 1 passes at most.
    pub fn passes(pairs: usize, experts: usize) usize {
        return pairs / bm + experts + 1;
    }

    fn loadSet(m: cuda.Module, ws: []const u32, nm: [2][:0]const u8, sms: usize) !Set {
        var st: Set = undefined;
        st.gu = try m.function(nm[0]);
        st.dn = try m.function(nm[1]);
        st.gu_smem = @intCast(setSmem(ws, 2, 2, gu_tile));
        st.dn_smem = @intCast(setSmem(ws, 1, 1, dn_tile));
        try st.gu.allowDynamicShared(st.gu_smem);
        try st.dn.allowDynamicShared(st.dn_smem);
        const per_gu = try st.gu.occupancy(threads, st.gu_smem);
        const per_dn = try st.dn.occupancy(threads, st.dn_smem);
        if (per_gu == 0 or per_dn == 0) return error.UnsupportedShape; // a CTA does not fit an SM
        st.gu_grid = @intCast(sms * per_gu);
        st.dn_grid = @intCast(sms * per_dn);
        return st;
    }

    /// The x3gm image (cuda.kernels.dsv41_x3gm or a TF_DS_KERNEL_DIR file), persistent grids of `sms` SMs, tables
    /// for chunks of up to `max_pairs` (rows x slots) over up to `max_experts` experts.
    pub fn load(d: *const cuda.Driver, image: []const u8, sms: usize, max_pairs: usize, max_experts: usize) !X3gm {
        if (max_experts == 0 or max_experts >= plan_max_experts) return error.UnsupportedShape;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        var sets: [set_widths.len]Set = undefined;
        for (&sets, set_widths, set_names) |*st, ws, nm| st.* = try loadSet(m, ws, nm, sms);
        const w10 = try loadSet(m, &.{wide}, w10_names, sms);
        const tl = passes(max_pairs, max_experts);
        var tables = try cuda.DeviceBuffer.alloc(d, 4 * (max_pairs + 3 * tl + 1));
        errdefer tables.free();
        return .{ .module = m, .plan = try m.function(plan_sym), .rot = try m.function(rot_sym), .combine = try m.function("dsv41_x3gm_combine"), .sets = sets, .w10 = w10, .tables = tables, .max_pairs = max_pairs, .max_experts = max_experts };
    }

    pub fn unload(x: *X3gm) void {
        x.tables.free();
        x.module.unload();
        x.* = undefined;
    }

    /// The narrowest width set holding every width in `widths`, or null.
    pub fn pickSet(widths: []const i32) ?usize {
        set: for (set_widths, 0..) |ws, i| {
            for (widths) |w| {
                if (w < 0 or std.mem.indexOfScalar(u32, ws, @intCast(w)) == null) continue :set;
            }
            return i;
        }
        return null;
    }

    /// One matrix kind's launches from its experts' widths: the K2 10 experts one contiguous id range, the narrowest
    /// set holding every other width (no other: set 0, whose launch then has no pass); else null.
    pub fn partOf(k2: []const i32) ?Part {
        var lo: usize = k2.len;
        var hi: usize = 0;
        for (k2, 0..) |w, j| if (w == wide) {
            lo = @min(lo, j);
            hi = j + 1;
        };
        if (hi == 0) lo = 0;
        for (k2[lo..hi]) |w| if (w != wide) return null; // not one range
        const set = next: for (set_widths, 0..) |ws, i| {
            for (k2) |w| {
                if (w == wide) continue;
                if (w < 0 or std.mem.indexOfScalar(u32, ws, @intCast(w)) == null) continue :next;
            }
            break :next i;
        } else return null;
        return .{ .set = set, .wide_lo = @intCast(lo), .wide_hi = @intCast(hi) };
    }

    /// A layer's launches from its experts' gate, up and down widths: gate = up expert by expert (gate / up's launch
    /// reads one table), and a part each for gate / up and down; else null (the served kernels).
    pub fn planOf(gate: []const i32, up: []const i32, down: []const i32) ?Plan {
        if (!std.mem.eql(i32, gate, up)) return null;
        return .{ .gu = partOf(gate) orelse return null, .dn = partOf(down) orelse return null };
    }

    /// Admits a layer's experts at load: their K2 tables read back, planOf. A layer it cannot take keeps the served
    /// kernels (logged once here, never an error).
    pub fn admit(x: *X3gm, d: *const cuda.Driver, gpa: std.mem.Allocator, ex: weights.Experts) !void {
        if (ex.rest != null or ex.down_k != ex.width or ex.down_n != ex.dims or ex.count > x.max_experts) return;
        if (x.n_layers == max_layers) return;
        const e: usize = ex.count;
        const k2 = try gpa.alloc(i32, 3 * e);
        defer gpa.free(k2);
        for ([_]u64{ ex.gate_k2, ex.up_k2, ex.down_k2 }, 0..) |t, j| {
            try d.check(d.api.cuMemcpyDtoH_v2(@ptrCast(k2[j * e ..].ptr), t, 4 * e), "cuMemcpyDtoH");
        }
        const plan = planOf(k2[0..e], k2[e .. 2 * e], k2[2 * e ..]) orelse {
            std.log.warn("TF_DS_X3GM_PREFILL: a layer's widths are outside the x3gm sets or gate and up differ (gate/up {d}-{d}, down {d}-{d}), served kernels there", .{ ex.k2_gu[0], ex.k2_gu[1], ex.k2_d[0], ex.k2_d[1] });
            return;
        };
        x.layers[x.n_layers] = .{ .gate_k2 = ex.gate_k2, .plan = plan };
        x.n_layers += 1;
    }

    /// The admitted launches of a layer's experts (by its gate K2 table), or null: the served kernels.
    pub fn planFor(x: *const X3gm, ex: weights.Experts) ?Plan {
        for (x.layers[0..x.n_layers]) |l| if (l.gate_k2 == ex.gate_k2) return l.plan;
        return null;
    }

    /// A set's launch (its width set's passes, the part's K2 10 range skipped), then the w10 launch over that range.
    fn gm(x: *const X3gm, s: cuda.Stream, part: Part, down: bool, args: GmArgs) !void {
        // the two launches share one GmArgs: a ticket would carry the set launch's final count into the w10 launch
        std.debug.assert(args.ticket == 0);
        const sets = [2]Set{ x.sets[part.set], x.w10 };
        const n: usize = if (part.wide_lo < part.wide_hi) 2 else 1;
        for (sets[0..n]) |st| {
            var a: cuda.Args = .{};
            a.add(args);
            a.add(@as(c_int, @intCast(part.wide_lo)));
            a.add(@as(c_int, @intCast(part.wide_hi)));
            const f, const grid, const sh = if (down) .{ st.dn, st.dn_grid, st.dn_smem } else .{ st.gu, st.gu_grid, st.gu_smem };
            try cuda.launch.launch(f, .{ .grid = .{ .x = grid }, .block = .{ .x = threads }, .shared = sh }, s, &a);
        }
    }

    /// prompt() through x3gm: plan, rot, gate / up, down, combine on `s`. Scratch as prompt()'s: xg, xu fp16 [P, D],
    /// xd fp16 [P, I], z fp32 (down's y [P, D]; promptZ(D, I) >= D floats a pair). Gate / up reads xg and xu while it
    /// writes xd, and down reads xd while it writes z: the four never share memory (prompt.zig expertRegions).
    pub fn prompt(x: *const X3gm, plan_: Plan, s: cuda.Stream, ex: weights.Experts, sc: Scratch, xin: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
        const d: usize = ex.dims;
        const i: usize = ex.width;
        const e: usize = ex.count;
        const slots = sc.slots;
        const p = r * slots;
        if (p == 0 or p > x.max_pairs or e > x.max_experts) return error.UnsupportedShape;
        if (d % 128 != 0 or i % 128 != 0 or (d / 16) % gu_tile[2] != 0 or (i / 16) % dn_tile[2] != 0) return error.UnsupportedShape;
        const tl = passes(x.max_pairs, x.max_experts);
        const order = x.tables.ptr;
        const pe = order + 4 * x.max_pairs;
        const poff = pe + 4 * tl;
        const pcnt = poff + 4 * tl;
        const npass = pcnt + 4 * tl;

        var a: cuda.Args = .{};
        a.add(pick);
        for ([_]usize{ p, e, bm }) |v| i32a(&a, v);
        for ([_]u64{ order, pe, poff, pcnt, npass }) |v| a.add(v);
        try launch(x.plan, s, .{ 1, 1, 1 }, 512, &a);

        const items = p * (d / 128);
        a = .{};
        a.add(xin);
        i32a(&a, x_stride);
        for ([_]u64{ pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu }) |v| a.add(v);
        for ([_]usize{ d, slots, items }) |v| i32a(&a, v);
        try launch(x.rot, s, .{ (items + 7) / 8, 1, 1 }, 256, &a);

        const plan: GmArgs = .{ .order = order, .pe = pe, .poff = poff, .pcnt = pcnt, .npass = npass };
        var gu = plan;
        gu.x0 = sc.xg;
        gu.x1 = sc.xu;
        gu.tp0 = ex.gate_ptr;
        gu.tp1 = ex.up_ptr;
        gu.k2e = ex.gate_k2; // admit: up's widths are gate's
        gu.sv0 = ex.svh_g;
        gu.sv1 = ex.svh_u;
        gu.sd = ex.suh_d;
        gu.xd = sc.xd;
        gu.K = @intCast(d);
        gu.N = @intCast(i);
        gu.limit = limit;
        try x.gm(s, plan_.gu, false, gu);

        var dn = plan;
        dn.x0 = sc.xd;
        dn.x1 = sc.xd;
        dn.tp0 = ex.down_ptr;
        dn.tp1 = ex.down_ptr;
        dn.k2e = ex.down_k2;
        dn.sv0 = ex.svh_d;
        dn.y = sc.z;
        dn.K = @intCast(i);
        dn.N = @intCast(d);
        try x.gm(s, plan_.dn, true, dn);

        a = .{};
        for ([_]u64{ sc.z, wts, out }) |v| a.add(v);
        for ([_]usize{ d, slots }) |v| i32a(&a, v);
        try launch(x.combine, s, .{ r, (d + 255) / 256, 1 }, 256, &a);
    }
};

/// experts_grouped.cuh's DecodeEpi, field for field (C layout, its defaults; the C padding as zero fields, the bytes
/// every recorded launch passed): grouped_cp_kernel's by-value epilogue. The gate / up launch fills svh_g .. act_mode,
/// the down launch svh_d .. store_y, both pick, E, cnt, the readiness (ready, ready_cnt, epoch) and discard.
pub const DecodeEpi = extern struct {
    pick: u64 = 0,
    E: c_int = 0,
    pad0: c_int = 0,
    svh_g: u64 = 0,
    svh_u: u64 = 0,
    suh_d: u64 = 0,
    xd: u64 = 0,
    limit: f32 = 0,
    act_mode: c_int = 1,
    svh_d: u64 = 0,
    y: u64 = 0,
    wts: u64 = 0,
    add: u64 = 0,
    out: u64 = 0,
    store_y: c_int = 1,
    pad1: c_int = 0,
    cnt: u64 = 0,
    ready: u64 = 0,
    ready_cnt: u64 = 0,
    epoch: u64 = 0,
    discard: c_int = 0,
    pad2: c_int = 0,
};

comptime {
    // the layout the kernels were compiled with (pointers 8 bytes, ints and floats 4, C padding)
    std.debug.assert(@sizeOf(DecodeEpi) == 144 and @offsetOf(DecodeEpi, "svh_g") == 16 and @offsetOf(DecodeEpi, "cnt") == 104 and @offsetOf(DecodeEpi, "discard") == 136);
}

/// A decode Scratch (experts.py Scratch(prompt=False); the served engine's holds max(n, 64) rows) for windows of up to
/// `rows` rows of `slots` slots: device addresses the caller allocated with these sizes and initial contents. A call
/// writes ids, count and members (decode_prep), the routed slots' xg and xu rows (decode_prep), z and xd (gate / up)
/// and y (down) before it reads them. epoch is the call's number (decode_prep adds one) and ready[u] the number expert
/// place u's rows were last published to down under: both carry over from call to call. The counters cnt_gu, cnt_d and
/// ready_cnt start at zero and each launch's last program leaves them zero. Scratch's counts, no_y and no_work reach
/// no decode launch (experts.cu passes a null pointer for each tensor a launch does not take).
pub const DecodeScratch = struct {
    rows: usize,
    slots: usize,
    xg: u64, // fp16 [rows * slots, D], zeros
    xu: u64, // fp16 [rows * slots, D], zeros
    xd: u64, // fp16 [rows * slots, I], zeros
    z: u64, // fp32 [max(2 * gate/up splits * I, down splits * D) * rows * slots], zeros
    y: u64, // fp32 [rows * slots, D], zeros
    cnt_gu: u64, // int32 [maxu * max(1, I / 128)], zeros
    cnt_d: u64, // int32 [rows * max(1, D / 128)], zeros
    epoch: u64, // int32 [1], zeros
    ready: u64, // int32 [max(1, maxu)], zeros
    ready_cnt: u64, // int32 [max(1, maxu)], zeros
    ids: u64, // int32 [maxu], zeros
    count: u64, // int32 [1], zeros
    members: u64, // int32 [maxu * ceil(rows / 128) * 128], -1

    /// Bytes of each buffer, in the field order above (xg .. members); maxu = min(rows * slots, E).
    pub fn sizes(rows: usize, slots: usize, d: usize, i: usize, e: usize) ![13]usize {
        const p = rows * slots;
        const maxu = @min(p, e);
        const one: usize = 1;
        const zrow = @max(2 * (try config(d, i, true))[2] * i, (try config(i, d, false))[2] * d);
        return .{ 2 * p * d, 2 * p * d, 2 * p * i, 4 * zrow * p, 4 * p * d, 4 * maxu * @max(one, i / 128), 4 * rows * @max(one, d / 128), 4, 4 * @max(one, maxu), 4 * @max(one, maxu), 4 * maxu, 4, 4 * maxu * ((rows + 127) / 128 * 128) };
    }
};

/// One of decode's launches: its kernel (decode_prep, or grouped_cp_kernel with the gate / up or the down epilogue at
/// K2 range `range`), configuration and arguments.
pub const DecodeLaunch = struct {
    kernel: enum { prep, gate_up, down },
    range: usize = 0,
    cfg: cuda.Config,
    args: cuda.Args = .{},
};

/// routed(x, pick, wts, ex, s, None, R, limit, ACT_F32, before_down=None, shared_slot=slots - 1) on a decode window
/// (R < 64), the served Model.moe's one call a layer: out fp32 [R, D] = each row's slots' expert outputs weighted by
/// wts, summed in slot order. x bf16 [R, D] (row stride x_stride elements), pick int32 and wts fp32 [R, slots]
/// contiguous, every pick an expert id (the shared expert, the last, in every row's last slot); out need not be
/// initialized. shared_slot changes nothing here (only a prompt chunk's SHARED_DENSE path reads it), and without
/// before_down nothing waits before down. Three launches on `s`: decode_prep plain, gate / up and down as programmatic
/// dependents.
pub fn decode(k: *const Kernels, s: cuda.Stream, ex: weights.Experts, sc: DecodeScratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    var ls = try decodeLaunches(ex, sc, x, x_stride, pick, wts, out, r, limit);
    var fs: [3]cuda.Function = undefined;
    for (&ls, &fs) |*l, *f| f.* = switch (l.kernel) {
        .prep => k.decode_prep,
        .gate_up => k.cp[l.range][0] orelse return error.MissingKernel,
        .down => k.cp[l.range][1] orelse return error.MissingKernel,
    };
    for (&ls, fs) |*l, f| try cuda.launch.launch(f, l.cfg, s, &l.args);
}

/// decode's three launches in order: experts.py _routed_fused, experts.cu exl3x_decode_prep_cuda and
/// exl3x_grouped_decode_cuda, experts_grouped.cuh grouped_cp_launch.
pub fn decodeLaunches(ex: weights.Experts, sc: DecodeScratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) ![3]DecodeLaunch {
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = ex.count;
    const slots = sc.slots;
    // a window holds up to exact_rows rows (the scratch's): the callers send chunks of fewer than exact_rows rows here
    // (routed()), and a round of round.max_rows = exact_rows rows (4 member tiles, as 49..63; maxm <= 128 threads)
    if (r == 0 or r > exact_rows or r > sc.rows) return error.NotADecodeWindow;
    // routed()'s gate of the fused path: GLM's tiles for gate / up (8 n tiles, 4 warps) and down (one split), 128-column
    // blocks, at most 32 slots; and every trellis 16-byte aligned (weights packs each at a multiple of 16 bytes)
    const cgu = try config(d, i, true);
    const cd = try config(i, d, false);
    if (cgu[0] != 8 or cgu[1] != 4 or cd[0] != 8 or cd[1] != 4 or cd[2] != 1) return error.UnsupportedShape;
    if (i % 128 != 0 or d % 128 != 0 or slots > 32) return error.UnsupportedShape;
    const p = r * slots;
    const maxu = @min(p, e); // the window's expert places (Scratch.window): ids [maxu], members [maxu, R]
    const mt = (r + 15) / 16; // a place's 16-row member tiles

    // decode_prep: block 0 adds one to epoch, groups the picks (ids, count, members) and combines the rows that route
    // no slot; the other blocks rotate gate / up's input rows, a warp a (member, 128 columns, matrix)
    var prep: cuda.Args = .{};
    prep.add(x);
    i32a(&prep, x_stride);
    for ([_]u64{ pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu }) |v| prep.add(v);
    for ([_]usize{ d, slots, e, r }) |v| i32a(&prep, v);
    for ([_]u64{ sc.ids, sc.count, sc.members }) |v| prep.add(v);
    i32a(&prep, r); // maxm: the member lists' stride
    for ([_]u64{ wts, sc.y, 0, out }) |v| prep.add(v); // no add
    for ([_]usize{ d, 1 }) |v| i32a(&prep, v); // store_y: a slot that is not routed adds the y it finds
    prep.add(sc.epoch);
    const prep_warps = prep_threads / 32;
    const blocks = 1 + (p * (d / 128) * 2 + prep_warps - 1) / prep_warps;

    // gate and up: grid (places, I / 128, 2 matrices x K splits x member tiles), 4 warps copying trellis words through
    // 3-stage rings, the last place first; the program completing a (place, 128 columns) sums the splits into the
    // gate / up epilogue (xd) and the place's last such program publishes ready[place] = epoch; with discard the
    // summed partials (8 x splits <= 32 lanes) and the place's rotated rows leave L2 unwritten
    var gu: cuda.Args = .{};
    for ([_]u64{ sc.xg, sc.xu, ex.gate_ptr, ex.up_ptr, ex.gate_k2, ex.up_k2, sc.ids, sc.count, sc.members, sc.z }) |v| gu.add(v);
    for ([_]usize{ d, i, p, cgu[2], r, slots }) |v| i32a(&gu, v);
    gu.add(DecodeEpi{ .pick = pick, .E = @intCast(e), .svh_g = ex.svh_g, .svh_u = ex.svh_u, .suh_d = ex.suh_d, .xd = sc.xd, .limit = limit, .act_mode = act_f32, .cnt = sc.cnt_gu, .ready = sc.ready, .ready_cnt = sc.ready_cnt, .epoch = sc.epoch, .discard = @intFromBool(8 * cgu[2] <= 32) });

    // down: grid (places, D / 128, member tiles), one split; a program copies its first trellis steps, waits for its
    // place's ready == epoch, writes its rows' slot outputs to y, and the program completing a (row, 128 columns)
    // combines the row's slots with wts into out, then drops their y from L2 (4 x slots <= 32 lanes); limit and
    // act_mode keep DecodeEpi's defaults
    var dn: cuda.Args = .{};
    for ([_]u64{ sc.xd, sc.xd, ex.down_ptr, ex.down_ptr, ex.down_k2, ex.down_k2, sc.ids, sc.count, sc.members, sc.z }) |v| dn.add(v);
    for ([_]usize{ i, d, p, 1, r, slots }) |v| i32a(&dn, v);
    dn.add(DecodeEpi{ .pick = pick, .E = @intCast(e), .svh_d = ex.svh_d, .y = sc.y, .wts = wts, .out = out, .cnt = sc.cnt_d, .ready = sc.ready, .ready_cnt = sc.ready_cnt, .epoch = sc.epoch, .discard = @intFromBool(4 * slots <= 32) });

    return .{
        .{ .kernel = .prep, .cfg = .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = prep_threads }, .shared = @intCast(2 * p * 4) }, .args = prep },
        .{ .kernel = .gate_up, .range = range(ex.k2_gu[0], ex.k2_gu[1]), .cfg = .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(i / 128), .z = @intCast(2 * cgu[2] * mt) }, .block = .{ .x = 4 * 32 }, .pdl = true }, .args = gu },
        .{ .kernel = .down, .range = range(ex.k2_d[0], ex.k2_d[1]), .cfg = .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(d / 128), .z = @intCast(mt) }, .block = .{ .x = 4 * 32 }, .pdl = true }, .args = dn },
    };
}

test "template arguments of the served experts kernels" {
    var t5: [5]i64 = undefined;
    try std.testing.expect(templateArgs("ILi2ELi2ELi10ELb1ELi4EEEvPK6__half", &t5));
    try std.testing.expectEqualSlices(i64, &.{ 2, 2, 10, 1, 4 }, &t5);
    var t8: [8]i64 = undefined;
    try std.testing.expect(templateArgs("ILi2ELi8ELi4ELi1ELi8ELi8ELi2ELb0EEEvPK6__half", &t8));
    try std.testing.expectEqualSlices(i64, &.{ 2, 8, 4, 1, 8, 8, 2, 0 }, &t8);
    try std.testing.expect(!templateArgs("ILi2ELi8EEEv", &t5));
    try std.testing.expect(!templateArgs("v", &t5));
}

test "a TP2 DeepSeek-V4.1 rank's prompt experts: settings, lists and ranges" {
    // D 5120, I 1152, 385 experts (the shared one last), 7 slots
    try std.testing.expectEqual([4]usize{ 8, 4, 4, 1 }, try config(5120, 1152, true));
    try std.testing.expectEqual([4]usize{ 8, 4, 1, 1 }, try config(1152, 5120, false));
    try std.testing.expectEqual(@as(usize, 2048), memberStride(2048));
    try std.testing.expectEqual(@as(usize, 192), memberStride(181));
    try std.testing.expectEqual(@as(usize, 64), memberStride(64));
    try std.testing.expectEqual(@as(usize, 32), memberStride(20));
    try std.testing.expectEqual(@as(usize, (14336 + 385 * 63) / 64), listLen(2048 * 7, 385, 64));
    try std.testing.expectEqual(@as(usize, 0), range(8, 8));
    try std.testing.expectEqual(@as(usize, 1), range(3, 10));
    try std.testing.expectEqual(@as(usize, 2), range(4, 12));
    try std.testing.expectEqual(@as(usize, 5120), Scratch.promptZ(5120, 1152));
}

test "a TP2 DeepSeek-V4.1 rank's decode scratch and windows" {
    // a decoder layer (D 5120, I 1152, 385 experts, 7 slots) and an MTP layer (129 experts, 4 slots), 64 rows
    try std.testing.expectEqual([13]usize{ 4587520, 4587520, 1032192, 16515072, 9175040, 13860, 10240, 4, 1540, 1540, 1540, 4, 197120 }, try DecodeScratch.sizes(64, 7, 5120, 1152, 385));
    try std.testing.expectEqual([13]usize{ 2621440, 2621440, 589824, 9437184, 5242880, 4644, 10240, 4, 516, 516, 516, 4, 66048 }, try DecodeScratch.sizes(64, 4, 5120, 1152, 129));
    // 1 to 64 rows (no more than the scratch holds; 64: a round of round.max_rows); chunks of 64 and more take the prompt path
    const ex: weights.Experts = .{ .trellis = 0, .gate_ptr = 0, .up_ptr = 0, .down_ptr = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .count = 385, .dims = 5120, .width = 1152, .down_k = 1152, .down_n = 5120, .k2_gu = .{ 6, 10 }, .k2_d = .{ 6, 10 } };
    const sc: DecodeScratch = .{ .rows = 64, .slots = 7, .xg = 0, .xu = 0, .xd = 0, .z = 0, .y = 0, .cnt_gu = 0, .cnt_d = 0, .epoch = 0, .ready = 0, .ready_cnt = 0, .ids = 0, .count = 0, .members = 0 };
    for ([_]usize{ 0, 65 }) |r| try std.testing.expectError(error.NotADecodeWindow, decodeLaunches(ex, sc, 0, 5120, 0, 0, 0, r, 10));
    _ = try decodeLaunches(ex, sc, 0, 5120, 0, 0, 0, 64, 10); // a 64-row round
    var small = sc;
    small.rows = 8;
    try std.testing.expectError(error.NotADecodeWindow, decodeLaunches(ex, small, 0, 5120, 0, 0, 0, 9, 10));
    _ = try decodeLaunches(ex, small, 0, 5120, 0, 0, 0, 8, 10);
}

test "TF_DS_X3GM_PREFILL: x3gm's args, shared memory, tables and width sets" {
    // x3gm.cuh Args: 18 pointers, K, N, limit, padded to 8
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(GmArgs));
    try std.testing.expectEqual(@as(usize, 136), @offsetOf(GmArgs, "y"));
    // x3gm_prefill.cu's static_asserts: GU0 and DN1 at K2 8 and 10; every set's smem under sm_121's 101,376 B opt-in
    try std.testing.expectEqual(@as(usize, 73728), X3gm.smem(2, 2, 8, X3gm.gu_tile));
    try std.testing.expectEqual(@as(usize, 49152), X3gm.smem(1, 1, 8, X3gm.dn_tile));
    try std.testing.expectEqual(@as(usize, 79872), X3gm.smem(2, 2, X3gm.wide, X3gm.gu_tile));
    try std.testing.expectEqual(@as(usize, 53248), X3gm.smem(1, 1, X3gm.wide, X3gm.dn_tile));
    for (X3gm.set_widths ++ [_][]const u32{&.{X3gm.wide}}) |ws| {
        try std.testing.expect(X3gm.setSmem(ws, 2, 2, X3gm.gu_tile) <= 101376);
        try std.testing.expect(X3gm.setSmem(ws, 1, 1, X3gm.dn_tile) <= 101376);
    }
    // dn_w4, dn_w6 and dn_w58: MINB 2 (x3gm.cuh Cfg: two rings and 1,536 B each in 100 KB)
    for (X3gm.set_widths[0..3]) |ws| try std.testing.expect(2 * (X3gm.setSmem(ws, 1, 1, X3gm.dn_tile) + 1536) <= 102400);
    // a 4096-row chunk of 7 slots over 385 experts: P / 64 + E + 1 passes
    try std.testing.expectEqual(@as(usize, 4096 * 7 / 64 + 385 + 1), X3gm.passes(4096 * 7, 385));
    // narrowest set first: {4}, {6}, {5, 8}, {4, 5, 6, 8}; K2 3, 7 or 10: none
    try std.testing.expectEqual(@as(?usize, 0), X3gm.pickSet(&.{ 4, 4 }));
    try std.testing.expectEqual(@as(?usize, 1), X3gm.pickSet(&.{ 6, 6 }));
    try std.testing.expectEqual(@as(?usize, 2), X3gm.pickSet(&.{ 5, 5, 8, 5, 8 }));
    try std.testing.expectEqual(@as(?usize, 3), X3gm.pickSet(&.{ 4, 5, 6, 8 }));
    try std.testing.expectEqual(@as(?usize, 3), X3gm.pickSet(&.{ 6, 8 }));
    try std.testing.expectEqual(@as(?usize, null), X3gm.pickSet(&.{ 5, 7 }));
    try std.testing.expectEqual(@as(?usize, null), X3gm.pickSet(&.{ 3, 5 }));
    try std.testing.expectEqual(@as(?usize, null), X3gm.pickSet(&.{ 5, -1 }));
    try std.testing.expectEqual(@as(?usize, null), X3gm.pickSet(&.{ 6, 10 }));
}

test "TF_DS_X3GM_PREFILL: every 2.9 bpw layer kind admitted, the shared expert's K2 10 in a launch of its own" {
    const gpa = std.testing.allocator;
    const e = 385; // 384 routed, the shared expert last
    const Case = struct { routed: []const i32, shared: i32, set: usize };
    const cases = [_]Case{
        .{ .routed = &.{4}, .shared = 4, .set = 0 },
        .{ .routed = &.{4}, .shared = 10, .set = 0 },
        .{ .routed = &.{6}, .shared = 6, .set = 1 },
        .{ .routed = &.{6}, .shared = 10, .set = 1 },
        .{ .routed = &.{6}, .shared = 8, .set = 3 },
        .{ .routed = &.{ 6, 8 }, .shared = 8, .set = 3 },
        .{ .routed = &.{ 6, 8 }, .shared = 10, .set = 3 },
        .{ .routed = &.{5}, .shared = 8, .set = 2 },
        .{ .routed = &.{ 5, 8 }, .shared = 10, .set = 2 },
        .{ .routed = &.{ 4, 5, 6, 8 }, .shared = 10, .set = 3 },
    };
    const k2 = try gpa.alloc(i32, e);
    defer gpa.free(k2);
    for (cases) |c| {
        for (k2[0 .. e - 1], 0..) |*w, j| w.* = c.routed[j % c.routed.len];
        k2[e - 1] = c.shared;
        const plan = X3gm.planOf(k2, k2, k2) orelse return error.NotAdmitted;
        try std.testing.expectEqual(c.set, plan.gu.set);
        try std.testing.expectEqual(c.set, plan.dn.set);
        const lo: u32, const hi: u32 = if (c.shared == X3gm.wide) .{ e - 1, e } else .{ 0, 0 };
        try std.testing.expectEqual(lo, plan.gu.wide_lo);
        try std.testing.expectEqual(hi, plan.gu.wide_hi);
        try std.testing.expectEqual(lo, plan.dn.wide_lo);
        try std.testing.expectEqual(hi, plan.dn.wide_hi);
    }
    // gate / up and down each their own part: gate {6, 10}, down {6, 8}
    const dn = try gpa.dupe(i32, k2);
    defer gpa.free(dn);
    for (k2[0 .. e - 1], dn[0 .. e - 1], 0..) |*g, *d, j| {
        g.* = 6;
        d.* = if (j % 3 == 0) 8 else 6;
    }
    k2[e - 1] = 10;
    dn[e - 1] = 8;
    const p = X3gm.planOf(k2, k2, dn).?;
    try std.testing.expectEqual(X3gm.Plan{ .gu = .{ .set = 1, .wide_lo = e - 1, .wide_hi = e }, .dn = .{ .set = 3 } }, p);
    // a K2 10 range inside the ids, and every expert K2 10 (set 0's launch has no pass)
    try std.testing.expectEqual(X3gm.Part{ .set = 1, .wide_lo = 2, .wide_hi = 4 }, X3gm.partOf(&.{ 6, 6, 10, 10, 6 }).?);
    try std.testing.expectEqual(X3gm.Part{ .set = 0, .wide_lo = 0, .wide_hi = 3 }, X3gm.partOf(&.{ 10, 10, 10 }).?);
    // refused: two K2 10 ranges, a width outside every set, gate and up differ
    try std.testing.expectEqual(@as(?X3gm.Part, null), X3gm.partOf(&.{ 10, 6, 10 }));
    try std.testing.expectEqual(@as(?X3gm.Part, null), X3gm.partOf(&.{ 6, 7, 10 }));
    try std.testing.expectEqual(@as(?X3gm.Part, null), X3gm.partOf(&.{ 6, 3 }));
    try std.testing.expectEqual(@as(?X3gm.Plan, null), X3gm.planOf(&.{ 6, 10 }, &.{ 6, 8 }, &.{ 6, 10 }));
}
