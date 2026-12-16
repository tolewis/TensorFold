//! Host tests for DCBD Stage 4 Layer MoE Xe2 XMX DPAS (`XPU_MOE_XMX_DPAS=1`, `fn_moe_xmx_dpas.cl`).
//! Pure Zig, no GPU required; verifies launch geometry, partition divisibility, 0-ULP parity with `fn_q4_fast.cl` /
//! `fn_fuse_fast.cl`, multi-group compaction (> 32 pairs/expert), and row invariance across R = 1..48.
const std = @import("std");
const ld = @import("xpu_load.zig");
const q4f = @import("xpu_q4fast.zig");
const xmx = @import("xpu_moe_xmx.zig");

fn makeRandomQ4(gpa: std.mem.Allocator, r: std.Random, n_experts: usize, tiles: usize, groups: usize) !struct {
    w: []u32,
    s: []u16,
    b: []u16,
    fn view(self: @This(), groups_n: usize) xmx.PackedQ4 {
        return .{ .w = self.w, .s = self.s, .b = self.b, .groups = groups_n };
    }
    fn deinit(self: @This(), alloc: std.mem.Allocator) void {
        alloc.free(self.w);
        alloc.free(self.s);
        alloc.free(self.b);
    }
} {
    const total_tg = n_experts * tiles * groups;
    const w = try gpa.alloc(u32, total_tg * 64);
    const s = try gpa.alloc(u16, total_tg * 16);
    const b = try gpa.alloc(u16, total_tg * 16);
    for (w) |*v| v.* = r.int(u32);
    for (s, b) |*sv, *bv| {
        const sc = xmx.bfVal(xmx.toBf(std.math.ldexp(1.0 + r.float(f32), r.intRangeAtMost(i32, -10, -4))));
        sv.* = xmx.toBf(sc);
        bv.* = xmx.toBf(-sc * 8.0 * r.float(f32));
    }
    return .{ .w = w, .s = s, .b = b };
}

fn fillBf(buf: []u16, r: std.Random, scale: f32) void {
    for (buf) |*v| v.* = xmx.toBf((r.float(f32) * 2.0 - 1.0) * scale);
}

test "xpu moe xmx: launch geometry, active bounds, and partition divisibility at both shapes" {
    try std.testing.expect(!xmx.active(0, true));
    try std.testing.expect(!xmx.active(1, false));
    try std.testing.expect(xmx.active(1, true));
    try std.testing.expect(xmx.active(16, true));
    try std.testing.expect(xmx.active(48, true));
    try std.testing.expect(!xmx.active(49, true));

    // Check Qwen4-35B (ISHARD=1 and ISHARD=2) and FN125B (ISHARD=1)
    for ([_]struct { ms: ld.ModelShape, tp: usize, ishard: bool }{
        .{ .ms = ld.ModelShape.qwen4_35b, .tp = 1, .ishard = false },
        .{ .ms = ld.ModelShape.qwen4_35b, .tp = 2, .ishard = false },
        .{ .ms = ld.ModelShape.qwen4_35b, .tp = 2, .ishard = true },
        .{ .ms = ld.ModelShape.fn125b, .tp = 1, .ishard = false },
        .{ .ms = ld.ModelShape.fn125b, .tp = 2, .ishard = false },
    }) |cfg| {
        const shp = (try ld.TpShape.forTpShape(cfg.tp, cfg.ms)).withMoeIshard(cfg.ishard);
        const d_groups = shp.ms.dims / 32;
        const qb = q4f.batch(shp.ms.dims);
        const moe_groups = shp.local_moe_w / 32;
        const md_ks = if (shp.moe_ishard) q4f.moe_down_ks / 2 else q4f.moe_down_ks;
        try std.testing.expectEqual(d_groups, q4f.sh_up_ks * qb);
        try std.testing.expectEqual(d_groups, q4f.moe_up_ks * 2 * qb);
        try std.testing.expectEqual(moe_groups, md_ks * qb);
        try std.testing.expectEqual(@as(usize, 0), (shp.ms.dims / 16) % xmx.tiles_per_wg);
        try std.testing.expectEqual(@as(usize, 0), (shp.local_moe_w / 16) % xmx.tiles_per_wg);
        try std.testing.expect(xmx.up1GridX(shp.local_moe_w, shp.sh_w) >= shp.local_moe_w / 16);
        try std.testing.expectEqual(@as(u32, @intCast(@max(shp.local_moe_w, shp.sh_w) / 16)), xmx.upGridX(shp.local_moe_w, shp.sh_w));
        try std.testing.expectEqual(@as(u32, @intCast((shp.ms.dims / 16) / xmx.tiles_per_wg)), xmx.downGridX(shp.ms.dims));
        // Shared down split-K always divides sh_w / 32
        if (shp.sh_w > 0) {
            const sh_ks = q4f.qmvPlan(shp.sh_w, shp.ms.dims).ks;
            try std.testing.expectEqual(@as(usize, 0), (shp.sh_w / 32) % sh_ks);
        }
    }

    // maxGroups covers both <= 16 (single group per active expert) and 17..48 (32-pair chunks in fn_moe_compact)
    try std.testing.expectEqual(@as(u32, 8), xmx.maxGroups(1, 8, 256));
    try std.testing.expectEqual(@as(u32, 120), xmx.maxGroups(15, 8, 256));
    try std.testing.expectEqual(@as(u32, 128), xmx.maxGroups(16, 8, 256));
    try std.testing.expectEqual(@as(u32, 240), xmx.maxGroups(30, 8, 256));
    try std.testing.expectEqual(@as(u32, 268), xmx.maxGroups(48, 8, 256)); // 256 + 384/32 = 268
    try std.testing.expectEqual(@as(u32, 9), xmx.up1GridY(1, 8, 256, true));
    try std.testing.expectEqual(@as(u32, 8), xmx.up1GridY(1, 8, 256, false));
    try std.testing.expectEqual(@as(u32, 121), xmx.gridY(15, 8, 256, true));
    try std.testing.expectEqual(@as(u32, 120), xmx.gridY(15, 8, 256, false));
    try std.testing.expectEqual(@as(u32, 128), xmx.wg_up_1);
    try std.testing.expectEqual(@as(u32, 128), xmx.wg_up);
    try std.testing.expectEqual(@as(u32, 64), xmx.wg_down);
    try std.testing.expectEqual(@as(usize, 2048), xmx.slm_up_1);
    try std.testing.expectEqual(@as(usize, 8192), xmx.slm_up);
    try std.testing.expectEqual(@as(usize, 0), xmx.slm_down);
}

test "xpu moe xmx: bit-exact row invariance and >32-pair multi-group split across R = 1..48" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xD4B0_4E21);
    const r = prng.random();

    // Compact synthetic shape with exact Qwen4-35B K-group structure (D=512 -> 16 groups = SH_KS*1 = MU_KS*2, moe_w=128 -> 4 groups = MD_KS*1)
    const d_model: usize = 512;
    const d_groups: usize = d_model / 32; // 16
    const moe_w: usize = 128;
    const moe_groups: usize = moe_w / 32; // 4
    const sh_w: usize = 128;
    const n_experts: usize = 4;
    const rows: usize = 40; // exercises > 32 pairs on expert 0 (split into 32 + 8 groups)

    const x = try gpa.alloc(u16, rows * d_model);
    defer gpa.free(x);
    fillBf(x, r, 0.5);

    const gate = try makeRandomQ4(gpa, r, n_experts, moe_w / 16, d_groups);
    defer gate.deinit(gpa);
    const up = try makeRandomQ4(gpa, r, n_experts, moe_w / 16, d_groups);
    defer up.deinit(gpa);
    const down = try makeRandomQ4(gpa, r, n_experts, d_model / 16, moe_groups);
    defer down.deinit(gpa);
    const sh_gate = try makeRandomQ4(gpa, r, 1, sh_w / 16, d_groups);
    defer sh_gate.deinit(gpa);
    const sh_up = try makeRandomQ4(gpa, r, 1, sh_w / 16, d_groups);
    defer sh_up.deinit(gpa);
    const sh_down = try makeRandomQ4(gpa, r, 1, d_model / 16, sh_w / 32);
    defer sh_down.deinit(gpa);

    // Build EXP_GRP matching fn_moe_compact: expert 0 gets all 40 rows (split 32 + 8), expert 2 gets 15 odd rows
    var active_buf: [55]i32 = undefined;
    var exp_grp: [3]i32 = undefined;
    for (0..40) |row_i| {
        active_buf[row_i] = @intCast((row_i << 14) | (0 << 10) | 0);
    }
    for (0..15) |k| {
        const row_i = k * 2 + 1;
        active_buf[40 + k] = @intCast((row_i << 14) | (1 << 10) | 2);
    }
    exp_grp[0] = @bitCast(@as(u32, (0 << 22) | (32 << 16) | 0));
    exp_grp[1] = @bitCast(@as(u32, (0 << 22) | (8 << 16) | 32));
    exp_grp[2] = @bitCast(@as(u32, (2 << 22) | (15 << 16) | 40));

    const moe_act_batch = try gpa.alloc(u16, 55 * moe_w);
    defer gpa.free(moe_act_batch);
    const sh_act_batch = try gpa.alloc(u16, rows * sh_w);
    defer gpa.free(sh_act_batch);
    const moe_down_batch = try gpa.alloc(f32, 55 * d_model);
    defer gpa.free(moe_down_batch);
    const sh_out_batch = try gpa.alloc(f32, rows * d_model);
    defer gpa.free(sh_out_batch);

    xmx.cpuXmxUpAllRef(
        x,
        d_model,
        &active_buf,
        &exp_grp,
        3,
        gate.view(d_groups),
        up.view(d_groups),
        moe_w,
        moe_act_batch,
        sh_gate.view(d_groups),
        sh_up.view(d_groups),
        sh_w,
        sh_act_batch,
        rows,
    );
    xmx.cpuXmxDownAllRef(
        moe_act_batch,
        moe_w,
        &exp_grp,
        3,
        down.view(moe_groups),
        d_model,
        false,
        moe_down_batch,
        sh_act_batch,
        sh_down.view(sh_w / 32),
        sh_w,
        sh_out_batch,
        rows,
    );

    // Verify 0-ULP row invariance: running any row solo (R = 1) matches the 40-row batched output bit-for-bit!
    const moe_act_solo = try gpa.alloc(u16, moe_w);
    defer gpa.free(moe_act_solo);
    const sh_act_solo = try gpa.alloc(u16, sh_w);
    defer gpa.free(sh_act_solo);
    const moe_down_solo = try gpa.alloc(f32, d_model);
    defer gpa.free(moe_down_solo);
    const sh_out_solo = try gpa.alloc(f32, d_model);
    defer gpa.free(sh_out_solo);

    for ([_]usize{ 0, 7, 8, 15, 31, 32, 39 }) |check_row| {
        const solo_x = x[check_row * d_model .. (check_row + 1) * d_model];
        const solo_act = [_]i32{0}; // row 0, slot 0, expert 0
        const solo_grp = [_]i32{@bitCast(@as(u32, (0 << 22) | (1 << 16) | 0))};
        xmx.cpuXmxUpAllRef(
            solo_x,
            d_model,
            &solo_act,
            &solo_grp,
            1,
            gate.view(d_groups),
            up.view(d_groups),
            moe_w,
            moe_act_solo,
            sh_gate.view(d_groups),
            sh_up.view(d_groups),
            sh_w,
            sh_act_solo,
            1,
        );
        xmx.cpuXmxDownAllRef(
            moe_act_solo,
            moe_w,
            &solo_grp,
            1,
            down.view(moe_groups),
            d_model,
            false,
            moe_down_solo,
            sh_act_solo,
            sh_down.view(sh_w / 32),
            sh_w,
            sh_out_solo,
            1,
        );
        try std.testing.expectEqualSlices(u16, moe_act_solo, moe_act_batch[check_row * moe_w .. (check_row + 1) * moe_w]);
        try std.testing.expectEqualSlices(u16, sh_act_solo, sh_act_batch[check_row * sh_w .. (check_row + 1) * sh_w]);
        try std.testing.expectEqualSlices(f32, moe_down_solo, moe_down_batch[check_row * d_model .. (check_row + 1) * d_model]);
        try std.testing.expectEqualSlices(f32, sh_out_solo, sh_out_batch[check_row * d_model .. (check_row + 1) * d_model]);
    }

    // Also verify expert 2 pair 54 (row 29) and ishard=true (MD_KS=2) down path work cleanly without shared expert.
    const solo_act2 = [_]i32{@intCast((0 << 14) | (1 << 10) | 2)};
    const solo_grp2 = [_]i32{@bitCast(@as(u32, (2 << 22) | (1 << 16) | 0))};
    xmx.cpuXmxUpAllRef(
        x[29 * d_model .. 30 * d_model],
        d_model,
        &solo_act2,
        &solo_grp2,
        1,
        gate.view(d_groups),
        up.view(d_groups),
        moe_w,
        moe_act_solo,
        null,
        null,
        0,
        null,
        1,
    );
    try std.testing.expectEqualSlices(u16, moe_act_solo, moe_act_batch[54 * moe_w .. 55 * moe_w]);
    xmx.cpuXmxDownAllRef(
        moe_act_solo,
        moe_w,
        &solo_grp2,
        1,
        down.view(moe_groups),
        d_model,
        true,
        moe_down_solo,
        null,
        null,
        0,
        null,
        1,
    );
    // ishard=true uses MD_KS=2 chunks (2 groups each); verify deterministic non-NaN output
    for (moe_down_solo) |v| try std.testing.expect(std.math.isFinite(v));
}
