const std = @import("std");
const ld = @import("xpu_load.zig");
const pf = @import("xpu_prefill.zig");

test "wp-k14e: moeGroups128 bounds 128-pair expert tiles" {
    // 8192 rows * topk 8 = 65536 pairs over 256 experts -> at most 256 + 65536/128 = 768 tiles
    try std.testing.expectEqual(@as(u32, 768), ld.moeGroups128(8192, 8, 256));
    // 125B: 8192 rows * topk 10 = 81920 pairs over 512 experts -> 512 + 81920/128 = 1152 tiles
    try std.testing.expectEqual(@as(u32, 1152), ld.moeGroups128(8192, 10, 512));
    // Small rows: bounded by pairs (2 rows * 8 = 16 < 256)
    try std.testing.expectEqual(@as(u32, 16), ld.moeGroups128(2, 8, 256));
}

test "wp-k14e: moeGatherV2X covers 8 pairs per work-group" {
    try std.testing.expectEqual(@as(u32, 8192), ld.moeGatherV2X(8192, 8, 256));
    try std.testing.expectEqual(@as(u32, 1), ld.moeGatherV2X(1, 8, 256));
    try std.testing.expectEqual(@as(u32, 2), ld.moeGatherV2X(2, 8, 256));
    try std.testing.expectEqual(@as(u32, 667), ld.moeGatherV2X(667, 8, 256));
}

test "wp-k14e: shared SwiGLU Q8 (sq) fits inside dead aq buffer without aliasing moe_down or dq" {
    // 35B TP=1 (shared W8Layout inside moe_down)
    const l35 = pf.W8Layout.initDown(2048, 512, 8192, 8, 8192, 8192 * 8 * 2048 * 4, 2);
    const sq35: pf.Q8 = .{ .ms = l35.ms_d, .k = 512 };
    try std.testing.expect(sq35.bytes() <= l35.aq.bytes());
    try std.testing.expect(l35.aq_off >= 8192 * 8 * 2048 * 2); // past BF16 MOE_DOWN
    try std.testing.expect(l35.aq_off + sq35.bytes() <= l35.dq_off); // before dq (x)

    // 35B TP=2 ISHARD=2 (own W8Layout, moe_w=256, sh_w=512)
    const l35_is2 = pf.W8Layout.initDown(2048, 256, 8192, 8, 8192, 8192 * 8 * 2048 * 4, 4);
    try std.testing.expect(sq35.bytes() <= l35_is2.aq.bytes());
    try std.testing.expect(l35_is2.aq_off + sq35.bytes() <= l35_is2.dq_off);
}
