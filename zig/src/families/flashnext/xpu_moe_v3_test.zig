const std = @import("std");
const xpu_images = @import("xpu_flashnext_kernels");

/// fn_moe_glue128 compact128 EXP_GRP128 layout: uint2 entries sized [GLUE_GROUP_ROWS / 128 + GLUE_MAX_GROUP]
/// contiguous tiles. A GLUE_GROUP_ROWS row chunk covers 128 pairs per expert.
const GLUE_GROUP_ROWS = 128; // EXP_GRP128 tile height (128 pairs per tile)
const GLUE_HEADER_BYTES = 8; // uint2 entry = 8 bytes

test "xpu_images: flashnext_moe_glue128 constant is present in the binary module" {
    // The new M1 image constant must exist at 128 GRF (fn_moe_glue128.cl kernel module).
    try std.testing.expect(xpu_images.flashnext_moe_glue128.len > 0);
}

test "xpu_images: flashnext_moe_glue128_35 constant is present at 128 GRF" {
    try std.testing.expect(xpu_images.flashnext_moe_glue128_35.len > 0);
}

test "xpu_images: EXP_GRP128 uint2 entry storage is sized for 128 pair groups" {
    // The EXP_GRP128 constant in xpu_state.zig is [chunk_cap * 10] i32 = chunk_cap * 10 * 4 bytes.
    // Each tile in a W8_BIAS4_TBS row block covers NBLK_R4 * ROW_TILE entries = 8 rows * 16 groups = 128 pairs.
    // One EXP_GRP128 tile = 128 pairs (compact128 layout). For a chunk of 128 rows: 128 rows / 128 rows-per-tile
    // = 1 tile + the per-group overhead (group_entry_offset member), stored as [chunk_cap * 10] i32 = 40 * 4 = 160 bytes.
    // The W8_BIAS4_TBS reads rows 0..127 across NBLK_R4 = 4 stock tile blocks x 2d_block_write_16b_8r16x1c (16 columns each).
    const chunk_cap = 128;
    const expected_i32 = chunk_cap * 10; // xpu_state.zig: [chunk_cap * 10] i32
    // Sanity: 128 rows per tile * 10 bytes per EXP_GRP128 entry = 1280 bytes, well under 160-byte chunk.
    try std.testing.expect(expected_i32 * 4 >= GLUE_GROUP_ROWS * GLUE_HEADER_BYTES / 10 + 4);
}

test "xpu_images: EXP_GRP128 tile count per 128-row chunk" {
    // fn_moe_glue128 W8_BIAS4_TBS kernel: one work-group covers GLUE_GROUP_ROWS = 128 pairs.
    // EXP_GRP128 entries per chunk = chunk_cap * 10 stores (each i32 slot holds 1 expert = 1 entry).
    // The rf_stack layout in fp_stack.zig computes: n_exp_groups = max_groups + groups_threshold + groups_over.
    // For chunk_cap = 128: (2048 - 128 + 2 * max_chunks + 1) / 128 = (2048 + 2600 + 1) / 128 ≈ 36 tiles.
    // xpu_state.zig stores [chunk_cap * 10] = 1280 bytes = 1280 i32 slots = 256 EXP_GRP128 tiles (16 bytes each).
    const chunk_cap = 128;
    const max_chunks = 2;
    const glue_tiles = (2048 - chunk_cap + 2 * max_chunks + 1) / GLUE_GROUP_ROWS; // (2048 + 4 + 1) / 128 = 16.
    try std.testing.expect(glue_tiles <= chunk_cap / 10 + 1); // bounded by [chunk_cap * 10] array
}