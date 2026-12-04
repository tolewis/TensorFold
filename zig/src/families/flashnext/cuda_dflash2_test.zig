//! Real Qwen4-35B-A3B-Dflash2 config.json fixture + scratch/stream arithmetic.
const std = @import("std");
const cfg = @import("cuda_dflash2_config.zig");

const fixture_path = "/mnt/raid18/modelsArchive/radixark/Qwen4-35B-A3B-Dflash2/config.json";

test "the real fixture parses to the documented Qwen4 constants" {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, fixture_path, allocator, .limited(1 << 20));
    defer allocator.free(text);
    const c = try cfg.Config.parse(allocator, text);
    try std.testing.expectEqual(@as(u32, 2048), c.hidden);
    try std.testing.expectEqual(@as(u32, 5), c.layers);
    try std.testing.expectEqual(@as(u32, 16), c.heads);
    try std.testing.expectEqual(@as(u32, 2), c.kv_heads);
    try std.testing.expectEqual(@as(u32, 2048), c.hidden);
    try std.testing.expectEqual(@as(u32, 6144), c.ffn);
    try std.testing.expectEqual(@as(u32, 2048), c.window);
    try std.testing.expectEqual(@as(u32, 8), c.block);
    try std.testing.expectEqual(@as(u32, 248077), c.mask);
    try std.testing.expectEqual(@as(u32, 256), c.rank);
    try std.testing.expectEqual(@as(u32, 16), c.top_k);
    try std.testing.expectEqual(@as(u32, 16), c.conv_group_size);
    try std.testing.expect(c.is_causal);
    try std.testing.expectEqual(@as(f32, 10_000_000.0), c.theta);
    try std.testing.expectEqual(@as(f32, 1e-6), c.eps);
    try std.testing.expectEqual(@as(f32, 0.0), c.softcap);
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, &c.taps);
    try std.testing.expectEqualSlices(u32, &.{ 20, 24, 28, 32, 36 }, &cfg.Config.capture_layers);
    try std.testing.expect(std.mem.eql(u32, &c.taps, &cfg.default_taps));
    try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
    try std.testing.expectEqual(@as(u64, 11_141_120), cfg.streamBytes());
    try std.testing.expectEqual(@as(u64, cfg.layers_n * 2 * 2176 * cfg.kv_width * 2), cfg.streamBytes());
    var expected: u64 = 0;
    for (cfg.scratchSizes()) |size| expected += size;
    try std.testing.expectEqual(expected, cfg.scratchBytes());
}

test {
    _ = @import("cuda_dflash2_head.zig");
}

test "malformed configs are rejected with typed errors" {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const good = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, fixture_path, allocator, .limited(1 << 20));
    defer allocator.free(good);
    const parse = struct {
        fn run(a: std.mem.Allocator, text: []const u8) !cfg.Config {
            return cfg.Config.parse(a, text);
        }
    };
    // wrong head_dim
    const bad_head_dim = "{\"architectures\":[\"DFlash2DraftModel\"],\"head_dim\":64,\"vocab_size\":248320,\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"sliding_window\":2048,\"rope_theta\":10000000,\"rms_norm_eps\":0.000001,\"is_causal\":true,\"dflash_config\":{\"block_size\":8,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,\"mask_token_id\":248077,\"target_layer_ids\":[19,23,27,31,35]}}";
    try std.testing.expectError(error.UnsupportedDFlash2Config, parse.run(allocator, bad_head_dim));
    // wrong vocab_size
    const bad_vocab = "{\"architectures\":[\"DFlash2DraftModel\"],\"head_dim\":128,\"vocab_size\":100,\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"sliding_window\":2048,\"rope_theta\":10000000,\"rms_norm_eps\":0.000001,\"is_causal\":true,\"dflash_config\":{\"block_size\":8,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,\"mask_token_id\":248077,\"target_layer_ids\":[19,23,27,31,35]}}";
    try std.testing.expectError(error.UnsupportedDFlash2Config, parse.run(allocator, bad_vocab));
    // wrong block_size
    const bad_block = "{\"architectures\":[\"DFlash2DraftModel\"],\"head_dim\":128,\"vocab_size\":248320,\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"sliding_window\":2048,\"rope_theta\":10000000,\"rms_norm_eps\":0.000001,\"is_causal\":true,\"dflash_config\":{\"block_size\":4,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,\"mask_token_id\":248077,\"target_layer_ids\":[19,23,27,31,35]}}";
    try std.testing.expectError(error.UnsupportedDFlash2Config, parse.run(allocator, bad_block));
    // non-DFlash2 arch
    const bad_arch = "{\"architectures\":[\"LlamaForCausalLM\"],\"head_dim\":128,\"vocab_size\":248320,\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"sliding_window\":2048,\"rope_theta\":10000000,\"rms_norm_eps\":0.000001,\"is_causal\":true,\"dflash_config\":{\"block_size\":8,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,\"mask_token_id\":248077,\"target_layer_ids\":[19,23,27,31,35]}}";
    try std.testing.expectError(error.NotDFlash2Config, parse.run(allocator, bad_arch));
}
