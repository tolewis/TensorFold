//! The XPU launches gate 5 checks: Qwen3.8-27B glue and decode attention, Inkling 2 Mini attention, their recorded compiles, and controls.
const std = @import("std");
const limits = @import("xpu_limits.zig");
const inkling2_experts = @import("inkling2_experts_xpu_records.zig");

const X = limits.XpuLaunch;
const U = limits.XpuUsage;

/// A launch and what ocloc made of it for each card class; `compiled` false: only the declaration is checked.
pub const Record = struct { launch: X, usage: [limits.xe.len]U, compiled: bool = true };

const glue = limits.Format.native;
const dspark = @import("inkling2_dspark_xpu_records.zig");
const dflash2 = @import("inkling2_dflash2_xpu_records.zig");
const inkling2_dense = @import("inkling2_dense_xpu_records.zig");
const inkling2_dense_q8 = @import("inkling2_dense_q8_xpu_records.zig");
const inkling2_prefill_experts = @import("inkling2_prefill_experts_xpu_records.zig");
const inkling2_prefill = @import("inkling2_prefill_xpu_records.zig");

/// Qwen3.8-27B glue and attention, including the replaced pair and the attention-specific shape control.
const qwen27_records = [_]Record{
    .{
        .launch = .{ .name = "add_rmsnorm", .symbol = "add_rmsnorm", .image = "glue", .format = glue, .threads = .{ 128, 1, 1 }, .slm = 10272, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 10272, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "add_rmsnorm_dec", .symbol = "add_rmsnorm_dec", .image = "glue", .format = glue, .threads = .{ 512, 1, 1 }, .slm = 10368, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 512, 1, 1 }, .slm = 10368, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "gated_norm", .symbol = "gated_norm", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "swiglu", .symbol = "swiglu", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "argmax", .symbol = "argmax", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "topk_part", .symbol = "topk_part", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "topk_merge", .symbol = "topk_merge", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "embed", .symbol = "embed", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_f16", .symbol = "tp2_allreduce_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_f16", .symbol = "tp4_allreduce_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_rs_f16", .symbol = "tp2_rs_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_rs_f16", .symbol = "tp4_rs_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_bf16", .symbol = "tp2_allreduce_bf16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_bf16", .symbol = "tp4_allreduce_bf16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_f32", .symbol = "tp2_allreduce_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_f32", .symbol = "tp4_allreduce_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_rs_f32", .symbol = "tp4_rs_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "attn_decode", .symbol = "attn_decode", .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "attn_merge", .symbol = "attn_merge", .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream attn_decode", .symbol = "attn_decode", .image = "contract_attn_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream attn_merge", .symbol = "attn_merge", .image = "contract_attn_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted attn_merge dropping last slice", .symbol = "tf_ctl_attn_drop_slice", .image = "contract_gate_controls", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream standalone attn_merge", .symbol = "attn_merge", .image = "contract_merge_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted attn_merge weighing past its last slice", .symbol = "tf_ctl_attn_merge_unguarded", .image = "contract_gate_controls", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    // Inkling 2 Mini loop (zig/kernels/xpu/inkling2/loop.cl): the production image, then the same source with one
    // arithmetic anchor dropped for the contract's planted controls (zig/tests/xpu/inkling2_loop.zig).
    .{
        .launch = .{ .name = "inkling2 loop messages", .symbol = "tf_inkling2_loop_messages", .image = "contract_inkling2_loop", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 loop zeta", .symbol = "tf_inkling2_loop_zeta", .image = "contract_inkling2_loop", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 loop gates", .symbol = "tf_inkling2_loop_gates", .image = "contract_inkling2_loop", .format = glue, .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 loop messages without the 1/48 scale", .symbol = "tf_inkling2_loop_messages", .image = "contract_inkling2_loop_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 loop zeta without the bf16 rounding", .symbol = "tf_inkling2_loop_zeta", .image = "contract_inkling2_loop_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 loop gates beside the control zeta", .symbol = "tf_inkling2_loop_gates", .image = "contract_inkling2_loop_controls", .format = glue, .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse prologue", .symbol = "tf_ink2_fuse_pre", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 640, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 640, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse prologue stores zero", .symbol = "tf_ink2_fuse_pre", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 640, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 640, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse zeta", .symbol = "tf_ink2_zeta_wide", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse zeta stores zero", .symbol = "tf_ink2_zeta_wide", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse zeta split", .symbol = "tf_ink2_zeta_split", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9344, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9344, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse zeta split stores zero", .symbol = "tf_ink2_zeta_split", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 9280, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse gates", .symbol = "tf_ink2_fuse_gates", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse gates drops the message term", .symbol = "tf_ink2_fuse_gates", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 256, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse epilogue", .symbol = "tf_ink2_down_epilogue", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse epilogue drops the residual add", .symbol = "tf_ink2_down_epilogue", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 fuse norm-router", .symbol = "tf_ink2_router_norm_gemv", .image = "contract_inkling2_fuse", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 4672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 4672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted inkling2 fuse norm-router drops the norm", .symbol = "tf_ink2_router_norm_gemv", .image = "contract_inkling2_fuse_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 4672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 4672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention prep", .symbol = "tf_ink2_prep", .image = "inkling2_attention", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention relative table", .symbol = "tf_ink2_rel_table", .image = "inkling2_attention", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention decode", .symbol = "tf_ink2_attn_decode", .image = "inkling2_attention", .format = glue, .threads = .{ 16, 1, 1 }, .slm = 1536, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 1536, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention merge", .symbol = "tf_ink2_merge", .image = "inkling2_attention", .format = glue, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention merge split", .symbol = "tf_ink2_merge_split", .image = "inkling2_attention", .format = glue, .threads = .{ 128, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 prompt attention", .symbol = "tf_ink2_attn_prompt", .image = "inkling2_prompt", .format = glue, .threads = .{ 16, 1, 1 }, .slm = 512, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 512, .sub_group = 16, .grf = 256 }},
    },
    // attention_fast (XPU_SLIDE_FUSE and XPU_ATTN_FAST): GRF 128 with FMA on, so these records hold 128 too.
    .{
        .launch = .{ .name = "inkling2 fused sliding attention", .symbol = "tf_ink2_slide_fused8", .image = "inkling2_attention_fast", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 32832, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 32832, .sub_group = 16, .grf = 128 }},
    },
    .{
        .launch = .{ .name = "inkling2 sliding convolution prep", .symbol = "tf_ink2_conv_prep8_slide", .image = "inkling2_attention_fast", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 128 }},
    },
    .{
        .launch = .{ .name = "inkling2 sliding attention", .symbol = "tf_ink2_slide_attn8_24wg", .image = "inkling2_attention_fast", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 10944, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 10944, .sub_group = 16, .grf = 128 }},
    },
    .{
        .launch = .{ .name = "inkling2 sliding decode with relative bias", .symbol = "tf_ink2_slide_decode8_rel", .image = "inkling2_attention_fast", .format = glue, .threads = .{ 16, 1, 1 }, .slm = 1728, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 1728, .sub_group = 16, .grf = 128 }},
    },
    .{
        .launch = .{ .name = "inkling2 attention decode fast", .symbol = "tf_ink2_attn_decode8_fast", .image = "inkling2_attention_fast", .format = glue, .threads = .{ 16, 1, 1 }, .slm = 1536, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 1536, .sub_group = 16, .grf = 128 }},
    },
} ++ dspark.records ++ dflash2.records;

/// Every registered XPU launch: Qwen3.8-27B's, then Inkling 2 Mini's glue and runtime.
pub const records = qwen27_records ++ @import("xpu_inkling2_records.zig").records ++ inkling2_experts.list(Record) ++ inkling2_dense.records ++ inkling2_dense_q8.records ++ inkling2_prefill_experts.records ++ inkling2_prefill.records;

/// Gate 5's planted XPU controls: one for each fit rule the audit must fire.
pub const controls = [_]Record{
    .{
        .launch = .{ .name = "control: 2048 work-items a work-group", .symbol = "tf_ctl_wide_group", .image = "contract_controls", .format = glue, .threads = .{ 2048, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 200 work-items, not a multiple of sub-group 16", .symbol = "tf_ctl_wide_group", .image = "contract_controls", .format = glue, .threads = .{ 200, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 160 KiB of SLM", .symbol = "tf_ctl_big_slm", .image = "contract_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 160 * 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 160 * 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 1024 work-items at 256 GRF", .symbol = "tf_ctl_large_grf", .image = "contract_controls", .format = glue, .threads = .{ 1024, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 1024, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: sub-group 32 at 256 GRF", .symbol = "tf_ctl_subgroup32", .image = "contract_controls", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 32, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 32, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: sub-group 8", .symbol = "tf_ctl_subgroup8", .image = "contract_controls_sg8", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 8, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 8, .grf = 256 }},
        .compiled = false,
    },
};

fn empty(u: U) bool {
    return u.grf == 0 and u.sub_group == 0 and u.threads[0] == 0;
}

/// Every record's problems on every card class, printed; returns how many (a record with no compile is one).
pub fn check(a: std.mem.Allocator, list: []const Record, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (list) |r| for (limits.xe, r.usage) |t, u| {
        if (!r.compiled) {
            n += try limits.fits(r.launch, t, &out, a);
            continue;
        }
        if (empty(u)) {
            try out.print(a, "{s} on {s}: no compiled usage recorded\n", .{ r.launch.name, t.name });
            n += 1;
        } else n += try limits.xpu(r.launch, u, t, &out, a);
    };
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}

/// A planted control needs a compiled usage and a real limit violation on every card class; returns missed rows.
pub fn controlProblems(a: std.mem.Allocator, r: Record, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (limits.xe, r.usage) |t, u| {
        if (!r.compiled) {
            if (try limits.fits(r.launch, t, &out, a) == 0) {
                n += 1;
                try out.print(a, "{s} on {s}: planted control fits\n", .{ r.launch.name, t.name });
            }
        } else if (empty(u)) {
            n += 1;
            try out.print(a, "{s} on {s}: no compiled usage for control\n", .{ r.launch.name, t.name });
        } else if (try limits.fits(r.launch, t, &out, a) == 0) {
            n += 1;
            try out.print(a, "{s} on {s}: planted control fits\n", .{ r.launch.name, t.name });
        }
    }
    if (!quiet and n != 0) std.debug.print("{s}", .{out.items});
    return n;
}

test "every registered XPU launch fits the BMG card, and each planted control breaks one" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try check(a, &records, false));
    for (controls) |r| try std.testing.expectEqual(@as(usize, 0), try controlProblems(a, r, true));
    for (controls) |r| {
        var good = r;
        good.launch.threads = .{ 256, 1, 1 };
        good.launch.slm = 0;
        good.launch.sub_group = 16;
        for (&good.usage) |*u| u.* = .{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 };
        try std.testing.expectEqual(@as(usize, 0), try check(a, &.{good}, true));
    }
}

test "a control cannot fit or lack a compile on any card class" {
    const a = std.testing.allocator;
    for (controls) |r| {
        for (limits.xe, 0..) |_, i| {
            var legal = r;
            legal.launch.threads = .{ 256, 1, 1 };
            legal.launch.slm = 0;
            legal.launch.sub_group = 16;
            legal.usage[i] = .{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 };
            try std.testing.expectEqual(@as(usize, 1), try controlProblems(a, legal, true));
            if (!r.compiled) continue;
            var missing = r;
            missing.usage[i] = .{};
            try std.testing.expectEqual(@as(usize, 1), try controlProblems(a, missing, true));
        }
    }
}
