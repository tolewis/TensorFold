//! Flash Next CUDA MTP drafter weight format environment rule.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },
    .{ .name = "TF_FLASHNEXT_DEFER_SNAP", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: prompt-end snapshot saves as today; 1 defers the D2H behind Token 1 and skips short prompts)" },
    .{ .name = "TF_FLASHNEXT_DEFER_SNAP_MIN", .scope = .flashnext, .kind = .positive, .min = 1, .max = 262144, .forms = "a whole token count (default 512: prompts shorter than this skip the prompt-end save under TF_FLASHNEXT_DEFER_SNAP=1)" },
    .{ .name = "TF_FLASHNEXT_DFLASH_MIN_DEPTH", .scope = .flashnext, .kind = .u32, .min = 0, .max = 7, .forms = "a whole 0 through 7 (default 0: the depth rule keeps its bestRows optimum; 1-7 floors a drafted round's drafts)" },
    .{ .name = "TF_FLASHNEXT_HC_PREFILL_FAST", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: flashnext_hcn; 1 uses sm_120a BM=64 HC prefill tiles fn_hcn_down_bm64_q4 and fn_hcn_up_bm64_q4)" },
    .{ .name = "TF_FLASHNEXT_ATTN_V8", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: fn_attn_fused_fp8; 1 uses 4-CTA/SM packed-8-bit-V FP8 attention fn_attn_fused_fp8_v8)" },
    .{ .name = "TF_FLASHNEXT_ATTN_FP8_TC", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs sm_120a full-rate 628 TFLOPS FP8 Tensor-Core QSA prefill fn_attn_fused_fp8_tc_sm120)" },
    .{ .name = "TF_FLASHNEXT_ATTN_MERGE_GATE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 fuses decode fn_attn_merge and fn_attn_gate into a single bit-exact fn_attn_merge_gate launch)" },
    .{ .name = "TF_FLASHNEXT_DENSE_QUANT", .scope = .flashnext, .kind = .word, .words = &.{ "off", "mxfp8", "nvfp4", "mxfp8_attn_nvfp4_ffn" }, .forms = "off, mxfp8, nvfp4 or mxfp8_attn_nvfp4_ffn (unset or blank keeps off, the dense BF16 bits as stored; the others re-code the target's GDN, attention and shared-expert linears on CUDA at load, attention as MXFP8 and shared experts as NVFP4 under the last)" },
    // WP4-D5: the opt-in concurrency shrink (c=2): smaller prefill rows only while another stream decodes.
    .{ .name = "TF_FLASHNEXT_CHUNK_CONC", .scope = .flashnext, .kind = .size, .min = 1, .max = 16384, .forms = "a whole prompt-rows count from 1 to 16384 the pass shrinks to when another lane decodes (unset or blank: no shrink, the pass keeps its chunk)" },
    .{ .name = "TF_FLASHNEXT_W4A4_UP_ONLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 restricts TF_FLASHNEXT_W4A4_PREFILL to RMSNorm-ed gate+up SwiGLU tiles and keeps down_f32 on exact BF16-act FACT128)" },
    .{ .name = "TF_FLASHNEXT_W4A8_DOWN", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs NVFP4 routed expert down_f32 prompt tiles via sm_120a MXFP8 E4M3 activations x NVFP4 weights QMMA.SF.16832)" },
    .{ .name = "TF_FLASHNEXT_HC_QUANT", .scope = .flashnext, .kind = .word, .words = &.{ "off", "mxfp8" }, .forms = "off or mxfp8 (unset or blank keeps off, every HC down and up as stored; mxfp8 re-codes each HC layer's down and up into MXFP8 on CUDA at load and routes their read-out through the native lane matmuls)" },
    .{ .name = "TF_FLASHNEXT_HC_MIX_FAST", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: stock fn_hc_dense_mix8; 1 uses the vectorized fn_hc_dense_mix_fast HC read-out glue)" },
    // WP5-1: the three opt-in DFlash2 multi-stream flags (all default off).
    .{ .name = "TF_FLASHNEXT_DFLASH_STREAMS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 pipelines a 2+ lane round's block drafts: every lane queues, one cuEventSynchronize commits, one host unpack per lane)" },
    .{ .name = "TF_FLASHNEXT_DFLASH_GRAPH_ABSORB", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 graph-captures block-sized absorbKept absorbs per lane, with each start in the lane's meta buffer)" },
    .{ .name = "TF_FLASHNEXT_DFLASH_FAST", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 uses tf_fn_df2_attend_fused and tf_fn_df2_conv_vec for the block-8 DFlash2 draft)" },
};
