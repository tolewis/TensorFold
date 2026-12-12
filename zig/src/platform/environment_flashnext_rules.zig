//! Flash Next CUDA MTP drafter weight format environment rule.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },

    .{ .name = "TF_FLASHNEXT_DEFER_SNAP", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: prompt-end snapshot saves as today; 1 defers the D2H behind Token 1 and skips short prompts)" },
    .{ .name = "TF_FLASHNEXT_DEFER_SNAP_MIN", .scope = .flashnext, .kind = .positive, .min = 1, .max = 262144, .forms = "a whole token count (default 512: prompts shorter than this skip the prompt-end save under TF_FLASHNEXT_DEFER_SNAP=1)" },
    .{ .name = "TF_FLASHNEXT_DFLASH_MIN_DEPTH", .scope = .flashnext, .kind = .u32, .min = 0, .max = 7, .forms = "a whole 0 through 7 (default 0: the depth rule keeps its bestRows optimum; 1-7 floors a drafted round's drafts)" },
    .{ .name = "TF_FLASHNEXT_HC_PREFILL_FAST", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: flashnext_hcn; 1 uses sm_120a BM=64 HC prefill tiles fn_hcn_down_bm64_q4 and fn_hcn_up_bm64_q4)" },
    .{ .name = "TF_FLASHNEXT_ATTN_V8", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0: fn_attn_fused_fp8; 1 uses 4-CTA/SM packed-8-bit-V FP8 attention fn_attn_fused_fp8_v8)" },
};
