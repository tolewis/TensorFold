//! Flash Next CUDA MTP drafter weight format environment rule.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },
    .{ .name = "TF_FLASHNEXT_DENSE_QUANT", .scope = .flashnext, .kind = .word, .words = &.{ "off", "mxfp8", "nvfp4", "mxfp8_attn_nvfp4_ffn" }, .forms = "off, mxfp8, nvfp4 or mxfp8_attn_nvfp4_ffn (unset or blank keeps off, the dense BF16 bits as stored; the others re-code the target's GDN, attention and shared-expert linears on CUDA at load, attention as MXFP8 and shared experts as NVFP4 under the last)" },
    // WP4-D5: the opt-in concurrency shrink (c=2): smaller prefill rows only while another stream decodes.
    .{ .name = "TF_FLASHNEXT_CHUNK_CONC", .scope = .flashnext, .kind = .size, .min = 1, .max = 16384, .forms = "a whole prompt-rows count from 1 to 16384 the pass shrinks to when another lane decodes (unset or blank: no shrink, the pass keeps its chunk)" },
};
