//! Named environment validation before model, driver and transport work; successful values keep their old semantics.
const std = @import("std");
const sys = @import("sys.zig");

pub const Error = error{InvalidEnvironment};
pub const Scope = enum { common, cuda, metal, xpu, slide, hooks, dsv41, gemma4, drama3, glm, flashnext, nemotron, minimax_m3, chat, hub };
pub const Kind = enum { u32, u64, size, percent, positive, device, segments, mib, bit_width, word, prompt, flag, toggle, real, positive_real, signed_real, range, path, parallel, names };
/// The release from which the server refuses the rank aliases: the one after the release that first ships the flags.
pub const alias_retire = "1.4.0";
pub const Rule = struct {
    name: [:0]const u8,
    scope: Scope,
    kind: Kind,
    forms: []const u8,
    trim: []const u8 = "",
    first_digit: bool = false,
    blank_default: bool = true,
    /// A whole number's own bounds inside its kind's; a real kind applies `max` too when it is set.
    min: u64 = 0,
    max: u64 = std.math.maxInt(u64),
    base: u8 = 10,
    /// When nonempty, the only whole numbers accepted.
    only: []const u64 = &.{},
    /// A `.word` setting matches its texts in any case.
    ignore_case: bool = false,
    /// A `.word` setting's accepted texts; the parsed value is the matching index.
    words: []const []const u8 = &.{},
    /// A legacy name that is ignored, and so never refused, while its canonical name is set.
    alias_of: ?[:0]const u8 = null,
    /// False where the old reader took only 0, false and off as off: "no" is refused, not read as off.
    no_word: bool = true,
    /// A rank variable kept as an alias of this server flag (fabric/mesh/launch.zig resolves it).
    flag: ?[]const u8 = null,
    /// The release from which the server refuses this alias, naming `flag`.
    retire: ?[]const u8 = null,
};

pub fn isReal(kind: Kind) bool {
    return kind == .real or kind == .positive_real or kind == .signed_real;
}

pub const rules = [_]Rule{
    .{ .name = "TF_CUDA_POOL_AFTER_WARMUP", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; size an idle Qwen DFlash2 device pool after warm-up)" },
    .{ .name = "TF_QWEN_KV_HOST_GIB", .scope = .cuda, .kind = .u64, .min = 1, .max = std.math.maxInt(u64) >> 30, .forms = "positive whole GiB fitting an unsigned 64-bit byte count; blank or unset: one full KV window" },
    .{ .name = "TF_CACHE_EVICT", .scope = .common, .kind = .word, .words = &.{ "main", "decayed_resume" }, .forms = "main or decayed_resume (default main)" },
    .{ .name = "TF_FLASHNEXT_BATCH_DRAWS", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (0 restores per-stream Flash Next row draws; default 1)" },
    .{ .name = "TF_STARTUP_RECEIPT", .scope = .common, .kind = .flag, .forms = "0 or 1 (opt-in startup and first completion receipts)" },
    .{ .name = "TF_SHARED_PRICE_LOG", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 logs the shared plain price, a line a round)" },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .scope = .common, .kind = .flag, .forms = "0 or 1 (0 skips serve's device-profile check; default 1)" },
    .{ .name = "TENSORFOLD_VIDEO_TOKENS", .scope = .common, .kind = .u64, .forms = "a nonnegative whole video-token budget (default 16384; unsigned 64-bit count)" },
    .{ .name = "TENSORFOLD_MAX_PDF_PAGES", .scope = .common, .kind = .positive, .forms = "a whole number from 1 to 4294967295 (capped by --vision-max-images)" },
    .{ .name = "TENSORFOLD_PARALLEL", .scope = .common, .kind = .parallel, .trim = " \t", .min = 1, .max = 4096, .forms = "a whole number from 1 to 4096, or auto (up to 8 lanes; the --parallel flag wins when present)" },
    .{ .name = "TENSORFOLD_PRESSURE_CACHE_PERCENT", .scope = .common, .kind = .percent, .trim = " \t", .forms = "a whole percentage from 0 to 100" },
    .{ .name = "TENSORFOLD_PREFIX_WAIT_MS", .scope = .common, .kind = .u32, .trim = " \t", .first_digit = true, .forms = "whole milliseconds from 0 to 4294967295 (0 disables waiting)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit read count (0 disables reading ahead; capped at 65536)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_GIB", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit GiB count (capped at 16777216)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_MS", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "whole unsigned 64-bit milliseconds (capped at 1099511627776)" },
    .{ .name = "TENSORFOLD_PULL_CONNECT_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's connect timeout; default 30)" },
    .{ .name = "TENSORFOLD_PULL_STALL_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's no-progress timeout; default 60)" },
    .{ .name = "TENSORFOLD_TOOL_ID_KEY_FILE", .scope = .common, .kind = .path, .forms = "a path without control characters to a file only its owner can read, holding at least 32 key bytes" },
    .{ .name = "TENSORFOLD_CUDA_KERNELS", .scope = .cuda, .kind = .path, .forms = "a captured kernel set's folder without control characters, or native for the engine's own kernels" },
    .{ .name = "TF_NCCL_LIB", .scope = .cuda, .kind = .path, .forms = "an NCCL library path without control characters, or blank for libnccl.so.2" },
    .{ .name = "TF_CUDA_DEVICE", .scope = .cuda, .kind = .device, .trim = " ", .forms = "a whole GPU ordinal from 0 to 4294967295, or empty for the default" },
    .{ .name = "TF_CUDA_SEGMENTS", .scope = .cuda, .kind = .segments, .trim = " ", .forms = "a whole number from 1 to 4, or empty for the default" },
    .{ .name = "TF_CUDA_CARVEOUT", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_CUDA_CARVEOUT_MIB", .scope = .cuda, .kind = .mib, .forms = "a positive whole MiB count fitting a native byte size, or empty for 1792 MiB" },
    .{ .name = "TF_MTP_DRAFTS", .scope = .cuda, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the drafter's window)" },
    .{ .name = "TF_DSPINE_WINDOW", .scope = .cuda, .kind = .size, .min = 16, .max = 8192, .forms = "a whole row count from 16 to 8192, at most the DSpine drafter's own sliding_window" },
    .{ .name = "TF_DRAFT_NODES", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size node count (capped by the drafter's window)" },
    .{ .name = "TF_QMMF_HALF_BELOW", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size block count (0 disables half tiles)" },
    .{ .name = "TF_HY4_MEM_FLOOR_GIB", .scope = .cuda, .kind = .size, .forms = "whole GiB of MemAvailable below which the Hy4-flash CUDA loader stops (default 10)" },
    // Qwen 3.5 CUDA and HIP settings, read through this table:
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .scope = .cuda, .kind = .real, .forms = "a finite GiB amount (the HIP admission's floor and the memory's size still bound it)" },
    .{ .name = "TENSORFOLD_HIP_MEMORY_LIMIT_GB", .scope = .cuda, .kind = .real, .forms = "a finite GiB amount (the HIP admission still fits its byte count in a 64-bit size)" },
    .{ .name = "TF_QWEN_KEEP_LATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_KV_PAGE_TEST", .scope = .cuda, .kind = .size, .min = 1, .max = 2147483647, .forms = "a whole page size from 1 to 2147483647 (unset: off)" },
    .{ .name = "TF_COST_KEY_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_TIMING", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_NO_TREES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps the CUDA drafter's chains only)" },
    .{ .name = "TF_MTP_TREES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; opt in to sampled MTP tree drafting)" },
    .{ .name = "TF_MTP_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 keeps one stream at a time)" },
    .{ .name = "TF_QWEN_POOL_LOG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q27_POCKET_OFF", .scope = .cuda, .kind = .path, .forms = "all, or a list of layer:neuron pairs without control characters (default off)" },
    .{ .name = "TF_Q27_TAIL", .scope = .cuda, .kind = .word, .words = &.{"off"}, .forms = "off (default: each nudged sequence's tail rows)" },
    .{ .name = "TF_Q27_GEMM", .scope = .cuda, .kind = .word, .words = &.{"narrow"}, .forms = "narrow (default: 128x128 tiles)" },
    .{ .name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q35_DFLASH_ABSORB_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TENSORFOLD_LFM2_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset leases pool pages)" },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (an integrated GPU on Linux: 1 counts /proc/meminfo, 0 the CUDA pool)" },
    .{ .name = "TF_ROCE_GID_INDEX", .scope = .cuda, .kind = .u32, .forms = "a whole GID index from 0 to 2147483647" },
    .{ .name = "TF_QWEN35_CHUNK_SOLO", .scope = .cuda, .kind = .size, .forms = "a solo prompt pass's rows, 4096 (off) or 8192" },
    .{ .name = "TF_ROCE_HCA", .scope = .cuda, .kind = .names, .max = 2, .forms = "one or two RDMA device names, comma-separated (the RoCE all-gather stripes over at most two)" },
    .{ .name = "TF_GEMMA4_CHUNK_SOLO", .scope = .gemma4, .kind = .size, .forms = "a solo prompt pass's rows, a multiple of 512 up to 4096" },
    .{ .name = "TF_GEMMA4_ARGMAX_GRAPH", .scope = .gemma4, .kind = .flag, .forms = "0 or 1 (1 puts a greedy round's argmax in the target graph; default 0)" },
    .{ .name = "TF_DRAMA_PREFILL_ROWS", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "whole prompt rows a chunk, 1 through 1024 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_DRAMA_REFERENCE_CACHE", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "kept reference states, 0 (off) through 16 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_Q27_COPY_ROWS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (0 disables copied rows)" },
    .{ .name = "TF_Q27_DRAFT_SLOTS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the current stream bounds)" },
    .{ .name = "TF_Q27_DFLASH_ADAPTIVE_BLOCK", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 lets a lone Qwen3.8-27B stream's DFlash2 block take 8 or 16 rows from its landed depth; default 0)" },
    .{ .name = "TF_Q27_DFLASH_ABSORB_BATCH", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 absorbs a shared round's DFlash2 taps for all streams in one pass)" },
    .{ .name = "TF_HEAD_GEOMETRY", .scope = .metal, .kind = .size, .forms = "a whole nonnegative native-size geometry count" },
    .{ .name = "TF_PROMPT_ROWS", .scope = .metal, .kind = .prompt, .forms = "a multiple of 16 from 128 to 2048 for native serving" },
    .{ .name = "TF_ANE_COLUMNS", .scope = .metal, .kind = .u32, .forms = "a whole column count from 0 to 4294967295 (0 disables the share)" },
    .{ .name = "TF_METAL4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 keeps Metal 3; 1 sends the work of a family that supports it through Metal 4 on macOS 26 and later, the default for DeepSeek-V4.1 there)" },
    .{ .name = "TF_METAL4_TIMELINE", .scope = .metal, .kind = .u32, .forms = "a whole round count from 0 to 4294967295 (0, the default, stamps nothing; n stamps every stage of n rounds of each kind on a Metal 4 queue and logs them)" },
    .{ .name = "TF_DSV41_ROUND_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs DeepSeek-V4.1 Metal decode rounds' host and GPU milliseconds by rows)" },
    .{ .name = "TF_FLASHNEXT_SCALE_INDEX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0: Flash Next's 4-bit expert kernels read the stored scales and biases, not their 16-bit index)" },
    .{ .name = "GLM_EHPROJ_NAX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 serves GLM's MTP eh_proj on the scalar kernel)" },
    .{ .name = "TF_FLASHNEXT_GROUPED_ROWS", .scope = .metal, .kind = .size, .forms = "0 (never) or the rows, 1 to 32, from which a window's experts run grouped", .max = 32 },
    .{ .name = "TF_FN_GX_GATEUP_MB2", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: Flash Next's grouped gate/up decodes an expert's weights once for two rows; same output bits)" },
    .{ .name = "TF_QWEN27_SLOT_RESUME", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 stops slot 0 resuming a later prompt; unset or blank keeps it on)" },
    .{ .name = "TF_QWEN27_SHARED_PREFIX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 keeps the 27B's cached keys on the tail kernel before M5; unset or blank is 1)" },
    .{ .name = "TF_QWEN27_METAL_KV_PAGES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 puts the 27B's keys and values in core-pool pages; unset or blank is 0)" },
    .{ .name = "TF_QWEN27_JOIN", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs a window's rows in pairs in the 27B's decode tail before M5; unset or blank is 1)" },
    .{ .name = "TF_QWEN35_METAL_KV_PAGES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 puts the streams' keys and values in core-pool pages; unset or blank is 0)" },
    .{ .name = "TF_DSV41_SMALL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 reads a DeepSeek-V4.1 Metal checkpoint's config at its own small shapes)" },
    .{ .name = "TF_DSV41_ASSETS", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding DeepSeek-V4.1's Engram token map" },
    .{ .name = "TF_DSV41_ENGRAM_DIR", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding DeepSeek-V4.1's packed Engram tables" },
    .{ .name = "TF_DSV41_ENGRAM_VERIFY", .scope = .metal, .kind = .word, .words = &.{ "sample", "full" }, .forms = "sample or full (full also checks every byte of the Engram tables at boot)" },
    .{ .name = "TF_DSV41_ENGRAM_CACHE", .scope = .metal, .kind = .u32, .forms = "a whole Engram record count a layer from 0 to 4294967295 (default 4194304)" },
    .{ .name = "TF_DSV41_MARKOV_GPU", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 draws DSpark drafts on the host from each row's 64 best logits; default 1)" },
    .{ .name = "TF_DSV41_DSPARK_BLOCK", .scope = .metal, .kind = .u32, .forms = "a whole DSpark block of 1 to 15 drafts, 0 for the checkpoint's (default 7)" },
    .{ .name = "TF_DSV41_CALIB", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "cached", "default", "real", "measure", "zig" }, .forms = "cached, default, real, measure or zig, in any case (unset or blank: default on Metal)" },
    .{ .name = "TF_DSV41_CALIB_DIR", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding stored cost tables" },
    .{ .name = "TF_DSV41_CALIB_FILE", .scope = .metal, .kind = .path, .forms = "a path without control characters to one stored cost table" },
    .{ .name = "TF_DSV41_CALIB_SHAPE", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "raw", "fit" }, .forms = "raw or fit, in any case (naming it times every row 1 to 16)" },
    .{ .name = "TF_DSV41_CALIB_STAT", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "median", "min" }, .forms = "median or min, in any case" },
    .{ .name = "TF_DSV41_CALIB_REPS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .min = 1, .max = 50, .forms = "a whole number of timed runs from 1 to 50" },
    .{ .name = "TF_DSV41_CALIB_WARM", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 20, .forms = "a whole number of untimed runs from 0 to 20" },
    .{ .name = "TF_DSV41_CALIB_RECHECK", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 8, .forms = "a whole row count from 0 to 8" },
    .{ .name = "TF_DSV41_CALIB_CYCLE", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 8, .forms = "a whole row count from 0 to 8" },
    .{ .name = "TF_DSV41_CALIB_DEEP_REPS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .min = 1, .max = 50, .forms = "a whole number of timed runs from 1 to 50" },
    .{ .name = "TF_DSV41_CALIB_BUDGET_MS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 600000, .forms = "whole milliseconds from 0 to 600000 (0: no limit)" },
    .{ .name = "XPU_A8_BITS", .scope = .xpu, .kind = .bit_width, .forms = "4 or 8" },
    .{ .name = "XPU_TP", .scope = .xpu, .kind = .u32, .only = &.{ 1, 2, 4 }, .forms = "1, 2 or 4" },
    .{ .name = "XPU_DUMP_H", .scope = .xpu, .kind = .path, .forms = "a file path without control characters" },
    .{ .name = "XPU_FAST_Q4", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs Flash Next 1..16-row Q4 projections on the fast kernels)" },
    .{ .name = "XPU_CTX", .scope = .xpu, .kind = .positive, .min = 1, .max = 262144, .forms = "a whole context length from 1 to 262144" },
    .{ .name = "XPU_MTP", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (0 disables MTP drafting; default 1)" },
    .{ .name = "XPU_MTP_DEPTH", .scope = .xpu, .kind = .u32, .min = 1, .max = 15, .forms = "a whole draft depth from 1 to 15 (default 6)" },
    .{ .name = "XPU_MTP_CONF", .scope = .xpu, .kind = .signed_real, .forms = "a finite cumulative log-probability cut (default -0.4)" },
    .{ .name = "XPU_KV_INT8", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 keeps attention keys and values as int8 with a scale a head; default 0)" },
    .{ .name = "XPU_FAST_CTRL", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the fn_ctrl_fast.cl control kernels)" },
    .{ .name = "XPU_FUSE_STEP", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs Flash Next 1..16-row GDN and MoE steps on the fused kernels; default 0)" },
    .{ .name = "XPU_VERIFY_FUSE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs Flash Next 2..16-row verify steps on the fused router + route, routed + shared down + combine and HC up-mix kernels of fn_verify_fuse.cl; default 0)" },
    .{ .name = "XPU_MOE_XMX_DPAS", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs Flash Next 1..48-row Layer MoE gate + up + SwiGLU and down projections on the Xe2 XMX DPAS kernels of fn_moe_xmx_dpas.cl; default 0)" },
    .{ .name = "XPU_FAST_PREFILL", .scope = .xpu, .kind = .u32, .only = &.{ 0, 1, 2 }, .forms = "0, 1 or 2 (Flash Next Q4 projections over 16 rows: 1 runs the fast BF16 prefill kernels, 2 the per-group W4A8 int8 kernels; default 0)" },
    .{ .name = "XPU_PF_QMM4", .scope = .xpu, .kind = .u32, .only = &.{ 0, 1, 2, 3, 4 }, .forms = "0, 1, 2, 3 or 4 (QMM4 direct-build W4A8 mode from fn_qmm_v3.cl: 0 off; 1 256x128, 2 128x256, 3 128x128, 4 router_dpas_v2 + f32_128x128 keeping stock bf16 qmm; default 0)" },
    .{ .name = "XPU_PREFILL_V2", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the Flash Next prefill v2 kernels: 256 x 256 W4A8 tiles, wider MoE tiles, fused int8 epilogues and 4-row HC norm with XPU_FAST_PREFILL=2 and XPU_FAST_CTRL=1, 512-row GDN sub-ranges with XPU_GDN_CHUNK=1; default 0)" },
    .{ .name = "XPU_GDN_CHUNK", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the Flash Next Gated DeltaNet prefill of 64 rows or more on the chunked-WY DPAS kernels; default 0)" },
    .{ .name = "XPU_PF_GDN4", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the GDN4 full-chunk prefill: fn_gdn_front_fast + fn_gdn_chunk_prep_v3 + fn_gdn_chunk_scan_v2 + fn_gdn_norm_fast over the whole range with no 512-row sub-range split; default 0)" },
    .{ .name = "XPU_ATTN_PREFILL", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the Flash Next int8 GQA-8 attention of more than 16 rows on the one-pass prefill kernel; default 0)" },
    .{ .name = "XPU_PF_QSA4", .scope = .xpu, .kind = .u32, .only = &.{ 0, 1, 2, 3 }, .forms = "0 (off), 1 (tile8_v4 + prep_pf), 2 (tile8_v4s + prep_pf), 3 (prep_pf only); default 0" },
    .{ .name = "XPU_PF_HC4", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs rows > 16 HC prefill on 128-GRF kernels in fn_hc_prefill.cl; default 0)" },
    .{ .name = "XPU_PF_MOE4", .scope = .xpu, .kind = .u32, .only = &.{ 0, 1, 2, 3 }, .forms = "0 (off), 1 (128-pair compact/up_128x128/down_v3 + 128-GRF glue + sh_up_q8_v2), 2 (64-pair up_64x256 + 128-GRF glue + sh_up_q8_v2), 3 (128-GRF glue gather_q8_v2 + combine_*_128 with stock v1 MoE GEMMs); default 0" },
    .{ .name = "XPU_TP_SPIN", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs Flash Next TP=2 AllReduces of up to 16 rows on the event-free peer-store spin kernel; default 0)" },
    .{ .name = "XPU_TP_HC_FUSE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 fuses Flash Next TP=2 spin AllReduce with 4-stream HC writeback and RMSNorm; requires XPU_TP_SPIN=1 and tp 2; default 0)" },
    .{ .name = "XPU_PF_HC_Q8", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 fuses the Flash Next rows > 16 HC writeback + norm with the W4A8 activation quantize of NORM in one launch; needs XPU_PF_HC4=1 and XPU_FAST_PREFILL=2; default 0)" },
    .{ .name = "XPU_TP_SP_HC", .scope = .xpu, .kind = .u32, .only = &.{ 0, 1, 2 }, .forms = "0, 1 or 2 (Flash Next tp 2 prefill HC sublayers sequence-parallel over posted P2P writes: 1 FP32 ReduceScatter, 2 BF16 ReduceScatter; needs XPU_PF_HC4=1 and XPU_FAST_PREFILL=2; default 0)" },
    .{ .name = "XPU_PLE_VRAM", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 shards Layer 1 PLE n-gram table into GPU VRAM with 4 GiB headroom fallback; default 0)" },
    .{ .name = "XPU_PLE_ASYNC", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 overlaps host PLE staging with GPU Layer 0 + marked chunk lookaheads on the double-buffered async gather; default 0)" },
    .{ .name = "XPU_MOE_ISHARD", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 shards Qwen4-35B routed MoE experts along intermediate width I=512->256/rank on TP=2; default 0)" },
    .{ .name = "XPU_L0_GRAPH", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 replays Flash Next passes of 1 to 16 rows from recorded Level Zero command lists at tp 1, or tp 2 with XPU_TP_SPIN=1, with XPU_KV_INT8=1 and XPU_FAST_CTRL=1; default 0)" },
    .{ .name = "XPU_MULTISLOT", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the Flash Next shared verify of up to 6 streams of 8 rows (48 rows) in one pass with pointer-table multi-slot kernels, replays it from recorded Level Zero lists with XPU_L0_GRAPH=1, and drafts DFlash-2 streams with one host wait; default 0)" },
    .{ .name = "XPU_GPU_SAMPLE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 draws Flash Next sampled rows with top_k 0, top_p 1 and min_p 0 on the GPU; default 0)" },
    .{ .name = "XPU_DRAFTER", .scope = .xpu, .kind = .path, .forms = "a DFlash2 drafter folder without control characters (Flash Next drafts with it instead of MTP)" },
    .{ .name = "XPU_DF2_FAST", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs the fused DFlash2 trunk and register-Q attention kernels in fn_df2_fast.cl; default 0)" },
    .{ .name = "XPU_DF2_SHORTLIST", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 narrows DFlash2 draft LM-head scoring to the Qwen4 shortlist with hysteresis auto-widening; default 0)" },
    .{ .name = "XPU_DF2_TP_TOPK", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 computes DFlash2 top-16 per TP rank and merges 896 B over P2P instead of gathering full shard logits; default 0)" },
    .{ .name = "XPU_DF2_XMX_ATTN", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs single-pass 128-GRF XMX DPAS block attention fn_df2_block_attn_xmx for DFlash2 rows <= 8; default 0)" },
    .{ .name = "XPU_DF2_ASYNC", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 pipelines DFlash2 commit/absorb/propose with single-sync batched submission and device event resets; default 0)" },
    .{ .name = "XPU_DF2_PACKED", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 packs concurrent TP=1 DFlash2 proposals across streams into shared Q4 and LM-head passes; default 0)" },
    .{ .name = "XPU_DCBD_SCHED", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 enables the DCBD static-bucket asymmetric MoE goodput and ITL scheduler; default 0)" },
    .{ .name = "XPU_SAM_COPY", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 enables the zero-VRAM arena suffix-automaton copy proposer with Beta-Binomial precision gating; default 0)" },
    .{ .name = "XPU_LAZY_HEAD", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs greedy TP=1 LM-head argmax passes on the certified lossless Xe2 XMX 2-bit sketch + sparse Q4 rescore kernels; default 0)" },
    .{ .name = "XPU_MOE_CUTOFF", .scope = .xpu, .kind = .u32, .max = 512, .forms = "a whole unique-expert cap from 0 to 512 for prefix-safe speculative MoE suffix cutoff on verify passes (0 disables cutoff; default 0)" },
    .{ .name = "XPU_DFLASH2_TAP_MODE", .scope = .xpu, .kind = .word, .words = &.{ "mean", "mixed" }, .forms = "mean or mixed (the DFlash2 target taps: the mean of the four streams, or the next layer's attention input; default mixed)" },
    .{ .name = "XPU_DDTREE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 enables 16-node best-first DDTree speculative verification for Flash Next DFlash2; default 0)" },
    .{ .name = "XPU_DDTREE_NODES", .scope = .xpu, .kind = .positive, .min = 1, .max = 15, .forms = "a whole DDTree draft node budget from 1 to 15 (default 15)" },
    .{ .name = "XPU_DDTREE_TEMP", .scope = .xpu, .kind = .positive_real, .forms = "a positive finite softmax temperature for DDTree per-edge log-probabilities (default 1.0)" },
    .{ .name = "XPU_DDTREE_CUT", .scope = .xpu, .kind = .real, .max = 1, .forms = "a finite cumulative probability cut in [0, 1] for DDTree frontier expansion (default 0.05)" },
    .{ .name = "XPU_CHUNK", .scope = .xpu, .kind = .u32, .min = 1, .max = 8192, .forms = "a whole busy prompt row count from 1 to 8192 (default 64)" },
    .{ .name = "XPU_CHUNK_SOLO", .scope = .xpu, .kind = .u32, .min = 1, .max = 8192, .forms = "a whole solo prompt row count from busy to 8192 (default 2048)" },
    .{ .name = "XPU_ROOT_COPIES", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 enables root copies: the first window copies root rows the target later accepts)" },
    .{ .name = "XPU_COPY_MATCH", .scope = .xpu, .kind = .positive, .min = 1, .max = 64, .forms = "a whole copy-match depth from 1 to 64 (default 4 when XPU_ROOT_COPIES=1, 8 when off)" },
    .{ .name = "XPU_VERIFY_TEST", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs stand-in verify checks)" },
    .{ .name = "XPU_FLASHNEXT_WARM", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (0 skips host PLE warmup; 1 forces it)" },
    .{ .name = "XPU_PROFILE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 enables per-kernel GPU timestamp profiling)" },
    .{ .name = "XPU_HOST_CACHE", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 keeps prompt-cache snapshots in host RAM, not VRAM; default 0)" },
    .{ .name = "XPU_HOST_CACHE_FAST", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 saves and restores XPU_HOST_CACHE=1 snapshots on parallel double-buffered async DMA; default 0)" },
    .{ .name = "XPU_DEVICE_ID", .scope = .xpu, .kind = .positive, .base = 0, .forms = "a nonzero PCI device id in decimal or 0x hex" },
    .{ .name = "LFM3_FUSE", .scope = .xpu, .kind = .u32, .forms = "a whole fusion mask from 0 to 4294967295" },
    .{ .name = "TF_SLIDE_POCKET_KEY", .scope = .slide, .kind = .word, .words = &.{ "auto", "reply", "subject", "both" }, .forms = "auto, reply, subject or both" },
    .{ .name = "TF_SLIDE_FIT_GIB", .scope = .slide, .kind = .size, .forms = "a whole nonnegative native-size GiB count" },
    .{ .name = "TF_SLIDE_POCKET_DUMP", .scope = .slide, .kind = .path, .forms = "a directory path without control characters, where each lesson's read rows are written" },
    .{ .name = "TF_SLIDE_TAKE_OUT_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 takes every kept lesson out again to check the facts before it come back)" },
    .{ .name = "TF_SLIDE_TAP_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 checks tapped rows against a fresh run's)" },
    .{ .name = "TF_SLIDE_FORGET_FAIL", .scope = .hooks, .kind = .u32, .trim = " ", .forms = "a whole fact index from 0 to 4294967295 (0 disables the planted failure)" },
    .{ .name = "TF_GLM_RANK", .scope = .glm, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_GLM_WORLD", .scope = .glm, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_RANK", .scope = .minimax_m3, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_WORLD", .scope = .minimax_m3, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_RANK", .scope = .nemotron, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_WORLD", .scope = .nemotron, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_WIDE_ROUNDS", .scope = .nemotron, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_HOST_CACHE", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_VISION_HOST", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PROF", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_LINK_WAIT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PDL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN_PDL", .scope = .common, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PROMPT_STEPS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_SHARED", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_DSEL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_DSCORES", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_MOE_DIRECT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_DFLASH2_LOG", .scope = .glm, .kind = .u64, .forms = "a whole unsigned 64-bit round count (0 logs no drafts)" },
    .{ .name = "TF_GLM_DRAFT_CONFIDENCE", .scope = .glm, .kind = .real, .max = 1, .forms = "a finite chain-chance cut from 0 to 1 (default 0.7 on CUDA, 0.5 on Metal)" },
    // 2^31 - 32: GLM's slots, the window and its 32 verify rows (glm/cuda_native.zig's capacity), keep i32 positions
    .{ .name = "TF_GLM_CONTEXT_CEILING", .scope = .glm, .kind = .u64, .first_digit = true, .min = 1, .max = 2147483616, .forms = "a whole token count from 1 to 2147483616 (the window GLM-5.3-Flash may serve in place of config.json's)" },
    .{ .name = "TF_GLM_EXPERT_FORM", .scope = .glm, .kind = .word, .words = &.{ "classic", "factored" }, .forms = "classic or factored at every width (unset races the two at each width when a build first loads)" },
    .{ .name = "TF_DSV41_MHC_DEFER", .scope = .dsv41, .kind = .toggle, .trim = " \t", .no_word = false, .forms = "0, 1, true, false, on, off or yes (any case)" },
    .{ .name = "TF_DSV41_COEF_LATE", .scope = .dsv41, .kind = .toggle, .trim = " \t", .no_word = false, .forms = "0, 1, true, false, on, off or yes (any case)" },
    .{ .name = "TF_DSV41_LOOKUP", .scope = .dsv41, .kind = .toggle, .trim = " \t", .forms = "0, 1, true, false, on, off, yes or no (any case); blank turns lookup drafts off" },
    .{ .name = "TF_DSV41_LOOKUP_PLAN", .scope = .dsv41, .kind = .toggle, .trim = " \t", .forms = "0, 1, true, false, on, off, yes or no (any case)" },
    .{ .name = "TF_DSV41_COPY_DRAFTER", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_GM_V3", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_OWN_PREFILL", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_DRAFTS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_GRAPHS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_AOT_GUARD", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ENGRAM_PREFETCH", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_BIAS_VL", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1 (either selects the vision bias; unset or blank does not)" },
    .{ .name = "TF_DSV41_FLOOR_PRICE", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SESSIONS", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SAMPLING", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SLOT_DRAFTS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_FORMS_INPLACE", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_EX_STACKS", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_STREAM_LAZY", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_GRAPH_LOG", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_WIN_PROF", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_BOOT_TRACE", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_PREFILL_PIECES", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_GREEDY_GPU", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_DRAFT_TIMED", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SYNC_EACH", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ENGRAM_POLL", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ENGRAM_AIO", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ENGRAM_URING", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_KV_SPLIT", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_NEEDS_POOL", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_KV_SPLIT_DEDUP", .scope = .dsv41, .kind = .flag, .trim = " \t", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_KV_SPLIT_EARLY", .scope = .dsv41, .kind = .flag, .trim = " \t", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_KV_SPLIT_HISTORY", .scope = .dsv41, .kind = .flag, .trim = " \t", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_PREFILL_ADAPT", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_R1", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_PREFETCH_AHEAD", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_KV_NORM_STORE", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_FLOAT_LINEAR", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ROUTER_GROUP_ROT", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SCHEMA_PROMPT", .scope = .dsv41, .kind = .flag, .trim = " \t\r\n", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_TOOL_GRAMMAR", .scope = .dsv41, .kind = .flag, .trim = " ", .alias_of = "TENSORFOLD_TOOL_GRAMMAR", .forms = "0 or 1 (ignored while TENSORFOLD_TOOL_GRAMMAR is set)" },
    .{ .name = "TF_DSV41_PIECE_RUNS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_REPLAY_RUNS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_JOIN_DRAFTS", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_TAIL_JOIN", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_PF_WS_SHARE", .scope = .dsv41, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SESSION_SKIP_COVERED", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SESSION_DELTA", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_SESSION_SLOTS", .scope = .dsv41, .kind = .flag, .trim = " ", .forms = "0 or 1" },
    .{ .name = "TF_DSV41_ENGRAM_QD", .scope = .dsv41, .kind = .u32, .forms = "a whole reader-thread count from 0 to 4294967295 (0 reads serially)" },
    .{ .name = "TF_DSV41_ENGRAM_READERS", .scope = .dsv41, .kind = .u32, .max = 32, .forms = "a whole reader-thread count from 0 to 32 (0 reads serially)" },
    .{ .name = "TF_DSV41_GEN_STREAMS", .scope = .dsv41, .kind = .size, .min = 1, .forms = "a whole request count from 1 to the native size maximum" },
    .{ .name = "TF_HY4_ENGRAM", .scope = .metal, .kind = .word, .words = &.{ "nvme", "ram", "gpu" }, .forms = "nvme, ram or gpu (where Hy4-flash's Engram tables live; default nvme)" },
    .{ .name = "TF_HY4_DRAFT_BITS", .scope = .metal, .kind = .u32, .only = &.{ 4, 8, 16 }, .forms = "4, 8 or 16 (Hy4-flash's DFly2 linears quantized at load; default 16, BF16)" },
    .{ .name = "TF_DSV41_CONTEXT", .scope = .dsv41, .kind = .u64, .min = 1, .max = std.math.maxInt(i64), .forms = "a whole position count from 1 to 9223372036854775807" },
    .{ .name = "TF_DSV41_SLOTS", .scope = .dsv41, .kind = .u32, .min = 1, .max = 16, .forms = "a whole slot count from 1 to 16" },
    .{ .name = "TF_DSV41_NUCLEUS", .scope = .dsv41, .kind = .u32, .forms = "a whole candidate count from 0 to 4294967295 (0 disables the nucleus)" },
    .{ .name = "TF_DSV41_POOL_TOKENS", .scope = .dsv41, .kind = .u64, .forms = "a whole unsigned 64-bit token count" },
    .{ .name = "TF_DSV41_KV_SPLIT_UNION_MIB", .scope = .dsv41, .kind = .u64, .max = std.math.maxInt(i64) >> 20, .forms = "a whole MiB count from 0 to 8796093022207" },
    .{ .name = "TF_DSV41_PREFILL_ROWS", .scope = .dsv41, .kind = .u64, .trim = " ", .forms = "a whole unsigned 64-bit row count" },
    .{ .name = "TF_DSV41_INDEX_BUDGET_MIB", .scope = .dsv41, .kind = .u64, .trim = " ", .min = 1, .max = 4096, .forms = "a whole MiB count from 1 to 4096" },
    .{ .name = "TF_DSV41_BATCH_SHORT", .scope = .dsv41, .kind = .u64, .trim = " ", .forms = "a whole unsigned 64-bit token count" },
    .{ .name = "TF_DSV41_LONG_PROMPT", .scope = .dsv41, .kind = .u64, .trim = " ", .min = 1, .forms = "a whole token count of at least 1" },
    .{ .name = "TF_DSV41_PREFILL_CONCURRENT", .scope = .dsv41, .kind = .u64, .trim = " ", .forms = "a whole unsigned 64-bit prompt count" },
    .{ .name = "TF_DSV41_PREFILL_ADAPT_MIN", .scope = .dsv41, .kind = .u64, .trim = " ", .min = 16, .forms = "a whole row count of at least 16" },
    .{ .name = "TF_DSV41_FLOOR_HARD_GIB", .scope = .dsv41, .kind = .positive_real, .trim = " ", .forms = "a finite GiB amount greater than 0" },
    .{ .name = "TF_DSV41_PF_WS_FLOOR_GIB", .scope = .dsv41, .kind = .real, .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_GRAPH_FLOOR_GIB", .scope = .dsv41, .kind = .real, .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_GRAPH_COST_MIB", .scope = .dsv41, .kind = .real, .forms = "a finite MiB amount of at least 0" },
    .{ .name = "TF_DSV41_EXPERT_TOPP", .scope = .dsv41, .kind = .signed_real, .forms = "a finite number" },
    .{ .name = "TF_DSV41_PREFILL_SHARE", .scope = .dsv41, .kind = .positive_real, .trim = " ", .max = 1, .forms = "a finite share greater than 0 and at most 1" },
    .{ .name = "TF_DSV41_FLOOR_GIB", .scope = .dsv41, .kind = .positive_real, .trim = " ", .forms = "a finite GiB amount greater than 0" },
    .{ .name = "TF_DSV41_FLOOR_PF_CHUNK_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_FLOOR_PF_INDEX_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_FLOOR_PF_HOST_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_FLOOR_PF_OTHER_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_ADMIT_FREE_FLOOR_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_FLOOR_REFUSE_S", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite number of seconds of at least 0" },
    .{ .name = "TF_DSV41_ADMIT_CACHE_KEEP_GB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_PREFILL_ADAPT_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_PREFILL_ADAPT_UP_GIB", .scope = .dsv41, .kind = .real, .trim = " ", .forms = "a finite GiB amount of at least 0" },
    .{ .name = "TF_DSV41_IMAGES", .scope = .dsv41, .kind = .word, .trim = " ", .words = &.{ "0", "native" }, .forms = "native or 0" },
    .{ .name = "TF_DSV41_LAYERS", .scope = .dsv41, .kind = .range, .forms = "lo-hi: two whole layer numbers from 0 to 4294967295 with lo <= hi" },
    .{ .name = "TF_DSV41_ROWS_CAP", .scope = .dsv41, .kind = .u32, .only = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64 }, .forms = "1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48 or 64" },
    .{ .name = "TF_FLASHNEXT_PROMPT_BF16", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_LANE_PARTS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_KEEP_INPASS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_FIRST_EARLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_GPU_TOPK", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_GDN_FUSED", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_GDN_LANES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_BATCH_HEADS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SAMPLED_HEADS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARED_DRAFTS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARED_SIDE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_HC_FUSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_READOUT_FUSED", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_KEEP_LATE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (unset or blank leaves it unset)" },
    .{ .name = "TF_FLASHNEXT_DECODE_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_SPLIT_DENSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARD_HEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_FUSED_SPLIT", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_ATTN_LANES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_WARM_AHEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_TABLE_WARM", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GATHER_EARLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1: one pooled n-gram gather a shared pass; default 0)" },
    .{ .name = "TF_FLASHNEXT_PROFILE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_VERIFY_HOST_LOGITS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 6; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS_GREEDY", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 8; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_GREEDY_WIDE", .scope = .flashnext, .kind = .size, .forms = "a whole round width from 0 to the native size maximum (default 4)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default the shared round's rows; capped by them)" },
    .{ .name = "TF_FLASHNEXT_READOUT_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_CHUNK", .scope = .flashnext, .kind = .size, .min = 1, .max = 16384, .forms = "whole prompt rows a pass, 1 to 16384 (default 3072)" },
    .{ .name = "TF_FLASHNEXT_CHUNK_SOLO", .scope = .flashnext, .kind = .size, .max = 16384, .forms = "whole prompt rows a pass with no stream decoding, TF_FLASHNEXT_CHUNK to 16384 (unset: 8192 alone at --parallel 1, else off)" },
    .{ .name = "TF_FLASHNEXT_FACT_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_KV_PAGE_TEST", .scope = .flashnext, .kind = .size, .forms = "a page size the kernels take, whole blocks of the indexer's ratio up to the window (unset: off)" },
    .{ .name = "TF_FLASHNEXT_CONFIDENCE", .scope = .flashnext, .kind = .signed_real, .forms = "a finite number (default -0.4)" },
    .{ .name = "TF_FLASHNEXT_PROMPT", .scope = .flashnext, .kind = .word, .words = &.{"rows"}, .forms = "rows for the rows path (unset or blank keeps the plain path)" },
    .{ .name = "TENSORFOLD_API_KEY", .scope = .chat, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "API keys split by commas, without control characters (checked here by tensorfold chat --url)" },
    .{ .name = "HF_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HUGGING_FACE_HUB_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HF_TOKEN_PATH", .scope = .hub, .kind = .path, .forms = "a path without control characters to the Hugging Face token file (pull only)" },
    .{ .name = "TF_FLASHNEXT_DRAFT_HEAD", .scope = .flashnext, .kind = .word, .words = &.{ "bf16", "affine4" }, .forms = "bf16 or affine4 (unset or blank keeps affine4, a bf16 language head's draft rows as 4-bit groups of 32; bf16 keeps the rows as stored)" },
    // Family rank and prompt settings below are read through their own family's startup scope.
    .{ .name = "TF_GLM_INDEX_CUDA", .scope = .glm, .kind = .word, .words = &.{ "1", "0", "scores" }, .forms = "1 (both kernels), 0 (neither) or scores (scores only; unset or blank is both)" },
    .{ .name = "TF_GLM_KV_HOST_GIB", .scope = .glm, .kind = .real, .forms = "a finite GiB amount of at least 0 (unset or blank uses one full window and 16 rows a page)" },
    .{ .name = "TF_GLM_INDEX_SPLIT", .scope = .glm, .kind = .u32, .forms = "a whole prompt position from 0 to 4294967295 (split from that position; 0 never splits; default 2048)" },
};

/// An alias the server refuses at `version` (semantic versions; a pre-release is before its release), else null.
pub fn retired(name: []const u8, version: []const u8) ?Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) {
        const at = std.SemanticVersion.parse(r.retire orelse return null) catch return null;
        const now = std.SemanticVersion.parse(version) catch return null;
        return if (now.order(at) != .lt) r else null;
    };
    return null;
}

pub fn rule(name: []const u8) Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) return r;
    @panic("unregistered strict environment parser");
}

/// A compile error unless `name` has a row, so a strict read can never reach `rule`'s panic at run time.
pub fn registered(comptime name: []const u8) void {
    @setEvalBranchQuota(20 * rules.len * 64);
    for (rules) |r| if (std.mem.eql(u8, r.name, name)) return;
    @compileError(name ++ " has no row in platform/environment.zig");
}

/// Null means unset, or blank when the row preserves a legacy blank default, never malformed.
pub fn parse(name: []const u8, raw: ?[]const u8) Error!?u64 {
    const r = rule(name);
    if (std.mem.trim(u8, raw orelse return null, " \t\r\n").len == 0) return if (r.blank_default) null else error.InvalidEnvironment;
    const text = std.mem.trim(u8, raw.?, r.trim);
    if (r.first_digit and (text[0] < '0' or text[0] > '9')) return error.InvalidEnvironment;
    if (r.kind == .word) {
        for (r.words, 0..) |v, i| if (if (r.ignore_case) std.ascii.eqlIgnoreCase(text, v) else std.mem.eql(u8, text, v)) return i;
        return error.InvalidEnvironment;
    }
    // "auto" travels as 0: the caller reads it back through `parallel`, never the raw number
    if (r.kind == .parallel) {
        if (std.ascii.eqlIgnoreCase(text, "auto")) return 0;
        const n = std.fmt.parseInt(u64, text, 10) catch return error.InvalidEnvironment;
        if (n < r.min or n > r.max) return error.InvalidEnvironment;
        return n;
    }
    if (r.kind == .toggle) return toggle(r, text) orelse error.InvalidEnvironment;
    if (r.kind == .names) return try nameCount(r, text);
    // a path travels as 0, its text read by `path`; the file itself is its reader's to check
    if (r.kind == .path) return if (for (text) |ch| {
        if (ch < 0x20 or ch == 0x7f) break true;
    } else false) error.InvalidEnvironment else 0;
    // a real travels as its f64 bits and a range as lo above hi; `value` and `range` decode them
    if (isReal(r.kind)) return @bitCast(try real(r, text));
    if (r.kind == .range) {
        var it = std.mem.splitScalar(u8, text, '-');
        const lo = std.fmt.parseInt(u32, it.next().?, 10) catch return error.InvalidEnvironment;
        const hi = std.fmt.parseInt(u32, it.next() orelse "", 10) catch return error.InvalidEnvironment;
        if (it.next() != null or hi < lo) return error.InvalidEnvironment;
        return @as(u64, lo) << 32 | hi;
    }
    if (r.kind == .flag or r.kind == .bit_width) {
        const a: []const u8 = if (r.kind == .flag) "0" else "4";
        const b: []const u8 = if (r.kind == .flag) "1" else "8";
        if (!std.mem.eql(u8, text, a) and !std.mem.eql(u8, text, b)) return error.InvalidEnvironment;
    }
    const n = std.fmt.parseInt(u64, text, r.base) catch return error.InvalidEnvironment;
    const max: u64 = switch (r.kind) {
        .u32, .positive, .device => std.math.maxInt(u32),
        .percent => 100,
        .size, .mib => std.math.maxInt(usize),
        .segments => 4,
        else => std.math.maxInt(u64),
    };
    if (n > max or n < r.min or n > r.max) return error.InvalidEnvironment;
    if (r.only.len > 0 and std.mem.indexOfScalar(u64, r.only, n) == null) return error.InvalidEnvironment;
    if ((r.kind == .positive or r.kind == .segments or r.kind == .mib) and n == 0) return error.InvalidEnvironment;
    if (r.kind == .mib and n > std.math.maxInt(usize) / (1 << 20)) return error.InvalidEnvironment;
    if (r.kind == .prompt and (n < 128 or n > 2048 or n % 16 != 0)) return error.InvalidEnvironment;
    if (std.mem.eql(u8, name, "TF_ROCE_GID_INDEX") and n > std.math.maxInt(c_int)) return error.InvalidEnvironment;
    return n;
}

/// A comma-separated list's nonblank entries, from one to the row's `max`, without control characters: their count.
fn nameCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w| n += @intFromBool(std.mem.trim(u8, w, " ").len != 0);
    return if (n == 0 or n > r.max) error.InvalidEnvironment else n;
}

/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is off.
fn toggle(r: Rule, text: []const u8) ?u64 {
    if (!r.no_word and std.ascii.eqlIgnoreCase(text, "no")) return null;
    for ([_][]const u8{ "0", "false", "off", "no", "1", "true", "on", "yes" }, 0..) |v, i|
        if (std.ascii.eqlIgnoreCase(text, v)) return i / 4;
    return null;
}

/// Finite only; `.real` is at least 0, `.positive_real` above 0, and a set `max` caps either.
fn real(r: Rule, text: []const u8) Error!f64 {
    const x = std.fmt.parseFloat(f64, text) catch return error.InvalidEnvironment;
    const low = switch (r.kind) {
        .real => x >= 0,
        .positive_real => x > 0,
        else => true,
    };
    if (!std.math.isFinite(x) or !low) return error.InvalidEnvironment;
    if (r.max != std.math.maxInt(u64) and x > @as(f64, @floatFromInt(r.max))) return error.InvalidEnvironment;
    return x;
}

/// A `.path` setting's text is never shown: a key pasted into it by mistake would reach the log.
pub fn describe(a: std.mem.Allocator, name: []const u8, raw: []const u8) ![]const u8 {
    if (rule(name).kind == .path) return std.fmt.allocPrint(a, "{s}: expected {s}", .{ name, rule(name).forms });
    return std.fmt.allocPrint(a, "{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw), rule(name).forms });
}

/// A registered setting's raw text, for readers that parse it against runtime bounds the table cannot name.
pub fn rawText(name: [:0]const u8) ?[]const u8 {
    return sys.getenv(name);
}

/// A direct family/tool entry point gets the same refusal even when it has no server problem buffer.
fn checked(name: [:0]const u8, raw: ?[]const u8) Error!?u64 {
    return parse(name, raw) catch {
        if (!@import("builtin").is_test) if (rule(name).kind == .path) std.log.err("{s}: expected {s}", .{ name, rule(name).forms }) else std.log.err("{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw.?), rule(name).forms });
        return error.InvalidEnvironment;
    };
}

pub fn check(name: [:0]const u8, raw: ?[]const u8) Error!void {
    _ = try checked(name, raw);
}

/// One setting in its reader's type: a switch as bool, a real as a float, any other kind as its whole number.
pub fn value(comptime T: type, name: [:0]const u8, raw: ?[]const u8, default: T) Error!T {
    std.debug.assert(isReal(rule(name).kind) == (@typeInfo(Plain(T)) == .float) and rule(name).kind != .range and rule(name).kind != .path);
    return decode(T, (try checked(name, raw)) orelse return default);
}

fn Plain(comptime T: type) type {
    return if (@typeInfo(T) == .optional) @typeInfo(T).optional.child else T;
}

fn decode(comptime T: type, n: u64) T {
    return switch (@typeInfo(T)) {
        .optional => |o| decode(o.child, n),
        .bool => n != 0,
        .float => @floatCast(@as(f64, @bitCast(n))),
        else => @intCast(n),
    };
}

pub fn read(comptime T: type, name: [:0]const u8, default: T) Error!T {
    return value(T, name, sys.getenv(name), default);
}

/// A `.range` setting's lo and hi, or null when unset or blank.
pub fn range(name: [:0]const u8, raw: ?[]const u8) Error!?[2]u32 {
    const n = (try checked(name, raw)) orelse return null;
    return .{ @intCast(n >> 32), @truncate(n) };
}

/// A `.path` setting's text, or null when unset or blank; nothing is logged, so the caller words the refusal.
pub fn path(name: [:0]const u8, raw: ?[]const u8) Error!?[]const u8 {
    std.debug.assert(rule(name).kind == .path);
    _ = (try parse(name, raw)) orelse return null;
    return std.mem.trim(u8, raw.?, rule(name).trim);
}

/// A `.names` setting's text from the process, or null when unset or blank; a malformed list is logged and refused.
pub fn list(name: [:0]const u8) Error!?[:0]const u8 {
    std.debug.assert(rule(name).kind == .names);
    const raw = sys.getenv(name) orelse return null;
    _ = (try checked(name, raw)) orelse return null;
    return raw;
}

/// One scope's rules in table order, without allocating: the first malformed value is logged and refused.
pub fn checkScope(scope: Scope, environment: anytype) Error!void {
    for (rules) |r| if (r.scope == scope and !masked(r, environment)) {
        _ = try checked(r.name, environment.get(r.name));
    };
}

fn masked(r: Rule, environment: anytype) bool {
    return if (r.alias_of) |canonical| environment.get(canonical) != null else false;
}

/// Every CUDA entry point shares flag precedence, accepted text and diagnostics.
pub fn device(flag: ?u32, raw: ?[]const u8) Error!u32 {
    if (flag) |n| return n;
    return @intCast((try checked("TF_CUDA_DEVICE", raw)) orelse 0);
}

/// TENSORFOLD_PARALLEL's text: the flag wins, else the trimmed setting, else null; bad values are refused by name.
pub fn parallel(flag: ?[]const u8, raw: ?[]const u8) Error!?[]const u8 {
    if (flag) |f| return f;
    _ = try checked("TENSORFOLD_PARALLEL", raw);
    const text = std.mem.trim(u8, raw orelse return null, rule("TENSORFOLD_PARALLEL").trim);
    return if (text.len == 0) null else text;
}

pub const Flags = struct {
    cuda: bool = false,
    metal: bool = false,
    xpu: bool = false,
    slide: bool = false,
    hooks: bool = false,
    dsv41: bool = false,
    gemma4: bool = false,
    drama3: bool = false,
    glm: bool = false,
    flashnext: bool = false,
    nemotron: bool = false,
    minimax_m3: bool = false,
    chat: bool = false,
    hub: bool = false,
    device: ?u32 = null,
    segments: ?u32 = null,
    carveout: bool = false,
    /// --parallel named: TENSORFOLD_PARALLEL then stays out of the way, as a flag-named device does.
    parallel_named: bool = false,

    fn includes(f: Flags, scope: Scope) bool {
        return switch (scope) {
            .common => true,
            .cuda => f.cuda,
            .metal => f.metal,
            .xpu => f.xpu,
            .slide => f.slide,
            .hooks => f.hooks,
            .dsv41 => f.dsv41,
            .gemma4 => f.gemma4,
            .drama3 => f.drama3,
            .glm => f.glm,
            .flashnext => f.flashnext,
            .nemotron => f.nemotron,
            .minimax_m3 => f.minimax_m3,
            .chat => f.chat,
            .hub => f.hub,
        };
    }
};

/// The environment is injectable so the actual startup validator runs against host fixtures without a GPU.
pub fn refusal(a: std.mem.Allocator, environment: anytype, flags: Flags) !?[]const u8 {
    for (rules) |r| {
        if (!flags.includes(r.scope) or masked(r, environment)) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_DEVICE") and flags.device != null) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_SEGMENTS") and flags.segments != null) continue;
        if (std.mem.eql(u8, r.name, "TENSORFOLD_PARALLEL") and flags.parallel_named) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT") and flags.carveout) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT_MIB") and !flags.carveout and
            !std.mem.eql(u8, environment.get("TF_CUDA_CARVEOUT") orelse "0", "1")) continue;
        if (std.mem.eql(u8, r.name, "TF_DRAFT_NODES") and environment.get("TF_NO_TREES") != null) continue;
        const raw = environment.get(r.name) orelse continue;
        _ = parse(r.name, raw) catch return try describe(a, r.name, raw);
    }
    return null;
}

pub const Process = struct {
    pub fn get(_: Process, name: [:0]const u8) ?[]const u8 {
        return sys.getenv(name);
    }
};

test {
    _ = @import("environment_test.zig");
    _ = @import("environment_flashnext_test.zig");
}
