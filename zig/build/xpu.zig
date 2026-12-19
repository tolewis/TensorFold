//! XPU (Intel Xe2 over Level Zero): opt-in steps for the Qwen3.8-27B runner (`xpu-qwen27`) and Nemotron (`-Dxpu`).

const std = @import("std");
const exlr8_build = @import("exlr8.zig");
const xpu_contract = @import("xpu_contract.zig");
const xpu_inkling2 = @import("xpu_inkling2.zig");

/// The flashnext images built at 256 GRF; every other flashnext image (decode included) and the Gemma 4 rows images
/// stay at 128.
/// ze.zig as its own module: the Qwen27 runner and the Nemotron runtime share one Level Zero table.
fn zeModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = target, .optimize = optimize, .link_libc = true });
}

/// The images built at 128 GRF a thread (`-cl-intel-128-GRF-per-thread`): the Gemma 4 prompt rows, `tp`, and every
/// Flash Next image except the rows > 16 prefill GEMMs (`*_prefillfast`), the chunked-WY GDN prefill (`*_gdnchunk`),
/// and the 256-GRF XMX QSA prefill (`flashnext_attnprefill`). The decode images stay at 128 GRF.
pub fn rowsGrf(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, "rows_") or std.mem.eql(u8, name, "tp")) return true;
    if (!std.mem.startsWith(u8, name, "flashnext")) return false;
    if (std.mem.containsAtLeast(u8, name, 1, "_qmmv3")) return false;
    if (std.mem.endsWith(u8, name, "_moev3") or std.mem.endsWith(u8, name, "_moev3_35") or std.mem.endsWith(u8, name, "_moev3_35_is2")) return false;
    return !std.mem.endsWith(u8, name, "_prefillfast") and !std.mem.endsWith(u8, name, "_prefillfast_is2") and !std.mem.endsWith(u8, name, "_gdnchunk") and !std.mem.eql(u8, name, "flashnext_attnprefill");
}

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options) void {
    const ocloc = b.option([]const u8, "ocloc", "Intel offline compiler") orelse "ocloc";
    const device = b.option([]const u8, "xpu-device", "ocloc device for the XPU kernels") orelse "bmg";
    const dpas = b.option(bool, "xpu-dpas", "The device has DPAS (XMX); off: plain fallbacks (default off for Gen12LP: tgllp, rkl, adl-*, dg1)") orelse hasDpas(device);
    const ngen_include = b.option([]const u8, "ngen-include", "nGEN header directory (oneDNN)") orelse "ngen";
    const files = b.addWriteFiles();
    const opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread";
    // the Gemma 4 prompt-rows attention: 128 registers a thread, twice the resident threads to hide latency
    const opts_rows = "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread";
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "glue", "zig/kernels/xpu/qwen27/glue.cl", "" },
        .{ "decode", "zig/kernels/xpu/qwen27/decode.cl", "" },
        .{ "glue_tp2", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=2" },
        .{ "decode_tp2", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=2" },
        .{ "glue_tp4", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=4" },
        .{ "decode_tp4", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=4" },
        .{ "gemm", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=64" },
        .{ "gemm128", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=128" },
        .{ "gdn", "zig/kernels/xpu/qwen27/gdn_chunk.cl", "" },
        .{ "drafter", "zig/kernels/xpu/qwen27/drafter.cl", "" },
        // TP collectives: elementwise and the XPU_TP_SPIN=1 one-work-group spin, GRF 128
        .{ "tp", "zig/kernels/xpu/tp.cl", "" },
        .{ "flashnext", "zig/kernels/xpu/flashnext/flashnext.cl", " -DFN_SHAPE=125 -I zig/kernels/xpu/flashnext" },
        .{ "flashnext35", "zig/kernels/xpu/flashnext/flashnext.cl", " -DFN_SHAPE=35 -I zig/kernels/xpu/flashnext" },
        .{ "flashnext35_is2", "zig/kernels/xpu/flashnext/flashnext.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -I zig/kernels/xpu/flashnext" },
        // XPU_KV_INT8=1: the int8 K/V attention of both Flash Next shapes (shape-free), FMA contraction on, GRF 128
        .{ "flashnext_fast", "zig/kernels/xpu/flashnext/fn_mixers_fast.cl", " -cl-mad-enable" },
        .{ "flashnext_vision", "zig/kernels/xpu/flashnext/fn_vision_xpu.cl", " -cl-mad-enable" },
        // XPU_FAST_Q4=1: the fast Q4-G32 image (own unit: explicit fma, no FP_CONTRACT OFF)
        .{ "flashnext_q4fast", "zig/kernels/xpu/flashnext/fn_q4_fast.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_q4fast", "zig/kernels/xpu/flashnext/fn_q4_fast.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext35_q4fast_is2", "zig/kernels/xpu/flashnext/fn_q4_fast.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        // XPU_FAST_CTRL=1 control kernels: their own image, contraction allowed (no FP_CONTRACT OFF)
        .{ "flashnext_ctrlfast", "zig/kernels/xpu/flashnext/fn_ctrl_fast.cl", " -cl-mad-enable -DFN_SHAPE=125" },
        .{ "flashnext35_ctrlfast", "zig/kernels/xpu/flashnext/fn_ctrl_fast.cl", " -cl-mad-enable -DFN_SHAPE=35" },
        // XPU_GPU_SAMPLE=1 race sampler: shape-free (V is an argument), FP_CONTRACT OFF, no -cl-mad-enable
        .{ "flashnext_sample", "zig/kernels/xpu/flashnext/fn_sample.cl", "" },
        // XPU_PLE_VRAM=1: sharded VRAM PLE gather + dequant (shape-free, FP_CONTRACT OFF, GRF 128)
        .{ "flashnext_plevram", "zig/kernels/xpu/flashnext/fn_ple_vram.cl", "" },
        // --drafter: the DFlash2 drafter image (RadixArk Qwen4-35B-A3B-Dflash2), contraction allowed, GRF 128
        .{ "flashnext_dflash2", "zig/kernels/xpu/flashnext/fn_dflash2.cl", " -cl-mad-enable" },
        .{ "flashnext_df2fast", "zig/kernels/xpu/flashnext/fn_df2_fast.cl", " -cl-mad-enable" },
        .{ "flashnext_df2packed", "zig/kernels/xpu/flashnext/fn_df2_packed.cl", " -cl-mad-enable" },
        // XPU_FUSE_STEP=1: the fused MoE step kernels (explicit fma, like flashnext_q4fast) and the fused Gated
        // DeltaNet step (FP_CONTRACT OFF, no -cl-mad-enable, like flashnext)
        .{ "flashnext_fusefast", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_fusefast", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext35_fusefast_is2", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        // XPU_VERIFY_FUSE=1: the 2..16-row verify critical path (fused router + route, routed + shared down + combine,
        // HC up-mix): explicit fma like flashnext_fusefast, GRF 128, 0 B spill
        .{ "flashnext_verifyfuse", "zig/kernels/xpu/flashnext/fn_verify_fuse.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_verifyfuse", "zig/kernels/xpu/flashnext/fn_verify_fuse.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext35_verifyfuse_is2", "zig/kernels/xpu/flashnext/fn_verify_fuse.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        // XPU_MOE_XMX_DPAS=1 (DCBD Stage 4): 1..48-row Layer MoE Xe2 XMX DPAS gate+up+SwiGLU and down, GRF 128, 0 B spill
        .{ "flashnext_moexmx", "zig/kernels/xpu/flashnext/fn_moe_xmx_dpas.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_moexmx", "zig/kernels/xpu/flashnext/fn_moe_xmx_dpas.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext35_moexmx_is2", "zig/kernels/xpu/flashnext/fn_moe_xmx_dpas.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        .{ "flashnext_gdnexact", "zig/kernels/xpu/flashnext/fn_gdn_exact.cl", " -DFN_SHAPE=125" },
        .{ "flashnext35_gdnexact", "zig/kernels/xpu/flashnext/fn_gdn_exact.cl", " -DFN_SHAPE=35" },
        // XPU_FAST_PREFILL=1|2: the rows > 16 Q4-G32 prefill GEMMs (explicit fma, like flashnext_q4fast), GRF 256
        .{ "flashnext_prefillfast", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_prefillfast", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext35_prefillfast_is2", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        // WP-K14d V3 direct-build W4A8 QMM kernels (256 GRF). FN_SHAPE=35 or 125.
        .{ "flashnext_qmmv3", "zig/kernels/xpu/flashnext/fn_qmm_v3.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_qmmv3", "zig/kernels/xpu/flashnext/fn_qmm_v3.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        // XPU_PF_MOE4 (WP-K14e): 128-GRF glue + 256-GRF MoE GEMMs; both shapes + ISHARD=2 variant.
        .{ "flashnext_moe_glue128", "zig/kernels/xpu/flashnext/fn_moe_glue128.cl", " -I zig/kernels/xpu/flashnext -cl-mad-enable" },
        .{ "flashnext_moe_glue128_35", "zig/kernels/xpu/flashnext/fn_moe_glue128.cl", " -DFN_SHAPE=35 -I zig/kernels/xpu/flashnext -cl-mad-enable" },
        .{ "flashnext_moev3", "zig/kernels/xpu/flashnext/fn_moe_v3.cl", " -cl-mad-enable" },
        .{ "flashnext_moev3_35", "zig/kernels/xpu/flashnext/fn_moe_v3.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext_moev3_35_is2", "zig/kernels/xpu/flashnext/fn_moe_v3.cl", " -DFN_SHAPE=35 -DFN_MOE_ISHARD=2 -cl-mad-enable" },
        // XPU_GDN_CHUNK=1: the chunked-WY Gated DeltaNet prefill (bf16 DPAS, f32 state), contraction allowed, GRF 256
        .{ "flashnext_gdnchunk", "zig/kernels/xpu/flashnext/fn_gdn_chunk.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_gdnchunk", "zig/kernels/xpu/flashnext/fn_gdn_chunk.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        // XPU_PREFILL_V2=1: the sub-range GDN front and the quantizing GDN norm (shape-free), built like flashnext
        // (FP_CONTRACT OFF, no -cl-mad-enable, GRF 128)
        .{ "flashnext_gdnsub", "zig/kernels/xpu/flashnext/fn_gdn_sub.cl", "" },
        // XPU_ATTN_PREFILL=1: the int8 GQA-8 prefill attention and XMX indexer scores (shape-free), contraction allowed,
        // GRF 256: the 8-row x 8-head attention holds 64 query rows of accumulators (it spills at 128)
        .{ "flashnext_attnprefill", "zig/kernels/xpu/flashnext/fn_attn_prefill.cl", " -cl-mad-enable" },
        // XPU_L0_GRAPH=1: the device-position (`_dpos`) int8 K/V prep and QSA-select kernels a recorded pass replays,
        // two images like their stock kernels (fn_mixers_fast.cl, fn_ctrl_fast.cl), contraction allowed, GRF 128
        .{ "flashnext_graphkv", "zig/kernels/xpu/flashnext/fn_graph_kv.cl", " -cl-mad-enable" },
        .{ "flashnext_graphctrl", "zig/kernels/xpu/flashnext/fn_graph_kv.cl", " -cl-mad-enable -DFN_GRAPH_CTRL" },
        // XPU_DDTREE=1: 7-node best-first DDTree speculative verification (128 GRF; GDN image has no -cl-mad-enable)
        .{ "flashnext_ddtree", "zig/kernels/xpu/flashnext/fn_ddtree.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_ddtree", "zig/kernels/xpu/flashnext/fn_ddtree.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        .{ "flashnext_ddtree_gdn", "zig/kernels/xpu/flashnext/fn_ddtree_gdn.cl", " -DFN_SHAPE=125" },
        .{ "flashnext35_ddtree_gdn", "zig/kernels/xpu/flashnext/fn_ddtree_gdn.cl", " -DFN_SHAPE=35" },
        // XPU_PF_HC4=1: the 128-GRF HC prefill kernels (fn_hc_upmix_pre128, fn_act_q8_g32_v2), contraction on
        .{ "flashnext_hcprefill", "zig/kernels/xpu/flashnext/fn_hc_prefill.cl", " -DFN_SHAPE=125 -cl-mad-enable" },
        .{ "flashnext35_hcprefill", "zig/kernels/xpu/flashnext/fn_hc_prefill.cl", " -DFN_SHAPE=35 -cl-mad-enable" },
        // XPU_MULTISLOT=1: the pointer-table shared verify kernels, GRF 128. Part 0 (GDN step, PLE conv, stream saves)
        // builds like fn_gdn_exact.cl (FP_CONTRACT OFF, no -cl-mad-enable); parts 1 and 2 like flashnext_fast and
        // flashnext_graphctrl (shape-free, contraction allowed)
        .{ "flashnext_multislot", "zig/kernels/xpu/flashnext/fn_multislot.cl", " -DFN_MS_PART=0 -DFN_SHAPE=125 -I zig/kernels/xpu/flashnext" },
        .{ "flashnext35_multislot", "zig/kernels/xpu/flashnext/fn_multislot.cl", " -DFN_MS_PART=0 -DFN_SHAPE=35 -I zig/kernels/xpu/flashnext" },
        .{ "flashnext_multislot_kv", "zig/kernels/xpu/flashnext/fn_multislot.cl", " -DFN_MS_PART=1 -cl-mad-enable -I zig/kernels/xpu/flashnext" },
        .{ "flashnext_multislot_ctrl", "zig/kernels/xpu/flashnext/fn_multislot.cl", " -DFN_MS_PART=2 -cl-mad-enable -I zig/kernels/xpu/flashnext" },
        .{ "glue_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "glue_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
    }) |k| {
        const c = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
        c.addFileArg(b.path(k[1]));
        c.addArgs(&.{ "-device", device, "-options", b.fmt("{s}{s} -I zig/kernels/xpu/qwen27", .{ if (rowsGrf(k[0])) opts_rows else opts, k[2] }), "-output_no_suffix", "-output", k[0], "-out_dir" });
        c.setCwd(b.path("."));
        c.addFileInput(b.path("zig/kernels/xpu/gemma4/attn_rows_g4.cl"));
        for ([_][]const u8{ "flashnext.cl", "fn_dpas.cl", "fn_mixers.cl", "fn_moe_head.cl", "fn_mixers_fast.cl", "fn_q4_fast.cl", "fn_ctrl_fast.cl", "fn_sample.cl", "fn_dflash2.cl", "fn_df2_fast.cl", "fn_df2_packed.cl", "fn_fuse_fast.cl", "fn_verify_fuse.cl", "fn_moe_xmx_dpas.cl", "fn_gdn_exact.cl", "fn_prefill_fast.cl", "fn_gdn_chunk.cl", "fn_gdn_sub.cl", "fn_attn_prefill.cl", "fn_graph_kv.cl", "fn_ddtree.cl", "fn_ddtree_gdn.cl", "fn_multislot.cl", "fn_hc_prefill.cl", "fn_qmm_v3.cl", "fn_moe_glue128.cl", "fn_moe_v3.cl" }) |part| c.addFileInput(b.path(b.fmt("zig/kernels/xpu/flashnext/{s}", .{part})));
        for ([_][]const u8{ "glue.cl", "glue_attn.cl", "glue_quant.cl", "shape.h" }) |part| c.addFileInput(b.path(b.fmt("zig/kernels/xpu/qwen27/{s}", .{part})));
        const dir = c.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{k[0]}));
        _ = files.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{k[0]})), b.fmt("{s}.bin", .{k[0]}));
    }
    // nGEN generator, built for the host and run at build time for the two prompt GEMM families (groups of 64 and 128).
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("w4_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/w4_ngen.cpp"));
    for ([_][]const u8{ "w4_prompt.hpp", "w4a8_prompt.hpp" }) |h| gen.addFileInput(b.path(b.fmt("zig/tools/xpu/{s}", .{h})));
    for ([_]struct { []const u8, []const u8, []const []const u8 }{
        .{ "ngen_wide", "64", &.{"b3"} },
        .{ "ngen_narrow", "64", &.{ "s4", "asplit" } },
        .{ "ngen_wide128", "128", &.{"b3"} },
        .{ "ngen_narrow128", "128", &.{ "s4", "asplit" } },
        .{ "ngen_swiglu", "64", &.{ "b3", "swiglu" } },
        .{ "ngen_swiglu128", "128", &.{ "b3", "swiglu" } },
        .{ "ngen_geglu", "64", &.{ "b3", "geglu" } },
        .{ "ngen_a8", "128", &.{"a8"} },
        .{ "ngen_a8_swiglu", "128", &.{ "a8", "swiglu" } },
        .{ "ngen_a4", "128", &.{"a4"} },
    }) |z| {
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{z[0]}));
        run.addFileArg(gen_bin);
        run.addArgs(&.{ "xe2", z[1] });
        const out = run.addOutputFileArg(b.fmt("{s}.zebin", .{z[0]}));
        run.addArgs(z[2]);
        _ = files.addCopyFile(out, b.fmt("{s}.zebin", .{z[0]}));
    }
    const embedded = b.createModule(.{ .root_source_file = files.add("xpu_qwen27_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue.bin").*;
        \\pub const decode align(8) = @embedFile("decode.bin").*;
        \\pub const glue_tp2 align(8) = @embedFile("glue_tp2.bin").*;
        \\pub const decode_tp2 align(8) = @embedFile("decode_tp2.bin").*;
        \\pub const glue_tp4 align(8) = @embedFile("glue_tp4.bin").*;
        \\pub const decode_tp4 align(8) = @embedFile("decode_tp4.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const gemm128 align(8) = @embedFile("gemm128.bin").*;
        \\pub const gdn align(8) = @embedFile("gdn.bin").*;
        \\pub const drafter align(8) = @embedFile("drafter.bin").*;
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_wide128 align(8) = @embedFile("ngen_wide128.zebin").*;
        \\pub const ngen_narrow128 align(8) = @embedFile("ngen_narrow128.zebin").*;
        \\pub const ngen_swiglu align(8) = @embedFile("ngen_swiglu.zebin").*;
        \\pub const ngen_swiglu128 align(8) = @embedFile("ngen_swiglu128.zebin").*;
        \\pub const ngen_a8 align(8) = @embedFile("ngen_a8.zebin").*;
        \\pub const ngen_a8_swiglu align(8) = @embedFile("ngen_a8_swiglu.zebin").*;
        \\pub const ngen_a4 align(8) = @embedFile("ngen_a4.zebin").*;
        \\
    ) });
    // Gemma 4 E4B: its glue, and the Qwen GEMMs (same files, same bits)
    const embedded_g4 = b.createModule(.{ .root_source_file = files.add("xpu_gemma4_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue_g4s.bin").*; // head 256: the sliding layers
        \\pub const glue_g align(8) = @embedFile("glue_g4g.bin").*; // head 512: the global layers
        \\pub const rows align(8) = @embedFile("rows_g4s.bin").*; // the same at 128 registers: the prompt-rows attention only
        \\pub const rows_g align(8) = @embedFile("rows_g4g.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_geglu align(8) = @embedFile("ngen_geglu.zebin").*; // gate_up with the GeGLU epilogue
        \\
    ) });
    const embedded_fn = b.createModule(.{ .root_source_file = files.add("xpu_flashnext_kernels.zig",
        \\pub const flashnext align(8) = @embedFile("flashnext.bin").*;
        \\pub const flashnext35 align(8) = @embedFile("flashnext35.bin").*;
        \\pub const flashnext35_is2 align(8) = @embedFile("flashnext35_is2.bin").*;
        \\pub const flashnext_fast align(8) = @embedFile("flashnext_fast.bin").*;
        \\pub const flashnext_vision align(8) = @embedFile("flashnext_vision.bin").*;
        \\pub const flashnext_q4fast align(8) = @embedFile("flashnext_q4fast.bin").*;
        \\pub const flashnext35_q4fast align(8) = @embedFile("flashnext35_q4fast.bin").*;
        \\pub const flashnext35_q4fast_is2 align(8) = @embedFile("flashnext35_q4fast_is2.bin").*;
        \\pub const flashnext_ctrlfast align(8) = @embedFile("flashnext_ctrlfast.bin").*;
        \\pub const flashnext35_ctrlfast align(8) = @embedFile("flashnext35_ctrlfast.bin").*;
        \\pub const flashnext_sample align(8) = @embedFile("flashnext_sample.bin").*;
        \\pub const flashnext_plevram align(8) = @embedFile("flashnext_plevram.bin").*;
        \\pub const flashnext_dflash2 align(8) = @embedFile("flashnext_dflash2.bin").*;
        \\pub const flashnext_df2fast align(8) = @embedFile("flashnext_df2fast.bin").*;
        \\pub const flashnext_df2packed align(8) = @embedFile("flashnext_df2packed.bin").*;
        \\pub const flashnext_fusefast align(8) = @embedFile("flashnext_fusefast.bin").*;
        \\pub const flashnext35_fusefast align(8) = @embedFile("flashnext35_fusefast.bin").*;
        \\pub const flashnext35_fusefast_is2 align(8) = @embedFile("flashnext35_fusefast_is2.bin").*;
        \\pub const flashnext_verifyfuse align(8) = @embedFile("flashnext_verifyfuse.bin").*;
        \\pub const flashnext35_verifyfuse align(8) = @embedFile("flashnext35_verifyfuse.bin").*;
        \\pub const flashnext35_verifyfuse_is2 align(8) = @embedFile("flashnext35_verifyfuse_is2.bin").*;
        \\pub const flashnext_moexmx align(8) = @embedFile("flashnext_moexmx.bin").*;
        \\pub const flashnext35_moexmx align(8) = @embedFile("flashnext35_moexmx.bin").*;
        \\pub const flashnext35_moexmx_is2 align(8) = @embedFile("flashnext35_moexmx_is2.bin").*;
        \\pub const flashnext_gdnexact align(8) = @embedFile("flashnext_gdnexact.bin").*;
        \\pub const flashnext35_gdnexact align(8) = @embedFile("flashnext35_gdnexact.bin").*;
        \\pub const flashnext_prefillfast align(8) = @embedFile("flashnext_prefillfast.bin").*;
        \\pub const flashnext_moe_glue128 align(8) = @embedFile("flashnext_moe_glue128.bin").*;
        \\pub const flashnext_moe_glue128_35 align(8) = @embedFile("flashnext_moe_glue128_35.bin").*;
        \\pub const flashnext_moev3 align(8) = @embedFile("flashnext_moev3.bin").*;
        \\pub const flashnext_moev3_35 align(8) = @embedFile("flashnext_moev3_35.bin").*;
        \\pub const flashnext_moev3_35_is2 align(8) = @embedFile("flashnext_moev3_35_is2.bin").*;
        \\pub const flashnext35_prefillfast align(8) = @embedFile("flashnext35_prefillfast.bin").*;
        \\pub const flashnext35_prefillfast_is2 align(8) = @embedFile("flashnext35_prefillfast_is2.bin").*;
        \\pub const flashnext_qmmv3 align(8) = @embedFile("flashnext_qmmv3.bin").*;
        \\pub const flashnext35_qmmv3 align(8) = @embedFile("flashnext35_qmmv3.bin").*;
        \\pub const flashnext_gdnchunk align(8) = @embedFile("flashnext_gdnchunk.bin").*;
        \\pub const flashnext35_gdnchunk align(8) = @embedFile("flashnext35_gdnchunk.bin").*;
        \\pub const flashnext_gdnsub align(8) = @embedFile("flashnext_gdnsub.bin").*;
        \\pub const flashnext_attnprefill align(8) = @embedFile("flashnext_attnprefill.bin").*;
        \\pub const flashnext_graphkv align(8) = @embedFile("flashnext_graphkv.bin").*;
        \\pub const flashnext_graphctrl align(8) = @embedFile("flashnext_graphctrl.bin").*;
        \\pub const flashnext_ddtree align(8) = @embedFile("flashnext_ddtree.bin").*;
        \\pub const flashnext35_ddtree align(8) = @embedFile("flashnext35_ddtree.bin").*;
        \\pub const flashnext_ddtree_gdn align(8) = @embedFile("flashnext_ddtree_gdn.bin").*;
        \\pub const flashnext35_ddtree_gdn align(8) = @embedFile("flashnext35_ddtree_gdn.bin").*;
        \\pub const flashnext_multislot align(8) = @embedFile("flashnext_multislot.bin").*;
        \\pub const flashnext35_multislot align(8) = @embedFile("flashnext35_multislot.bin").*;
        \\pub const flashnext_multislot_kv align(8) = @embedFile("flashnext_multislot_kv.bin").*;
        \\pub const flashnext_multislot_ctrl align(8) = @embedFile("flashnext_multislot_ctrl.bin").*;
        \\pub const flashnext_hcprefill align(8) = @embedFile("flashnext_hcprefill.bin").*;
        \\pub const flashnext35_hcprefill align(8) = @embedFile("flashnext35_hcprefill.bin").*;
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\
    ) });
    const ze_mod = zeModule(b, target, optimize);
    const tp_mod = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = target, .optimize = optimize, .link_libc = true });
    tp_mod.addImport("ze", ze_mod);
    // one `core` for these trees: the Gemma 4 config, the safetensors readers, Nemotron, the CLI and server
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    {
        const embedded_tp = b.createModule(.{ .root_source_file = files.add("xpu_tp_kernels.zig",
            \\pub const tp align(8) = @embedFile("tp.bin").*;
            \\
        ) });
        const tpb = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp_bench.zig"), .target = target, .optimize = optimize, .link_libc = true });
        tpb.addImport("xpu_tp_kernels", embedded_tp);
        tpb.addImport("ze", ze_mod);
        const tpb_exe = b.addExecutable(.{ .name = "tf-xpu-tp-bench", .root_module = tpb });
        b.step("xpu-tp-bench", "Build the multi-GPU Level Zero P2P TP=2/4 collective benchmark").dependOn(&b.addInstallArtifact(tpb_exe, .{}).step);
    }
    {
        const g4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        g4.addImport("xpu_gemma4_kernels", embedded_g4);
        g4.addImport("core", core);
        g4.addImport("ze", ze_mod);
        const g4_exe = b.addExecutable(.{ .name = "xpu-gemma4", .root_module = g4 });
        b.step("xpu-gemma4", "Build the Gemma 4 E4B XPU runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&b.addInstallArtifact(g4_exe, .{}).step);
    }
    const module = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    module.addImport("xpu_qwen27_kernels", embedded);
    // the device runners' own `core` at `optimize` (Qwen27's FP64 references and headers, Nemotron's binaries)
    const runner_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner_core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    module.addImport("core", runner_core);
    module.addImport("ze", ze_mod);
    module.addImport("xpu_tp", tp_mod);
    const exe = b.addExecutable(.{ .name = "xpu-qwen27", .root_module = module });
    const install = b.addInstallArtifact(exe, .{});
    b.step("xpu-qwen27", "Build the Qwen3.8-27B XPU forward runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&install.step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    {
        const fn_runner = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        fn_runner.addImport("xpu_flashnext_kernels", embedded_fn);
        fn_runner.addImport("xpu_tp", tp_mod);
        fn_runner.addImport("core", runner_core);
        fn_runner.addImport("ze", ze_mod);
        fn_runner.addImport("lanes", lanes);
        const fn_exe = b.addExecutable(.{ .name = "xpu-flashnext", .root_module = fn_runner });
        b.step("xpu-flashnext", "Build the Qwen3.8 Flash Next XPU TP={1,2,4} forward & MTP runner").dependOn(&b.addInstallArtifact(fn_exe, .{}).step);

        const vis_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/families/flashnext/xpu_vision_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        vis_mod.addImport("xpu_flashnext_kernels", embedded_fn);
        vis_mod.addImport("xpu_tp", tp_mod);
        vis_mod.addImport("core", runner_core);
        vis_mod.addImport("ze", ze_mod);
        vis_mod.addImport("lanes", lanes);
        const vis_exe = b.addExecutable(.{ .name = "xpu-vision-test", .root_module = vis_mod });
        b.step("xpu-vision-test", "Build the XPU Qwen4-VL vision tower silicon test").dependOn(&b.addInstallArtifact(vis_exe, .{}).step);
    }
    // device tests: a skip message and exit 0 without a Level Zero device or a model (`xpu-tests` is Nemotron's, -Dxpu)
    const tests_step = b.step("xpu-qwen27-tests", "Build the 27B XPU device tests (means, seam, close and tf-xpu-qwen27-tail-test)");
    for ([_][2][]const u8{
        .{ "tf-xpu-qwen27-means-test", "zig/src/xpu/means_test.zig" },
        .{ "tf-xpu-qwen27-seam-test", "zig/src/xpu/seam_test.zig" },
        .{ "tf-xpu-qwen27-close-test", "zig/src/xpu/close_test.zig" },
        .{ "tf-xpu-qwen27-tail-test", "zig/src/xpu/tail_test.zig" },
    }) |t| {
        const m = b.createModule(.{ .root_source_file = b.path(t[1]), .target = target, .optimize = optimize, .link_libc = true });
        m.addImport("xpu_qwen27_kernels", embedded);
        m.addImport("ze", ze_mod);
        m.addImport("xpu_tp", tp_mod);
        m.addImport("core", runner_core);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = t[0], .root_module = m }), .{}).step);
    }

    // tensorfold-native with the XPU engines (native/xpu.zig), as the CUDA build's `native` step makes it.
    const qwen27 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = target, .optimize = optimize, .link_libc = true });
    qwen27.addImport("xpu_qwen27_kernels", embedded);
    qwen27.addImport("ze", ze_mod);
    qwen27.addImport("xpu_tp", tp_mod);
    qwen27.addImport("core", core);
    // the runner's open rules (one runner at a time, every option back to the process's own), run on this host
    const host = b.graph.host.result;
    if (target.result.cpu.arch == host.cpu.arch and target.result.os.tag == host.os.tag) tests_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen27 })).step);
    const nem = nemotronModules(b, target, optimize, ocloc, device, dpas, ze_mod, core, lanes);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const ink_images = xpu_inkling2.productionModule(b, target, optimize, ocloc, device, ngen_include);
    const engines = b.createModule(.{ .root_source_file = b.path("zig/src/native/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes }, .{ .name = "xpu", .module = nem.xpu }, .{ .name = "nemotron_xpu", .module = nem.nemotron }, .{ .name = "lfm3_xpu", .module = lfm3Module(b, target, optimize, nem.xpu) }, .{ .name = "inkling2_xpu", .module = xpu_inkling2.familyModule(b, target, optimize, nem.xpu, core, lanes, ink_images) } } });
    // the Qwen3.8-27B runner and Gemma 4 E4B (DPAS, nGEN) only with DPAS: a Gen12LP server serves Nemotron and LFM3
    const engine_options = b.addOptions();
    engine_options.addOption(bool, "qwen27", dpas);
    engine_options.addOption(bool, "gemma4", dpas);
    engines.addOptions("xpu_engine_options", engine_options);
    if (dpas) {
        engines.addImport("xpu_qwen27", qwen27);
        const flashnext = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
        flashnext.addImport("xpu_flashnext_kernels", embedded_fn);
        flashnext.addImport("xpu_tp", tp_mod);
        flashnext.addImport("core", core);
        flashnext.addImport("ze", ze_mod);
        flashnext.addImport("lanes", lanes);
        engines.addImport("flashnext_xpu", flashnext);
        const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
        gemma4.addImport("xpu_gemma4_kernels", embedded_g4);
        gemma4.addImport("core", core);
        gemma4.addImport("ze", ze_mod);
        engines.addImport("gemma4_xpu", gemma4);
    }
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const checkpoint_cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "native_engines", .module = engines }, exlr8_build.cliImport(b, target, .ReleaseSafe, core), .{ .name = "core", .module = core } } });
    const server = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engines }, .{ .name = "checkpoint_cli", .module = checkpoint_cli } },
    }) });
    server.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, server.root_module, target, .ReleaseSafe);
    const install_server = b.addInstallArtifact(server, .{ .dest_dir = .{ .override = .{ .custom = "xpu/bin" } } });
    b.step("xpu-native", "tensorfold-native with the XPU engines into zig-out/xpu/bin").dependOn(&install_server.step);
    // Nemotron's device binaries: the same modules over the runners' `core`, the SPIR-V images shared
    var runners = family(b, target, optimize, runtime(b, target, optimize, &nem.images, ze_mod, runner_core, dpas), runner_core, lanes);
    runners.images = nem.images;
    nemotronSteps(b, target, optimize, runners);
    {
        // Inkling 2 Mini on the device: the resident model, the whole forward and their device tests. The runtime is host-only
        // (the kernels are the family's own zebins, loaded by `inkling2_xpu`).
        const resident_xpu = runtime(b, target, optimize, &.{}, ze_mod, core, dpas);
        const inkling2 = xpu_inkling2.familyModule(b, target, optimize, resident_xpu, core, lanes, ink_images);
        const resident = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/inkling2_resident.zig"), .target = target, .optimize = optimize, .link_libc = true });
        resident.addImport("xpu", resident_xpu);
        resident.addImport("inkling2_xpu", inkling2);
        const logits = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/inkling2_logits.zig"), .target = target, .optimize = optimize, .link_libc = true });
        logits.addImport("xpu", resident_xpu);
        logits.addImport("inkling2_xpu", inkling2);
        logits.addImport("lanes", lanes);
        const sample = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/inkling2_sample.zig"), .target = target, .optimize = optimize, .link_libc = true });
        sample.addImport("xpu", resident_xpu);
        sample.addImport("inkling2_xpu", inkling2);
        sample.addImport("lanes", lanes);
        const tests = b.step("xpu-inkling2-tests", "Build the Inkling 2 Mini device tests (tf-xpu-inkling2-resident-test, tf-xpu-inkling2-logits, tf-xpu-inkling2-sample) and the P2P probe");
        tests.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-inkling2-resident-test", .root_module = resident }), .{}).step);
        tests.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-inkling2-logits", .root_module = logits }), .{}).step);
        tests.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-inkling2-sample", .root_module = sample }), .{}).step);
        // XPU_HEAD_LAZY=1's proxy head: the exactness test against the full bf16 head and the race, then the timing
        const lazy_bench = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/inkling2_head_lazy_bench.zig"), .target = target, .optimize = optimize, .link_libc = true });
        lazy_bench.addImport("xpu", resident_xpu);
        lazy_bench.addImport("inkling2_xpu", inkling2);
        lazy_bench.addImport("inkling2_xpu_images", ink_images);
        b.step("xpu-inkling2-head-lazy-bench", "Build the Mini lazy proxy head bench: exactness against the full bf16 head and the timing")
            .dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-inkling2-head-lazy-bench", .root_module = lazy_bench }), .{}).step);
        // WP-2C: the standalone peer-to-peer probe over two devices of one host (tf-xpu-p2p-probe)
        tests.dependOn(&b.addInstallArtifact(xpu_inkling2.p2pProbe(b, target, optimize, ocloc, device, resident_xpu), .{}).step);
    }
    const with_contract = b.option(bool, "xpu-contract", "Build the XPU kernel contract's limits audit (needs ocloc for the objects)") orelse false;
    const images = b.option([]const u8, "xpu-images", "A directory of zebins made with xpu-kernel-contract-objects: glue, tp, decode, contract_attn_upstream, contract_merge_upstream, contract_controls, contract_gate_controls (.bin)");
    if (with_contract) xpu_contract.steps(b, target, optimize, ocloc, device, images, ngen_include);
}

/// One SPIR-V image: the .cl in zig/kernels/xpu (`src`, else `name`) and its ocloc options (dot/matrix kernels: CL3.0).
const Kernel = struct { name: []const u8, src: ?[]const u8 = null, options: []const u8 = "", include: bool = false };

const cl3 = "-cl-std=CL3.0";

/// An explicit list: other files in the folder never join the build. The SPIR-V is device independent.
const kernels = [_]Kernel{
    .{ .name = "attn", .options = cl3 },
    .{ .name = "basic", .options = cl3 },
    .{ .name = "moe", .options = cl3 },
    .{ .name = "mamba" },
    .{ .name = "glue" },
    .{ .name = "qmv4" },
    .{ .name = "vadd" },
    .{ .name = "nem_rows", .options = cl3 },
    .{ .name = "nem_rows_r1", .src = "nem_rows", .options = cl3 ++ " -DMAXR=1" },
    .{ .name = "nem_rows_r2", .src = "nem_rows", .options = cl3 ++ " -DMAXR=2" },
    .{ .name = "nem_rows_r4", .src = "nem_rows", .options = cl3 ++ " -DMAXR=4" },
    .{ .name = "nem_rows_r8", .src = "nem_rows", .options = cl3 ++ " -DMAXR=8" },
    .{ .name = "nem_prow", .options = cl3 },
    .{ .name = "nem_prow_gen12", .src = "nem_prow", .options = cl3 ++ " -DPO=4" },
    .{ .name = "nem_attn_dec", .options = cl3 },
    .{ .name = "lfm3", .options = cl3 },
    .{ .name = "lfm3_mv", .options = cl3 },
};

/// The runtime module; `with_kernels` false builds it host-only (empty images).
fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const std.Build.LazyPath, ze: *std.Build.Module, core: *std.Build.Module, dpas: bool) *std.Build.Module {
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", images.len == kernels.len);
    options.addOption(bool, "dpas", dpas);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);
    if (images.len == kernels.len) for (kernels, images) |k, image| xpu.addAnonymousImport(b.fmt("spv_{s}", .{k.name}), .{ .root_source_file = image });
    return xpu;
}

const Modules = struct { xpu: *std.Build.Module, core: *std.Build.Module, nemotron: *std.Build.Module, images: [kernels.len]std.Build.LazyPath = undefined };

fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    const nemotron = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    nemotron.addImport("xpu", xpu);
    nemotron.addImport("core", core);
    nemotron.addImport("lanes", lanes);
    return .{ .xpu = xpu, .core = core, .nemotron = nemotron };
}

/// Nemotron's SPIR-V images (built only when a step needs them), its runtime and its family module.
fn nemotronModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, dpas: bool, ze: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    var images: [kernels.len]std.Build.LazyPath = undefined;
    for (kernels, &images) |k, *image| image.* = spirv(b, ocloc, device, dpas, k);
    var m = family(b, target, optimize, runtime(b, target, optimize, &images, ze, core, dpas), core, lanes);
    m.images = images;
    return m;
}

fn cliModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, mods: Modules) *std.Build.Module {
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cli.addImport("xpu", xpu);
    cli.addImport("core", mods.core);
    cli.addImport("nemotron_xpu", mods.nemotron);
    return cli;
}

/// ocloc -spv_only on one kernel source: `name`.spv in its own output directory.
fn spirv(b: *std.Build, ocloc: []const u8, device: []const u8, dpas: bool, k: Kernel) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-device", device, "-spv_only", "-output", k.name, "-output_no_suffix", "-q" });
    // ocloc builds from a copy of the source, so the header directory is named (the Run step's cwd is the build root)
    const options = if (dpas) k.options else b.fmt("{s} -DTF_XPU_NO_DPAS", .{k.options}); // Gen12LP: the kernels' plain fallbacks
    if (options.len > 0) run.addArgs(&.{ "-options", if (k.include) b.fmt("{s} -I zig/kernels/xpu", .{options}) else options });
    _ = k.include;
    run.addArg("-file");
    run.addFileArg(b.path(b.fmt("zig/kernels/xpu/{s}.cl", .{k.src orelse k.name})));
    run.addArg("-out_dir");
    const out = run.addOutputDirectoryArg(b.fmt("{s}_spirv", .{k.name}));
    return out.path(b, b.fmt("{s}.spv", .{k.name}));
}

/// Whether ocloc's `device` has DPAS (XMX): not Gen12LP (Tiger Lake, Rocket Lake, Alder Lake, DG1).
fn hasDpas(device: []const u8) bool {
    for ([_][]const u8{ "tgllp", "rkl", "adl", "dg1", "gen12lp" }) |p| if (std.mem.startsWith(u8, device, p)) return false;
    return true;
}

/// LFM3's forward and engine on the runtime module `xpu`.
fn lfm3Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", xpu);
    const core = xpu.import_table.get("core") orelse @panic("lfm3Module: the xpu module imports core");
    const wf = b.addWriteFiles();
    const rope = wf.add("rope_freq.zig", "const r = @import(\"core\").rope_freq;\npub const inverseFrequencies = r.inverseFrequencies;\npub const proportional = r.proportional;\n");
    m.addImport("rope_freq", b.createModule(.{ .root_source_file = rope, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }));
    return m;
}

/// The standalone op and model tests, each its own program `tf-xpu-<name>-test` (step `xpu-tests`).
const test_programs = [_][]const u8{
    "panic", "nem_rows", "nem_prefill", "nem_gen", "nem_mtp", "nem_kl", "nem_norm_bench", "nem_mv_bench", "nem_slot", "nem_format", "nem_seam", "nem_attn_dec", "nem_fp64", "memory", "lfm3_conv", "lfm3_rope", "lfm3_attn", "lfm3_norm", "lfm3_fwd", "lfm3_bench", "lfm3_rows", "lfm3_streams", "lfm3_chunks", "lfm3_pgemm",
};

/// `-Dxpu` (Linux): Nemotron's SPIR-V images, `tensorfold-xpu` and `tf-xpu-test`; needs ocloc, not nvcc or CUDA.
fn nemotronSteps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: Modules) void {
    const enabled = b.option(bool, "xpu", "Build Nemotron on the Intel GPU into the install step (needs ocloc)") orelse false;
    if (!enabled or target.result.os.tag != .linux) return;
    const spirv_step = b.step("xpu-spirv", "Compile the Intel GPU kernels to SPIR-V and install them");
    for (kernels, mods.images) |k, image| spirv_step.dependOn(&b.addInstallFile(image, b.fmt("spirv/{s}.spv", .{k.name})).step);
    const xpu = mods.xpu;
    b.installArtifact(b.addExecutable(.{ .name = "tensorfold-xpu", .root_module = cliModule(b, target, optimize, xpu, mods) }));
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner.addImport("xpu", xpu);
    runner.addImport("core", mods.core);
    runner.addImport("nemotron_xpu", mods.nemotron);
    b.installArtifact(b.addExecutable(.{ .name = "tf-xpu-test", .root_module = runner }));
    const tests_step = b.step("xpu-tests", "Build the standalone Intel GPU op and model tests (tf-xpu-<name>-test)");
    const lfm3 = lfm3Module(b, target, optimize, xpu);
    for (test_programs) |name| {
        const mod = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/xpu/{s}.zig", .{name})), .target = target, .optimize = optimize, .link_libc = true });
        mod.addImport("xpu", xpu);
        mod.addImport("core", mods.core);
        mod.addImport("nemotron_xpu", mods.nemotron);
        mod.addImport("lfm3_xpu", lfm3);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = b.fmt("tf-xpu-{s}-test", .{name}), .root_module = mod }), .{}).step);
    }
}

/// Host unit tests of the Intel GPU runtime, the Nemotron family on it and its CLI (no GPU, no ocloc), on any host.
pub fn hostTests(b: *std.Build, step: *std.Build.Step) void {
    const host = b.graph.host;
    // Inkling 2 Mini attention's launch geometry and ABI: pure host code
    const ink2_plan = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu/attention_plan.zig"), .target = host, .optimize = .debug }) }));
    b.step("test-inkling2-xpu-attention-host", "Inkling 2 Mini XPU attention: ring, window and launch geometry, no device").dependOn(&ink2_plan.step);
    step.dependOn(&ink2_plan.step);
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .optimize = .debug, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    const xpu = runtime(b, host, .debug, &.{}, zeModule(b, host, .debug), core, true);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const mods = family(b, host, .debug, xpu, core, lanes);
    const ze = xpu.import_table.get("ze").?;
    const tp_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = host, .optimize = .debug, .link_libc = true });
    tp_host.addImport("ze", ze);
    // the empty images, and the stock and `_dpos` kernel sources for the XPU_L0_GRAPH source-parity test
    const empty_files = b.addWriteFiles();
    for ([_][]const u8{ "fn_graph_kv.cl", "fn_mixers_fast.cl", "fn_ctrl_fast.cl", "fn_multislot.cl", "fn_mixers.cl" }) |cl| _ = empty_files.addCopyFile(b.path(b.fmt("zig/kernels/xpu/flashnext/{s}", .{cl})), cl);
    const empty = b.createModule(.{ .root_source_file = empty_files.add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext35_is2 = [_]u8{};\npub const flashnext_fast = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext35_q4fast_is2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_sample = [_]u8{};\npub const flashnext_plevram = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_df2fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext35_fusefast_is2 = [_]u8{};\npub const flashnext_verifyfuse = [_]u8{};\npub const flashnext35_verifyfuse = [_]u8{};\npub const flashnext35_verifyfuse_is2 = [_]u8{};\npub const flashnext_moexmx = [_]u8{};\npub const flashnext35_moexmx = [_]u8{};\npub const flashnext35_moexmx_is2 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const flashnext35_prefillfast_is2 = [_]u8{};\npub const flashnext_moe_glue128 = [_]u8{};\npub const flashnext_moe_glue128_35 = [_]u8{};\npub const flashnext_moev3 = [_]u8{};\npub const flashnext_moev3_35 = [_]u8{};\npub const flashnext_moev3_35_is2 = [_]u8{};\npub const flashnext_qmmv3 = [_]u8{};\npub const flashnext35_qmmv3 = [_]u8{};\npub const flashnext_hcprefill = [_]u8{};\npub const flashnext35_hcprefill = [_]u8{};\npub const flashnext_gdnchunk = [_]u8{};\npub const flashnext35_gdnchunk = [_]u8{};\npub const flashnext_gdnsub = [_]u8{};\npub const flashnext_attnprefill = [_]u8{};\npub const flashnext_graphkv = [_]u8{};\npub const flashnext_graphctrl = [_]u8{};\npub const flashnext_ddtree = [_]u8{};\npub const flashnext35_ddtree = [_]u8{};\npub const flashnext_ddtree_gdn = [_]u8{};\npub const flashnext35_ddtree_gdn = [_]u8{};\npub const flashnext_multislot = [_]u8{};\npub const flashnext35_multislot = [_]u8{};\npub const flashnext_multislot_kv = [_]u8{};\npub const flashnext_multislot_ctrl = [_]u8{};\npub const flashnext_df2packed = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\npub const src_graph_kv = @embedFile(\"fn_graph_kv.cl\");\npub const src_mixers_fast = @embedFile(\"fn_mixers_fast.cl\");\npub const src_ctrl_fast = @embedFile(\"fn_ctrl_fast.cl\");\npub const src_multislot = @embedFile(\"fn_multislot.cl\");\npub const src_mixers = @embedFile(\"fn_mixers.cl\");\n") });
    const qwen = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const fn_host = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_engine.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "core", .module = core }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "xpu_flashnext_kernels", .module = empty }, .{ .name = "lanes", .module = lanes } } });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "xpu", .module = xpu }, .{ .name = "xpu_qwen27", .module = qwen }, .{ .name = "flashnext_xpu", .module = fn_host }, .{ .name = "nemotron_xpu", .module = mods.nemotron } } });
    const gemma_native = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = host, .link_libc = true });
    gemma_native.addImport("core", mods.core);
    gemma_native.addImport("ze", ze);
    gemma_native.addImport("xpu_gemma4_kernels", empty);
    sources.addImport("gemma4_xpu", gemma_native);
    sources.addImport("lfm3_xpu", lfm3Module(b, b.graph.host, .debug, xpu));
    sources.addImport("inkling2_xpu", xpu_inkling2.familyModule(b, host, .debug, xpu, core, lanes, xpu_inkling2.productionModule(b, host, .debug, null, "bmg", "")));
    // the host test checks every family's admission, so it builds with both DPAS engines
    const source_options = b.addOptions();
    source_options.addOption(bool, "qwen27", true);
    source_options.addOption(bool, "gemma4", true);
    sources.addOptions("xpu_engine_options", source_options);
    const inventory = b.step("test-xpu-refusal-host", "Unknown-model inventory with and without DPAS, without devices");
    inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"capability audit: XPU unknown-model"} })).step);
    const no_dpas = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .link_libc = true });
    var imports = sources.import_table.iterator();
    while (imports.next()) |entry| no_dpas.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const no_dpas_options = b.addOptions();
    no_dpas_options.addOption(bool, "qwen27", false);
    no_dpas_options.addOption(bool, "gemma4", false);
    no_dpas.addOptions("xpu_engine_options", no_dpas_options);
    inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = no_dpas, .filters = &.{"capability audit: XPU unknown-model"} })).step);
    const source_tests = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"draft sources:"} }));
    b.step("test-slide-xpu-host", "Unsupported XPU learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"slide admission:"} })).step);
    // the Gemma 4 runner's shard header reader on core (gemma4/xpu_dev.zig), so its malformed inputs run
    const dev = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_dev.zig"), .target = host, .optimize = .debug, .link_libc = true });
    dev.addImport("core", mods.core);
    dev.addImport("ze", ze);
    const dev_tests = b.addRunArtifact(b.addTest(.{ .root_module = dev }));
    const draft_step = b.step("test-draft-xpu-host", "XPU draft source metadata and the Gemma 4 shard reader without devices or kernel compilation");
    draft_step.dependOn(&source_tests.step);
    draft_step.dependOn(&dev_tests.step);
    step.dependOn(&source_tests.step);
    step.dependOn(&dev_tests.step);
    // xpu/safetensors.zig's own tests, on the same `core`
    const st_tests = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = host, .imports = &.{.{ .name = "core", .module = core }} });
    for ([_]*std.Build.Module{ xpu, mods.nemotron, cliModule(b, host, .debug, xpu, mods), zeModule(b, host, .debug), st_tests }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    // the 27B runner's RoPE tables on core's rope_freq, printed beside the expressions they replaced
    const rope = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/rope_table.zig"), .target = host });
    rope.addImport("core", core);
    const rope_tests = b.addRunArtifact(b.addTest(.{ .root_module = rope }));
    b.step("test-rope-xpu-host", "The XPU 27B runner's RoPE tables on core's rope_freq, without devices or ocloc").dependOn(&rope_tests.step);
    step.dependOn(&rope_tests.step);
    // Inkling 2 Mini's XPU cache geometry, capacity math and snapshot sizes (host arithmetic only)
    const inkling2_host = xpu_inkling2.familyModule(b, host, .debug, xpu, core, lanes, xpu_inkling2.productionModule(b, host, .debug, null, "bmg", ""));
    const inkling2_tests = b.addRunArtifact(b.addTest(.{ .root_module = inkling2_host }));
    b.step("test-inkling2-xpu-host", "Inkling 2 Mini's XPU stream state and snapshot geometry without devices").dependOn(&inkling2_tests.step);
    step.dependOn(&inkling2_tests.step);
    // the Gemma 4 E4B runner's admission, over the family config (which takes `core` by name)
    const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_config.zig"), .target = host, .optimize = .debug });
    gemma4.addImport("core", core);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma4 })).step);
    // the Qwen27 runner's GDN FP64 reference (xpu/fp64_gdn.zig), which only the device runner otherwise compiles
    const gdn = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fp64_gdn.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const gdn_tests = b.addRunArtifact(b.addTest(.{ .root_module = gdn }));
    b.step("test-fp64-gdn-xpu-host", "The XPU GDN FP64 reference's bf16 rounding without devices or ocloc").dependOn(&gdn_tests.step);
    step.dependOn(&gdn_tests.step);
    // the Qwen27 runner's config.json check (xpu/qwen27_config.zig), which Runner.init makes before any load
    const shape = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_config.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = shape }));
    b.step("test-qwen27-config-xpu-host", "The XPU 27B runner's config.json shape and layer pattern without devices or ocloc").dependOn(&shape_tests.step);
    step.dependOn(&shape_tests.step);
    const tail_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu prompt tail:"} }));
    b.step("test-qwen27-prompt-tail-xpu-host", "The XPU 27B layer-63 prompt-tail plan without devices").dependOn(&tail_tests.step);
    step.dependOn(&tail_tests.step);
    const fn_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_host }));
    b.step("test-flashnext-xpu-host", "The XPU Flash Next TP sharding, token-id bounds, and PLE hash checks without devices").dependOn(&fn_tests.step);
    step.dependOn(&fn_tests.step);
    const moe_ishard_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_host, .filters = &.{"moe_ishard:"} }));
    b.step("test-moe-ishard-xpu-host", "The XPU Flash Next TP=2 intermediate-sharded MoE checks without devices").dependOn(&moe_ishard_tests.step);
    // the device seam check is compiled on the host too; running it needs a B70 and a checkpoint
    const tail_test = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const tail_exe = b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test-host", .root_module = tail_test });
    b.step("compile-xpu-qwen27-tail-host", "Compile the XPU 27B prompt-tail device check without devices").dependOn(&tail_exe.step);
    const linux = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const core_linux = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    core_linux.addImport("gpu_memory", @import("gpu_memory.zig").module(b, linux));
    const ze_linux = zeModule(b, linux, .ReleaseFast);
    const tp_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    tp_linux.addImport("ze", ze_linux);
    const empty_linux = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext35_is2 = [_]u8{};\npub const flashnext_fast = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext35_q4fast_is2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_sample = [_]u8{};\npub const flashnext_plevram = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_df2fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext35_fusefast_is2 = [_]u8{};\npub const flashnext_verifyfuse = [_]u8{};\npub const flashnext35_verifyfuse = [_]u8{};\npub const flashnext35_verifyfuse_is2 = [_]u8{};\npub const flashnext_moexmx = [_]u8{};\npub const flashnext35_moexmx = [_]u8{};\npub const flashnext35_moexmx_is2 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const flashnext35_prefillfast_is2 = [_]u8{};\npub const flashnext_moe_glue128 = [_]u8{};\npub const flashnext_moe_glue128_35 = [_]u8{};\npub const flashnext_moev3 = [_]u8{};\npub const flashnext_moev3_35 = [_]u8{};\npub const flashnext_moev3_35_is2 = [_]u8{};\npub const flashnext_qmmv3 = [_]u8{};\npub const flashnext35_qmmv3 = [_]u8{};\npub const flashnext_hcprefill = [_]u8{};\npub const flashnext35_hcprefill = [_]u8{};\npub const flashnext_gdnchunk = [_]u8{};\npub const flashnext35_gdnchunk = [_]u8{};\npub const flashnext_gdnsub = [_]u8{};\npub const flashnext_attnprefill = [_]u8{};\npub const flashnext_graphkv = [_]u8{};\npub const flashnext_graphctrl = [_]u8{};\npub const flashnext_ddtree = [_]u8{};\npub const flashnext35_ddtree = [_]u8{};\npub const flashnext_ddtree_gdn = [_]u8{};\npub const flashnext35_ddtree_gdn = [_]u8{};\npub const flashnext_multislot = [_]u8{};\npub const flashnext35_multislot = [_]u8{};\npub const flashnext_multislot_kv = [_]u8{};\npub const flashnext_multislot_ctrl = [_]u8{};\npub const flashnext_df2packed = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n"), .target = linux });
    const tail_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze_linux }, .{ .name = "xpu_tp", .module = tp_linux }, .{ .name = "core", .module = core_linux }, .{ .name = "xpu_qwen27_kernels", .module = empty_linux } } });
    b.step("compile-xpu-qwen27-tail-linux", "Cross-compile the XPU 27B prompt-tail device check for Linux").dependOn(&b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test", .root_module = tail_linux }).step);
}
