//! Inkling 2 Mini's XPU kernels in the contract build: the glue and runtime images, their planted-control images
//! (the production source with one edit a kernel, made by a build tool) and the host wrappers the runner links.
const std = @import("std");

/// ocloc's options for these images: IEEE `/` and sqrt, as the Metal source's precise:: calls are.
const options = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -cl-fp32-correctly-rounded-divide-sqrt";

/// The image names the records and the runner use.
pub const names = [_][]const u8{ "inkling2_glue", "inkling2_runtime", "inkling2_glue_ctl", "inkling2_runtime_ctl", "inkling2_prefill", "inkling2_prefill_ctl" };

fn compile(b: *std.Build, ocloc: []const u8, device: []const u8, name: []const u8, source: std.Build.LazyPath) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(source);
    run.addArgs(&.{ "-device", device, "-options", options, "-output_no_suffix", "-output", name, "-out_dir" });
    run.setCwd(b.path("."));
    const dir = run.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{name}));
    return dir.path(b, b.fmt("{s}.bin", .{name}));
}

fn control(b: *std.Build, gen: *std.Build.Step.Compile, part: []const u8, production: []const u8, out: []const u8) std.Build.LazyPath {
    const run = b.addRunArtifact(gen);
    run.addArgs(&.{part});
    run.addFileArg(b.path(production));
    return run.addOutputFileArg(out);
}

/// The four zebins for `device`, in `names` order.
pub fn images(b: *std.Build, ocloc: []const u8, device: []const u8) [6]std.Build.LazyPath {
    const gen = b.addExecutable(.{ .name = "inkling2-control-gen", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_control_gen.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) });
    const glue = "zig/kernels/xpu/inkling2/glue.cl";
    const runtime = "zig/kernels/xpu/inkling2/runtime.cl";
    const prefill = "zig/kernels/xpu/inkling2/prefill.cl";
    return .{
        compile(b, ocloc, device, names[0], b.path(glue)),
        compile(b, ocloc, device, names[1], b.path(runtime)),
        compile(b, ocloc, device, names[2], control(b, gen, "glue", glue, "glue_ctl.cl")),
        compile(b, ocloc, device, names[3], control(b, gen, "runtime", runtime, "runtime_ctl.cl")),
        compile(b, ocloc, device, names[4], b.path(prefill)),
        compile(b, ocloc, device, names[5], control(b, gen, "prefill", prefill, "prefill_ctl.cl")),
    };
}

/// The two host wrappers over the xpu runtime, with the pure launch plans they share with the Metal wrappers.
pub fn hosts(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module) [2]*std.Build.Module {
    const glue_plan = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/glue_plan.zig"), .target = target, .optimize = optimize });
    const runtime_plan = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/runtime_plan.zig"), .target = target, .optimize = optimize });
    return .{
        b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu/glue.zig"), .target = target, .optimize = optimize, .imports = &.{
            .{ .name = "xpu", .module = xpu },
            .{ .name = "inkling2_glue_plan", .module = glue_plan },
        } }),
        b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu/runtime.zig"), .target = target, .optimize = optimize, .imports = &.{
            .{ .name = "xpu", .module = xpu },
            .{ .name = "inkling2_runtime_plan", .module = runtime_plan },
        } }),
    };
}

/// `zig build test-inkling2-xpu-controls`: every control applies once and renames only its own kernel (no device).
pub fn controlsTest(b: *std.Build) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/inkling2_controls.zig"), .target = b.graph.host, .optimize = .Debug });
    m.addAnonymousImport("inkling2_glue_cl", .{ .root_source_file = b.path("zig/kernels/xpu/inkling2/glue.cl") });
    m.addAnonymousImport("inkling2_runtime_cl", .{ .root_source_file = b.path("zig/kernels/xpu/inkling2/runtime.cl") });
    m.addAnonymousImport("inkling2_prefill_cl", .{ .root_source_file = b.path("zig/kernels/xpu/inkling2/prefill.cl") });
    b.step("test-inkling2-xpu-controls", "Inkling 2 Mini's XPU source controls plant one fault each (no device, no ocloc)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
}

/// One production image: the source, ocloc's options after the common ones, and the files the source includes.
const Production = struct { name: []const u8, path: []const u8, extra: []const u8 = "", inputs: []const []const u8 = &.{}, grf: []const u8 = "-cl-intel-256-GRF-per-thread" };

/// The kernels the whole forward runs, built as the contract builds them (the same sources and options, no controls).
const production_images = [_]Production{
    .{ .name = "attention", .path = "zig/kernels/xpu/inkling2/attention.cl" },
    .{ .name = "prompt", .path = "zig/kernels/xpu/inkling2/prompt_attention.cl" },
    // XPU_SLIDE_FUSE and XPU_ATTN_FAST: the fused sliding visits and the fast global decode, at GRF 256 like every other
    // decode image with FMA on (no FP_CONTRACT OFF, no correctly rounded divide or sqrt). The engine loads this image always
    // and launches from it only with a switch; the shipped `attention` image is unchanged.
    .{ .name = "attention_fast", .path = "zig/kernels/xpu/inkling2/attention_fast.cl" },
    .{ .name = "glue", .path = "zig/kernels/xpu/inkling2/glue.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    .{ .name = "experts", .path = "zig/kernels/xpu/inkling2/experts.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    // Multi-row verify only. Same source, GRF 128. The one-row launch keeps `experts`.
    .{ .name = "experts_mrow", .path = "zig/kernels/xpu/inkling2/experts.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2", .grf = "-cl-intel-128-GRF-per-thread" },
    // The factored one-row NVFP4 decode (XPU_NVFP4_FAST=1|2). GRF 128, no FP_CONTRACT OFF, no correctly rounded divide:
    // one DPAS and one FMA a 16-weight block, the per-expert factor once a row.
    .{ .name = "experts_fast", .path = "zig/kernels/xpu/inkling2/experts_fast.cl", .extra = " -I zig/kernels/xpu/inkling2", .grf = "-cl-intel-128-GRF-per-thread" },
    .{ .name = "loop", .path = "zig/kernels/xpu/inkling2/loop.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    .{ .name = "fuse", .path = "zig/kernels/xpu/inkling2/fuse.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    .{ .name = "runtime", .path = "zig/kernels/xpu/inkling2/runtime.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    .{ .name = "dense", .path = "zig/kernels/xpu/inkling2/dense.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    // the sampler's candidate selection
    .{ .name = "sample", .path = "zig/kernels/xpu/inkling2/sample.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    // the drafter's kernels: the engine loads this one only with a drafter
    .{ .name = "dspark", .path = "zig/kernels/xpu/inkling2/dspark.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    .{ .name = "dflash2", .path = "zig/kernels/xpu/inkling2/dflash2.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    // WP-4A2 (TF_DFLASH2_FAST=1): the coalesced 8-row attention, fused conv and norm, parallel norms. Loaded only with the switch.
    .{ .name = "dflash2_fast", .path = "zig/kernels/xpu/inkling2/dflash2_fast.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    .{ .name = "dense_q8", .path = "zig/kernels/xpu/inkling2/dense_q8.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    .{ .name = "tp", .path = "zig/kernels/xpu/inkling2/tp.cl" },
    // tp2-even (XPU_TP_EXPERT_EVEN): the decode-path even keep; the engine loads it only with the switch. The pick's weight
    // division rounds as in fuse.
    .{ .name = "even", .path = "zig/kernels/xpu/inkling2/even.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
    // the prompt chunk's row-batched glue, grouped expert GEMMs, DPAS projections and attention
    .{ .name = "prefill", .path = "zig/kernels/xpu/inkling2/prefill.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    .{ .name = "prefill_experts", .path = "zig/kernels/xpu/inkling2/prefill_experts.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt -I zig/kernels/xpu/inkling2" },
    // XPU_HEAD_LAZY=1: the 4-bit proxy head's candidate selection, the bf16 rescore and the one-work-group pick. GRF 256
    // a thread like every other decode image, and no correctly rounded divide, so the proxy loop keeps FMA.
    .{ .name = "head_lazy", .path = "zig/kernels/xpu/inkling2/head_lazy.cl" },
    // WP-2B: the slot-order expert combine (XPU_COMBINE_FAST=1), 256 GRF a thread like every other decode image.
    // WP-3B-1 adds the down epilogue, whose `/ SQRT5` must round as fuse.cl's does, so the image takes the correctly
    // rounded divide and sqrt (neither existing kernel divides, so their bytes do not change).
    .{ .name = "combine_fast", .path = "zig/kernels/xpu/inkling2/combine_fast.cl", .extra = " -cl-fp32-correctly-rounded-divide-sqrt" },
};

/// The nGEN NVFP4 decode kernels (XPU_NVFP4_FAST=3), `ngen_names` order: the one-row pair, then the 2 to 8 row pair
/// (XPU_NVFP4_MR=1), then WP-4A's DFlash 2 dense projections (TF_DFLASH2_Q4=1). The generator is built for the host
/// with the nGEN headers in `ngen_include` and runs once a kernel. nGEN's ELF writer emits one kernel a zebin.
pub const ngen_names = [_][]const u8{ "ink2_nvfp4_gu_ngen", "ink2_nvfp4_down_ngen", "ink2_nvfp4_gu_ngen_mr", "ink2_nvfp4_down_ngen_mr", "ink2_dense_nvfp4_ngen" };

pub fn ngenImages(b: *std.Build, ngen_include: []const u8) [ngen_names.len]std.Build.LazyPath {
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("ink2_nvfp4_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/ink2_nvfp4_ngen.cpp"));
    gen.addFileInput(b.path("zig/tools/xpu/ink2_nvfp4_ngen.hpp"));
    gen.addFileInput(b.path("zig/tools/xpu/ink2_nvfp4_ngen_mr.hpp"));
    gen.addFileInput(b.path("zig/tools/xpu/ink2_dense_nvfp4_ngen.hpp"));
    var out: [ngen_names.len]std.Build.LazyPath = undefined;
    for (ngen_names, [_][]const u8{ "gu", "down", "gu_mr", "down_mr", "dense_nvfp4" }, 0..) |name, which, i| {
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{name}));
        run.addFileArg(gen_bin);
        run.addArg(which);
        out[i] = run.addOutputFileArg(b.fmt("{s}.zebin", .{name}));
    }
    return out;
}

/// The module `inkling2_xpu_images`: every production kernel as a native zebin for `device`, one `align(8)` array each,
/// named as in `production_images`, and the nGEN decode kernels named as in `ngen_names`. Pass `ocloc` null for a
/// module of empty arrays (host tests build without a compiler); `ngen_include` is read only with `ocloc`.
pub fn productionModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: ?[]const u8, device: []const u8, ngen_include: []const u8) *std.Build.Module {
    const files = b.addWriteFiles();
    var source: std.ArrayList(u8) = .empty;
    for (production_images) |img| {
        if (ocloc) |tool| {
            const run = b.addSystemCommand(&.{ tool, "compile", "-q", "-file" });
            run.addFileArg(b.path(img.path));
            const opts = b.fmt("-cl-std=CL3.0 {s} -I zig/kernels/xpu/qwen27{s}", .{ img.grf, img.extra });
            run.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", img.name, "-out_dir" });
            run.setCwd(b.path("."));
            run.addFileInput(b.path("zig/kernels/xpu/qwen27/shape.h"));
            run.addFileInput(b.path("zig/kernels/xpu/inkling2/experts.cl"));
            const dir = run.addOutputDirectoryArg(b.fmt("ocloc-production-{s}", .{img.name}));
            _ = files.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{img.name})), b.fmt("{s}.bin", .{img.name}));
            source.print(b.allocator, "pub const {s} align(8) = @embedFile(\"{s}.bin\").*;\n", .{ img.name, img.name }) catch @panic("OOM");
        } else {
            source.print(b.allocator, "pub const {s} align(8) = [_]u8{{}};\n", .{img.name}) catch @panic("OOM");
        }
    }
    if (ocloc != null) {
        for (ngen_names, ngenImages(b, ngen_include)) |name, image| {
            _ = files.addCopyFile(image, b.fmt("{s}.zebin", .{name}));
            source.print(b.allocator, "pub const {s} align(8) = @embedFile(\"{s}.zebin\").*;\n", .{ name, name }) catch @panic("OOM");
        }
    } else for (ngen_names) |name| source.print(b.allocator, "pub const {s} align(8) = [_]u8{{}};\n", .{name}) catch @panic("OOM");
    return b.createModule(.{ .root_source_file = files.add("inkling2_xpu_images.zig", source.items), .target = target, .optimize = optimize });
}

/// WP-2C: the standalone P2P probe (`tf-xpu-p2p-probe`): its one-line write kernel is compiled here, embedded, and the
/// binary links the XPU runtime. Built for the host, run on the XPU pair; a refused mapping is printed, not failed.
pub fn p2pProbe(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, xpu: *std.Build.Module) *std.Build.Step.Compile {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path("zig/kernels/xpu/inkling2/p2p_probe.cl"));
    run.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", "-output_no_suffix", "-output", "p2p_probe", "-out_dir" });
    run.setCwd(b.path("."));
    const dir = run.addOutputDirectoryArg("ocloc-p2p-probe");
    const files = b.addWriteFiles();
    _ = files.addCopyFile(dir.path(b, "p2p_probe.bin"), "p2p_probe.bin");
    const img = b.createModule(.{ .root_source_file = files.add("p2p_probe_image.zig", "pub const p2p_probe align(8) = @embedFile(\"p2p_probe.bin\").*;\n"), .target = target, .optimize = optimize });
    return b.addExecutable(.{ .name = "tf-xpu-p2p-probe", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_p2p_probe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "xpu", .module = xpu }, .{ .name = "p2p_probe_image", .module = img } },
    }) });
}

/// The module `inkling2_xpu` and the pure launch plans it takes by name, over the xpu runtime `xpu`, `core` and the lane core.
pub fn familyModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, images_module: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", xpu);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("inkling2_xpu_images", images_module);
    m.addAnonymousImport("inkling2_dflash2_fast_cl", .{ .root_source_file = b.path("zig/kernels/xpu/inkling2/dflash2_fast.cl") });
    m.addImport("qwen_group", b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen_group/root.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    for ([_][2][]const u8{
        .{ "inkling2_glue_plan", "zig/src/families/inkling2/metal/glue_plan.zig" },
        .{ "inkling2_runtime_plan", "zig/src/families/inkling2/metal/runtime_plan.zig" },
        .{ "inkling2_loop_plan", "zig/src/families/inkling2/metal/loop_plan.zig" },
    }) |plan| m.addImport(plan[0], b.createModule(.{ .root_source_file = b.path(plan[1]), .target = target, .optimize = optimize }));
    return m;
}
