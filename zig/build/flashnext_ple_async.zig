//! WP-K14f host tests: bf16 round edges, ids/window advance, and the async fill worker lifecycle.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = b.graph.host, .link_libc = true });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/flashnext/xpu_ple_async_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const root_t = b.addTest(.{ .root_module = mod });
    const step = b.step("test-xpu-ple-async-host", "WP-K14f host tests: bf16 round + ids advance + async fill lifecycle");
    step.dependOn(&b.addRunArtifact(root_t).step);
    parent.dependOn(step);
}
