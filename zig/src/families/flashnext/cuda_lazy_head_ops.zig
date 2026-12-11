//! WP-2B1 lazy lm_head CUDA runtime wrapper: loads flashnext_lazy_head.fatbin, builds & uploads the
//! Q4-G32 proxy (~319 MiB for V=248320, D=2048), and launches the 4-kernel certified greedy argmax
//! pipeline or the BF16 DFlash2 draft-logits kernel (reusing the same Q4 codes with 0 extra VRAM).
const std = @import("std");
const cuda = @import("cuda");
const lh = @import("cuda_lazy_head.zig");

pub const LazyHead = struct {
    mod: cuda.Module,
    prep_fn: cuda.Function,
    scan_fn: cuda.Function,
    rescore_fn: cuda.Function,
    fallback_fn: cuda.Function,
    draft_logits_fn: cuda.Function,
    wq: cuda.DeviceBuffer,
    sz: cuda.DeviceBuffer,
    err: cuda.DeviceBuffer,
    scratch: cuda.DeviceBuffer,
    vocab: u32,

    pub fn init(gpa: std.mem.Allocator, driver: *const cuda.Driver, raw_bf16: []const u8, vocab: usize) !LazyHead {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        if (vocab == 0 or vocab > std.math.maxInt(u32)) return error.UnexpectedTensor;
        const v: u32 = @intCast(vocab);
        var proxy = try lh.buildProxyBytes(gpa, raw_bf16, v, lh.dim);
        defer proxy.deinit(gpa);

        var mod = try cuda.Module.load(driver, cuda.kernels.flashnext_lazy_head);
        errdefer mod.unload();
        const prep_fn = try mod.function(lh.prep_symbol);
        const scan_fn = try mod.function(lh.scan_symbol);
        const rescore_fn = try mod.function(lh.rescore_symbol);
        const fallback_fn = try mod.function(lh.fallback_symbol);
        const draft_logits_fn = try mod.function(lh.draft_logits_symbol);
        // Allow up to max_rows=16 dynamic SMEM (65,536 B for scan, 69,632 B for draft_logits).
        try scan_fn.allowDynamicShared(lh.scanSmem(lh.max_rows));
        try draft_logits_fn.allowDynamicShared(lh.draftSmem(lh.max_rows));

        var wq = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.wq));
        errdefer wq.free();
        var sz = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.sz));
        errdefer sz.free();
        var err_buf = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.err));
        errdefer err_buf.free();
        var scratch = try cuda.DeviceBuffer.alloc(driver, lh.scratch_bytes);
        errdefer scratch.free();

        const total_mib = @as(f64, @floatFromInt(wq.len + sz.len + err_buf.len + scratch.len)) / (1024.0 * 1024.0);
        std.log.info("flashnext: TF_FLASHNEXT_LAZY_HEAD=1: Q4-G32 lm_head proxy loaded (V={d}, D={d}, {d:.1} MiB VRAM)", .{ v, lh.dim, total_mib });

        return .{
            .mod = mod,
            .prep_fn = prep_fn,
            .scan_fn = scan_fn,
            .rescore_fn = rescore_fn,
            .fallback_fn = fallback_fn,
            .draft_logits_fn = draft_logits_fn,
            .wq = wq,
            .sz = sz,
            .err = err_buf,
            .scratch = scratch,
            .vocab = v,
        };
    }

    pub fn deinit(self: *LazyHead) void {
        self.scratch.free();
        self.err.free();
        self.sz.free();
        self.wq.free();
        self.mod.unload();
        self.* = undefined;
    }

    /// Launch the 4-kernel certified greedy argmax pipeline (100% CUDA-graph-capturable).
    /// `tiled_w` is `e.head_q.w.ptr` (qmmf.packBf16 layout); `x` is `[rows, 2048]` BF16.
    pub fn argmax(self: *const LazyHead, stream: cuda.Stream, tiled_w: u64, x: u64, rows: usize) !void {
        if (rows == 0 or rows > lh.max_rows) return error.UnexpectedTensor;
        const r32: u32 = @intCast(rows);
        const r_i32: i32 = @intCast(rows);
        const v_i32: i32 = @intCast(self.vocab);

        // Kernel 0: prep (||x||_2, per-group x_sum, non-finite check, scratch resets).
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            try cuda.launch.launch(self.prep_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = lh.scan_block } }, stream, &a);
        }
        // Kernel 1: certified Q4-G32 proxy scan.
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(self.wq.ptr);
            a.add(self.sz.ptr);
            a.add(self.err.ptr);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            try cuda.launch.launch(self.scan_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .shared = lh.scanSmem(r32) }, stream, &a);
        }
        // Kernel 2: exact top-1 pivot + certified BF16 rescore.
        {
            var a: cuda.Args = .{};
            a.add(tiled_w);
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            try cuda.launch.launch(self.rescore_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = lh.scan_block } }, stream, &a);
        }
        // Kernel 3: always-launched fail-closed exact BF16 rescan (~1.5 us early-out when not triggered).
        {
            var a: cuda.Args = .{};
            a.add(tiled_w);
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            try cuda.launch.launch(self.fallback_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = lh.scan_block } }, stream, &a);
        }
    }

    /// Synchronize `stream` and download the `rows` exact greedy token IDs, failing closed on non-finite logits.
    pub fn downloadArgmax(self: *const LazyHead, stream: cuda.Stream, rows: usize, out_ids: []u32) !void {
        if (rows == 0 or rows > lh.max_rows or out_ids.len < rows) return error.UnexpectedTensor;
        try stream.synchronize();
        var ids_buf: [lh.max_rows]u32 = undefined;
        var vals_buf: [lh.max_rows]f32 = undefined;
        const id_off: u64 = @offsetOf(lh.LazyHeadScratch, "out_id");
        const val_off: u64 = @offsetOf(lh.LazyHeadScratch, "out_val");
        try cuda.memory.download(stream.d, self.scratch.ptr + id_off, std.mem.sliceAsBytes(ids_buf[0..rows]));
        try cuda.memory.download(stream.d, self.scratch.ptr + val_off, std.mem.sliceAsBytes(vals_buf[0..rows]));
        for (0..rows) |r| {
            if (!std.math.isFinite(vals_buf[r]) or ids_buf[r] >= self.vocab) return error.ProposalNonfinite;
            out_ids[r] = ids_buf[r];
        }
    }

    /// Launch the Q4-G32 DFlash2 draft-logits kernel writing BF16 `[rows, V]` into `out_bf16` (CUDA-graph-safe).
    pub fn draftLogits(self: *const LazyHead, stream: cuda.Stream, x: u64, out_bf16: u64, rows: usize) !void {
        if (rows == 0 or rows > lh.max_rows) return error.UnexpectedTensor;
        const r32: u32 = @intCast(rows);
        var a: cuda.Args = .{};
        a.add(x);
        a.add(self.wq.ptr);
        a.add(self.sz.ptr);
        a.add(out_bf16);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(self.vocab)));
        try cuda.launch.launch(self.draft_logits_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .shared = lh.draftSmem(r32) }, stream, &a);
    }
};
