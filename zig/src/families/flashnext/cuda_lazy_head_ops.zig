//! WP-3B certified Q8-row lazy lm_head CUDA runtime wrapper: loads flashnext_lazy_head.fatbin, builds &
//! uploads the Q8-row proxy (~510.6 MiB for V=248320, D=2048), and launches the certified BF16-rounded
//! greedy argmax pipeline (with fast 680-block parallel fallback) or the Q8 DFlash2 draft-logits kernel.
const std = @import("std");
const cuda = @import("cuda");
const lh = @import("cuda_lazy_head.zig");

pub const LazyHead = struct {
    mod: cuda.Module,
    prep_fn: cuda.Function,
    scan_fn: cuda.Function,
    scan_tc_fn: cuda.Function = undefined,
    rescore_fn: cuda.Function,
    fallback_fn: cuda.Function,
    fallback_finish_fn: cuda.Function,
    draft_logits_fn: cuda.Function,
    use_tc: bool = false,
    wq: cuda.DeviceBuffer,
    scale: cuda.DeviceBuffer,
    err: cuda.DeviceBuffer,
    wnorm: cuda.DeviceBuffer,
    scratch: cuda.DeviceBuffer,
    vocab: u32,
    /// WP4-D3: TF_FLASHNEXT_PDL opt-in; adds the programmatic launch attribute on
    /// prep -> scan_q8 -> rescore so the SM prologues overlap while each kernel still
    /// reads each predecessor's outputs only after enter()'s griddepcontrol.wait.
    pdl: bool = false,
    /// WP6-4: TF_FLASHNEXT_LAZY_PINNED_SYNC opt-in; when enabled, downloadArgmax copies
    /// out_id+out_val with one async copy into this pinned staging buffer plus one
    /// cuEventSynchronize, replacing the blocking stream.synchronize() + two
    /// synchronous cuMemcpyDtoH calls. Empty (len 0): the blocking path runs.
    pin: cuda.memory.HostBuffer = undefined,
    evt: cuda.abi.Event = null,
    /// Bytes of contiguous pinned readback staging (out_id + out_val): 0 keeps the old path.
    pin_bytes: usize = 0,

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
        const scan_tc_fn = try mod.function(lh.scan_tc_symbol);
        const rescore_fn = try mod.function(lh.rescore_symbol);
        const fallback_fn = try mod.function(lh.fallback_symbol);
        const fallback_finish_fn = try mod.function(lh.fallback_finish_symbol);
        const draft_logits_fn = try mod.function(lh.draft_logits_symbol);
        const use_tc = lh.tcEnabledEnv();
        try scan_fn.allowDynamicShared(lh.scanSmem(lh.max_rows));
        try draft_logits_fn.allowDynamicShared(lh.draftSmem(lh.max_rows));

        var wq = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.wq));
        errdefer wq.free();
        var scale = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.scale));
        errdefer scale.free();
        var err_buf = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.err));
        errdefer err_buf.free();
        var wnorm_buf = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(proxy.wnorm));
        errdefer wnorm_buf.free();
        var scratch = try cuda.DeviceBuffer.alloc(driver, lh.scratch_bytes);
        errdefer scratch.free();
        const pinned_sync = lh.pinnedSyncEnabledEnv();
        var pin: cuda.memory.HostBuffer = undefined;
        var pin_ready = false;
        errdefer if (pin_ready) pin.free();
        var evt: cuda.abi.Event = null;
        errdefer if (evt != null) {
            _ = driver.api.cuEventDestroy_v2(evt.?);
        };
        if (pinned_sync) {
            pin = try cuda.memory.HostBuffer.alloc(driver, lh.pinnedSyncBytes);
            pin_ready = true;
            try driver.check(driver.api.cuEventCreate(&evt, 2), "cuEventCreate"); // CU_EVENT_DISABLE_TIMING
            std.log.info("flashnext: TF_FLASHNEXT_LAZY_PINNED_SYNC=1: argmax readback: one async copy of {d} pinned bytes + one event sync", .{lh.pinnedSyncBytes});
        }

        const total_mib = @as(f64, @floatFromInt(wq.len + scale.len + err_buf.len + wnorm_buf.len + scratch.len)) / (1024.0 * 1024.0);
        std.log.info("flashnext: TF_FLASHNEXT_LAZY_HEAD=1: Q8-row {s} lm_head proxy loaded (V={d}, D={d}, {d:.1} MiB VRAM, max_dispatch_rows={d})", .{ if (use_tc) "m16n8k32-TC" else "__dp4a", v, lh.dim, total_mib, if (use_tc) lh.max_rows else lh.max_dispatch_rows });

        return .{
            .mod = mod,
            .prep_fn = prep_fn,
            .scan_fn = scan_fn,
            .scan_tc_fn = scan_tc_fn,
            .rescore_fn = rescore_fn,
            .fallback_fn = fallback_fn,
            .fallback_finish_fn = fallback_finish_fn,
            .draft_logits_fn = draft_logits_fn,
            .use_tc = use_tc,
            .wq = wq,
            .scale = scale,
            .err = err_buf,
            .wnorm = wnorm_buf,
            .scratch = scratch,
            .vocab = v,
            .pin = if (pinned_sync) pin else undefined,
            .evt = evt,
            .pin_bytes = if (pinned_sync) lh.pinnedSyncBytes else 0,
            .pdl = try @import("cuda_pdl.zig").read(driver),
        };
    }

    pub fn deinit(self: *LazyHead) void {
        if (self.evt != null) _ = self.pin.d.api.cuEventDestroy_v2(self.evt.?);
        if (self.pin_bytes != 0) self.pin.free();
        self.scratch.free();
        self.wnorm.free();
        self.err.free();
        self.scale.free();
        self.wq.free();
        self.mod.unload();
        self.* = undefined;
    }

    /// Launch the certified Q8-row greedy argmax pipeline (100% CUDA-graph-capturable).
    pub fn argmax(self: *const LazyHead, stream: cuda.Stream, tiled_w: u64, x: u64, rows: usize) !void {
        if (rows == 0 or rows > lh.max_rows) return error.UnexpectedTensor;
        const r32: u32 = @intCast(rows);
        const r_i32: i32 = @intCast(rows);
        const v_i32: i32 = @intCast(self.vocab);

        // Kernel 0: prep (||x||_2, non-finite check, scratch resets).
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            try cuda.launch.launch(self.prep_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = lh.scan_block }, .pdl = self.pdl }, stream, &a);
        }
        // Kernel 1: certified Q8xQ8 proxy scan (m16n8k32 Tensor Core for rows>=2 when TF_FLASHNEXT_LAZY_HEAD_TC=1).
        {
            var a: cuda.Args = .{};
            a.add(self.wq.ptr);
            a.add(self.scale.ptr);
            a.add(self.err.ptr);
            a.add(self.wnorm.ptr);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            if (self.use_tc and rows >= 2) {
                try cuda.launch.launch(self.scan_tc_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .pdl = self.pdl }, stream, &a);
            } else {
                try cuda.launch.launch(self.scan_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .shared = lh.scanSmem(r32), .pdl = self.pdl }, stream, &a);
            }
        }
        // Kernel 2: exact BF16-rounded top-1 pivot + certified rescore.
        {
            var a: cuda.Args = .{};
            a.add(tiled_w);
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            try cuda.launch.launch(self.rescore_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = lh.scan_block }, .pdl = self.pdl }, stream, &a);
        }
        // Kernel 3a: parallel 680-block fail-closed exact BF16 fallback (< 1.5 us early-out when not triggered).
        {
            var a: cuda.Args = .{};
            a.add(tiled_w);
            a.add(x);
            a.add(self.scratch.ptr);
            a.add(r_i32);
            a.add(v_i32);
            try cuda.launch.launch(self.fallback_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .pdl = self.pdl }, stream, &a);
        }
        // Kernel 3b: unpack parallel fallback winner into out_id / out_val if triggered.
        {
            var a: cuda.Args = .{};
            a.add(self.scratch.ptr);
            a.add(r_i32);
            try cuda.launch.launch(self.fallback_finish_fn, .{ .grid = .{ .x = r32 }, .block = .{ .x = 32 }, .pdl = self.pdl }, stream, &a);
        }
    }

    pub fn downloadArgmax(self: *const LazyHead, stream: cuda.Stream, rows: usize, out_ids: []u32) !void {
        if (rows == 0 or rows > lh.max_rows or out_ids.len < rows) return error.UnexpectedTensor;
        if (self.pin_bytes != 0) {
            // WP6-4: one async DtoH of the contiguous out_id..out_val region into pinned host
            // memory, one event record + synchronize; no stream.synchronize, no extra driver syncs.
            const id_off: u64 = @offsetOf(lh.LazyHeadScratch, "out_id");
            const bytes: usize = lh.pinnedSyncBytes;
            try self.scratch.downloadAsync(@as(usize, id_off), self.pin.bytes[0..bytes], stream.handle);
            try self.pin.d.check(self.pin.d.api.cuEventRecord(self.evt.?, stream.handle), "cuEventRecord");
            try self.pin.d.check(self.pin.d.api.cuEventSynchronize(self.evt.?), "cuEventSynchronize");
            const ids = std.mem.bytesAsSlice(u32, self.pin.bytes[0..lh.pinnedSyncIdBytes()]);
            const vals = std.mem.bytesAsSlice(f32, self.pin.bytes[lh.pinnedSyncIdBytes()..][0..lh.pinnedSyncIdBytes()]);
            for (0..rows) |r| {
                if (!std.math.isFinite(vals[r]) or ids[r] >= self.vocab) return error.ProposalNonfinite;
                out_ids[r] = ids[r];
            }
            return;
        }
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

    /// Launch Q8-row DFlash2 draft logits writing BF16 `[rows, V]` into `out_bf16`.
    pub fn draftLogits(self: *const LazyHead, stream: cuda.Stream, x: u64, out_bf16: u64, rows: usize) !void {
        if (rows == 0 or rows > lh.max_rows) return error.UnexpectedTensor;
        const r32: u32 = @intCast(rows);
        var a: cuda.Args = .{};
        a.add(x);
        a.add(self.wq.ptr);
        a.add(self.scale.ptr);
        a.add(out_bf16);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(self.vocab)));
        try cuda.launch.launch(self.draft_logits_fn, .{ .grid = .{ .x = lh.scan_grid }, .block = .{ .x = lh.scan_block }, .shared = lh.draftSmem(r32), .pdl = self.pdl }, stream, &a);
    }
};
