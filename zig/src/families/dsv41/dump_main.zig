//! tf-dsv41-dump MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --rows FILE --out DIR [--start I] [--limit N]
//!   [--max-len S] [--chunk R] [tf-dsv41-lanes' model flags] [--loop-adapter DIR --loop-depth 2 --loop-mode full ...]:
//! the Loop Adapter v2 training rows of a JSONL file (one {"id", "input_ids", "loss_start", "ce_weight"} a line), one
//! row-NNNNNN.safetensors a row on rank 0 (dump.zig names its tensors; train_loop_v2.py load_rows reads them).
//! Every rank reads the same FILE and runs the same prompt passes in step (TP2: rank 1 beside rank 0, no lane core):
//! a row's S = len(input_ids) - 1 tokens from position 0 of slot 0 in chunks of R (128: inside the loop's 144-row
//! scratch) with no bounded replay, so every position runs through L20-39 (and the loop's passes with
//! TF_DS_LOOP_ADAPTER). Before each row the ranks all-gather (go, S, the ids' sha256) and stop on a difference: a row
//! whose file exists on rank 0 (a resumed run) or longer than --max-len is skipped on every rank.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");

const dump = dsv41.dump;

const usage = "usage: tf-dsv41-dump MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --rows FILE --out DIR [--start I] [--limit N] [--max-len S] [--chunk R] [--pool P] [--context C] [--drafts 0|1] [--arena-gib G] [--engram DIR --token-map FILE] [--rdma DEVICES --rdma-kernels FATBIN] [--streams S] [--round-rows R] [--loop-adapter DIR [--loop-depth T] [--loop-mode full] [--loop-cd-omega X] [--loop-cd-ref prev|first] [--loop-scale S]]\n";

const Row = struct {
    id: std.json.Value = .null,
    input_ids: []const i64,
    loss_start: i64 = 0,
    ce_weight: f64 = 1,
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 8) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var o: dsv41.model.Options = .{
        .model_dir = args[1],
        .cache_dir = args[2],
        .rank = try std.fmt.parseInt(u32, args[3], 10),
        .world = try std.fmt.parseInt(u32, args[4], 10),
        .master = try dsv41.link.parseIp(args[5]),
        .port = try std.fmt.parseInt(u16, args[6], 10),
        .kit_dir = args[7],
        .drafts = false, // (the drafter reads nothing a row needs)
    };
    var loop_txt: [6]?[]const u8 = undefined; // adapter, depth, mode, omega, ref, scale (TF_DS_LOOP_*, then the flags)
    for (&loop_txt, [_][:0]const u8{ "TF_DS_LOOP_ADAPTER", "TF_DS_LOOP_DEPTH", "TF_DS_LOOP_MODE", "TF_DS_LOOP_CD_OMEGA", "TF_DS_LOOP_CD_REF", "TF_DS_LOOP_SCALE" }) |*t, name|
        t.* = if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    var rows_file: ?[]const u8 = null;
    var out_dir: ?[]const u8 = null;
    var first: usize = 0;
    var limit: usize = std.math.maxInt(usize);
    var max_len: usize = 6144;
    var chunk: usize = 128;
    var arena_gib: ?usize = null;
    var ai: usize = 8;
    while (ai + 1 < args.len) : (ai += 2) {
        const key = args[ai];
        const val = args[ai + 1];
        if (std.mem.eql(u8, key, "--rows")) {
            rows_file = val;
        } else if (std.mem.eql(u8, key, "--out")) {
            out_dir = val;
        } else if (std.mem.eql(u8, key, "--start")) {
            first = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--limit")) {
            limit = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--max-len")) {
            max_len = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--chunk")) {
            chunk = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--round-rows")) {
            o.round_rows = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--round-ms")) {
            o.round_ms = try dsv41.lanes.parseMs(a, val);
        } else if (std.mem.eql(u8, key, "--streams")) {
            o.streams = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--pool")) {
            o.pool = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--context")) {
            o.context = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--drafts")) {
            o.drafts = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--arena-gib")) {
            arena_gib = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--aio")) {
            o.engram_aio = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--prefetch")) {
            o.prefetch = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--side")) {
            o.side = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--graphs")) {
            o.graphs = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--graph-cap")) {
            o.graph_cap = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--rdma")) {
            o.rdma_devices = val;
        } else if (std.mem.eql(u8, key, "--rdma-kernels")) {
            o.rdma_kernels = val;
        } else if (std.mem.eql(u8, key, "--engram")) {
            o.engram_dir = val;
        } else if (std.mem.eql(u8, key, "--token-map")) {
            o.token_map = val;
        } else if (std.mem.eql(u8, key, "--vision-bias")) {
            o.vision_bias = val;
        } else if (loopFlag(key)) |i| {
            loop_txt[i] = val;
        } else if (laneOnly(key)) {
            // tf-dsv41-lanes' lane-core flags: no lane core here
        } else return error.BadArgument;
    }
    if (ai != args.len) return error.BadArgument;
    o.loop = try loopSettings(loop_txt);
    o.arena_bytes = (arena_gib orelse 0) << 30;
    if (o.world != 2) return error.DumpNeedsTp2; // (the 2D split's prompt passes are not hooked)
    if (chunk == 0 or chunk > dsv41.model.chunk_rows or max_len == 0) return error.BadArgument;
    // the loop's passes: pass 0 and its last (R5-A: depth 2, full), or none
    var last_pass: usize = 0;
    if (o.loop) |ls| {
        if (ls.mode != .full or ls.depth < 2) return error.DumpLoopNeedsFullDepth2;
        last_pass = ls.depth - 1;
    }

    var out_buf: [1 << 14]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    const w = &out.interface;

    // the rows (every rank the same file): its non-empty lines
    const text = try std.Io.Dir.cwd().readFileAlloc(io, rows_file orelse return error.NoRows, a, .limited(1 << 34));
    var lines: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |ln| {
        const t = std.mem.trim(u8, ln, " \t\r");
        if (t.len > 0) try lines.append(a, t);
    }
    const end = first + @min(limit, lines.items.len -| first);
    var out_d: ?std.Io.Dir = null;
    defer if (out_d) |*d| d.close(io);
    if (o.rank == 0) {
        const p = out_dir orelse return error.NoOut;
        try std.Io.Dir.cwd().createDirPath(io, p);
        out_d = try std.Io.Dir.cwd().openDir(io, p, .{});
    }

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const t0 = std.Io.Timestamp.now(io, .awake);
    const m = try dsv41.model.Model.open(gpa, io, &ctx, o);
    defer m.close();
    if (m.ch.loop) |ls| if (chunk > ls.rows) return error.DumpChunkOverLoopRows;
    try w.print("{{\"rank\": {d}, \"loaded_s\": {d:.1}, \"rows\": {d}, \"from\": {d}, \"to\": {d}, \"chunk\": {d}, \"max_len\": {d}, \"loop_last_pass\": {d}, \"arena_used\": {d}}}\n", .{ o.rank, seconds(t0, io), lines.items.len, first, end, chunk, max_len, last_pass, m.arena.used });
    try w.flush();

    // rank 0's capture (rank 1: none, the same passes)
    const c = &m.cfg;
    var cap: ?dump.Capture = null;
    defer if (cap) |*x| x.deinit();
    var post: ?cuda.DeviceBuffer = null;
    defer if (post) |*b| b.free();
    if (o.rank == 0) {
        cap = try dump.Capture.init(gpa, max_len, c.hidden, c.hc, c.head_dim, c.index_head_dim, last_pass);
        post = try cuda.DeviceBuffer.alloc(ctx.d, chunk * c.hc * c.hidden * 2);
        cap.?.post = post.?.ptr;
        cap.?.post_rows = chunk;
        m.dump = &cap.?;
    }
    defer m.dump = null;
    // the step's words (f32: go, S, two 16-bit pieces of the ids' sha256) and every rank's
    var sync_buf = try cuda.DeviceBuffer.alloc(ctx.d, 4 * 4 * (1 + o.world));
    defer sync_buf.free();
    var gathered: [4 * 4]f32 = undefined;

    var made: usize = 0;
    var skipped: usize = 0;
    const started = std.Io.Timestamp.now(io, .awake);
    var row_arena = std.heap.ArenaAllocator.init(gpa);
    defer row_arena.deinit();
    for (first..end) |ri| {
        _ = row_arena.reset(.retain_capacity);
        const ra = row_arena.allocator();
        const row = try std.json.parseFromSliceLeaky(Row, ra, lines.items[ri], .{ .ignore_unknown_fields = true });
        const ids = try ra.alloc(i32, row.input_ids.len);
        for (ids, row.input_ids) |*d, s| d.* = std.math.cast(i32, s) orelse return error.BadTokenId;
        const s_len = ids.len -| 1;
        var dg: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &dg, .{});
        var name_buf: [64]u8 = undefined;
        const name = try dump.rowName(&name_buf, ri);
        var go = s_len >= 1 and s_len <= max_len;
        if (go) if (out_d) |d| {
            if (d.access(io, name, .{})) |_| {
                go = false; // a resumed run: the row is made
            } else |_| {}
        };
        // every rank's words; rank 0's go for all, the rest must agree on the row
        const mine = [4]f32{ @floatFromInt(@intFromBool(go)), @floatFromInt(s_len), @floatFromInt(std.mem.readInt(u16, dg[0..2], .little)), @floatFromInt(std.mem.readInt(u16, dg[2..4], .little)) };
        try driver.check(driver.api.cuMemcpyHtoDAsync_v2(sync_buf.ptr, &mine, 16, m.stream.handle), "cuMemcpyHtoDAsync");
        try m.comm.allGather(sync_buf.ptr, sync_buf.ptr + 16, 4, .f32, m.stream);
        try driver.check(driver.api.cuMemcpyDtoHAsync_v2(&gathered, sync_buf.ptr + 16, 16 * o.world, m.stream.handle), "cuMemcpyDtoHAsync");
        try m.stream.synchronize();
        for (1..o.world) |r| if (!std.mem.eql(f32, gathered[r * 4 + 1 ..][0..3], gathered[1..4])) {
            try w.print("{{\"rank\": {d}, \"row\": {d}, \"error\": \"RowMismatch\", \"rank0\": [{d}, {d}, {d}], \"rank{d}\": [{d}, {d}, {d}]}}\n", .{ o.rank, ri, gathered[1], gathered[2], gathered[3], r, gathered[r * 4 + 1], gathered[r * 4 + 2], gathered[r * 4 + 3] });
            try w.flush();
            return error.RowMismatch;
        };
        if (gathered[0] == 0) {
            skipped += 1;
            if (o.rank == 0) {
                try w.print("[dump] row {d}/{d} S={d} skip ({s})\n", .{ ri + 1, end, s_len, if (s_len < 1 or s_len > max_len) "length" else "exists" });
                try w.flush();
            }
            continue;
        }
        const r0 = std.Io.Timestamp.now(io, .awake);
        // the prompt pass: slot 0 from position 0, chunk by chunk, no replay
        const seq = ids[0..s_len];
        if (cap) |*x| x.reset();
        m.joinAhead();
        try m.fillBegin(0, 0);
        m.fill_seq = seq;
        defer {
            m.joinAhead();
            m.fill_seq = &.{};
        }
        m.next_rows = chunk; // (the Engram read-ahead's next chunk)
        var start: usize = 0;
        while (start < s_len) {
            const n = @min(chunk, s_len - start);
            _ = try m.fillChunk(seq[0 .. start + n], start, n, 0);
            start += n;
        }
        try m.stream.synchronize();
        if (o.rank != 0) {
            made += 1;
            continue;
        }
        const x = &cap.?;
        if (!x.complete(s_len)) return error.DumpIncomplete;
        // L20's rows as the FP4 cache returns them (fp4_store's formats), checked against the cache's own bytes
        const kv = try ra.alloc(u16, s_len * c.head_dim);
        const ik = try ra.alloc(u16, s_len * c.index_head_dim);
        @memcpy(std.mem.sliceAsBytes(kv), try x.rows(.kv, s_len));
        @memcpy(std.mem.sliceAsBytes(ik), try x.rows(.ik, s_len));
        dump.fakeQuant(.e4m3_b16, kv);
        dump.fakeQuant(.e8m0_b32, ik);
        const kv_eq = try cacheCheck(ra, m, .e4m3_b16, m.view.comp_codes[x.kv_layer], m.view.comp_scales[x.kv_layer], c.head_dim, kv);
        const ik_eq = try cacheCheck(ra, m, .e8m0_b32, m.view.idx_codes[x.kv_layer], m.view.idx_scales[x.kv_layer], c.index_head_dim, ik);
        const loss_start = [1]i32{std.math.cast(i32, row.loss_start) orelse return error.BadLossStart};
        const ce = [1]i32{@intFromBool(row.ce_weight > 0)};
        var shapes: [11][3]usize = undefined;
        var ts: [11]dump.Tensor = undefined;
        const tensors = try dump.rowTensors(x, ids, &loss_start, &ce, kv, ik, &shapes, &ts);
        var id_buf: std.Io.Writer.Allocating = .init(ra);
        try std.json.Stringify.value(row.id, .{}, &id_buf.writer);
        var meta_buf: [4][32]u8 = undefined;
        const meta = [_][2][]const u8{
            .{ "format", "tf-dsv41-dump-v1" },
            .{ "id", id_buf.written() },
            .{ "row", try std.fmt.bufPrint(&meta_buf[0], "{d}", .{ri}) },
            .{ "loop", if (loop_txt[0]) |p| p else "none" },
            .{ "loop_last_pass", try std.fmt.bufPrint(&meta_buf[1], "{d}", .{last_pass}) },
            .{ "chunk", try std.fmt.bufPrint(&meta_buf[2], "{d}", .{chunk}) },
            .{ "kv_cache_equal", if (kv_eq and ik_eq) "true" else "false" },
        };
        try dump.writeFile(gpa, io, out_d.?, name, tensors, &meta);
        made += 1;
        const ms = @as(f64, @floatFromInt(r0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        try w.print("[dump] row {d}/{d} S={d} ms={d:.0} kv_cache_equal={} ik_cache_equal={} file={s}\n", .{ ri + 1, end, s_len, ms, kv_eq, ik_eq, name });
        try w.flush();
    }
    try w.print("{{\"rank\": {d}, \"made\": {d}, \"skipped\": {d}, \"seconds\": {d:.1}}}\n", .{ o.rank, made, skipped, seconds(started, io) });
    try w.flush();
    return 0;
}

/// Whether the FP4 cache's rows [0, S) (codes and scales of the slot's view) decode to `want` (bf16 [S, d]).
fn cacheCheck(a: std.mem.Allocator, m: *dsv41.model.Model, k: dump.Fp4, codes: u64, scales: u64, d: usize, want: []const u16) !bool {
    const s = want.len / d;
    const cb = try a.alloc(u8, s * d / 2);
    const sb = try a.alloc(u8, s * d / k.block());
    const got = try a.alloc(u16, want.len);
    const dr = m.ctx.d;
    try dr.check(dr.api.cuMemcpyDtoHAsync_v2(cb.ptr, codes, cb.len, m.stream.handle), "cuMemcpyDtoHAsync");
    try dr.check(dr.api.cuMemcpyDtoHAsync_v2(sb.ptr, scales, sb.len, m.stream.handle), "cuMemcpyDtoHAsync");
    try m.stream.synchronize();
    dump.decodeRows(k, cb, sb, d, got);
    // (+0 and -0 alike: the attention reads the same value)
    for (got, want) |g, x| if (g != x and ((g | x) & 0x7FFF) != 0) return false;
    return true;
}

fn seconds(t: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(t.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

/// tf-dsv41-lanes' flags for its lane core (taken, unused here).
fn laneOnly(key: []const u8) bool {
    for ([_][]const u8{ "--requests", "--parallel", "--serial", "--fix-k", "--profile", "--logits-sha" }) |f| if (std.mem.eql(u8, key, f)) return true;
    return false;
}

/// The --loop-* flag's slot in loop_txt (adapter, depth, mode, omega, ref, scale), null for any other key.
fn loopFlag(key: []const u8) ?usize {
    const flags = [_][]const u8{ "--loop-adapter", "--loop-depth", "--loop-mode", "--loop-cd-omega", "--loop-cd-ref", "--loop-scale" };
    for (flags, 0..) |f, i| if (std.mem.eql(u8, key, f)) return i;
    return null;
}

/// The loop adapter's settings from TF_DS_LOOP_* and the --loop-* flags (null: no adapter, or an empty directory).
fn loopSettings(t: [6]?[]const u8) !?dsv41.loop_adapter.Settings {
    const dir = t[0] orelse return null;
    if (dir.len == 0) return null;
    return try dsv41.loop_adapter.Settings.parse(dir, t[1], t[2], t[3], t[4], t[5]);
}
