//! tf-dsv41-tap-dump MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --rows FILE --out DIR
//!   [--start I] [--limit N] [--max-len 4096] [--chunk 128] [tf-dsv41-lanes model flags]:
//! dumps clean target prefill L0..39 taps and post-MoE collapsed pre-norm hidden states (`final_xc`) from rank 0
//! into per-row `row-NNNNNN.safetensors` files for DSpark drafter fine-tuning.
//! Both ranks run the same prompts in lockstep (TP2); a row whose file already exists on rank 0 or whose length
//! exceeds `--max-len` is skipped on every rank.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");

const tap_dump = dsv41.tap_dump;

const usage = "usage: tf-dsv41-tap-dump MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --rows FILE --out DIR [--start I] [--limit N] [--max-len 4096] [--chunk 128] [--pool P] [--context C] [--drafts 0|1] [--arena-gib G] [--engram DIR --token-map FILE] [--rdma DEVICES --rdma-kernels FATBIN] [--vision-bias FILE] [--streams S] [--round-rows R]\n";

const Row = struct {
    id: std.json.Value = .null,
    input_ids: []const i64,
    loss_start: i64 = 1,
};

fn getenv(name: [:0]const u8) ?[]const u8 {
    const p = std.c.getenv(name) orelse return null;
    const s = std.mem.span(p);
    return if (s.len > 0) s else null;
}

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
        .drafts = false,
    };
    var rows_file: ?[]const u8 = null;
    var out_dir: ?[]const u8 = null;
    var first: usize = 0;
    var limit: usize = std.math.maxInt(usize);
    var max_len: usize = 4096;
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
        } else if (laneOnly(key)) {
            // Ignored lane-core flags for invocation compatibility.
        } else return error.BadArgument;
    }
    if (ai != args.len) return error.BadArgument;
    if (o.engram_dir == null) o.engram_dir = getenv("TF_DS_ENGRAM");
    if (o.token_map == null) o.token_map = getenv("TF_DS_TOKEN_MAP");
    o.arena_bytes = (arena_gib orelse 0) << 30;
    if (o.world != 2) return error.TapDumpNeedsTp2;
    if (chunk == 0 or chunk % 2 != 0 or chunk > dsv41.model.chunk_rows or max_len == 0) return error.BadArgument;

    var out_buf: [1 << 14]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    const w = &out.interface;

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
    if (max_len > m.ctx_cap) return error.MaxLenOverContext;
    const c = &m.cfg;
    const n_taps = c.dspark_taps.slice().len;
    if (n_taps == 0) return error.NoDsparkTaps;
    // Enable tap capture on both ranks so L37..39 issue identical kernels across TP2.
    m.force_taps = true;
    try w.print("{{\"rank\": {d}, \"loaded_s\": {d:.1}, \"rows\": {d}, \"from\": {d}, \"to\": {d}, \"chunk\": {d}, \"max_len\": {d}, \"taps\": {d}, \"arena_used\": {d}}}\n", .{ o.rank, seconds(t0, io), lines.items.len, first, end, chunk, max_len, n_taps, m.arena.used });
    try w.flush();

    var cap: ?tap_dump.Capture = null;
    defer if (cap) |*x| x.deinit();
    if (o.rank == 0) {
        cap = try tap_dump.Capture.init(gpa, ctx.d, max_len, chunk, c.hidden, n_taps);
        m.tap_dump = &cap.?;
    }
    defer m.tap_dump = null;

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
        const s_len = ids.len;
        var dg: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &dg, .{});
        var name_buf: [64]u8 = undefined;
        const name = try tap_dump.rowName(&name_buf, ri);
        var go = s_len >= 1 and s_len <= max_len;
        if (go) if (out_d) |d| {
            if (d.access(io, name, .{})) |_| {
                go = false;
            } else |_| {}
        };
        const mine = [4]f32{
            @floatFromInt(@intFromBool(go)),
            @floatFromInt(s_len),
            @floatFromInt(std.mem.readInt(u16, dg[0..2], .little)),
            @floatFromInt(std.mem.readInt(u16, dg[2..4], .little)),
        };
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
                try w.print("[tap-dump] row {d}/{d} S={d} skip ({s})\n", .{ ri + 1, end, s_len, if (s_len < 1 or s_len > max_len) "length" else "exists" });
                try w.flush();
            }
            continue;
        }
        const r0 = std.Io.Timestamp.now(io, .awake);
        if (cap) |*x| x.reset();
        m.joinAhead();
        try m.fillBegin(0, 0);
        m.fill_seq = ids;
        defer {
            m.joinAhead();
            m.fill_seq = &.{};
        }
        m.next_rows = chunk;
        var start: usize = 0;
        while (start < s_len) {
            const n = @min(chunk, s_len - start);
            _ = try m.fillChunk(ids[0 .. start + n], start, n, 0);
            start += n;
        }
        try m.stream.synchronize();
        if (o.rank != 0) {
            made += 1;
            continue;
        }
        const x = &cap.?;
        if (!x.complete(s_len)) return error.DumpIncomplete;
        if (row.loss_start < 0 or row.loss_start > std.math.maxInt(i32)) return error.BadLossStart;
        const loss_start = [1]i32{@intCast(row.loss_start)};
        var shapes: [4][3]usize = undefined;
        var ts: [4]tap_dump.Tensor = undefined;
        const tensors = try tap_dump.rowTensors(x, ids, &loss_start, &shapes, &ts);
        var id_buf: std.Io.Writer.Allocating = .init(ra);
        try std.json.Stringify.value(row.id, .{}, &id_buf.writer);
        var meta_buf: [2][32]u8 = undefined;
        const meta = [_][2][]const u8{
            .{ "format", "tf-dsv41-tap-dump-v1" },
            .{ "id", id_buf.written() },
            .{ "row", try std.fmt.bufPrint(&meta_buf[0], "{d}", .{ri}) },
            .{ "chunk", try std.fmt.bufPrint(&meta_buf[1], "{d}", .{chunk}) },
        };
        try tap_dump.writeFile(gpa, io, out_d.?, name, tensors, &meta);
        made += 1;
        const ms = @as(f64, @floatFromInt(r0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        try w.print("[tap-dump] row {d}/{d} S={d} ms={d:.0} file={s}\n", .{ ri + 1, end, s_len, ms, name });
        try w.flush();
    }
    try w.print("{{\"rank\": {d}, \"made\": {d}, \"skipped\": {d}, \"seconds\": {d:.1}}}\n", .{ o.rank, made, skipped, seconds(started, io) });
    try w.flush();
    return 0;
}

fn seconds(t: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(t.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

fn laneOnly(key: []const u8) bool {
    for ([_][]const u8{ "--requests", "--parallel", "--serial", "--fix-k", "--profile", "--logits-sha" }) |f| if (std.mem.eql(u8, key, f)) return true;
    return false;
}
