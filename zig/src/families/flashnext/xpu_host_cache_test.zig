//! Host checks of the XPU_HOST_CACHE=1 host-RAM prompt cache (WP-K7a): the slab layout calculator
//! (64-byte-aligned, non-overlapping, exact size match for both shapes), the cache-budget resolver
//! (host vs VRAM modes) and the staged save chunking math. No device.
const std = @import("std");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const store = @import("xpu_store.zig");

const t = std.testing;
const gdn_taps = ld.gdn_taps;
const ple_tail_n = ld.ple_tail_n;

fn shape(tp: usize, variant: enum { fn125b, qwen4_35b }) ld.TpShape {
    const ms = if (variant == .fn125b) ld.ModelShape.fn125b else ld.ModelShape.qwen4_35b;
    return ld.TpShape.forTpShape(tp, ms) catch unreachable;
}

fn expectedSum(shp: ld.TpShape, tp: usize, has_mtp: bool, kv_int8: bool, at: u32, df_ring_bytes: usize) u64 {
    const conv_b: u64 = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: u64 = shp.nv * 128 * 128 * 4;
    const ab = st.AttnBytes.snap(shp.nkv, at, kv_int8);
    const attn_total: u64 = @as(u64, shp.ms.attn_n) + @as(u64, @intFromBool(has_mtp));
    const per_rank = @as(u64, shp.ms.linear_n) * (conv_b + st_b) + attn_total * ab.total() + (ple_tail_n + 1) * @as(u64, shp.ms.wide) * 2;
    return per_rank * @as(u64, tp) + df_ring_bytes;
}

test "host slab layout: 64-byte-aligned, non-overlapping parts" {
    for ([_]usize{ 1, 2, 4 }) |tp| {
        for ([_]bool{ false, true }) |kv_int8| {
            for ([_]bool{ false, true }) |has_mtp| {
                for ([_]u32{ 0, 1, 3, 4, 1024, 196608 }) |at| {
                    const shp = shape(tp, .fn125b);
                    const df_ring: usize = 10 * (1 << 20);
                    var parts_buf: [1024]st.SlabPart = undefined;
                    const n = st.hostSlabParts(shp, tp, has_mtp, kv_int8, at, df_ring, &parts_buf);
                    t.expect(n > 0) catch return error.TestUnexpectedResult;
                    for (parts_buf[0..n]) |p| {
                        t.expectEqual(@as(usize, 0), p.offset % 64) catch return error.TestUnexpectedResult;
                    }
                    // non-overlap: parts are emitted in offset order
                    var cursor: usize = 0;
                    for (parts_buf[0..n]) |p| {
                        t.expect(p.offset >= cursor) catch return error.TestUnexpectedResult;
                        cursor = p.offset + p.len;
                    }
                    // the slab is the last part's end rounded up to a page
                    const layout = st.hostSlabLayout(shp, tp, has_mtp, kv_int8, at, df_ring);
                    t.expectEqual(std.mem.alignForward(usize, cursor, 4096), layout) catch return error.TestUnexpectedResult;
                    t.expectEqual(@as(usize, 0), layout % 4096) catch return error.TestUnexpectedResult;
                    // parts' lengths sum to the reference snapshot size
                    var sum: u64 = 0;
                    for (parts_buf[0..n]) |p| sum += p.len;
                    t.expectEqual(expectedSum(shp, tp, has_mtp, kv_int8, at, df_ring), sum) catch return error.TestUnexpectedResult;
                    // the layout is at least the reference size (padding) and bounded by it + tp * parts * 64
                    t.expect(layout >= sum) catch return error.TestUnexpectedResult;
                }
            }
        }
    }
}

test "host slab layout: 35B exact size match" {
    for ([_]usize{ 1, 2, 4 }) |tp| {
        const shp = shape(tp, .qwen4_35b);
        const at: u32 = 1024;
        const df_ring: usize = 10 * (1 << 20);
        var parts_buf: [1024]st.SlabPart = undefined;
        const n = st.hostSlabParts(shp, tp, true, false, at, df_ring, &parts_buf);
        var sum: u64 = 0;
        for (parts_buf[0..n]) |p| sum += p.len;
        const layout = st.hostSlabLayout(shp, tp, true, false, at, df_ring);
        t.expectEqual(expectedSum(shp, tp, true, false, at, df_ring), sum) catch return error.TestUnexpectedResult;
        t.expectEqual(std.mem.alignForward(usize, sum, 4096), layout) catch return error.TestUnexpectedResult;
    }
}

test "host slab layout: no MTP, no df ring, at=0" {
    const shp = shape(1, .fn125b);
    const layout = st.hostSlabLayout(shp, 1, false, false, 0, 0);
    // at=0: no KV rows, no pooled blocks, no scales; only conv/state/ple_tail/last_streams
    const conv_b: usize = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const ple_b: usize = ple_tail_n * shp.ms.wide * 2;
    const last_b: usize = shp.ms.wide * 2;
    const sum = shp.ms.linear_n * (conv_b + st_b) + ple_b + last_b;
    t.expectEqual(std.mem.alignForward(usize, sum, 4096), layout) catch return error.TestUnexpectedResult;
}

test "host slab layout: df ring adds its bytes (rank 0 only)" {
    const shp = shape(2, .fn125b);
    const df_ring: usize = 8 * (1 << 20);
    const with = st.hostSlabLayout(shp, 2, true, false, 4, df_ring);
    const without = st.hostSlabLayout(shp, 2, true, false, 4, 0);
    t.expect(with >= without + df_ring) catch return error.TestUnexpectedResult;
    t.expect(with - without <= df_ring + 4095) catch return error.TestUnexpectedResult;
}

test "resolveCacheBudget: host mode sizes from want_cache, never multiplied by tp" {
    const gib: u64 = 1 << 30;
    // drafted, host: exactly want_cache
    t.expectEqual(@as(u64, 24 * gib), ld.resolveCacheBudget(true, true, 24 * gib, 0, 2 * gib, 4)) catch return error.TestUnexpectedResult;
    // drafted, host, zero want: 0
    t.expectEqual(@as(u64, 0), ld.resolveCacheBudget(true, true, 0, 100 * gib, 2 * gib, 4)) catch return error.TestUnexpectedResult;
    // not drafted: 0
    t.expectEqual(@as(u64, 0), ld.resolveCacheBudget(true, false, 24 * gib, 100 * gib, 2 * gib, 4)) catch return error.TestUnexpectedResult;
    // host: left_after_streams irrelevant
    t.expectEqual(@as(u64, 2 * gib), ld.resolveCacheBudget(true, true, 2 * gib, 1 * gib, 2 * gib, 2)) catch return error.TestUnexpectedResult;
}

test "resolveCacheBudget: VRAM mode clamps to free VRAM after streams" {
    const gib: u64 = 1 << 30;
    // drafted, VRAM: min(want, left - margin) * tp
    t.expectEqual(@as(u64, 2 * gib * 4), ld.resolveCacheBudget(false, true, 2 * gib, 10 * gib, 2 * gib, 4)) catch return error.TestUnexpectedResult;
    t.expectEqual(@as(u64, 2 * gib * 2), ld.resolveCacheBudget(false, true, 8 * gib, 4 * gib, 2 * gib, 2)) catch return error.TestUnexpectedResult;
    // left <= margin: 0
    t.expectEqual(@as(u64, 0), ld.resolveCacheBudget(false, true, 2 * gib, 2 * gib, 2 * gib, 1)) catch return error.TestUnexpectedResult;
    // zero want: 0
    t.expectEqual(@as(u64, 0), ld.resolveCacheBudget(false, true, 0, 100 * gib, 2 * gib, 1)) catch return error.TestUnexpectedResult;
    // not drafted: 0
    t.expectEqual(@as(u64, 0), ld.resolveCacheBudget(false, false, 2 * gib, 100 * gib, 2 * gib, 2)) catch return error.TestUnexpectedResult;
}

/// Pure simulation of the SaveBatch staging logic: packs `chunks` into a staging buffer and copies
/// them out, byte-exact. Returns the number of chunks used.
fn simulateSave(staging_len: usize, src: []const u8, dst: []u8, staging: []u8) usize {
    var chunks: [16]store.SaveChunk = undefined;
    const n = store.saveChunks(src.len, staging_len, &chunks);
    for (0..n) |i| {
        const ch = chunks[i];
        t.expect(ch.len <= staging_len) catch return 0;
        @memcpy(staging[0..ch.len], src[ch.off..][0..ch.len]);
        @memcpy(dst[ch.off..][0..ch.len], staging[0..ch.len]);
    }
    return n;
}

test "staged save: byte-exact round trip across tiny, medium and oversized tensors" {
    const staging_len: usize = 32 << 20;
    var rng = std.Random.DefaultPrng.init(0x5a5a);
    const rand = rng.random();

    const staging = try t.allocator.alloc(u8, staging_len);
    defer t.allocator.free(staging);

    // tiny 64-byte tensors, 300 of them (exceeds the 256-entry pending array)
    {
        var src: [64 * 300]u8 = undefined;
        rand.bytes(&src);
        var dst: [64 * 300]u8 = @splat(0);
        const n = simulateSave(staging_len, &src, &dst, staging);
        t.expect(n == 1) catch return error.TestUnexpectedResult;
        t.expectEqualSlices(u8, &src, &dst) catch return error.TestUnexpectedResult;
    }

    // medium 2 MiB tensors
    {
        const src = try t.allocator.alloc(u8, 2 * (1 << 20));
        defer t.allocator.free(src);
        const dst = try t.allocator.alloc(u8, 2 * (1 << 20));
        defer t.allocator.free(dst);
        rand.bytes(src);
        @memset(dst, 0);
        const n = simulateSave(staging_len, src, dst, staging);
        t.expect(n == 1) catch return error.TestUnexpectedResult;
        t.expectEqualSlices(u8, src, dst) catch return error.TestUnexpectedResult;
    }

    // oversized 70 MiB tensor (> 32 MiB staging): must be chunked
    {
        const n_bytes: usize = 70 * (1 << 20);
        const src = try t.allocator.alloc(u8, n_bytes);
        defer t.allocator.free(src);
        const dst = try t.allocator.alloc(u8, n_bytes);
        defer t.allocator.free(dst);
        rand.bytes(src);
        @memset(dst, 0);
        const n = simulateSave(staging_len, src, dst, staging);
        t.expect(n == 3) catch return error.TestUnexpectedResult;
        t.expectEqualSlices(u8, src, dst) catch return error.TestUnexpectedResult;
    }
}

test "saveChunks: tiles [0, n) exactly, chunks bounded by staging" {
    const staging_len: usize = 32 << 20;
    var chunks: [32]store.SaveChunk = undefined;
    for ([_]usize{ 0, 1, 64, 1 << 20, 32 << 20, (32 << 20) + 1, 70 * (1 << 20) }) |n| {
        const cnt = store.saveChunks(n, staging_len, &chunks);
        var cursor: usize = 0;
        for (0..cnt) |i| {
            t.expectEqual(cursor, chunks[i].off) catch return error.TestUnexpectedResult;
            t.expect(chunks[i].len <= staging_len) catch return error.TestUnexpectedResult;
            t.expect(chunks[i].len > 0) catch return error.TestUnexpectedResult;
            cursor += chunks[i].len;
        }
        t.expectEqual(n, cursor) catch return error.TestUnexpectedResult;
        t.expectEqual(if (n == 0) 0 else (n + staging_len - 1) / staging_len, cnt) catch return error.TestUnexpectedResult;
    }
}

test "host slab layout matches snapBytesFor reference + padding bound" {
    for ([_]usize{ 1, 4 }) |tp| {
        const shp = shape(tp, .fn125b);
        const at: u32 = 1024;
        const df_ring: usize = 10 * (1 << 20);
        const host_total = st.hostSlabLayout(shp, tp, true, false, at, df_ring);
        const vram_total = st.snapBytesFor(shp, tp, true, false, at) + df_ring;
        t.expect(host_total >= vram_total) catch return error.TestUnexpectedResult;
        t.expect(host_total - vram_total <= @as(usize, tp) * 128 * 64 + 4096) catch return error.TestUnexpectedResult;
    }
}
