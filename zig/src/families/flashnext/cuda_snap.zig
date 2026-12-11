const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next prompt states for the shared prompt cache.

        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
        const pages = @import("cuda_pages.zig").NS(S);
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const host_cache = @import("cuda_host_cache.zig");

        const index_row = wt.index_dim * 2;
        const tail_bytes = wt.ple_tail_n * wt.wide * 2;
        /// The MTP head's cache: its own layer, whole on every rank.
        const head_heads: Heads = .full;

        /// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
        pub const ladder = .{ .tokens = 8192, .most = 4 };

        /// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
        pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

        /// One attention cache's first `at` key, value and indexer-key rows at heads `h` and the FP8 flag the shapes hold.
        fn attnBytes(at: usize, h: Heads, kv8: bool) usize {
            return at * (2 * sizes.kvRowBytes(h, kv8) + index_row) + at / wt.index_ratio * index_row;
        }

        /// Device bytes a state at the model's heads after `at` tokens takes.
        pub fn bytes(at: usize, head: bool, h: Heads) usize {
            return bytesOfMode(at, head, h, no_extra, false);
        }

        /// Device bytes a state at the model's heads after `at` tokens takes, `kv8` the FP8 layout.
        pub fn bytesMode(at: usize, head: bool, h: Heads, kv8: bool) usize {
            return bytesOfMode(at, head, h, no_extra, kv8);
        }

        /// --loop-adapter's extra DeltaNet and attention slots a sequence holds past linear_n and attn_n (Loop.slots).
        pub const Extra = [2]usize;
        pub const no_extra: Extra = .{ 0, 0 };

        /// Slots `seq` holds past model layers: extra passes states and caches (none without adapter).
        pub fn extraOf(seq: *const prompt.Seq) Extra {
            return .{ seq.conv.len -| wt.linear_n, seq.kc.len -| wt.attn_n };
        }

        /// `bytes` with `x` extra slots: DeltaNet conv window + state, attention rows.
        pub fn bytesOf(at: usize, head: bool, h: Heads, x: Extra) usize {
            return bytesOfMode(at, head, h, x, false);
        }

        /// `bytesOf` with the FP8 KV layout (`kv8`).
        pub fn bytesOfMode(at: usize, head: bool, h: Heads, x: Extra, kv8: bool) usize {
            const own = (wt.linear_n + x[0]) * (sizes.convBytes(h) + sizes.stateBytes(h)) + (wt.attn_n + x[1]) * attnBytes(at, h, kv8) + tail_bytes;
            return own + if (head) attnBytes(at, head_heads, kv8) else 0;
        }

        /// One kept state; `head`: it holds the MTP head's cache over the same rows, which a drafting stream needs.
        pub const Snap = struct {
            rank_id: u64 = 0,
            buf: cuda.DeviceBuffer,
            at: usize,
            history: [2]i64,
            head: bool,
            /// The model's heads its pieces hold (the saved sequence's): a sequence of other heads cannot take it.
            heads: Heads = .full,
            /// The FP8 E4M3 layout the saved states hold (the FP8 snapshot refuses the bf16 shape).
            kv8: bool = false,
            /// Extra pass slots past model layers (--loop-adapter): matching sequence only; no disk.
            extra: Extra = no_extra,
            /// External DFlash2 sliding-window K/V rings saved at `at` (null when DFlash2 is inactive).
            dflash_buf: ?cuda.DeviceBuffer = null,
            dflash_from: u64 = 0,
            dflash_end: u64 = 0,
            /// Pre-allocated pinned host-RAM slabs (WP-2A2); null when `buf` lives in GPU VRAM.
            host: ?host_cache.HostBuf = null,
            /// True when `host` carries the DFlash2 K/V rings in its mutable prefix.
            host_dflash: bool = false,
            /// Bytes occupied by DFlash2 K/V rings inside `host` (0 unless `host_dflash`).
            host_dflash_bytes: usize = 0,
        };

        /// Where a kept state's pieces sit in its buffer (move's order).
        pub const layout = struct {
            const conv_bytes = sizes.convBytes(.full);
            const state_bytes = sizes.stateBytes(.full);
            /// A linear layer's conv window and the n-gram tail, in bytes.
            pub const conv_size = conv_bytes;
            pub const tail_size = tail_bytes;
            /// Linear layer li's conv window.
            pub fn conv(li: usize) u64 {
                return li * conv_bytes;
            }
            /// Linear layer li's DeltaNet state.
            pub fn state(li: usize) u64 {
                return wt.linear_n * conv_bytes + li * state_bytes;
            }
            /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
            pub fn tail(n: usize) u64 {
                return tailMode(n, false);
            }
            /// The n-gram tail of a state after `n` tokens, `kv8` the FP8 KV layout.
            pub fn tailMode(n: usize, kv8: bool) u64 {
                return wt.linear_n * (conv_bytes + state_bytes) + wt.attn_n * attnBytes(n, .full, kv8);
            }
        };

        const Way = enum { save, restore, rows };

        /// A piece `move` copies: `layers` buffers of `n` bytes.
        pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };

        /// `move`'s pieces in order at `at` and the model's heads.
        pub const Order = struct { p: [11]Piece, len: usize };

        pub fn order(at: usize, head: bool, h: Heads) Order {
            return orderOfMode(at, head, h, no_extra, false);
        }

        pub fn orderMode(at: usize, head: bool, h: Heads, kv8: bool) Order {
            return orderOfMode(at, head, h, no_extra, kv8);
        }

        /// `order` with `x` extra slots, each after its kind's own layers in slice order (the same bytes at none).
        pub fn orderOf(at: usize, head: bool, h: Heads, x: Extra) Order {
            return orderOfMode(at, head, h, x, false);
        }

        /// `orderOf` with the FP8 KV layout (`kv8`).
        pub fn orderOfMode(at: usize, head: bool, h: Heads, x: Extra, kv8: bool) Order {
            var o: [11]Piece = undefined;
            o[0] = .{ .layers = wt.linear_n + x[0], .n = sizes.convBytes(h) };
            o[1] = .{ .layers = wt.linear_n + x[0], .n = sizes.stateBytes(h) };
            o[2..6].* = attnOrder(wt.attn_n + x[1], at, h, kv8);
            o[6] = .{ .layers = 1, .n = tail_bytes };
            if (head) o[7..11].* = attnOrder(1, at, head_heads, kv8);
            return .{ .p = o, .len = if (head) 11 else 7 };
        }

        /// An attention cache's pieces for `at` rows: complete pooled blocks only.
        fn attnOrder(layers: usize, at: usize, h: Heads, kv8: bool) [4]Piece {
            const kv_row = sizes.kvRowBytes(h, kv8);
            return .{
                .{ .layers = layers, .n = at * kv_row, .row = kv_row },
                .{ .layers = layers, .n = at * kv_row, .row = kv_row },
                .{ .layers = layers, .n = at * index_row, .row = index_row },
                .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
            };
        }

        const W = @import("core").state_walk.Device;
        const max_passes = @import("loop_adapter.zig").max_passes;

        /// A state's parts at most: every layer of the 11 pieces `order` names, each model layer once a pass at most.
        const max_parts = max_passes * (2 * wt.linear_n + 4 * wt.attn_n) + 1 + 4;

        /// The sequence's pieces (the head's too, with `d`) as walk parts in `orderOf`'s order, `of[k]` part k's piece.
        fn parts(seq: *prompt.Seq, d: ?*Draft, at: usize, out: *[max_parts]W.Part, of: *[max_parts]u8) ![]const W.Part {
            const x = extraOf(seq);
            // the extra passes' caches are contiguous slices only (paging is refused beside the adapter)
            if (x[1] != 0 and seq.paged != null) return error.SnapShape;
            const o = orderOfMode(at, d != null, seq.heads, x, seq.kv8);
            var bufs: [11][]cuda.DeviceBuffer = undefined;
            bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
            if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
            var n: usize = 0;
            for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
                if (layers.len != p.layers) return error.SnapShape;
                for (layers, 0..) |b, layer| {
                    if (p.n == 0) continue;
                    if (n == out.len) return error.SnapShape;
                    of[n] = @intCast(pi);
                    // the model's caches on the stream's pages; the head's too in a pool lane
                    const head = pi >= 7 and d != null and d.?.pg.pt != 0;
                    if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                        const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                        const row = pages.rowBytesMode(part, seq.kv8);
                        if (row != p.row) return error.SnapShape;
                        const span = pages.rows(part, pg.tokens) * row;
                        const live = pg.at(if (head) wt.attn_n else layer, part);
                        out[n] = .{ .live = live, .len = p.n, .span = span, .page = pages.pageBytesOfMode(pg.tokens, pg.layers, seq.kv8) };
                        n += 1;
                        continue;
                    };
                    out[n] = .{ .live = b.ptr, .len = p.n };
                    n += 1;
                }
            }
            return out[0..n];
        }

        /// Whether `.rows` passes over piece `pi`: the DeltaNet conv windows and states and the n-gram tail.
        fn notRows(pi: u8) bool {
            return pi < 2 or pi == 6;
        }

        /// The parts to or from the buffer at `base` on `stream`.
        fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, base: u64, at: usize, way: Way) !void {
            var store: [max_parts]W.Part = undefined;
            var of: [max_parts]u8 = undefined;
            const ps = try parts(seq, d, at, &store, &of);
            std.debug.assert(W.total(ps) == bytesOfMode(at, d != null, seq.heads, extraOf(seq), seq.kv8));
            const ids: []const u32 = if (seq.paged) |*pg| pg.ids else &.{};
            const c: Copy = .{ .s = stream, .out = way != .restore };
            if (way != .rows) return W.each(ps, ids, .{ .base = base }, c, Copy.run);
            var off: u64 = 0;
            for (ps, of[0..ps.len]) |p, pi| {
                if (!notRows(pi)) try W.each((&p)[0..1], ids, .{ .base = base + off }, c, Copy.run);
                off += p.len;
            }
        }

        /// The walk's hook: `out` copies live to kept (save, rows), else kept to live (restore).
        const Copy = struct {
            s: cuda.Stream,
            out: bool,
            fn run(c: Copy, live: u64, kept: u64, n: usize) anyerror!void {
                const dst, const src = if (c.out) .{ kept, live } else .{ live, kept };
                try c.s.d.check(c.s.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, c.s.handle), "cuMemcpyDtoDAsync");
            }
        };

        /// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
        pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
            const at = seq.fed;
            if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            const x = extraOf(seq);
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesOfMode(at, d != null, seq.heads, x, seq.kv8)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .kv8 = seq.kv8, .extra = x };
            errdefer snap.buf.free();
            errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
            try move(stream, seq, d, snap.buf.ptr, at, .save);
            try stream.synchronize();
            return snap;
        }

        /// A kept state for position `at` that a pass running past it fills.
        pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads, kv8: bool) !*Snap {
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesMode(at, head, heads, kv8)), .at = at, .history = history, .head = head, .heads = heads, .kv8 = kv8 };
            return snap;
        }

        /// After the pass ran past `snap.at`: the attention caches' first rows (and the head's) into `snap`, queued.
        pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
            if (seq.fed < snap.at) return error.NotAtMark;
            if (snap.kv8 != seq.kv8) return error.SnapShape;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            if (d) |h| if (!snap.head or h.len < snap.at) return error.NotAtMark;
            try move(stream, seq, d, snap.buf.ptr, snap.at, .rows);
        }

        /// `seq` becomes `snap`'s state; refused when it cannot hold it.
        pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
            if (snap.at > seq.cap) return error.SequenceTooShort;
            if (!snap.heads.eql(seq.heads)) return error.SnapShape;
            if (snap.kv8 != seq.kv8) return error.SnapShape;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
            // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
            try move(stream, seq, d, snap.buf.ptr, snap.at, .restore);
            try stream.synchronize();
            seq.history = snap.history;
            seq.fed = snap.at;
            if (d) |h| {
                h.reset();
                h.len = snap.at;
            }
        }

        /// TF_KV_SHARE: a state's own pieces at heads `h` (DeltaNet states, n-gram tail); its rows: the store's pages.
        pub fn ownBytes(h: Heads) usize {
            return bytes(0, false, h);
        }

        /// `seq`'s own pieces to (`out`) or from `kept`, queued on `stream`: at 0 `order` names no attention rows.
        pub fn moveOwn(stream: cuda.Stream, seq: *prompt.Seq, kept: @import("core").state_walk.Kept, out: bool) !void {
            var store: [max_parts]W.Part = undefined;
            var of: [max_parts]u8 = undefined;
            return W.each(try parts(seq, null, 0, &store, &of), &.{}, kept, Copy{ .s = stream, .out = out }, Copy.run);
        }

        /// A DFlash2 lane's K and V rings, layer by layer, to (`out`) or from `kept`, queued on `stream`.
        pub fn moveRings(stream: cuda.Stream, ring: anytype, kept: @import("core").state_walk.Kept, out: bool) !void {
            var store: [2 * @typeInfo(@TypeOf(ring.k)).array.len]W.Part = undefined;
            for (ring.k, ring.v, 0..) |k, v, i| store[2 * i ..][0..2].* = .{ .{ .live = k.ptr, .len = k.len }, .{ .live = v.ptr, .len = v.len } };
            return W.each(&store, &.{}, kept, Copy{ .s = stream, .out = out }, Copy.run);
        }

        const Collect = struct {
            gpa: std.mem.Allocator,
            list: *std.ArrayListUnmanaged(host_cache.Region),
            fn run(c: Collect, live: u64, _: u64, n: usize) anyerror!void {
                if (n == 0) return;
                try c.list.append(c.gpa, .{ .dev_ptr = live, .bytes = n, .mutable = false });
            }
        };

        /// Canonical WP-2A2 host-slab region order: ALL mutable device regions (conv, state, tail, optional
        /// DFlash2 rings) first so `mutable_done_event` frees compute_stream in ~5 ms, then all immutable
        /// append-only attention/indexer/head rows in canonical layer order (compatible across paged & contiguous).
        fn buildHostRegions(
            gpa: std.mem.Allocator,
            seq: *prompt.Seq,
            d: ?*Draft,
            at: usize,
            dflash_rings: ?[]const host_cache.Region,
            skip_dflash_bytes: usize,
            out: *std.ArrayListUnmanaged(host_cache.Region),
        ) !usize {
            var total: usize = 0;
            const conv_b = sizes.convBytes(seq.heads);
            for (seq.conv) |b| {
                try out.append(gpa, .{ .dev_ptr = b.ptr, .bytes = conv_b, .mutable = true });
                total += conv_b;
            }
            const state_b = sizes.stateBytes(seq.heads);
            for (seq.state) |b| {
                try out.append(gpa, .{ .dev_ptr = b.ptr, .bytes = state_b, .mutable = true });
                total += state_b;
            }
            try out.append(gpa, .{ .dev_ptr = seq.tail.ptr, .bytes = tail_bytes, .mutable = true });
            total += tail_bytes;
            if (dflash_rings) |rings| {
                for (rings) |r| {
                    try out.append(gpa, .{ .dev_ptr = r.dev_ptr, .bytes = r.bytes, .mutable = true });
                    total += r.bytes;
                }
            } else if (skip_dflash_bytes > 0) {
                try out.append(gpa, .{ .dev_ptr = 0, .bytes = skip_dflash_bytes, .mutable = true });
                total += skip_dflash_bytes;
            }
            var store: [max_parts]W.Part = undefined;
            var of: [max_parts]u8 = undefined;
            const ps = try parts(seq, d, at, &store, &of);
            const ids: []const u32 = if (seq.paged) |*pg| pg.ids else &.{};
            const collect: Collect = .{ .gpa = gpa, .list = out };
            for (ps, of[0..ps.len]) |p, pi| {
                if (!notRows(pi)) {
                    try W.each((&p)[0..1], ids, .{ .base = 0 }, collect, Collect.run);
                    total += p.len;
                }
            }
            return total;
        }

        /// WP-2A2 async host-RAM snapshot save: copies mutable regions first on `pool.copy_stream`,
        /// gates `stream` on `mutable_done_event` (~5 ms), and streams immutable KV pages overlapped.
        pub fn saveHost(
            gpa: std.mem.Allocator,
            pool: *host_cache.SlabPool,
            stream: cuda.Stream,
            seq: *prompt.Seq,
            d: ?*Draft,
            dflash_rings: ?[]const host_cache.Region,
        ) !*Snap {
            const at = seq.fed;
            if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
            var regions: std.ArrayListUnmanaged(host_cache.Region) = .empty;
            defer regions.deinit(gpa);
            const total = try buildHostRegions(gpa, seq, d, at, dflash_rings, 0, &regions);
            var df_bytes: usize = 0;
            if (dflash_rings) |rings| for (rings) |r| {
                df_bytes += r.bytes;
            };
            const x = extraOf(seq);
            std.debug.assert(total == bytesOfMode(at, d != null, seq.heads, x, seq.kv8) + df_bytes);
            var hbuf = try pool.saveAsync(stream, regions.items, total);
            errdefer pool.release(&hbuf) catch {};
            try pool.waitForDeviceReuse(stream, &hbuf);
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            snap.* = .{
                .buf = .{ .d = pool.d, .ptr = 0, .len = 0, .borrowed = true },
                .at = at,
                .history = seq.history,
                .head = d != null,
                .heads = seq.heads,
                .kv8 = seq.kv8,
                .extra = x,
                .host = hbuf,
                .host_dflash = dflash_rings != null,
                .host_dflash_bytes = df_bytes,
            };
            return snap;
        }

        /// WP-2A2 async host-RAM snapshot restore: queues H2D on `pool.copy_stream` and orders `stream`
        /// behind `restore_event` without blocking the host CPU thread.
        pub fn restoreHost(
            gpa: std.mem.Allocator,
            pool: *host_cache.SlabPool,
            stream: cuda.Stream,
            seq: *prompt.Seq,
            d: ?*Draft,
            snap: *const Snap,
            dflash_rings: ?[]const host_cache.Region,
        ) !void {
            if (snap.at > seq.cap) return error.SequenceTooShort;
            if (!snap.heads.eql(seq.heads)) return error.SnapShape;
            if (snap.kv8 != seq.kv8) return error.SnapShape;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
            if (dflash_rings != null and !snap.host_dflash) return error.NoHeadState;
            const hbuf = &(snap.host orelse return error.SnapShape);
            var regions: std.ArrayListUnmanaged(host_cache.Region) = .empty;
            defer regions.deinit(gpa);
            const skip_df = if (dflash_rings == null and snap.host_dflash) snap.host_dflash_bytes else 0;
            _ = try buildHostRegions(gpa, seq, d, snap.at, dflash_rings, skip_df, &regions);
            try pool.restoreAsync(stream, hbuf, regions.items);
            seq.history = snap.history;
            seq.fed = snap.at;
            if (d) |h| {
                h.reset();
                h.len = snap.at;
            }
        }

        /// Release a snapshot backed either by `pool` (host slabs) or GPU VRAM.
        pub fn dropHost(gpa: std.mem.Allocator, pool: ?*host_cache.SlabPool, stream: cuda.Stream, snap: *Snap) void {
            if (snap.host) |*hbuf| {
                if (pool) |p| p.release(hbuf) catch {};
                if (snap.dflash_buf) |*b| b.free();
                gpa.destroy(snap);
                return;
            }
            drop(gpa, stream, snap);
        }

        pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
            cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
            if (snap.dflash_buf) |*b| b.free();
            snap.buf.free();
            gpa.destroy(snap);
        }

        test "a state's bytes: about 110 MiB of DeltaNet states and the n-gram tail, then 27 KiB a token" {
            try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
            // a complete block of 4 adds its pooled row
            try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
            // the head's cache is one more attention layer's rows
            try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
            try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
        }

        test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
            const h = Heads.half;
            try std.testing.expectEqual(@as(usize, 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4) + 9 * 4 * 2560 * 2), bytes(0, false, h));
            try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2)), bytes(1, false, h) - bytes(0, false, h));
            // the head's cache keeps its two KV heads beside the model's one
            try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2) + (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, h) - bytes(0, true, h));
            const o = order(8, true, h);
            try std.testing.expectEqual(@as(usize, 3 * 5120 * 2), o.p[0].n);
            try std.testing.expectEqual(@as(usize, 24 * 128 * 128 * 4), o.p[1].n);
            for (o.p[2..4]) |p| try std.testing.expectEqual(@as(usize, 512), p.row);
            for (o.p[7..9]) |p| try std.testing.expectEqual(@as(usize, 1024), p.row);
            var sum: usize = 0;
            for (o.p[0..o.len]) |p| sum += p.layers * p.n;
            try std.testing.expectEqual(bytes(8, true, h), sum);
        }

        test "a state of the whole layer restores into no sequence of half the heads, and the reverse" {
            var driver: cuda.Driver = undefined;
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            for ([_][2]Heads{ .{ .full, .half }, .{ .half, .full } }) |pair| {
                const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = pair[0] };
                var seq: prompt.Seq = .{ .heads = pair[1], .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
                // refused before any copy: no driver call is made
                try std.testing.expectError(error.SnapShape, restore(stream, &seq, null, &kept));
                try std.testing.expectEqual(@as(usize, 0), seq.fed);
            }
        }

        test {
            _ = @import("cuda_paging_snap_test.zig").NS(S);
            _ = @import("cuda_penalties.zig").NS(S);
            _ = @import("cuda_lanes_verify.zig").NS(S);
            _ = @import("cuda_loop_snap_test.zig").NS(S);
            _ = @import("cuda_loop_graphs.zig").NS(S); // the adapter's graph keys and pending-row logs
        }
    };
}
