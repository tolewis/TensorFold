const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Prompt rows a pass: TF_FLASHNEXT_CHUNK while another stream decodes, TF_FLASHNEXT_CHUNK_SOLO when none does.
        const std = @import("std");
        const batch = @import("cuda_batch.zig").NS(S);
        const solo_chunk = @import("lanes").solo_chunk;

        /// TF_FLASHNEXT_CHUNK's rows a pass: unset or blank is the default; 1 to batch.max_chunk, the rest refused.
        pub fn parseChunk(v: ?[]const u8) !usize {
            return @import("sys").environment.value(usize, "TF_FLASHNEXT_CHUNK", v, batch.default_chunk) catch return error.BadChunk;
        }

        pub fn chunkRows() !usize {
            return parseChunk(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK"));
        }

        /// A pass's rows on a server of one stream: no request waits on a pass there.
        pub const lone_rows: usize = 8192;

        /// TF_FLASHNEXT_CHUNK_SOLO's rows: `lone_rows` when `lone`, else `busy` (off).
        pub fn parseSolo(v: ?[]const u8, busy: usize, lone: bool) !usize {
            const set = @import("sys").environment.parse("TF_FLASHNEXT_CHUNK_SOLO", v) catch return error.BadChunk;
            if (set == null) return if (lone) @max(busy, lone_rows) else busy;
            return solo_chunk.parse(v, .{ .busy = busy, .most = batch.max_chunk }) catch {
                // a value below the busy chunk is the usual mistake, so it is named before the plain refusal
                if (!@import("builtin").is_test and set.? < busy) std.log.err("TF_FLASHNEXT_CHUNK_SOLO=\"{s}\": expected at least TF_FLASHNEXT_CHUNK ({d})", .{ v.?, busy });
                return error.BadChunk;
            };
        }

        pub fn soloRows(busy: usize, lone: bool) !usize {
            return parseSolo(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK_SOLO"), busy, lone);
        }

        /// WP4-D5: TF_FLASHNEXT_CHUNK_CONC's rows: 0 when unset or blank (the adaptive shrink off), else
        /// 1 to batch.max_chunk, the rest refused as BadChunk (the platform row's range matches first).
        pub fn parseConc(v: ?[]const u8) !usize {
            const set = @import("sys").environment.parse("TF_FLASHNEXT_CHUNK_CONC", v) catch return error.BadChunk;
            if (set == null) return 0;
            const n = set.?;
            if (n < 1 or n > batch.max_chunk) return error.BadChunk;
            return @intCast(n);
        }

        /// chunkConcRows() reads the raw env text through the parseConc reader above.
        pub fn chunkConcRows() !usize {
            return parseConc(@import("sys").environment.rawText("TF_FLASHNEXT_CHUNK_CONC"));
        }

        /// The rows the pass of stream `own` takes when it starts: lanes.solo_chunk's rule on the lanes' `filled`.
        pub fn passRows(lanes: anytype, own: anytype, solo: usize, busy: usize) usize {
            return solo_chunk.passRows(lanes, own, "filled", solo, busy);
        }

        /// WP4-D5 c=2 adaptive shrink: passRows' rows, capped at TF_FLASHNEXT_CHUNK_CONC while any other
        /// lane actively decodes (filled != null means still filling, which solo_chunk ignores too).
        pub fn concPassRows(lanes: anytype, own: anytype, solo: usize, busy: usize, conc: usize) usize {
            const rows = solo_chunk.passRows(lanes, own, "filled", solo, busy);
            if (conc == 0) return rows;
            if (solo_chunk.othersDecode(lanes, own, "filled")) return @min(conc, rows);
            return rows;
        }

        /// Rows from which a read-out takes the tiles (default 64, 0 never), read once.
        pub fn readoutTileRows() usize {
            // the startup check refused every malformed value already, so a plain default stands here
            const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_READOUT_ROWS", 64) catch 64;
            return if (r == 0) std.math.maxInt(usize) else r;
        }

        test "TF_FLASHNEXT_CHUNK takes 1 to the largest measured pass and refuses the rest" {
            try std.testing.expectEqual(batch.default_chunk, try parseChunk(null));
            try std.testing.expectEqual(batch.default_chunk, try parseChunk(""));
            try std.testing.expectEqual(@as(usize, 1536), try parseChunk("1536"));
            try std.testing.expectEqual(@as(usize, 4096), try parseChunk("4096"));
            try std.testing.expectEqual(batch.max_chunk, try parseChunk("16384"));
            for ([_][]const u8{ "0", "16385", "-1", "4k" }) |bad| try std.testing.expectError(error.BadChunk, parseChunk(bad));
        }

        test "TF_FLASHNEXT_CHUNK_SOLO is off unset, takes the busy chunk to the largest pass and refuses the rest" {
            try std.testing.expectEqual(@as(usize, 1536), try parseSolo(null, 1536, false));
            try std.testing.expectEqual(@as(usize, 1536), try parseSolo("", 1536, false));
            try std.testing.expectEqual(@as(usize, 8192), try parseSolo("8192", 1536, false));
            try std.testing.expectEqual(@as(usize, 1536), try parseSolo("1536", 1536, false));
            for ([_][]const u8{ "1024", "0", "16385", "8k" }) |bad| try std.testing.expectError(error.BadChunk, parseSolo(bad, 1536, false));
        }

        test "a server of one stream takes the larger pass unless the variable or a larger busy chunk says otherwise" {
            try std.testing.expectEqual(lone_rows, try parseSolo(null, 1536, true));
            try std.testing.expectEqual(@as(usize, 8192), try parseSolo("", 1536, true));
            try std.testing.expectEqual(@as(usize, 1536), try parseSolo("1536", 1536, true));
            try std.testing.expectEqual(@as(usize, 16384), try parseSolo(null, 16384, true));
        }

        test "a pass takes the solo rows unless another lane decodes; prompts still filling do not count" {
            const L = struct { filled: ?usize };
            var m: std.AutoHashMapUnmanaged(u32, L) = .empty;
            defer m.deinit(std.testing.allocator);
            try m.put(std.testing.allocator, 0, .{ .filled = 0 });
            try std.testing.expectEqual(@as(usize, 8192), passRows(&m, 0, 8192, 1536));
            try m.put(std.testing.allocator, 1, .{ .filled = 3072 });
            try std.testing.expectEqual(@as(usize, 8192), passRows(&m, 0, 8192, 1536));
            m.getPtr(1).?.filled = null;
            try std.testing.expectEqual(@as(usize, 1536), passRows(&m, 0, 8192, 1536));
            try std.testing.expectEqual(@as(usize, 1536), passRows(&m, 0, 1536, 1536));
        }

        test "TF_FLASHNEXT_CHUNK_CONC takes 1 to max chunk and refuses the rest" {
            try std.testing.expectEqual(@as(usize, 0), try parseConc(null));
            try std.testing.expectEqual(@as(usize, 0), try parseConc(""));
            try std.testing.expectEqual(@as(usize, 512), try parseConc("512"));
            try std.testing.expectEqual(@as(usize, 1024), try parseConc("1024"));
            try std.testing.expectEqual(@as(usize, 16384), try parseConc("16384"));
            for ([_][]const u8{ "0", "16385", "-1", "1k", "512.5" }) |bad| try std.testing.expectError(error.BadChunk, parseConc(bad));
        }

        test "concPassRows shrinks beside a decoding lane, keeps the chunk otherwise, and 0 never censors" {
            const L = struct { filled: ?usize };
            var m: std.AutoHashMapUnmanaged(u32, L) = .empty;
            defer m.deinit(std.testing.allocator);
            try m.put(std.testing.allocator, 0, .{ .filled = 0 });
            try std.testing.expectEqual(@as(usize, 2048), concPassRows(&m, 0, 2048, 2048, 512)); // only its own lane: unchanged
            try m.put(std.testing.allocator, 1, .{ .filled = 3072 });
            try std.testing.expectEqual(@as(usize, 2048), concPassRows(&m, 0, 2048, 2048, 512)); // filling is not decoding
            m.getPtr(1).?.filled = null;
            try std.testing.expectEqual(@as(usize, 512), concPassRows(&m, 0, 2048, 2048, 512)); // decoding: 2048 -> 512
            try std.testing.expectEqual(@as(usize, 2048), concPassRows(&m, 0, 2048, 2048, 0)); // unset never censors
            try std.testing.expectEqual(@as(usize, 1024), concPassRows(&m, 0, 1024, 1024, 1024)); // solo == busy, conc larger: min keeps 1024
            try std.testing.expectEqual(@as(usize, 2048), concPassRows(&m, 0, 2048, 2048, 4096)); // conc above rows: min clamps to rows
        }
    };
}
