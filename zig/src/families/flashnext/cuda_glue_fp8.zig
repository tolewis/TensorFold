const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next's FP8 E4M3 KV-cache glue kernels (fn_attn_*_fp8*), loaded from the same attn module as cuda_glue.zig.
        //! Same argument lists as the BF16 forms except KC and VC are uint8_t* holding inline-scale rows of NKV*256+16 bytes.

        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const glue = @import("cuda_glue.zig").NS(S);

        const tile_head_dim = 256;
        const tile_heads = 16;
        const ahead_rows = glue.ahead_rows;

        fn int(x: usize) c_int {
            return @intCast(x);
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        fn chunkSmem(buffers: u32) u32 {
            return (tile_heads + buffers * 2 * 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
        }

        fn oneSmem() u32 {
            return (tile_heads + 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
        }

        /// WP4-P4 packed-8-bit-V dynamic SMEM (18560 B -> 4 CTAs/SM on sm_120): qs + v_codes[32][272] + ps + v_sc.
        pub fn v8Smem() u32 {
            return tile_heads * (tile_head_dim + 8) * 2 + 32 * (tile_head_dim + 16) + tile_heads * (32 + 8) * 2 + 32 * 4;
        }

        /// Opt-in TF_FLASHNEXT_ATTN_V8=1 (default OFF) routes fused FP8 prefill attention to packed-8-bit-V 4-CTA/SM kernels.
        pub fn attnV8On() bool {
            const raw = std.c.getenv("TF_FLASHNEXT_ATTN_V8") orelse return false;
            return std.mem.eql(u8, std.mem.span(raw), "1");
        }

        /// WP5-5: Opt-in full-rate 628 TFLOPS sm_120a FP8 Tensor-Core fused QSA prefill (default OFF).
        pub fn attnFp8TcOn() bool {
            const raw = std.c.getenv("TF_FLASHNEXT_ATTN_FP8_TC") orelse return false;
            return std.mem.eql(u8, std.mem.span(raw), "1");
        }

        /// WP7-1: Opt-in transposed exact-G=8 TK=64 FP8 Tensor-Core fused QSA prefill (default OFF).
        pub fn attnFp8TcV2On() bool {
            const raw = std.c.getenv("TF_FLASHNEXT_ATTN_FP8_TC_V2") orelse return false;
            return std.mem.eql(u8, std.mem.span(raw), "1");
        }

        /// The native kernels, by their extern "C" names (FP8 variants).
        const FnsFp8 = struct {
            prep: cuda.Function,
            prep_media: cuda.Function,
            prep_paged: cuda.Function,
            prep_media_paged: cuda.Function,
            prep_lanes: cuda.Function,
            chunks: cuda.Function,
            chunks_ahead: cuda.Function,
            chunks_one: cuda.Function,
            fused: cuda.Function,
            chunks_ahead_paged: cuda.Function,
            chunks_one_paged: cuda.Function,
            fused_paged: cuda.Function,
            fused_v8: cuda.Function,
            fused_v8_paged: cuda.Function,
            chunks_lanes: cuda.Function,
        };

        pub const Pg = glue.Pg;

        pub const Fp8 = struct {
            attn: cuda.Module,
            f: FnsFp8,
            pdl: bool = false,
            attn_v8: bool = false,
            attn_tc_mod: ?cuda.Module = null,
            fused_tc: cuda.Function = undefined,
            fused_tc_paged: cuda.Function = undefined,
            attn_tc_v2: bool = false,
            fused_tc_v2: cuda.Function = undefined,
            fused_tc_v2_paged: cuda.Function = undefined,

            pub fn load(d: *const cuda.Driver) !Fp8 {
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                var g: Fp8 = undefined;
                g.pdl = try @import("cuda_pdl.zig").read(d);
                g.attn_v8 = attnV8On();
                g.attn_tc_mod = null;
                g.attn_tc_v2 = false;
                g.attn = try cuda.Module.load(d, cuda.kernels.flashnext_attn);
                errdefer g.attn.unload();
                g.f = .{
                    .prep = try g.attn.function("fn_attn_prep_fp8"),
                    .prep_media = try g.attn.function("fn_attn_prep_media_fp8"),
                    .prep_paged = try g.attn.function("fn_attn_prep_fp8_paged"),
                    .prep_media_paged = try g.attn.function("fn_attn_prep_media_fp8_paged"),
                    .prep_lanes = try g.attn.function("fn_attn_prep_fp8_lanes"),
                    .chunks = try g.attn.function("fn_attn_chunks_fp8"),
                    .chunks_ahead = try g.attn.function("fn_attn_chunks_ahead_fp8"),
                    .chunks_one = try g.attn.function("fn_attn_chunks_one_fp8"),
                    .fused = try g.attn.function("fn_attn_fused_fp8"),
                    .chunks_ahead_paged = try g.attn.function("fn_attn_chunks_ahead_fp8_paged"),
                    .chunks_one_paged = try g.attn.function("fn_attn_chunks_one_fp8_paged"),
                    .fused_paged = try g.attn.function("fn_attn_fused_fp8_paged"),
                    .fused_v8 = try g.attn.function("fn_attn_fused_fp8_v8"),
                    .fused_v8_paged = try g.attn.function("fn_attn_fused_fp8_v8_paged"),
                    .chunks_lanes = try g.attn.function("fn_attn_chunks_fp8_lanes"),
                };
                try g.f.chunks.allowDynamicShared(chunkSmem(1));
                try g.f.chunks_ahead.allowDynamicShared(chunkSmem(2));
                try g.f.chunks_one.allowDynamicShared(oneSmem());
                try g.f.fused.allowDynamicShared(oneSmem());
                try g.f.chunks_ahead_paged.allowDynamicShared(chunkSmem(2));
                try g.f.chunks_lanes.allowDynamicShared(chunkSmem(2));
                try g.f.chunks_one_paged.allowDynamicShared(oneSmem());
                try g.f.fused_paged.allowDynamicShared(oneSmem());
                try g.f.fused_v8.allowDynamicShared(v8Smem());
                try g.f.fused_v8_paged.allowDynamicShared(v8Smem());
                if ((attnFp8TcOn() or attnFp8TcV2On()) and (try d.currentCapability()) >= 120) {
                    var tc_mod = try cuda.Module.load(d, cuda.kernels.flashnext_attn_fp8_tc_sm120);
                    errdefer tc_mod.unload();
                    g.fused_tc = try tc_mod.function("fn_attn_fused_fp8_tc_sm120");
                    g.fused_tc_paged = try tc_mod.function("fn_attn_fused_fp8_tc_paged_sm120");
                    g.attn_tc_mod = tc_mod;
                    if (attnFp8TcV2On()) {
                        g.fused_tc_v2 = try tc_mod.function("fn_attn_fused_fp8_tc_v2_sm120");
                        g.fused_tc_v2_paged = try tc_mod.function("fn_attn_fused_fp8_tc_v2_paged_sm120");
                        g.attn_tc_v2 = true;
                    }
                }
                return g;
            }

            pub fn deinit(g: *Fp8) void {
                if (g.attn_tc_mod) |*m| m.unload();
                g.attn.unload();
            }

            fn go(g: *const Fp8, f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: u32, shared: u32, a: *cuda.Args) !void {
                if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return;
                const cfg: cuda.Config = .{ .pdl = g.pdl, .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = block }, .shared = shared };
                try cuda.launch.launch(f, cfg, s, a);
            }

            fn ptrs(a: *cuda.Args, xs: []const u64) void {
                for (xs) |x| a.add(x);
            }

            fn ints(a: *cuda.Args, xs: []const usize) void {
                for (xs) |x| a.add(int(x));
            }

            /// Text positions, an FP8 cache: the layer's heads `h` and the whole indexer normed, roped and stored.
            pub fn attnPrep(g: *const Fp8, s: cuda.Stream, proj: u64, pos: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, rows: usize, h: Heads, pg: Pg) !void {
                if (wt.head_dim != tile_head_dim) return error.RowShape;
                var a: cuda.Args = .{};
                ptrs(&a, &.{ proj, pos, q_scale, k_scale, i_scale, inv, q, kc, vc, iq, ikc });
                a.add(eps);
                ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
                if (pg.pt != 0) a.add(pg);
                const f = if (pg.pt != 0) g.f.prep_paged else g.f.prep;
                try g.go(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a);
            }

            /// Attention over `ch`-key chunks (CH 512 default; 256 or 128 split sparse); sparse NCH bumps to
            /// cover the full key list, and the grid's z scales with chunks * (512 / CH).
            pub fn attnChunks(g: *const Fp8, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize, qsa: bool, pg: Pg) !void {
                const kv: usize = h.kv;
                const group = h.q / kv;
                if (group > tile_heads) return error.RowShape;
                var a: cuda.Args = .{};
                ptrs(&a, &.{ q, kc, vc, pos, po, pm, pl, ids, nk, sparse });
                const ch_k = glue.chSparse();
                const ch = if (qsa and ch_k != 0) ch_k else 512;
                const nch = if (qsa) (if (ch < 512) glue.narrowTier(wt.nch, ch) else wt.nch) else wt.dense_nch;
                const grid_z = if (qsa and ch < 512) @min(nch, chunks * (512 / ch)) else chunks;
                ints(&a, &.{ h.q, kv, group, ch, nch });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ wt.index_idw, @intFromBool(qsa) });
                if (pg.pt != 0) a.add(pg);
                const ahead = rows <= ahead_rows;
                const f = if (ahead) g.f.chunks_ahead else g.f.chunks_one;
                const paged = if (ahead) g.f.chunks_ahead_paged else g.f.chunks_one_paged;
                try g.go(if (pg.pt != 0) paged else f, s, .{ rows, kv, grid_z }, 128, if (ahead) chunkSmem(2) else oneSmem(), &a);
            }

            /// Prompt rows' attention with every chunk merged in the program (fn_attn_fused_fp8).
            pub fn attnFused(g: *const Fp8, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
                const kv: usize = h.kv;
                const group = h.q / kv;
                if (group > tile_heads) return error.RowShape;
                var a: cuda.Args = .{};
                ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse });
                ints(&a, &.{ h.q, kv, group, 512 });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ wt.index_idw, 1 });
                if (pg.pt != 0) a.add(pg);
                if (g.attn_tc_v2 and group == 8) {
                    return g.go(if (pg.pt != 0) g.fused_tc_v2_paged else g.fused_tc_v2, s, .{ rows, kv, 1 }, 128, 0, &a);
                }
                if (g.attn_tc_mod != null) {
                    return g.go(if (pg.pt != 0) g.fused_tc_paged else g.fused_tc, s, .{ rows, kv, 1 }, 128, 0, &a);
                }
                if (g.attn_v8) {
                    return g.go(if (pg.pt != 0) g.f.fused_v8_paged else g.f.fused_v8, s, .{ rows, kv, 1 }, 128, v8Smem(), &a);
                }
                try g.go(if (pg.pt != 0) g.f.fused_paged else g.f.fused, s, .{ rows, kv, 1 }, 128, oneSmem(), &a);
            }

            /// attnPrep over the round's `rows` rows, each into its lane's caches at its lane's positions.
            pub fn attnPrepLanes(g: *const Fp8, s: cuda.Stream, proj: u64, lp: u64, li: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, iq: u64, eps: f32, rows: usize) !void {
                if (wt.head_dim != tile_head_dim) return error.RowShape;
                var a: cuda.Args = .{};
                ptrs(&a, &.{ proj, lp, li, q_scale, k_scale, i_scale, inv, q, iq });
                a.add(eps);
                ints(&a, &.{ wt.proj_n, wt.q_heads, wt.kv_heads, wt.index_heads, wt.index_dim, wt.half });
                try g.go(g.f.prep_lanes, s, .{ rows, wt.q_heads + wt.kv_heads + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a);
            }

            /// attnChunks (sparse, the next tile ahead) over the round's rows, up to `chunks` chunks a row.
            /// A narrowed sparse chunk (CH env) scales CHUNKS and NCH: z = chunks * (512 / CH), NCH tier bumped
            /// to the rounding ceil for the idw-key coverage the launch must cover.
            pub fn attnChunksLanes(g: *const Fp8, s: cuda.Stream, q: u64, lp: u64, li: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize, chunks: usize) !void {
                const group = wt.q_heads / kv;
                if (group > tile_heads) return error.RowShape;
                var a: cuda.Args = .{};
                ptrs(&a, &.{ q, lp, li, po, pm, pl, ids, nk, sparse });
                const ch_k = glue.chSparse();
                const ch = if (ch_k != 0) ch_k else 512;
                const nch_l = if (ch < 512) glue.narrowTier(wt.nch, ch) else wt.nch;
                const grid_z = if (ch < 512) @min(nch_l, chunks * (512 / ch)) else chunks;
                ints(&a, &.{ wt.q_heads, kv, group, ch, nch_l });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ wt.index_idw, 1 });
                try g.go(g.f.chunks_lanes, s, .{ rows, kv, grid_z }, 128, chunkSmem(2), &a);
            }
        };
    };
}

const std = @import("std");

test "FP8 glue exposes the NS(S) .Fp8 type" {
    const Fp8_a = @import("cuda_glue_fp8.zig").NS(flashnext_geom.flashnext).Fp8;
    _ = Fp8_a;
    try std.testing.expect(true);
}
