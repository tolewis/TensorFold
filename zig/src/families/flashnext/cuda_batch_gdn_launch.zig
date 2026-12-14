const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The batched pass's DeltaNet launches over a block of rows: fn_gdn_front, then fn_gdn_rows or its forms.
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const gdn_fused = @import("cuda_gdn_fused.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const eps = @import("cuda_prompt_wt.zig").NS(S).eps;
        const Gdn = @import("cuda_batch_kernels.zig").NS(S).Gdn;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// fn_gdn_front over `rows` projection rows after the conv window `conv`.
        pub fn front(self: anytype, g: *const Gdn, lw: anytype, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(gk);
            f.add(gv);
            f.add(ggb);
            try cuda.launch.launch(g.front, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast(rows), .y = lw.heads.nk + lw.heads.nv }, .block = .{ .x = 256 } }, self.stream, &f);
        }

        /// fn_gdn_rows over `rows` rows from `state`, in place or (state_out) to fn_gdn_rows_to's; readouts into ys.
        pub fn chain(self: anytype, g: *const Gdn, h: Heads, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64) !void {
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            const form = gdn.chainForm(rows, state_out, self.k.forms.gdn_chain_tpr);
            if (form == .chain_tpr) {
                // two threads a state row (fn_gdn_chain_tpr), fn_gdn_rows' bits; in place without a rollback copy
                a.add(if (state_out != 0) state_out else state);
                a.add(cint(rows));
                a.add(ys);
                return cuda.launch.launch(g.chain_tpr, .{ .pdl = self.k.pdl, .grid = .{ .x = h.nv }, .block = .{ .x = 256 }, .shared = parts.chain_tpr_smem }, self.stream, &a);
            }
            if (state_out != 0) a.add(state_out);
            a.add(cint(rows));
            a.add(ys);
            try cuda.launch.launch(if (form == .chain_to) g.chain_to else g.chain, .{ .pdl = self.k.pdl, .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, self.stream, &a);
        }

        /// Chunked-WY BF16-2split Tensor-Core GDN prefill (WP-2A4 / WP4-P3 / WP5-3), tiled in 1024-row (C = 32 x 32 = 32-chunk)
        /// scratch slabs.
        pub fn wy(self: anytype, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64) !void {
            const wy_mod = @import("cuda_gdn_wy.zig");
            const w = &self.k.gdn_wy.?;
            const slab_max: usize = @as(usize, w.max_chunks) * wy_mod.chunk;
            const dst_state: u64 = if (state_out != 0) state_out else state;
            const base: u64 = w.scratch.ptr;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += slab_max) {
                const slab_rows = @min(rows - r0, slab_max);
                const nc: u32 = wy_mod.nChunks(slab_rows);
                const hdr: usize = @as(usize, nc) * wy_mod.nv;
                const w_buf = base;
                const u_buf = w_buf + hdr * wy_mod.chunk * wy_mod.dk * 4;
                const m_buf = u_buf + hdr * wy_mod.chunk * wy_mod.dk * 4;
                const g_buf = m_buf + hdr * wy_mod.chunk * wy_mod.chunk * 4;
                const gend_buf = g_buf + hdr * wy_mod.chunk * 4;

                const qn_off = gq + r0 * wy_mod.nk * wy_mod.dk * 4;
                const kn_off = gk + r0 * wy_mod.nk * wy_mod.dk * 4;
                const v_off = gv + r0 * wy_mod.nv * wy_mod.dv * 4;
                const gb_off = ggb + r0 * wy_mod.nv * 2 * 4;
                const ys_off = ys + r0 * wy_mod.nv * wy_mod.dv * 4;
                const cur_in: u64 = if (r0 == 0) state else dst_state;

                var p: cuda.Args = .{};
                p.add(qn_off);
                p.add(kn_off);
                p.add(v_off);
                p.add(gb_off);
                p.add(w_buf);
                p.add(u_buf);
                p.add(m_buf);
                p.add(g_buf);
                p.add(gend_buf);
                p.add(cint(nc));
                p.add(cint(slab_rows));
                try cuda.launch.launch(w.prep, .{ .pdl = self.k.pdl, .grid = .{ .x = nc, .y = wy_mod.nv }, .block = .{ .x = @intCast(wy_mod.blockDimPrep()) } }, self.stream, &p);

                var rc: cuda.Args = .{};
                rc.add(qn_off);
                rc.add(kn_off);
                rc.add(g_buf);
                rc.add(gend_buf);
                rc.add(w_buf);
                rc.add(u_buf);
                rc.add(m_buf);
                rc.add(cur_in);
                rc.add(ys_off);
                rc.add(dst_state);
                rc.add(cint(nc));
                rc.add(cint(slab_rows));
                try cuda.launch.launch(w.recur, .{ .pdl = self.k.pdl, .grid = .{ .x = wy_mod.nv, .y = wy_mod.dv / wy_mod.dv_tile }, .block = .{ .x = @intCast(wy_mod.blockDimRecur()) } }, self.stream, &rc);
            }
        }

        /// Parallel-V bit-exact GDN prefill chain (WP-3D, `fn_gdn_chain_v8`, grid 32x8x1 = 256 blocks).
        pub fn vsplit(self: anytype, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64, cuts: [parts.max_marks]gdn_fused.Cut) !void {
            const vs_mod = @import("cuda_gdn_vsplit.zig");
            const vs = &self.k.gdn_vsplit.?;
            const dst_state: u64 = if (state_out != 0) state_out else state;
            const gr = vs_mod.grid();
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            a.add(dst_state);
            a.add(cint(rows));
            a.add(ys);
            a.add(@as(c_int, @intCast(cuts[0].row)));
            a.add(cuts[0].state);
            a.add(@as(c_int, @intCast(cuts[1].row)));
            a.add(cuts[1].state);
            try cuda.launch.launch(vs.chain_v8, .{ .pdl = self.k.pdl, .grid = .{ .x = gr[0], .y = gr[1], .z = gr[2] }, .block = .{ .x = vs_mod.threads }, .shared = vs_mod.smem_bytes }, self.stream, &a);
        }

        /// Fused decode GDN (WP7-4, TF_FLASHNEXT_GDN_DECODE_FUSE=1): fn_gdn_front + fn_shift_window in
        /// one launch, grid 1x(NK+NV), block 256; one CTA per front unit holds its window in registers.
        pub fn frontShift(self: anytype, lw: anytype, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
            const v7 = &self.k.gdn_decode_v7.?;
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(gk);
            f.add(gv);
            f.add(ggb);
            f.add(cint(rows));
            try cuda.launch.launch(v7.front_shift, .{ .pdl = self.k.pdl, .grid = .{ .x = 1, .y = @intCast(lw.heads.nk + lw.heads.nv), .z = 1 }, .block = .{ .x = 256 } }, self.stream, &f);
        }

        /// fn_gdn_front_shift_v7 with the late keep: k, v and gates into the log after the pending rows.
        pub fn frontLogShift(self: anytype, lw: anytype, proj: u64, conv: u64, rows: usize, gq: u64, keep: parts.LayerKeep) !void {
            const v7 = &self.k.gdn_decode_v7.?;
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(keep.log);
            f.add(keep.log_ctl);
            f.add(cint(parts.late_rows));
            f.add(cint(rows));
            try cuda.launch.launch(v7.front_log_shift, .{ .pdl = self.k.pdl, .grid = .{ .x = 1, .y = @intCast(lw.heads.nk + lw.heads.nv), .z = 1 }, .block = .{ .x = 256 } }, self.stream, &f);
        }

        /// fn_gdn_rows_norm_v7: fn_gdn_rows + fn_gdn_norm in one cluster launch (grid 32x4, cluster 1x4).
        pub fn rowsNorm(self: anytype, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, proj: u64, norm: u64, gout: u64, gxs: u64) !void {
            const v7 = &self.k.gdn_decode_v7.?;
            const dst_state: u64 = if (state_out != 0) state_out else state;
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            a.add(dst_state);
            a.add(cint(rows));
            a.add(proj);
            a.add(norm);
            a.add(eps);
            a.add(gout);
            a.add(gxs);
            try cuda.launch.launch(v7.rows_norm, .{ .pdl = self.k.pdl, .grid = .{ .x = 32, .y = 4, .z = 1 }, .block = .{ .x = 256 }, .cluster = .{ .x = 1, .y = 4, .z = 1 } }, self.stream, &a);
        }

        /// fn_gdn_rows_late_norm_v7: the pending rows and the window's rows in one cluster launch.
        pub fn rowsLateNorm(self: anytype, gq: u64, keep: parts.LayerKeep, state: u64, state_out: u64, rows: usize, proj: u64, norm: u64, gout: u64, gxs: u64) !void {
            if (keep.state_out == 0) return error.UnexpectedTensor;
            const v7 = &self.k.gdn_decode_v7.?;
            const dst_state: u64 = if (state_out != 0) state_out else keep.state_out;
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(keep.log);
            a.add(keep.log_ctl);
            a.add(cint(parts.late_rows));
            a.add(cint(parts.late_store));
            a.add(state);
            a.add(dst_state);
            a.add(cint(rows));
            a.add(proj);
            a.add(norm);
            a.add(eps);
            a.add(gout);
            a.add(gxs);
            try cuda.launch.launch(v7.rows_late_norm, .{ .pdl = self.k.pdl, .grid = .{ .x = 32, .y = 4, .z = 1 }, .block = .{ .x = 256 }, .cluster = .{ .x = 1, .y = 4, .z = 1 } }, self.stream, &a);
        }
    };
}
