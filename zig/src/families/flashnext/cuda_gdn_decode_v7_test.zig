//! WP7-4 pure-Zig 0-ULP contract tests for the fused decode GDN: fn_gdn_front_shift_v7 vs
//! fn_gdn_front + fn_shift_window, and fn_gdn_rows_norm_v7 / fn_gdn_rows_late_norm_v7 vs
//! fn_gdn_rows(_late) + fn_gdn_norm. Every reduction keeps the stock op order (the fn_gdn_norm
//! XOR 16/8/4/2/1 warp-0 butterfly), so the fused kernels must match bit for bit.
const std = @import("std");
const testing = std.testing;
const v7 = @import("cuda_gdn_decode_v7.zig");

const nk = v7.nk;
const nv = v7.nv;
const dk = v7.dk;
const dv = v7.dv;
const taps = v7.taps;
const cd = v7.conv_dim;
const pw = v7.proj_width;
const eps: f32 = 1e-6;

/// RTNE BF16 rounding matching `__bfloat162float(__float2bfloat16_rn(x))`.
fn bf(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F800000) == 0x7F800000) return x;
    const lsb = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @bitCast(rounded & 0xFFFF0000);
}

/// `__float2bfloat16_rn` bits for the conv-window write-back and `out`.
fn f2bf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F800000) == 0x7F800000) return @truncate(u >> 16);
    const lsb = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

fn expf(x: f32) f32 {
    return @exp(x);
}

fn sqrtf(x: f32) f32 {
    return @sqrt(x);
}

fn log1pf(x: f32) f32 {
    return @floatCast(std.math.log1p(@as(f64, x)));
}

fn sigmoidf_(x: f32) f32 {
    return 1.0 / (1.0 + expf(-x));
}

fn softplusf_(x: f32) f32 {
    return if (x > 20.0) x else log1pf(expf(x));
}

/// 32-lane `warp_sum` (XOR offsets 16, 8, 4, 2, 1), as in fn_gdn_rows and fn_gdn_norm.
fn warpSum32(lanes: [32]f32) f32 {
    var x = lanes;
    var off: usize = 16;
    while (off >= 1) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = x[l] + x[l ^ off];
        x = next;
    }
    return x[0];
}

/// The fused norm tree over DSMEM partials s[L] (lane L = CTA(L/8), warp(L%8)):
/// p02[i] = w0[i]+w2[i], p13[i] = w1[i]+w3[i], q = p02+p13, then u, v, total.
fn normTree(s_w: [4][8]f32) f32 {
    var q: [8]f32 = undefined;
    for (0..8) |i| {
        const p02 = s_w[0][i] + s_w[2][i];
        const p13 = s_w[1][i] + s_w[3][i];
        q[i] = p02 + p13;
    }
    const t0 = q[0] + q[4];
    const t1 = q[1] + q[5];
    const t2 = q[2] + q[6];
    const t3 = q[3] + q[7];
    return (t0 + t2) + (t1 + t3);
}

/// fn_gdn::conv_act over the live window rows cs (f32, bf16-exact) and projection rows P.
fn convAct(cs: []const f32, P: []const f32, cw: []const f32, r: usize, cch: usize) f32 {
    var acc: f32 = 0.0;
    for (0..taps) |tap| {
        const at = r + tap;
        const x: f32 = if (at < taps - 1) cs[at * cd + cch] else P[(at - (taps - 1)) * pw + cch];
        acc = acc + cw[cch * taps + tap] * x;
    }
    return bf(acc / (1.0 + expf(-acc)));
}

/// One warp's stock fn_gdn_rows step over its 4 state rows (s[L][j][i]), kk per lane.
fn warpStep(s: *[32][4][4]f32, kk: [32][4]f32, vv: [4]f32, g: f32, beta: f32) void {
    for (0..4) |j| {
        var kvl: [32]f32 = undefined;
        for (0..32) |L| {
            for (0..4) |i| s[L][j][i] = s[L][j][i] * g;
            var kv: f32 = 0.0;
            for (0..4) |i| kv = kv + s[L][j][i] * kk[L][i];
            kvl[L] = kv;
        }
        const kv = warpSum32(kvl);
        for (0..32) |L| {
            const delta = (vv[j] - kv) * beta;
            for (0..4) |i| s[L][j][i] = s[L][j][i] + kk[L][i] * delta;
        }
    }
}

/// One warp's stock readout: o4[j] = bf(warp_sum(sum s[j][i]*qq[i])).
fn warpO4(s: [32][4][4]f32, qq: [32][4]f32, o4: *[4]f32) void {
    for (0..4) |j| {
        var ol: [32]f32 = undefined;
        for (0..32) |L| {
            var o: f32 = 0.0;
            for (0..4) |i| o = o + s[L][j][i] * qq[L][i];
            ol[L] = o;
        }
        o4[j] = bf(warpSum32(ol));
    }
}

/// Stock fn_gdn_norm over one (row, head): rinv, out (bf16), xs per stock warp.
fn stockNormOne(ys: []const f32, P: []const f32, norm_w: []const f32, r: usize, hv: usize, out: []u16, xs: []f32) void {
    var ss: [32]f32 = undefined;
    for (0..32) |L| {
        var s: f32 = 0.0;
        for (0..4) |i| {
            const y = ys[(r * nv + hv) * dv + L * 4 + i];
            s = s + y * y;
        }
        ss[L] = s;
    }
    const rinv = 1.0 / sqrtf(warpSum32(ss) / @as(f32, @floatFromInt(dv)) + eps);
    for (0..4) |w2| {
        var o_l: [32]f32 = undefined;
        for (0..32) |L| {
            const t = w2 * 32 + L;
            const yn = bf(bf(ys[(r * nv + hv) * dv + t] * rinv) * norm_w[t]);
            const z = P[r * pw + cd + hv * dv + t];
            const o = bf(yn * sigmoidf_(z));
            out[r * nv * dv + hv * dv + t] = f2bf(o);
            o_l[L] = o;
        }
        xs[r * (nv * dv / 32) + hv * (dv / 32) + w2] = warpSum32(o_l);
    }
}

/// Stock fn_gdn_front: every row against the same untouched window, per-head RMSNorm, gates.
fn stockFront(P: []const f32, cs: []const f32, cw: []const f32, a_log: []const f32, dt: []const f32, qn: []f32, kn: []f32, v: []f32, gb: []f32, rows: usize) void {
    for (0..rows) |r| {
        for (0..nk) |hk| {
            var x: [2][dk]f32 = undefined;
            for (0..2) |w| {
                for (0..dk) |col| {
                    const cch: usize = if (w == 0) hk * dk + col else nk * dk + hk * dk + col;
                    x[w][col] = convAct(cs, P, cw, r, cch);
                }
            }
            for (0..2) |w| {
                var v4: [32][4]f32 = undefined;
                var ss: [32]f32 = undefined;
                for (0..32) |lane| {
                    for (0..4) |i| v4[lane][i] = x[w][lane * 4 + i];
                    var s: f32 = 0.0;
                    for (0..4) |i| s = s + v4[lane][i] * v4[lane][i];
                    ss[lane] = s;
                }
                var inv = 1.0 / sqrtf(warpSum32(ss) + 1e-6);
                if (w == 0) inv = inv * (1.0 / sqrtf(@as(f32, @floatFromInt(dk))));
                for (0..32) |lane| {
                    for (0..4) |i| {
                        const idx = (r * nk + hk) * dk + lane * 4 + i;
                        if (w == 0) qn[idx] = v4[lane][i] * inv else kn[idx] = v4[lane][i] * inv;
                    }
                }
            }
        }
        for (0..nv) |hv| {
            for (0..dv) |t| {
                const cch: usize = 2 * nk * dk + hv * dv + t;
                v[r * nv * dv + hv * dv + t] = convAct(cs, P, cw, r, cch);
            }
            const nea = -expf(a_log[hv]);
            const dtb = dt[hv];
            const b = P[r * pw + cd + nv * dv + hv];
            const a = P[r * pw + cd + nv * dv + nv + hv];
            gb[(r * nv + hv) * 2] = expf(nea * softplusf_(a + dtb));
            gb[(r * nv + hv) * 2 + 1] = bf(sigmoidf_(b));
        }
    }
}

/// Stock fn_shift_window (called with taps-1 window rows): next[j] = (j+rows < taps-1) ? win[j+rows] : P[j+rows-(taps-1)].
fn stockShift(cs: []f32, P: []const f32, rows: usize) void {
    const wr = taps - 1;
    var next: [wr][cd]f32 = undefined;
    for (0..wr) |j| {
        const src = j + rows;
        for (0..cd) |cch| {
            next[j][cch] = if (src < wr) cs[src * cd + cch] else P[(src - wr) * pw + cch];
        }
    }
    for (0..wr) |j| {
        @memcpy(cs[j * cd ..][0..cd], next[j][0..]);
    }
}

/// Fused fn_gdn_front_shift_v7: one CTA per unit, register conv window, write-back at the end.
fn fusedFrontShift(P: []const f32, cs: []f32, cw: []const f32, a_log: []const f32, dt: []const f32, qn: []f32, kn: []f32, v: []f32, gb: []f32, rows: usize) void {
    for (0..nk + nv) |u| {
        if (u < nk) {
            const hk = u;
            var win: [2 * dk][3]f32 = undefined;
            for (0..2 * dk) |ti| {
                const cch: usize = if (ti < dk) hk * dk + ti else nk * dk + hk * dk + (ti - dk);
                win[ti][0] = cs[cch];
                win[ti][1] = cs[cd + cch];
                win[ti][2] = cs[2 * cd + cch];
            }
            for (0..rows) |r| {
                var x: [2][dk]f32 = undefined;
                for (0..2) |w| {
                    for (0..dk) |col| {
                        const ti: usize = if (w == 0) col else dk + col;
                        const cch: usize = if (w == 0) hk * dk + col else nk * dk + hk * dk + col;
                        var acc: f32 = 0.0;
                        for (0..taps) |tap| {
                            const at = r + tap;
                            const xv: f32 = if (at < taps - 1) win[ti][tap] else P[(at - (taps - 1)) * pw + cch];
                            acc = acc + cw[cch * taps + tap] * xv;
                        }
                        x[w][col] = bf(acc / (1.0 + expf(-acc)));
                    }
                }
                for (0..2) |w| {
                    var v4: [32][4]f32 = undefined;
                    var ss: [32]f32 = undefined;
                    for (0..32) |lane| {
                        for (0..4) |i| v4[lane][i] = x[w][lane * 4 + i];
                        var s: f32 = 0.0;
                        for (0..4) |i| s = s + v4[lane][i] * v4[lane][i];
                        ss[lane] = s;
                    }
                    var inv = 1.0 / sqrtf(warpSum32(ss) + 1e-6);
                    if (w == 0) inv = inv * (1.0 / sqrtf(@as(f32, @floatFromInt(dk))));
                    for (0..32) |lane| {
                        for (0..4) |i| {
                            const idx = (r * nk + hk) * dk + lane * 4 + i;
                            if (w == 0) qn[idx] = v4[lane][i] * inv else kn[idx] = v4[lane][i] * inv;
                        }
                    }
                }
                for (0..2 * dk) |ti| {
                    win[ti][0] = win[ti][1];
                    win[ti][1] = win[ti][2];
                    const cch: usize = if (ti < dk) hk * dk + ti else nk * dk + hk * dk + (ti - dk);
                    win[ti][2] = P[r * pw + cch];
                }
            }
            for (0..2 * dk) |ti| {
                const cch: usize = if (ti < dk) hk * dk + ti else nk * dk + hk * dk + (ti - dk);
                cs[cch] = win[ti][0];
                cs[cd + cch] = win[ti][1];
                cs[2 * cd + cch] = win[ti][2];
            }
        } else {
            const hv = u - nk;
            var win: [dv][3]f32 = undefined;
            for (0..dv) |t| {
                const cch: usize = 2 * nk * dk + hv * dv + t;
                win[t][0] = cs[cch];
                win[t][1] = cs[cd + cch];
                win[t][2] = cs[2 * cd + cch];
            }
            for (0..rows) |r| {
                for (0..dv) |t| {
                    const cch: usize = 2 * nk * dk + hv * dv + t;
                    var acc: f32 = 0.0;
                    for (0..taps) |tap| {
                        const at = r + tap;
                        const xv: f32 = if (at < taps - 1) win[t][tap] else P[(at - (taps - 1)) * pw + cch];
                        acc = acc + cw[cch * taps + tap] * xv;
                    }
                    v[r * nv * dv + hv * dv + t] = bf(acc / (1.0 + expf(-acc)));
                }
                for (0..dv) |t| {
                    win[t][0] = win[t][1];
                    win[t][1] = win[t][2];
                    win[t][2] = P[r * pw + 2 * nk * dk + hv * dv + t];
                }
            }
            for (0..dv) |t| {
                const cch: usize = 2 * nk * dk + hv * dv + t;
                cs[cch] = win[t][0];
                cs[cd + cch] = win[t][1];
                cs[2 * cd + cch] = win[t][2];
            }
            const nea = -expf(a_log[hv]);
            const dtb = dt[hv];
            for (0..rows) |r| {
                const b = P[r * pw + cd + nv * dv + hv];
                const a = P[r * pw + cd + nv * dv + nv + hv];
                gb[(r * nv + hv) * 2] = expf(nea * softplusf_(a + dtb));
                gb[(r * nv + hv) * 2 + 1] = bf(sigmoidf_(b));
            }
        }
    }
}

/// Stock fn_gdn_rows + fn_gdn_norm (live row buffers, in-place-capable state).
fn stockRowsNorm(qn: []const f32, kn: []const f32, v: []const f32, gb: []const f32, state_in: []f32, state_out: []f32, rows: usize, P: []const f32, norm_w: []const f32, out: []u16, xs: []f32, ys: []f32) void {
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        for (0..dv / 4) |w| {
            var s: [32][4][4]f32 = undefined;
            for (0..32) |L| {
                for (0..4) |j| {
                    for (0..4) |i| s[L][j][i] = state_in[(hv * dv + w * 4 + j) * dk + L * 4 + i];
                }
            }
            for (0..rows) |r| {
                var kk: [32][4]f32 = undefined;
                var qq: [32][4]f32 = undefined;
                var vv: [4]f32 = undefined;
                for (0..32) |L| {
                    for (0..4) |i| {
                        kk[L][i] = kn[(r * nk + hk) * dk + L * 4 + i];
                        qq[L][i] = qn[(r * nk + hk) * dk + L * 4 + i];
                    }
                }
                for (0..4) |j| vv[j] = v[r * nv * dv + hv * dv + w * 4 + j];
                const g = gb[(r * nv + hv) * 2];
                const beta = gb[(r * nv + hv) * 2 + 1];
                warpStep(&s, kk, vv, g, beta);
                var o4: [4]f32 = undefined;
                warpO4(s, qq, &o4);
                for (0..4) |j| ys[(r * nv + hv) * dv + w * 4 + j] = o4[j];
            }
            for (0..32) |L| {
                for (0..4) |j| {
                    for (0..4) |i| state_out[(hv * dv + w * 4 + j) * dk + L * 4 + i] = s[L][j][i];
                }
            }
        }
    }
    for (0..rows) |r| {
        for (0..nv) |hv| stockNormOne(ys, P, norm_w, r, hv, out, xs);
    }
}

/// Fused fn_gdn_rows_norm_v7: cluster of 4 CTAs per head, DSMEM norm tree.
fn fusedRowsNorm(qn: []const f32, kn: []const f32, v: []const f32, gb: []const f32, state_in: []f32, state_out: []f32, rows: usize, P: []const f32, norm_w: []const f32, out: []u16, xs: []f32) void {
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        var s_all: [4][8][32][4][4]f32 = undefined;
        for (0..4) |b| {
            for (0..8) |w| {
                for (0..32) |L| {
                    for (0..4) |j| {
                        for (0..4) |i| s_all[b][w][L][j][i] = state_in[(hv * dv + b * 32 + w * 4 + j) * dk + L * 4 + i];
                    }
                }
            }
        }
        for (0..rows) |r| {
            for (0..4) |b| {
                for (0..8) |w| {
                    var kk: [32][4]f32 = undefined;
                    var vv: [4]f32 = undefined;
                    for (0..32) |L| {
                        for (0..4) |i| kk[L][i] = kn[(r * nk + hk) * dk + L * 4 + i];
                    }
                    for (0..4) |j| vv[j] = v[r * nv * dv + hv * dv + b * 32 + w * 4 + j];
                    const g = gb[(r * nv + hv) * 2];
                    const beta = gb[(r * nv + hv) * 2 + 1];
                    warpStep(&s_all[b][w], kk, vv, g, beta);
                }
            }
            var s_y: [4][32]f32 = undefined;
            var s_w: [4][8]f32 = undefined;
            for (0..4) |b| {
                for (0..8) |w| {
                    var qq: [32][4]f32 = undefined;
                    for (0..32) |L| {
                        for (0..4) |i| qq[L][i] = qn[(r * nk + hk) * dk + L * 4 + i];
                    }
                    var o4: [4]f32 = undefined;
                    warpO4(s_all[b][w], qq, &o4);
                    for (0..4) |j| s_y[b][w * 4 + j] = o4[j];
                    var ss: f32 = 0.0;
                    for (0..4) |j| ss = ss + o4[j] * o4[j];
                    s_w[b][w] = ss;
                }
            }
            const rinv = 1.0 / sqrtf(normTree(s_w) / @as(f32, @floatFromInt(dv)) + eps);
            for (0..4) |b| {
                var o_l: [32]f32 = undefined;
                for (0..32) |L| {
                    const d = b * 32 + L;
                    const yn = bf(bf(s_y[b][L] * rinv) * norm_w[d]);
                    const z = P[r * pw + cd + hv * dv + d];
                    const o = bf(yn * sigmoidf_(z));
                    out[r * nv * dv + hv * dv + d] = f2bf(o);
                    o_l[L] = o;
                }
                xs[r * (nv * dv / 32) + hv * (dv / 32) + b] = warpSum32(o_l);
            }
        }
        for (0..4) |b| {
            for (0..8) |w| {
                for (0..32) |L| {
                    for (0..4) |j| {
                        for (0..4) |i| state_out[(hv * dv + b * 32 + w * 4 + j) * dk + L * 4 + i] = s_all[b][w][L][j][i];
                    }
                }
            }
        }
    }
}

/// Stock fn_gdn_rows_late + fn_gdn_norm: pending rows from the ring log first, then readout rows.
fn stockRowsLateNorm(qn: []const f32, log: []const f32, log_rows: usize, first: u32, np: u32, store_above: usize, state_in: []f32, state_out: []f32, rows: usize, P: []const f32, norm_w: []const f32, out: []u16, xs: []f32, ys: []f32) void {
    const vl_off = log_rows * nk * dk;
    const gl_off = vl_off + log_rows * nv * dv;
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        for (0..dv / 4) |w| {
            var s: [32][4][4]f32 = undefined;
            for (0..32) |L| {
                for (0..4) |j| {
                    for (0..4) |i| s[L][j][i] = state_in[(hv * dv + w * 4 + j) * dk + L * 4 + i];
                }
            }
            for (0..np + @as(u32, @intCast(rows))) |pp| {
                const p: usize = pp;
                if (p == np and @as(usize, np) > store_above) {
                    for (0..32) |L| {
                        for (0..4) |j| {
                            for (0..4) |i| state_in[(hv * dv + w * 4 + j) * dk + L * 4 + i] = s[L][j][i];
                        }
                    }
                }
                const lr = (first + @as(u32, @intCast(p))) % @as(u32, @intCast(log_rows));
                var kk: [32][4]f32 = undefined;
                var vv: [4]f32 = undefined;
                for (0..32) |L| {
                    for (0..4) |i| kk[L][i] = log[(lr * nk + hk) * dk + L * 4 + i];
                }
                for (0..4) |j| vv[j] = log[vl_off + lr * nv * dv + hv * dv + w * 4 + j];
                const g = log[gl_off + (lr * nv + hv) * 2];
                const beta = log[gl_off + (lr * nv + hv) * 2 + 1];
                warpStep(&s, kk, vv, g, beta);
                if (p < np) continue;
                const r = p - np;
                var qq: [32][4]f32 = undefined;
                for (0..32) |L| {
                    for (0..4) |i| qq[L][i] = qn[(r * nk + hk) * dk + L * 4 + i];
                }
                var o4: [4]f32 = undefined;
                warpO4(s, qq, &o4);
                for (0..4) |j| ys[(r * nv + hv) * dv + w * 4 + j] = o4[j];
            }
            for (0..32) |L| {
                for (0..4) |j| {
                    for (0..4) |i| state_out[(hv * dv + w * 4 + j) * dk + L * 4 + i] = s[L][j][i];
                }
            }
        }
    }
    for (0..rows) |r| {
        for (0..nv) |hv| stockNormOne(ys, P, norm_w, r, hv, out, xs);
    }
}

/// Fused fn_gdn_rows_late_norm_v7.
fn fusedRowsLateNorm(qn: []const f32, log: []const f32, log_rows: usize, first: u32, np: u32, store_above: usize, state_in: []f32, state_out: []f32, rows: usize, P: []const f32, norm_w: []const f32, out: []u16, xs: []f32) void {
    const vl_off = log_rows * nk * dk;
    const gl_off = vl_off + log_rows * nv * dv;
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        var s_all: [4][8][32][4][4]f32 = undefined;
        for (0..4) |b| {
            for (0..8) |w| {
                for (0..32) |L| {
                    for (0..4) |j| {
                        for (0..4) |i| s_all[b][w][L][j][i] = state_in[(hv * dv + b * 32 + w * 4 + j) * dk + L * 4 + i];
                    }
                }
            }
        }
        for (0..np + @as(u32, @intCast(rows))) |pp| {
            const p: usize = pp;
            if (p == np and @as(usize, np) > store_above) {
                for (0..4) |b| {
                    for (0..8) |w| {
                        for (0..32) |L| {
                            for (0..4) |j| {
                                for (0..4) |i| state_in[(hv * dv + b * 32 + w * 4 + j) * dk + L * 4 + i] = s_all[b][w][L][j][i];
                            }
                        }
                    }
                }
            }
            const lr = (first + @as(u32, @intCast(p))) % @as(u32, @intCast(log_rows));
            for (0..4) |b| {
                for (0..8) |w| {
                    var kk: [32][4]f32 = undefined;
                    var vv: [4]f32 = undefined;
                    for (0..32) |L| {
                        for (0..4) |i| kk[L][i] = log[(lr * nk + hk) * dk + L * 4 + i];
                    }
                    for (0..4) |j| vv[j] = log[vl_off + lr * nv * dv + hv * dv + b * 32 + w * 4 + j];
                    const g = log[gl_off + (lr * nv + hv) * 2];
                    const beta = log[gl_off + (lr * nv + hv) * 2 + 1];
                    warpStep(&s_all[b][w], kk, vv, g, beta);
                }
            }
            if (p < np) continue;
            const r = p - np;
            var s_y: [4][32]f32 = undefined;
            var s_w: [4][8]f32 = undefined;
            for (0..4) |b| {
                for (0..8) |w| {
                    var qq: [32][4]f32 = undefined;
                    for (0..32) |L| {
                        for (0..4) |i| qq[L][i] = qn[(r * nk + hk) * dk + L * 4 + i];
                    }
                    var o4: [4]f32 = undefined;
                    warpO4(s_all[b][w], qq, &o4);
                    for (0..4) |j| s_y[b][w * 4 + j] = o4[j];
                    var ss: f32 = 0.0;
                    for (0..4) |j| ss = ss + o4[j] * o4[j];
                    s_w[b][w] = ss;
                }
            }
            const rinv = 1.0 / sqrtf(normTree(s_w) / @as(f32, @floatFromInt(dv)) + eps);
            for (0..4) |b| {
                var o_l: [32]f32 = undefined;
                for (0..32) |L| {
                    const d = b * 32 + L;
                    const yn = bf(bf(s_y[b][L] * rinv) * norm_w[d]);
                    const z = P[r * pw + cd + hv * dv + d];
                    const o = bf(yn * sigmoidf_(z));
                    out[r * nv * dv + hv * dv + d] = f2bf(o);
                    o_l[L] = o;
                }
                xs[r * (nv * dv / 32) + hv * (dv / 32) + b] = warpSum32(o_l);
            }
        }
        for (0..4) |b| {
            for (0..8) |w| {
                for (0..32) |L| {
                    for (0..4) |j| {
                        for (0..4) |i| state_out[(hv * dv + b * 32 + w * 4 + j) * dk + L * 4 + i] = s_all[b][w][L][j][i];
                    }
                }
            }
        }
    }
}

var seed: u32 = 0x9E3779B9;

fn rnd() f32 {
    seed = seed *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt(seed >> 8)) / 8388608.0 - 0.5;
}

fn fillBf(slice: []f32) void {
    for (slice) |*x| x.* = bf(rnd());
}

test "gdn_decode_v7 front+shift matches fn_gdn_front + fn_shift_window bits" {
    const alloc = testing.allocator;
    for ([_]usize{ 1, 2, 3, 5, 16 }) |rows| {
        const P = try alloc.alloc(f32, rows * pw);
        defer alloc.free(P);
        const cs0 = try alloc.alloc(f32, (taps - 1) * cd);
        defer alloc.free(cs0);
        const cs1 = try alloc.alloc(f32, (taps - 1) * cd);
        defer alloc.free(cs1);
        const cw = try alloc.alloc(f32, cd * taps);
        defer alloc.free(cw);
        const a_log = try alloc.alloc(f32, nv);
        defer alloc.free(a_log);
        const dt = try alloc.alloc(f32, nv);
        defer alloc.free(dt);
        const qn_s = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(qn_s);
        const kn_s = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(kn_s);
        const v_s = try alloc.alloc(f32, rows * nv * dv);
        defer alloc.free(v_s);
        const gb_s = try alloc.alloc(f32, rows * nv * 2);
        defer alloc.free(gb_s);
        const qn_f = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(qn_f);
        const kn_f = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(kn_f);
        const v_f = try alloc.alloc(f32, rows * nv * dv);
        defer alloc.free(v_f);
        const gb_f = try alloc.alloc(f32, rows * nv * 2);
        defer alloc.free(gb_f);
        fillBf(P);
        fillBf(cs0);
        @memcpy(cs1, cs0);
        fillBf(cw);
        for (a_log) |*x| x.* = rnd() * 4.0 - 2.0;
        fillBf(dt);
        stockFront(P, cs0, cw, a_log, dt, qn_s, kn_s, v_s, gb_s, rows);
        stockShift(cs0, P, rows);
        fusedFrontShift(P, cs1, cw, a_log, dt, qn_f, kn_f, v_f, gb_f, rows);
        try testing.expectEqualSlices(f32, qn_s, qn_f);
        try testing.expectEqualSlices(f32, kn_s, kn_f);
        try testing.expectEqualSlices(f32, v_s, v_f);
        try testing.expectEqualSlices(f32, gb_s, gb_f);
        try testing.expectEqualSlices(f32, cs0, cs1);
    }
}

test "gdn_decode_v7 rows+norm matches fn_gdn_rows + fn_gdn_norm bits" {
    const alloc = testing.allocator;
    for ([_]usize{ 1, 2, 3, 5, 16 }) |rows| {
        const qn = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(qn);
        const kn = try alloc.alloc(f32, rows * nk * dk);
        defer alloc.free(kn);
        const v = try alloc.alloc(f32, rows * nv * dv);
        defer alloc.free(v);
        const gb = try alloc.alloc(f32, rows * nv * 2);
        defer alloc.free(gb);
        const P = try alloc.alloc(f32, rows * pw);
        defer alloc.free(P);
        const norm_w = try alloc.alloc(f32, dv);
        defer alloc.free(norm_w);
        const st0 = try alloc.alloc(f32, nv * dv * dk);
        defer alloc.free(st0);
        const st1 = try alloc.alloc(f32, nv * dv * dk);
        defer alloc.free(st1);
        const ys = try alloc.alloc(f32, rows * nv * dv);
        defer alloc.free(ys);
        const out_s = try alloc.alloc(u16, rows * nv * dv);
        defer alloc.free(out_s);
        const out_f = try alloc.alloc(u16, rows * nv * dv);
        defer alloc.free(out_f);
        const xs_s = try alloc.alloc(f32, rows * nv * dv / 32);
        defer alloc.free(xs_s);
        const xs_f = try alloc.alloc(f32, rows * nv * dv / 32);
        defer alloc.free(xs_f);
        fillBf(qn);
        fillBf(kn);
        fillBf(v);
        fillBf(gb);
        fillBf(P);
        fillBf(norm_w);
        fillBf(st0);
        @memcpy(st1, st0);
        stockRowsNorm(qn, kn, v, gb, st0, st0, rows, P, norm_w, out_s, xs_s, ys);
        fusedRowsNorm(qn, kn, v, gb, st1, st1, rows, P, norm_w, out_f, xs_f);
        try testing.expectEqualSlices(u16, out_s, out_f);
        try testing.expectEqualSlices(f32, xs_s, xs_f);
        try testing.expectEqualSlices(f32, st0, st1);
    }
}

test "gdn_decode_v7 rows_late+norm matches fn_gdn_rows_late + fn_gdn_norm bits" {
    const alloc = testing.allocator;
    const rows: usize = 3;
    const log_rows: usize = 48;
    const first: u32 = 37;
    const np: u32 = 15; // > store_above: exercises the mid-loop state write-back
    const store_above: usize = 12;
    const qn = try alloc.alloc(f32, rows * nk * dk);
    defer alloc.free(qn);
    const log = try alloc.alloc(f32, log_rows * nk * dk + log_rows * nv * dv + log_rows * nv * 2);
    defer alloc.free(log);
    const P = try alloc.alloc(f32, rows * pw);
    defer alloc.free(P);
    const norm_w = try alloc.alloc(f32, dv);
    defer alloc.free(norm_w);
    const st0 = try alloc.alloc(f32, nv * dv * dk);
    defer alloc.free(st0);
    const st1 = try alloc.alloc(f32, nv * dv * dk);
    defer alloc.free(st1);
    const ys = try alloc.alloc(f32, rows * nv * dv);
    defer alloc.free(ys);
    const out_s = try alloc.alloc(u16, rows * nv * dv);
    defer alloc.free(out_s);
    const out_f = try alloc.alloc(u16, rows * nv * dv);
    defer alloc.free(out_f);
    const xs_s = try alloc.alloc(f32, rows * nv * dv / 32);
    defer alloc.free(xs_s);
    const xs_f = try alloc.alloc(f32, rows * nv * dv / 32);
    defer alloc.free(xs_f);
    fillBf(qn);
    fillBf(log);
    fillBf(P);
    fillBf(norm_w);
    fillBf(st0);
    @memcpy(st1, st0);
    stockRowsLateNorm(qn, log, log_rows, first, np, store_above, st0, st0, rows, P, norm_w, out_s, xs_s, ys);
    fusedRowsLateNorm(qn, log, log_rows, first, np, store_above, st1, st1, rows, P, norm_w, out_f, xs_f);
    try testing.expectEqualSlices(u16, out_s, out_f);
    try testing.expectEqualSlices(f32, xs_s, xs_f);
    try testing.expectEqualSlices(f32, st0, st1);
}

test "gdn_decode_v7 module env parsing" {
    try testing.expect(v7.enabled("1"));
    try testing.expect(v7.enabled(" 1 "));
    try testing.expect(!v7.enabled("0"));
    try testing.expect(!v7.enabled(null));
    try testing.expect(!v7.enabled("true"));
    try testing.expect(!v7.enabled(""));
}
