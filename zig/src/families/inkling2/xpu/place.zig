//! Which heads and experts one TP rank holds. TP 1 is the full model. The kernels are not told the rank:
//! they see the slice this rank loaded, and the forward joins the partials.
const std = @import("std");

pub const hidden: u32 = 2304;
pub const experts: u32 = 128;
pub const q_heads: u32 = 24;
pub const kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const d_rel: u32 = 16;
pub const unpadded: u32 = 200058;

pub const Place = struct {
    tp: u32 = 1,
    rank: u32 = 0,
    /// XPU_TP_EXPERT_EVEN (tp2-even): a split rank holds all 128 experts of each layer, and the decode-path keep gives it 4
    /// of the 8 picks of each row (`evenKeep`). The native start sets it on a split place only. TP 1 ignores it.
    even: bool = false,
    /// XPU_TP_EXPERT_EVEN=2 (tp2-even form 2): the even rule on the NVFP4 layers only. The MXFP8 layers keep the half rule
    /// and the half load. `at` gives the place of one layer. Set with `even` on a split place only.
    even_nv: bool = false,

    pub fn parse(tp: u32, rank: u32) !Place {
        if (tp != 1 and tp != 2) return error.Inkling2Tp;
        if (rank >= tp) return error.Inkling2Tp;
        return .{ .tp = tp, .rank = rank };
    }

    pub fn split(p: Place) bool {
        return p.tp > 1;
    }

    pub fn qHeads(p: Place) u32 {
        return if (p.split()) q_heads / p.tp else q_heads;
    }

    pub fn kvHeads(p: Place) u32 {
        return if (p.split()) kv_heads / p.tp else kv_heads;
    }

    pub fn qWidth(p: Place) u32 {
        return p.qHeads() * head_dim;
    }

    pub fn kvWidth(p: Place) u32 {
        return p.kvHeads() * head_dim;
    }

    pub fn relWidth(p: Place) u32 {
        return p.qHeads() * d_rel;
    }

    /// The place of one layer (`nvfp4`: the layer's experts are NVFP4). Form 2 clears the even rule on an MXFP8 layer.
    /// Form 1 and the base give the place as it is.
    pub fn at(p: Place, nvfp4: bool) Place {
        var q = p;
        q.even = p.even and (nvfp4 or !p.even_nv);
        return q;
    }

    /// The form of the even switch of a model place: 0 off, 1 on every layer, 2 on the NVFP4 layers only.
    pub fn evenForm(p: Place) u2 {
        if (!p.even) return 0;
        return if (p.even_nv) 2 else 1;
    }

    /// The even rule is in force: a split place with the switch.
    pub fn evenSplit(p: Place) bool {
        return p.split() and p.even;
    }

    /// Expert ids this rank holds: a contiguous half, 0..63 or 64..127. With the even rule, all 128 from 0.
    pub fn expertBase(p: Place) u32 {
        return if (p.split() and !p.even) p.halfBase() else 0;
    }

    pub fn expertCount(p: Place) u32 {
        return if (p.split() and !p.even) p.halfCount() else experts;
    }

    /// The half rule's range of this rank, with or without the even rule. The prefill chunk keeps the half rule (tp2-even
    /// option H); with the even rule it reads its half from the full table at an offset of `halfBase` experts.
    pub fn halfBase(p: Place) u32 {
        return if (p.split()) p.rank * (experts / p.tp) else 0;
    }

    pub fn halfCount(p: Place) u32 {
        return if (p.split()) experts / p.tp else experts;
    }

    /// Experts a prefill chunk's expert pointers skip: the loaded table starts at expert `expertBase`, and the half rule
    /// starts at `halfBase`.
    pub fn prefillSkip(p: Place) u32 {
        return p.halfBase() - p.expertBase();
    }

    pub fn holdsExpert(p: Place, id: u32) bool {
        if (!p.split()) return id < experts;
        const b = p.expertBase();
        return id >= b and id < b + p.expertCount();
    }

    pub fn localExpert(p: Place, id: u32) u32 {
        return id - p.expertBase();
    }

    /// Unpadded vocab rows this rank owns. 200058 does not divide by 2: rank 0 takes the low 100029.
    pub fn vocabBase(p: Place) u32 {
        if (!p.split()) return 0;
        return if (p.rank == 0) 0 else (unpadded + 1) / 2;
    }

    pub fn vocabCount(p: Place) u32 {
        if (!p.split()) return unpadded;
        const mid = (unpadded + 1) / 2;
        return if (p.rank == 0) mid else unpadded - mid;
    }
};

/// The even rule of one row (tp2-even): the slots of `ids` (the 8 distinct picked ids, in any slot order) that rank
/// `half` keeps, as a mask. Rank 0 keeps the 4 lowest ids, rank 1 the 4 highest. tf_ink2_router_pick_even and tp_keep_even
/// (even.cl) do the same.
pub fn evenKeep(ids: [8]u32, half: u32) u8 {
    var mask: u8 = 0;
    for (ids, 0..) |id, j| {
        var below: u32 = 0;
        for (ids, 0..) |other, i| {
            if (other < id or (other == id and i < j)) below += 1;
        }
        if (below / 4 == half) mask |= @as(u8, 1) << @intCast(j);
    }
    return mask;
}

test "tp 1 is the full model and tp 2 splits even heads" {
    const one = try Place.parse(1, 0);
    try std.testing.expectEqual(@as(u32, 24), one.qHeads());
    try std.testing.expectEqual(@as(u32, 128), one.expertCount());
    const a = try Place.parse(2, 0);
    const b = try Place.parse(2, 1);
    try std.testing.expectEqual(@as(u32, 12), a.qHeads());
    try std.testing.expectEqual(@as(u32, 4), b.kvHeads());
    try std.testing.expect(a.holdsExpert(0) and !a.holdsExpert(64));
    try std.testing.expect(b.holdsExpert(64) and !b.holdsExpert(63));
    try std.testing.expectEqual(@as(u32, 100029), a.vocabCount());
    try std.testing.expectEqual(@as(u32, 100029), b.vocabCount());
    try std.testing.expectEqual(unpadded, a.vocabCount() + b.vocabCount());
}

test "tp2-even: the even place holds all experts, the half rule stays for the prefill" {
    const t = std.testing;
    for ([_]u32{ 0, 1 }) |r| {
        const off = try Place.parse(2, r);
        var on = off;
        on.even = true;
        try t.expectEqual(r * 64, off.expertBase());
        try t.expectEqual(@as(u32, 64), off.expertCount());
        try t.expectEqual(@as(u32, 0), off.prefillSkip());
        try t.expectEqual(@as(u32, 0), on.expertBase());
        try t.expectEqual(@as(u32, 128), on.expertCount());
        try t.expect(on.holdsExpert(0) and on.holdsExpert(127) and !on.holdsExpert(128));
        try t.expectEqual(on.localExpert(77), 77);
        try t.expectEqual(off.halfBase(), on.halfBase());
        try t.expectEqual(off.halfCount(), on.halfCount());
        try t.expectEqual(r * 64, on.prefillSkip());
    }
    var one = try Place.parse(1, 0);
    one.even = true;
    try t.expect(!one.evenSplit());
    try t.expectEqual(@as(u32, 0), one.expertBase());
    try t.expectEqual(@as(u32, 128), one.expertCount());
    try t.expectEqual(@as(u32, 0), one.prefillSkip());
}

// The prefill chunk of a rank reads the same expert set with the switch on as with it off (CL 14:31Z): the gemm keeps item
// expert e when e is in [base, base + nlocal) and reads table row (e - base). Off, the table holds experts from expertBase
// (its half); on, the full table is offset by prefillSkip experts. Both must give file expert e for every kept e, and keep
// the same e set.
test "tp2-even: the prefill reads the same experts with the switch on and off" {
    const t = std.testing;
    for ([_]u32{ 0, 1 }) |r| {
        const off = try Place.parse(2, r);
        var on = off;
        on.even = true;
        for (0..experts) |ei| {
            const e: u32 = @intCast(ei);
            const keep_off = e >= off.halfBase() and e - off.halfBase() < off.halfCount();
            const keep_on = e >= on.halfBase() and e - on.halfBase() < on.halfCount();
            try t.expectEqual(keep_off, keep_on);
            if (!keep_on) continue;
            // the file expert of table row (e - base) of the loaded table, past the pointer's skip
            const file_off = off.expertBase() + off.prefillSkip() + (e - off.halfBase());
            const file_on = on.expertBase() + on.prefillSkip() + (e - on.halfBase());
            try t.expectEqual(e, file_off);
            try t.expectEqual(e, file_on);
        }
    }
}

test "tp2-even: the two ranks keep disjoint halves of 4 whose union is the 8 picks, from the set alone" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x7e2e);
    const rnd = prng.random();
    for (0..10000) |_| {
        var ids: [8]u32 = undefined;
        var n: usize = 0;
        while (n < 8) {
            const c = rnd.uintLessThan(u32, experts);
            if (std.mem.indexOfScalar(u32, ids[0..n], c) == null) {
                ids[n] = c;
                n += 1;
            }
        }
        const a = evenKeep(ids, 0);
        const b = evenKeep(ids, 1);
        try t.expectEqual(@as(u8, 0), a & b);
        try t.expectEqual(@as(u8, 0xff), a | b);
        try t.expectEqual(@as(u4, 4), @popCount(a));
        // the kept id set does not depend on the slot order
        var perm = ids;
        rnd.shuffle(u32, &perm);
        const pa = evenKeep(perm, 0);
        var lo_max: u32 = 0;
        var hi_min: u32 = experts;
        for (0..8) |j| {
            if (pa & (@as(u8, 1) << @intCast(j)) != 0) lo_max = @max(lo_max, perm[j]) else hi_min = @min(hi_min, perm[j]);
            const in_a = a & (@as(u8, 1) << @intCast(std.mem.indexOfScalar(u32, &ids, perm[j]).?)) != 0;
            try t.expectEqual(in_a, pa & (@as(u8, 1) << @intCast(j)) != 0);
        }
        try t.expect(lo_max < hi_min);
    }
}

test "tp2-even form 2: the NVFP4 layers take the even rule, the MXFP8 layers keep the half rule and the half load" {
    const t = std.testing;
    for ([_]u32{ 0, 1 }) |r| {
        var two = try Place.parse(2, r);
        two.even = true;
        two.even_nv = true;
        try t.expectEqual(@as(u2, 2), two.evenForm());
        const nv = two.at(true);
        const mx = two.at(false);
        try t.expect(nv.evenSplit() and !mx.evenSplit());
        try t.expectEqual(@as(u32, 0), nv.expertBase());
        try t.expectEqual(@as(u32, 128), nv.expertCount());
        try t.expectEqual(r * 64, nv.prefillSkip());
        try t.expectEqual(r * 64, mx.expertBase());
        try t.expectEqual(@as(u32, 64), mx.expertCount());
        try t.expectEqual(@as(u32, 0), mx.prefillSkip());
        // the MXFP8 layer place is the base place
        const off = try Place.parse(2, r);
        try t.expectEqual(off.expertBase(), mx.expertBase());
        try t.expectEqual(off.expertCount(), mx.expertCount());
        // form 1 keeps the even rule on both formats
        var one = try Place.parse(2, r);
        one.even = true;
        try t.expectEqual(@as(u2, 1), one.evenForm());
        try t.expect(one.at(true).evenSplit() and one.at(false).evenSplit());
        try t.expectEqual(@as(u2, 0), off.evenForm());
        try t.expect(!off.at(true).evenSplit() and !off.at(false).evenSplit());
    }
}
