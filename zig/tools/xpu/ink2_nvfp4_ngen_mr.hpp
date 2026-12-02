// Inkling 2 Mini's NVFP4 grouped decode for 2 to 32 rows in Xe2 assembly (nGEN): tf_ink2_nvfp4_gu_ngen_mr and
// tf_ink2_nvfp4_down_ngen_mr, XPU_NVFP4_FAST=3 with XPU_NVFP4_MR=1. Arguments: the 11 of Nvfp4Decode and `routes`
// (rows * topk, at most 256). Grid: (tiles, routes, 1), 3 sub-groups of 16 lanes (KS = 3) a work-group.
//
// A work-group owns one expert of the call. Its route's expert e = ids[route]:
//  - e >= experts (unsigned, so -1 too): the route's 16 output rows are zero, and the group stops.
//  - an earlier route has e: the group stops. That route's group does the work.
//  - else the group's members are the routes j >= route with ids[j] == e, in route order, in batches of 8.
// The 8 blocks of a chunk unpack once to 64 B registers. Each member then runs the 1-row kernel's arithmetic on them:
// the same FP16 activation, 8 DPAS, the same 4 FMA into its own 2 accumulators, the same k slices and the same sum
// over sub-groups. So each member's output has the bits the 1-row kernel gives its route.
//
// Xe2 rules from WP-1A (docs/wp1a-nvfp4-receipt.md): every SIMD8 or SIMD16 32-bit operand starts at subregister 0, no
// strided or odd-subregister 32-bit region, 256 GRF, no spill. Per-member registers are static (r + 4m, r + 2m): an
// unrolled m loop leaves at m >= live. No address register.
#pragma once
#include <cstdint>

#include "ngen_elf.hpp"

namespace ink2 {
using namespace ngen;

template <HW hw>
class Nvfp4DecodeMR : public ELFCodeGenerator<hw> {
    NGEN_FORWARD_ELF(hw)

    static constexpr int KSG = 3;            // sub-groups a work-group: the k slices of one tile
    static constexpr int MAXH = 8;           // members a batch
    static constexpr int SLOT = KSG * 16 * 4;   // local bytes of one member's three slices
    static constexpr int TRANS = MAXH * SLOT;   // sub-group 0's 64 bytes for the gate / up split

    // Registers. r0 is the thread header, r1 to r3 the local IDs, the arguments start at r4.
    static constexpr int rS = 10, rQ = 11, rPH = 12;
    static constexpr int rAD0 = 13, rAD1 = 14, rLD0 = 15, rLD1 = 16;
    static constexpr int rLANE = 17, rTMP = 18, rROW = 19;
    static constexpr int rWA = 20, rWA2 = 22, rSA = 24;    // W (two halves) and S: 64-bit a lane
    static constexpr int rS2 = 26;                         // more scalar values
    static constexpr int rSH0 = 27, rSH1 = 28;             // word shift counts (12, 8) and (4, 0)
    static constexpr int rMEM = 29;                        // ud m: the route of member m
    static constexpr int rMASK = 30;                       // ud 0-7: members (256 bits), ud 8: temp b, ud 9: earlier
    static constexpr int rTX = 31;                         // 2 registers: BF16 << 16 as FP32
    static constexpr int rA = 33;                          // 8 registers: X of block u as FP16
    static constexpr int rD = 41;                          // 8 registers: DPAS results
    static constexpr int rSC = 49;                         // 8 registers: the E4M3 scales as FP32
    static constexpr int rT64 = 57;                        // 2 registers: 64-bit lane addresses
    static constexpr int rBAR = 59, rFENCE = 60;
    static constexpr int rXA = 61;                         // 8 registers: member m's X address (scalar)
    static constexpr int rACC = 69;                        // 16 registers: member m's blocks 0-3 and 4-7
    static constexpr int rBB = 85;                         // 64 registers: B of the chunk's 8 blocks
    static constexpr int rW0 = 149, rS0 = 165, rX0 = 167;  // buffer 0: W 16, S 2, X 4 a member
    static constexpr int rW1 = 199, rS1 = 215, rX1 = 217;  // buffer 1, to r248
    // r252 to r254: epilogue(). The prologue's argument load uses r127 before any of this.
    static_assert(rX1 + 4 * MAXH <= 252, "registers");

    struct Buf {
        int w, s, x;
    };

    // The lane addresses (two uq registers) of base + the lane's ud value in `off`.
    void laneAddr(const GRF &dst, const GRF &off, const Subregister &base) {
        mov(16, GRF(rT64).ud(0)(2), off.ud());
        mov(16, GRF(rT64).ud(1)(2), 0);
        add(16, dst.uq(), GRF(rT64).uq(), base(0, 1, 0));
    }

    // base + a * b as a 64-bit scalar, with a < 2^16 * 2^16 and b < 2^16 (two 32x16 products, no 64-bit multiply).
    void addProduct64(const Subregister &dst, const Subregister &base, const Subregister &a, const Subregister &b,
                      const Subregister &t0, const Subregister &t1, const Subregister &t64) {
        mul(1, t0, b, a.uw(0));
        mul(1, t1, b, a.uw(1));
        mov(1, t64, t1);
        shl(1, t64, t64, 16);
        add(1, t64, t64, t0);
        add(1, dst, t64, base);
    }

    // The W, S and X loads of the next chunk into `buf` (X for the live members), then the addresses step KS chunks.
    void loadChunk(const Buf &buf, const Subregister &live) {
        load.ugm(16, GRF(buf.w), scattered(DataSizeLSC::D32, 8), A64, GRF(rWA));
        load.ugm(16, GRF(buf.w + 8), scattered(DataSizeLSC::D32, 8), A64, GRF(rWA2));
        load.ugm(16, GRF(buf.s), scattered(DataSizeLSC::D32, 2), A64, GRF(rSA));
        add(16, GRF(rWA).uq(), GRF(rWA).uq(), 64 * KSG);
        add(16, GRF(rWA2).uq(), GRF(rWA2).uq(), 64 * KSG);
        add(16, GRF(rSA).uq(), GRF(rSA).uq(), 8 * KSG);
        Label done;
        for (int m = 0; m < MAXH; m++) {
            if (m > 0) {
                cmp(1 | le | f1[1], live, m);
                jmpi(1 | f1[1], done);
            }
            load.ugm(1, GRF(buf.x + 4 * m), block(DataSizeLSC::D32, 64), A64, GRF(rXA + m));
            add(1, GRF(rXA + m).uq(0), GRF(rXA + m).uq(0), 256 * KSG);
        }
        mark(done);
    }

    // One chunk of 8 blocks from `buf`: the scales and the 64 B registers once, then for each live member X to FP16,
    // 8 DPAS and 4 FMA into the member's accumulators (the 1-row kernel's order: blocks j and j + 4 a SIMD32 FMA).
    void decodeChunk(const Buf &buf, const Subregister &live) {
        // Scale byte j of S dword h is block j + 4h: (byte & 0x7f) << 20 is e4m3 * 2^-120 as FP32 bits.
        for (int j = 0; j < 4; j++) {
            const GRF sc = GRF(rSC + 2 * j);
            if (j < 3)
                shl(32, sc.ud(), GRF(buf.s).ud(), 20 - 8 * j);
            else
                shr(32, sc.ud(), GRF(buf.s).ud(), 4);
            and_(32, sc.ud(), sc.ud(), 0x07F00000u);
            mul(32, sc.f(), sc.f(), 0x1p120f);
        }
        for (int u = 0; u < 8; u++) {
            const int bb = rBB + 8 * u;
            const GRF w0 = GRF(buf.w + 2 * u), w1 = GRF(buf.w + 2 * u + 1);
            for (int q = 0; q < 8; q++) {
                const GRF w = q < 4 ? w0 : w1;
                const int qq = q & 3;
                shl(32, GRF(bb + q).uw(), w.uw(qq >> 1)(2, 2, 0), GRF((qq & 1) ? rSH1 : rSH0).uw());
            }
            for (int q = 0; q < 8; q++) asr(32, GRF(bb + q).w(), GRF(bb + q).w(), 3);
            for (int q = 0; q < 8; q += 2) and_(32, GRF(bb + q).ud(), GRF(bb + q).ud(), 0x8E008E00u);
        }
        Label done;
        for (int m = 0; m < MAXH; m++) {
            if (m > 0) {
                cmp(1 | le | f1[1], live, m);
                jmpi(1 | f1[1], done);
            }
            const int x = buf.x + 4 * m;
            for (int u = 0; u < 8; u++) {
                const GRF tx = GRF(rTX + (u & 1));
                mov(16, tx.uw(1)(2), GRF(x + u / 2).uw((u & 1) * 16)(1));   // BF16 << 16: the low words stay zero
                mov(16, GRF(rA + u).hf(0)(1), tx.f());
            }
            for (int u = 0; u < 8; u++)
                dpas(16, 8, 1, GRF(rD + 2 * (u & 3) + u / 4).f(), null.f(), GRF(rBB + 8 * u).hf(), GRF(rA + u).hf());
            const GRF acc = GRF(rACC + 2 * m);
            for (int j = 0; j < 4; j++) mad(32, acc.f(), acc.f(), GRF(rSC + 2 * j).f(), GRF(rD + 2 * j).f());
        }
        mark(done);
    }

    // Y[route * n + oidx] = data (BF16 in the low word of each lane) where oidx < n.
    void storeOut(const GRF &oidx, const GRF &data, const Subregister &n, const Subregister &route,
                  const Subregister &yarg, const Subregister &t0) {
        cmp(16 | lt | f1[0], oidx.ud(), n);
        mul(1, t0, n, route.uw(0));
        add(16, GRF(rTMP).ud(), oidx.ud(), t0);
        shl(16, GRF(rTMP).ud(), GRF(rTMP).ud(), 1);
        laneAddr(GRF(rWA), GRF(rTMP), yarg);
        store.ugm(16 | f1[0], D16U32, A64, GRF(rWA), data);
    }

    // Output index a lane: down, the row (tile * 16 + lane); gu, gate-up pair tile * 8 + lane in lanes 0-7, lanes 8-15
    // set to n (never stored).
    void outIndex(bool gu, const GRF &oidx, const Subregister &tile, const Subregister &n, const Subregister &t0) {
        shl(1, t0, tile, gu ? 3 : 4);
        add(16, oidx.ud(), GRF(rLANE).ud(), t0);
        if (gu) {
            cmp(16 | lt | f1[0], GRF(rLANE).ud(), 8);
            sel(16 | f1[0], oidx.ud(), oidx.ud(), n);
        }
    }

    // x = bf16(x) back to FP32, SIMD8 from subregister 0.
    void roundBf16(const GRF &x, const GRF &q) {
        mov(8, q.bf(0)(1), x.f());
        mov(8, x.ud(), q.uw(0)(1));
        shl(8, x.ud(), x.ud(), 16);
    }

    // dst = C * tanh(x / C), SIMD8 from subregister 0 (the 1-row kernel's sequence).
    void softCap(const GRF &dst, const GRF &x, double C, const GRF (&t)[10]) {
        const GRF &ax = t[0], &ay = t[1], &ex = t[2], &num = t[3], &den = t[4], &tb = t[5], &y2 = t[6], &pl = t[7],
                  &ts = t[8], &sgn = t[9];
        mov(8, ax.f(), abs(x.f()));
        mul(8, ay.f(), ax.f(), float(1.0 / C));
        mul(8, ex.f(), ax.f(), float(-2.8853900817779268 / C));
        math(8, MathFunction::exp, ex.f(), ex.f());
        add(8, num.f(), -ex.f(), 1.0f);
        add(8, den.f(), ex.f(), 1.0f);
        math(8, MathFunction::inv, den.f(), den.f());
        mul(8, tb.f(), num.f(), den.f());
        mul(8, y2.f(), ay.f(), ay.f());
        mul(8, pl.f(), y2.f(), float(2.0 / 15.0));
        add(8, pl.f(), pl.f(), float(-1.0 / 3.0));
        mul(8, pl.f(), pl.f(), y2.f());
        add(8, pl.f(), pl.f(), 1.0f);
        mul(8, ts.f(), pl.f(), ay.f());
        cmp(8 | lt | f0[1], ay.f(), 0.0625f);
        sel(8 | f0[1], dst.f(), ts.f(), tb.f());
        mul(8, dst.f(), dst.f(), float(C));
        and_(8, sgn.ud(), x.ud(), 0x80000000u);
        or_(8, dst.ud(), dst.ud(), sgn.ud());
    }

public:
    Nvfp4DecodeMR(Product product, bool gu) : ELFCodeGenerator<hw>(product) {
        newArgument("X", ExternalArgumentType::GlobalPtr);
        newArgument("W", ExternalArgumentType::GlobalPtr);
        newArgument("S", ExternalArgumentType::GlobalPtr);
        newArgument("amax", ExternalArgumentType::GlobalPtr);
        newArgument("den", ExternalArgumentType::GlobalPtr);
        newArgument("ids", ExternalArgumentType::GlobalPtr);
        newArgument("Y", ExternalArgumentType::GlobalPtr);
        newArgument("k", DataType::ud);
        newArgument("n", DataType::ud);
        newArgument("topk", DataType::ud);
        newArgument("experts", DataType::ud);
        newArgument("routes", DataType::ud);
        externalName(gu ? "tf_ink2_nvfp4_gu_ngen_mr" : "tf_ink2_nvfp4_down_ngen_mr");
        requireSIMD(16);
        requireGRF(256);
        requireLocalID(1);
        requireDPAS();
        requireSLM(TRANS + 64);
        requireBarrier();
        requireWorkgroup(16 * KSG, 1, 1);
        finalizeInterface();

        setDefaultNoMask();
        setDefaultAutoSWSB(true);
        prologue();
        or_(1, cr0, cr0, uint16_t(0x14C0));            // IEEE rounding, f16/f32/f64 denormals kept (like oneDNN)

        const auto X = getArgument("X"), W = getArgument("W"), S = getArgument("S"), AMAX = getArgument("amax"),
                   DEN = getArgument("den"), IDS = getArgument("ids"), Y = getArgument("Y"), K = getArgument("k"),
                   N = getArgument("n"), TOPK = getArgument("topk"), EXPERTS = getArgument("experts"),
                   ROUTES = getArgument("routes");

        const GRF s = GRF(rS), q = GRF(rQ), ph = GRF(rPH), s2 = GRF(rS2), msk = GRF(rMASK), mem = GRF(rMEM);
        const Subregister e = s.ud(0), rt = s.ud(1), sg = s.ud(2), chunks = s.ud(3), c = s.ud(4), cn = s.ud(5);
        const Subregister kh = s.ud(6), nb = s.ud(7), t0 = s.ud(8), t1 = s.ud(9), t2 = s.ud(10), xrow = s.ud(11);
        const Subregister tile = s.ud(12), route = s.ud(13), erow = s.ud(14);
        const Subregister live = s2.ud(0), j = s2.ud(1), em = s2.ud(2), rm1 = s2.ud(3), xsg = s2.ud(4);
        const Subregister fj = s2.f(5), invk = s2.f(6), xstride = s2.ud(7), topkf = s2.f(8), widx = s2.ud(9);
        const Subregister earlier = msk.ud(9);
        const Subregister WE = q.uq(0), SE = q.uq(1), t64 = q.uq(3);
        const Subregister phi14 = ph.f(7);
        const GRF lane = GRF(rLANE), tmp = GRF(rTMP), row = GRF(rROW);
        const Buf buf0{rW0, rS0, rX0}, buf1{rW1, rS1, rX1};
        Label lZero, lScanDone, lBatch, lGot, lReduce, lLoop, lSkip0, lSkip1, lStored, lNext, lEpi, lEnd;

        mov(1, tile, r0.ud(1));
        mov(1, route, r0.ud(6));
        shr(1, sg, getLocalID(0).uw(0), 4);
        mov(16, lane.ud(), getLocalID(0).uw(0)(1));
        and_(16, lane.ud(), lane.ud(), 15);

        // e = ids[route]; an id past the table (a split rank's packed one, or -1) writes zero and reads nothing.
        shl(1, t0, route, 2);
        add(1, GRF(rAD0).uq(0), IDS, t0);
        load.ugm(1, GRF(rLD0), block(DataSizeLSC::D32, 1), A64, GRF(rAD0));
        mov(1, e, GRF(rLD0).ud(0));
        cmp(1 | ge | f0[0], e, EXPERTS);
        jmpi(1 | f0[0], lZero);

        // ids[0 .. routes) up to 256 routes (8 words of 32 routes in msk ud 0-7). Skips words at or past `routes`.
        // msk ud 8 holds the current word's (route_idx < route) mask; `earlier` accumulates any match before `route`.
        mov(16, msk.ud(), 0u);
        add(1, rm1, ROUTES, int32_t(-1));
        for (int w = 0; w < 8; w++) {
            if (w > 0) {
                cmp(1 | le | f0[0], ROUTES, uint32_t(32 * w));
                jmpi(1 | f0[0], lScanDone);
            }
            for (int p = 0; p < 2; p++) {
                const GRF jv = GRF(rBB + 12 + p), jc = GRF(rBB + 16 + p);
                add(16, jv.ud(), lane.ud(), uint32_t(32 * w + 16 * p));
                sel(16 | lt, jc.ud(), jv.ud(), rm1);
                shl(16, jc.ud(), jc.ud(), 2);
                laneAddr(GRF(rBB + 2 * p), jc, IDS);
                load.ugm(16, GRF(rBB + 8 + p), scattered(DataSizeLSC::D32, 1), A64, GRF(rBB + 2 * p));
            }
            for (int p = 0; p < 2; p++) {
                const GRF jv = GRF(rBB + 12 + p), v = GRF(rBB + 8 + p);
                cmp(16 | lt | f0[1], jv.ud(), ROUTES);
                sel(16 | f0[1], v.ud(), v.ud(), 0xFFFFFFFFu);
                cmp(16 | eq | f0[0], v.ud(), e);
                mov(1, msk.uw(2 * w + p), f0[0]);
                cmp(16 | lt | f1[1], jv.ud(), route);
                mov(1, msk.uw(16 + p), f1[1]);
            }
            and_(1, t0, msk.ud(w), msk.ud(8));
            or_(1, earlier, earlier, t0);
        }
        mark(lScanDone);
        // An earlier route has e: its group does the work. Otherwise every bit of msk ud 0-7 is a member >= route.
        cmp(1 | ne | f0[0], earlier, 0u);
        jmpi(1 | f0[0], lEnd);

        // amax[e] and den[0] in flight while the addresses form.
        shl(1, t0, e, 2);
        add(1, GRF(rAD0).uq(0), AMAX, t0);
        load.ugm(1, GRF(rLD0), block(DataSizeLSC::D32, 1), A64, GRF(rAD0));
        mov(1, GRF(rAD1).uq(0), DEN);
        load.ugm(1, GRF(rLD1), block(DataSizeLSC::D32, 1), A64, GRF(rAD1));

        if (gu)
            shl(1, rt, N, 1);
        else
            mov(1, rt, N);
        shr(1, kh, K, 1);
        shr(1, nb, K, 4);
        shr(1, chunks, K, 7);

        // row = raw < rows_total ? raw : 0, raw = tile * 16 + lane.
        shl(1, t0, tile, 4);
        add(16, tmp.ud(), lane.ud(), t0);
        cmp(16 | lt | f1[0], tmp.ud(), rt);
        sel(16 | f1[0], row.ud(), tmp.ud(), 0);

        // The expert's W and S: base + (e * rows_total) * row bytes, 64-bit.
        mul(1, erow, rt, e.uw(0));
        addProduct64(WE, W, erow, kh, t0, t1, t64);
        addProduct64(SE, S, erow, nb, t0, t1, t64);

        // X: a row is 2k bytes; sub-group sg starts at chunk sg (256 sg bytes). gu reads token row route / topk:
        // floor((j + 0.5) / topk) is exact in FP32 for j < 2^16. No float-to-integer move: the FP32 pipe adds 2^23 and
        // the integer pipe masks the mantissa, so both pipes agree on the dependency.
        shl(1, xstride, K, 1);
        shl(1, xsg, sg, 8);
        if (gu) {
            mov(1, topkf, TOPK);
            math(1, MathFunction::inv, invk, topkf);
        }

        // Word shift counts for the nibble pairs: (12, 8) for bytes 0 and 2 of a dword, (4, 0) for bytes 1 and 3.
        mov(16, GRF(rSH0).ud(), 0x0008000Cu);
        mov(16, GRF(rSH1).ud(), 0x00000004u);
        mov(16, GRF(rTX).ud(), 0u);
        mov(16, GRF(rTX + 1).ud(), 0u);

        // phi * 2^14 = bf16(amax[e]) / bf16(den[0]) * 16384: the reciprocal, then one Newton step on the quotient.
        mov(1, ph.bf(0), GRF(rLD0).f(0));
        mov(1, ph.bf(2), GRF(rLD1).f(0));
        mov(1, ph.ud(2), ph.uw(0));
        shl(1, ph.ud(2), ph.ud(2), 16);
        mov(1, ph.ud(3), ph.uw(2));
        shl(1, ph.ud(3), ph.ud(3), 16);
        math(1, MathFunction::inv, ph.f(4), ph.f(3));
        mul(1, ph.f(5), ph.f(2), ph.f(4));
        mad(1, ph.f(6), ph.f(2), -ph.f(3), ph.f(5));
        mad(1, ph.f(5), ph.f(5), ph.f(6), ph.f(4));
        mul(1, phi14, ph.f(5), 16384.0f);

        // A batch: take up to 8 members, lowest route first, off the 256-bit mask (msk ud 0-7).
        mark(lBatch);
        mov(1, live, 0);
        for (int m = 0; m < MAXH; m++) {
            if (m > 0) {
                or_(1, t0, msk.ud(0), msk.ud(1));
                or_(1, t1, msk.ud(2), msk.ud(3));
                or_(1, t0, t0, t1);
                or_(1, t1, msk.ud(4), msk.ud(5));
                or_(1, t0, t0, t1);
                or_(1, t1, msk.ud(6), msk.ud(7));
                or_(1, t0, t0, t1);
                cmp(1 | eq | f0[0], t0, 0u);
                jmpi(1 | f0[0], lGot);
            }
            mov(1, j, 0u);
            mov(1, widx, 0u);
            for (int w = 7; w >= 0; w--) {
                fbl(1, t0, msk.ud(w));
                add(1, t0, t0, uint32_t(32 * w));
                cmp(1 | ne | f0[0], msk.ud(w), 0u);
                sel(1 | f0[0], j, t0, j);
                sel(1 | ~f0[0], widx, widx, uint32_t(w));
            }
            for (int w = 0; w < 8; w++) {
                add(1, t0, msk.ud(w), int32_t(-1));
                and_(1, t0, t0, msk.ud(w));
                cmp(1 | eq | f0[0], widx, uint32_t(w));
                sel(1 | f0[0], msk.ud(w), t0, msk.ud(w));
            }
            mov(1, mem.ud(m), j);
            if (gu) {
                mov(1, fj, j);
                add(1, fj, fj, 0.5f);
                mul(1, fj, fj, invk);
                rndd(1, fj, fj);
                add(1, fj, fj, 8388608.0f);                // 2^23 + row: the row in the low mantissa bits
                and_(1, xrow, fj.ud(), 0x007FFFFFu);
            } else {
                mov(1, xrow, j);
            }
            mul(1, t0, xstride, xrow.uw(0));
            add(1, GRF(rXA + m).uq(0), X, t0);
            add(1, GRF(rXA + m).uq(0), GRF(rXA + m).uq(0), xsg);
            mov(32, GRF(rACC + 2 * m).f(), 0.0f);
            add(1, live, live, 1);
        }
        mark(lGot);

        // The lane's chunk sg: W at row * k/2 + 64 sg, S at row * k/16 + 8 sg (again for each batch).
        mul(16, tmp.ud(), row.ud(), kh.uw(0));
        shl(1, t0, sg, 6);
        add(16, tmp.ud(), tmp.ud(), t0);
        laneAddr(GRF(rWA), tmp, WE);
        add(16, GRF(rWA2).uq(), GRF(rWA).uq(), 32);
        mul(16, tmp.ud(), row.ud(), nb.uw(0));
        shl(1, t0, sg, 3);
        add(16, tmp.ud(), tmp.ud(), t0);
        laneAddr(GRF(rSA), tmp, SE);

        // The pipeline: chunk c decodes from one buffer while chunk c + KS loads into the other.
        mov(1, c, sg);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        loadChunk(buf0, live);
        mark(lLoop);
        add(1, cn, c, KSG);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip0);
        loadChunk(buf1, live);
        mark(lSkip0);
        decodeChunk(buf0, live);
        mov(1, c, cn);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        add(1, cn, c, KSG);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip1);
        loadChunk(buf0, live);
        mark(lSkip1);
        decodeChunk(buf1, live);
        mov(1, c, cn);
        cmp(1 | lt | f0[0], c, chunks);
        jmpi(1 | f0[0], lLoop);

        // The slices meet: every sub-group writes member m's sum at m * 192 + sg * 64 + 4 lane, one barrier, then
        // sub-group 0 adds them in sub-group order (the 1-row kernel's order) and writes each member's rows.
        mark(lReduce);
        shl(16, tmp.ud(), lane.ud(), 2);
        shl(1, t0, sg, 6);
        add(16, tmp.ud(), tmp.ud(), t0);
        for (int m = 0; m < MAXH; m++) {
            const GRF acc = GRF(rACC + 2 * m);
            if (m > 0) {
                cmp(1 | le | f1[1], live, m);
                jmpi(1 | f1[1], lStored);
                add(16, tmp.ud(), tmp.ud(), SLOT);
            }
            add(16, acc.f(), acc.f(), GRF(rACC + 2 * m + 1).f());
            store.slm(16, scattered(DataSizeLSC::D32, 1), SLM, tmp, acc);
        }
        mark(lStored);
        // The stores above fork 8 ways at the jumps: wait for every send's source read here, so no later write to the
        // address or the accumulators races a store still reading them.
        sync(SyncFunction::allrd);
        slmfence(GRF(rFENCE), r0);
        wrdep(GRF(rFENCE));
        barrier(GRF(rBAR), r0);
        cmp(1 | eq | f0[0], sg, 0);
        jmpi(1 | ~f0[0], lNext);

        // Sub-group 0, member em = 0 .. live - 1; mem ud 0 is always the current member's route.
        const GRF eb = GRF(rBB), ea1 = GRF(rBB + 1), ea2 = GRF(rBB + 2), p0 = GRF(rBB + 3), p1 = GRF(rBB + 4),
                  p2 = GRF(rBB + 5), sum = GRF(rBB + 6), oidx = GRF(rBB + 7), data = GRF(rBB + 8), qb = GRF(rBB + 9);
        mov(1, em, 0);
        shl(16, eb.ud(), lane.ud(), 2);
        mark(lEpi);
        add(16, ea1.ud(), eb.ud(), 64);
        add(16, ea2.ud(), eb.ud(), 128);
        load.slm(16, p0, scattered(DataSizeLSC::D32, 1), SLM, eb);
        load.slm(16, p1, scattered(DataSizeLSC::D32, 1), SLM, ea1);
        load.slm(16, p2, scattered(DataSizeLSC::D32, 1), SLM, ea2);
        add(16, sum.f(), p0.f(), p1.f());
        add(16, sum.f(), sum.f(), p2.f());
        mul(16, sum.f(), sum.f(), phi14);
        if (gu) {
            // Gate and up apart through sub-group 0's own 64 bytes at TRANS: store the 16 sums by lane, then lanes 0-7
            // load bytes 8 i (gate) and 8 i + 4 (up), each into its own GRF from subregister 0 (no strided read).
            const GRF ta = GRF(rBB + 10), ga = GRF(rBB + 11), ua = GRF(rBB + 12);
            const GRF g = GRF(rBB + 13), u = GRF(rBB + 14), cg = GRF(rBB + 15), cu = GRF(rBB + 16),
                      sig = GRF(rBB + 17), out = GRF(rBB + 18);
            const GRF tmps[10] = {GRF(rBB + 19), GRF(rBB + 20), GRF(rBB + 21), GRF(rBB + 22), GRF(rBB + 23),
                                  GRF(rBB + 24), GRF(rBB + 25), GRF(rBB + 26), GRF(rBB + 27), GRF(rBB + 28)};
            shl(16, ta.ud(), lane.ud(), 2);
            add(16, ta.ud(), ta.ud(), TRANS);
            store.slm(16, scattered(DataSizeLSC::D32, 1), SLM, ta, sum);
            slmfence(GRF(rFENCE), r0);
            wrdep(GRF(rFENCE));
            and_(16, ga.ud(), lane.ud(), 7);
            shl(16, ga.ud(), ga.ud(), 3);
            add(16, ga.ud(), ga.ud(), TRANS);
            add(16, ua.ud(), ga.ud(), 4);
            load.slm(16, g, scattered(DataSizeLSC::D32, 1), SLM, ga);
            load.slm(16, u, scattered(DataSizeLSC::D32, 1), SLM, ua);
            roundBf16(g, qb);
            roundBf16(u, qb);
            softCap(cg, g, 4.0, tmps);
            softCap(cu, u, 25.0, tmps);
            // sigmoid(g) = 1 / (1 + 2^(-g log2 e)), g clamped at -80 so no infinity forms.
            sel(8 | ge, sig.f(), g.f(), -80.0f);
            mul(8, sig.f(), sig.f(), float(-1.4426950408889634));
            math(8, MathFunction::exp, sig.f(), sig.f());
            add(8, sig.f(), sig.f(), 1.0f);
            math(8, MathFunction::inv, sig.f(), sig.f());
            mul(8, out.f(), cg.f(), sig.f());
            mul(8, out.f(), out.f(), cu.f());
            mov(16, data.ud(), 0u);
            mov(8, qb.bf(0)(1), out.f());
            mov(8, data.ud(), qb.uw(0)(1));
        } else {
            mov(16, qb.bf(0)(1), sum.f());
            mov(16, data.ud(), qb.uw(0)(1));
        }
        outIndex(gu, oidx, tile, N, t0);
        storeOut(oidx, data, N, mem.ud(0), Y, t0);
        for (int m = 0; m + 1 < MAXH; m++) mov(1, mem.ud(m), mem.ud(m + 1));
        add(16, eb.ud(), eb.ud(), SLOT);
        add(1, em, em, 1);
        cmp(1 | lt | f0[0], em, live);
        jmpi(1 | f0[0], lEpi);

        // More members (only when more than 8 routes share the expert): all sub-groups wait until sub-group 0 has read
        // the local sums, then take the next batch.
        mark(lNext);
        or_(1, t0, msk.ud(0), msk.ud(1));
        or_(1, t1, msk.ud(2), msk.ud(3));
        or_(1, t0, t0, t1);
        or_(1, t1, msk.ud(4), msk.ud(5));
        or_(1, t0, t0, t1);
        or_(1, t1, msk.ud(6), msk.ud(7));
        or_(1, t0, t0, t1);
        cmp(1 | eq | f0[0], t0, 0u);
        jmpi(1 | f0[0], lEnd);
        barrier(GRF(rBAR), r0);
        jmpi(1, lBatch);

        // e >= experts: the same rows as the decode would write, all zero.
        mark(lZero);
        mov(16, GRF(rBB + 1).ud(), 0u);
        outIndex(gu, GRF(rBB), tile, N, t0);
        storeOut(GRF(rBB), GRF(rBB + 1), N, route, Y, t0);

        mark(lEnd);
        epilogue();
    }
};

}  // namespace ink2
