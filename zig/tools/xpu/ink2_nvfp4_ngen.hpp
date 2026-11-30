// Inkling 2 Mini's NVFP4 one-row decode in Xe2 assembly (nGEN): tf_ink2_nvfp4_gu_ngen and tf_ink2_nvfp4_down_ngen,
// XPU_NVFP4_FAST=3. Same arguments, grid and arithmetic as tf_ink2_nvfp4_{gu,down}_fp16 in experts_fast.cl.
//
// One work-group: 3 sub-groups of 16 lanes (KS = 3) over one 16-row tile of one route. Lane n owns row tile * 16 + n.
// Sub-group sg decodes the 128-weight chunks c = sg, sg + 3, ... of k; the three slices meet in 192 bytes of local memory.
//
// The weights reach the DPAS without a multiply. With cr0 |= 0x14C0 (FP16 and FP32 denormals kept), the FP16 bits
// ((n & 8) << 12) | ((n & 7) << 9) are exactly e2m1(n) * 2^-14 for all 16 nibbles. Each lane builds them with three
// integer instructions a B register: a word shift that puts the nibble in bits 12 to 15, an arithmetic shift right by
// 3 (bit 15 keeps the sign, bits 9 to 11 get the magnitude), and a mask with 0x8E00 (done on two registers at once).
// The activation converts BF16 to FP16 once a chunk. The 2^14 goes back in the per-expert factor, once a row.
//
// The chunk loop is software pipelined: the W, S and X loads of chunk c + 3 go into the other register buffer before
// the decode of chunk c starts. X is one uniform 256-byte block load a chunk. No local memory and no shuffle in the loop.
#pragma once
#include <cstdint>

#include "ngen_elf.hpp"

namespace ink2 {
using namespace ngen;

// Sub-groups a work-group: the k slices of one tile.
static constexpr int KS = 3;

template <HW hw>
class Nvfp4Decode : public ELFCodeGenerator<hw> {
    NGEN_FORWARD_ELF(hw)

    // Registers. r0 is the thread header, r1 to r3 the local IDs, the arguments start at r4.
    static constexpr int rS = 10;          // scalar ud values
    static constexpr int rQ = 11;          // scalar 64-bit addresses
    static constexpr int rPH = 12;         // the per-expert factor
    static constexpr int rAD0 = 13, rAD1 = 14, rLD0 = 15, rLD1 = 16;   // scalar load addresses and results
    static constexpr int rLANE = 17, rTMP = 18, rROW = 19;
    static constexpr int rWA = 20, rWA2 = 22, rSA = 24, rXA = 26;      // W (two halves) and S: 64-bit a lane; X: scalar
    static constexpr int rSH0 = 27, rSH1 = 28;                         // word shift counts (12, 8) and (4, 0)
    static constexpr int rACC = 29;                                    // 2 registers: blocks 0-3 and 4-7 of each chunk
    static constexpr int rTX = 31;                                     // 2 registers: BF16 << 16 as FP32
    static constexpr int rA = 33;                                      // 8 registers: X of block u as FP16
    static constexpr int rB0 = 41, rB1 = 49;                           // 8 registers each: the DPAS B operand
    static constexpr int rD = 57;                                      // 8 registers: DPAS results
    static constexpr int rSC = 65;                                     // 8 registers: the E4M3 scales as FP32
    static constexpr int rW0 = 73, rS0 = 89, rX0 = 91;                 // buffer 0: W 16, S 2, X 4 registers
    static constexpr int rW1 = 95, rS1 = 111, rX1 = 113;               // buffer 1
    static constexpr int rT64 = 117;                                   // 2 registers: 64-bit lane addresses
    static constexpr int rBAR = 119, rFENCE = 120;
    // r124 to r127: epilogue() and the argument load.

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

    // The W, S and X loads of the next chunk into `buf`, then the addresses step KS chunks.
    void loadChunk(const Buf &buf) {
        load.ugm(16, GRF(buf.w), scattered(DataSizeLSC::D32, 8), A64, GRF(rWA));
        load.ugm(16, GRF(buf.w + 8), scattered(DataSizeLSC::D32, 8), A64, GRF(rWA2));
        load.ugm(16, GRF(buf.s), scattered(DataSizeLSC::D32, 2), A64, GRF(rSA));
        load.ugm(1, GRF(buf.x), block(DataSizeLSC::D32, 64), A64, GRF(rXA));
        add(16, GRF(rWA).uq(), GRF(rWA).uq(), 64 * KS);
        add(16, GRF(rWA2).uq(), GRF(rWA2).uq(), 64 * KS);
        add(16, GRF(rSA).uq(), GRF(rSA).uq(), 8 * KS);
        add(1, GRF(rXA).uq(0), GRF(rXA).uq(0), 256 * KS);
    }

    // One chunk of 8 blocks from `buf`: X to FP16, the nibbles to FP16 B registers, 8 DPAS, the scales, 4 FMA.
    void decodeChunk(const Buf &buf) {
        for (int u = 0; u < 8; u++) {
            const GRF tx = GRF(rTX + (u & 1));
            mov(16, tx.uw(1)(2), GRF(buf.x + u / 2).uw((u & 1) * 16)(1));   // BF16 << 16: the low words stay zero
            mov(16, GRF(rA + u).hf(0)(1), tx.f());
        }
        for (int u = 0; u < 8; u++) {
            const int bb = (u & 1) ? rB1 : rB0;
            const GRF w0 = GRF(buf.w + 2 * u), w1 = GRF(buf.w + 2 * u + 1);
            // B[q] holds weights 2q and 2q + 1 of the block: byte q & 3 of w0 (q < 4) or w1. Words 2n and 2n + 1 of the
            // register both read word (q & 3) >> 1 of lane n's dword, shifted left 12 - 4j for nibble j of that word.
            for (int q = 0; q < 8; q++) {
                const GRF w = q < 4 ? w0 : w1;
                const int qq = q & 3;
                shl(32, GRF(bb + q).uw(), w.uw(qq >> 1)(2, 2, 0), GRF((qq & 1) ? rSH1 : rSH0).uw());
            }
            for (int q = 0; q < 8; q++) asr(32, GRF(bb + q).w(), GRF(bb + q).w(), 3);
            for (int q = 0; q < 8; q += 2) and_(32, GRF(bb + q).ud(), GRF(bb + q).ud(), 0x8E008E00u);
            // Block u = j + 4h writes D + 2j + h: the scale pass then takes blocks j and j + 4 in one SIMD32 FMA.
            dpas(16, 8, 1, GRF(rD + 2 * (u & 3) + u / 4).f(), null.f(), GRF(bb).hf(), GRF(rA + u).hf());
        }
        // Scale byte j of S dword h is block j + 4h: (byte & 0x7f) << 20 is e4m3 * 2^-120 as FP32 bits.
        for (int j = 0; j < 4; j++) {
            const GRF sc = GRF(rSC + 2 * j);
            if (j < 3)
                shl(32, sc.ud(), GRF(buf.s).ud(), 20 - 8 * j);
            else
                shr(32, sc.ud(), GRF(buf.s).ud(), 4);
            and_(32, sc.ud(), sc.ud(), 0x07F00000u);
            mul(32, sc.f(), sc.f(), 0x1p120f);
            mad(32, GRF(rACC).f(), GRF(rACC).f(), sc.f(), GRF(rD + 2 * j).f());
        }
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

    // dst = C * tanh(x / C), SIMD8 from subregister 0. e = 2^(-2|x| / (C ln 2)) in (0, 1] never overflows and
    // tanh = (1 - e) / (1 + e); below |x / C| = 1/16 the odd series y (1 - y^2/3 + 2 y^4/15) keeps the relative error
    // under 2^-26. The sign of x is put back last.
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
    Nvfp4Decode(Product product, bool gu) : ELFCodeGenerator<hw>(product) {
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
        externalName(gu ? "tf_ink2_nvfp4_gu_ngen" : "tf_ink2_nvfp4_down_ngen");
        requireSIMD(16);
        // 256 GRF a thread, the mode every other decode image runs at: the kernel uses r0 to r127 and spills nothing,
        // so the mode costs no register and the driver never switches STATE_COMPUTE_MODE between it and its neighbours.
        requireGRF(256);
        requireLocalID(1);
        requireDPAS();
        requireSLM(KS * 16 * 4);
        requireBarrier();
        requireWorkgroup(16 * KS, 1, 1);
        finalizeInterface();

        setDefaultNoMask();
        setDefaultAutoSWSB(true);
        prologue();
        or_(1, cr0, cr0, uint16_t(0x14C0));            // IEEE rounding, f16/f32/f64 denormals kept (like oneDNN)

        const auto X = getArgument("X"), W = getArgument("W"), S = getArgument("S"), AMAX = getArgument("amax"),
                   DEN = getArgument("den"), IDS = getArgument("ids"), Y = getArgument("Y"), K = getArgument("k"),
                   N = getArgument("n"), TOPK = getArgument("topk"), EXPERTS = getArgument("experts");

        const GRF s = GRF(rS), q = GRF(rQ), ph = GRF(rPH);
        const Subregister e = s.ud(0), rt = s.ud(1), sg = s.ud(2), chunks = s.ud(3), c = s.ud(4), cn = s.ud(5);
        const Subregister kh = s.ud(6), nb = s.ud(7), t0 = s.ud(8), t1 = s.ud(9), t2 = s.ud(10), xrow = s.ud(11);
        const Subregister tile = s.ud(12), route = s.ud(13), erow = s.ud(14);
        const Subregister WE = q.uq(0), SE = q.uq(1), XR = q.uq(2), t64 = q.uq(3);
        const Subregister phi14 = ph.f(7);
        const GRF lane = GRF(rLANE), tmp = GRF(rTMP), row = GRF(rROW);
        const Buf buf0{rW0, rS0, rX0}, buf1{rW1, rS1, rX1};
        Label lZero, lReduce, lLoop, lSkip0, lSkip1, lSg0, lEnd;

        mov(1, tile, r0.ud(1));
        mov(1, route, r0.ud(6));
        shr(1, sg, getLocalID(0).uw(0), 4);
        mov(16, lane.ud(), getLocalID(0).uw(0)(1));
        and_(16, lane.ud(), lane.ud(), 15);

        // e = ids[route]; an id past the table (a split rank's packed one) writes zero and reads nothing.
        shl(1, t0, route, 2);
        add(1, GRF(rAD0).uq(0), IDS, t0);
        load.ugm(1, GRF(rLD0), block(DataSizeLSC::D32, 1), A64, GRF(rAD0));
        mov(1, e, GRF(rLD0).ud(0));
        cmp(1 | ge | f0[0], e, EXPERTS);
        jmpi(1 | f0[0], lZero);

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

        // The lane's chunk sg: W at row * k/2 + 64 sg, S at row * k/16 + 8 sg.
        mul(16, tmp.ud(), row.ud(), kh.uw(0));
        shl(1, t0, sg, 6);
        add(16, tmp.ud(), tmp.ud(), t0);
        laneAddr(GRF(rWA), tmp, WE);
        add(16, GRF(rWA2).uq(), GRF(rWA).uq(), 32);
        mul(16, tmp.ud(), row.ud(), nb.uw(0));
        shl(1, t0, sg, 3);
        add(16, tmp.ud(), tmp.ud(), t0);
        laneAddr(GRF(rSA), tmp, SE);

        // X row: the one token's row (0) for gu, since the call has one row and routes <= topk; the route for down.
        if (gu)
            mov(1, xrow, 0);
        else
            mov(1, xrow, route);
        shl(1, t2, K, 1);
        mul(1, t0, t2, xrow.uw(0));
        add(1, XR, X, t0);
        shl(1, t0, sg, 8);
        add(1, GRF(rXA).uq(0), XR, t0);

        // Word shift counts for the nibble pairs: (12, 8) for bytes 0 and 2 of a dword, (4, 0) for bytes 1 and 3.
        mov(16, GRF(rSH0).ud(), 0x0008000Cu);
        mov(16, GRF(rSH1).ud(), 0x00000004u);
        mov(16, GRF(rTX).ud(), 0u);
        mov(16, GRF(rTX + 1).ud(), 0u);
        mov(16, GRF(rACC).f(), 0.0f);
        mov(16, GRF(rACC + 1).f(), 0.0f);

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

        // The pipeline: chunk c decodes from one buffer while chunk c + KS loads into the other.
        mov(1, c, sg);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        loadChunk(buf0);
        mark(lLoop);
        add(1, cn, c, KS);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip0);
        loadChunk(buf1);
        mark(lSkip0);
        decodeChunk(buf0);
        mov(1, c, cn);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        add(1, cn, c, KS);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip1);
        loadChunk(buf0);
        mark(lSkip1);
        decodeChunk(buf1);
        mov(1, c, cn);
        cmp(1 | lt | f0[0], c, chunks);
        jmpi(1 | f0[0], lLoop);

        // The three slices meet: sub-groups 1 and 2 write part[sg * 16 + lane], sub-group 0 adds them in order.
        mark(lReduce);
        add(16, GRF(rACC).f(), GRF(rACC).f(), GRF(rACC + 1).f());
        shl(16, tmp.ud(), lane.ud(), 2);
        cmp(1 | eq | f0[0], sg, 0);
        jmpi(1 | f0[0], lSg0);
        shl(1, t0, sg, 6);
        add(16, tmp.ud(), tmp.ud(), t0);
        store.slm(16, scattered(DataSizeLSC::D32, 1), SLM, tmp, GRF(rACC));
        slmfence(GRF(rFENCE), r0);
        wrdep(GRF(rFENCE));
        barrier(GRF(rBAR), r0);
        jmpi(1, lEnd);

        mark(lSg0);
        barrier(GRF(rBAR), r0);
        const GRF p1 = GRF(rA), p2 = GRF(rA + 1), a2 = GRF(rA + 2), sum = GRF(rACC);
        add(16, tmp.ud(), tmp.ud(), 64);
        add(16, a2.ud(), tmp.ud(), 64);
        load.slm(16, p1, scattered(DataSizeLSC::D32, 1), SLM, tmp);
        load.slm(16, p2, scattered(DataSizeLSC::D32, 1), SLM, a2);
        add(16, sum.f(), sum.f(), p1.f());
        add(16, sum.f(), sum.f(), p2.f());
        mul(16, sum.f(), sum.f(), phi14);

        // Epilogue registers: the decode buffers are free now.
        const GRF oidx = GRF(rB0), data = GRF(rB0 + 1), qb = GRF(rB0 + 2), rr = GRF(rB0 + 3);
        if (gu) {
            // Even lanes are gate rows, odd lanes up rows. Gate and up each take their own GRF from subregister 0, SIMD8:
            // no 32-bit operand starts at the upper half of a GRF (B70 read r61.8 SIMD8 as r61.0, see the receipt). Both
            // round to BF16, the soft caps (C = 4 gate, C = 25 up) and the sigmoid on the gate follow.
            const GRF g = GRF(rB1), u = GRF(rB1 + 1), cg = GRF(rB1 + 2), cu = GRF(rB1 + 3), sig = GRF(rB1 + 4),
                      out = GRF(rB1 + 5);
            const GRF tmps[10] = {GRF(rB1 + 6), GRF(rB1 + 7), GRF(rD), GRF(rD + 1), GRF(rD + 2),
                                  GRF(rD + 3), GRF(rD + 4), GRF(rD + 5), GRF(rD + 6), GRF(rD + 7)};
            // Gate and up apart through sg 0's own 64 bytes of SLM (bytes 0-63, which no other sub-group writes): store
            // the 16 sums by lane, then lanes 0-7 load bytes 8 i (gate) and 8 i + 4 (up). No strided or odd-subregister
            // register read (B70 read r29.1<8;4,2>:f as r29.0, see the receipt). Lanes 8-15 load a copy of lanes 0-7.
            shl(16, tmp.ud(), lane.ud(), 2);
            store.slm(16, scattered(DataSizeLSC::D32, 1), SLM, tmp, sum);
            slmfence(GRF(rFENCE), r0);
            wrdep(GRF(rFENCE));
            and_(16, a2.ud(), lane.ud(), 7);
            shl(16, a2.ud(), a2.ud(), 3);
            add(16, p1.ud(), a2.ud(), 4);
            load.slm(16, g, scattered(DataSizeLSC::D32, 1), SLM, a2);
            load.slm(16, u, scattered(DataSizeLSC::D32, 1), SLM, p1);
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
        storeOut(oidx, data, N, route, Y, t0);
        jmpi(1, lEnd);

        // e >= experts: the same rows as the decode would write, all zero.
        mark(lZero);
        mov(16, GRF(rB0 + 1).ud(), 0u);
        outIndex(gu, GRF(rB0), tile, N, t0);
        storeOut(GRF(rB0), GRF(rB0 + 1), N, route, Y, t0);

        mark(lEnd);
        epilogue();
    }
};

}  // namespace ink2
