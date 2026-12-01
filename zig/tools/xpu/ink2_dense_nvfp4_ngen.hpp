// WP-4A: DFlash 2's dense projections in NVFP4 (TF_DFLASH2_Q4=1) in Xe2 assembly (nGEN): tf_ink2_dense_nvfp4_ngen.
//
//   out_s[r][n] = bf16( sum_k X[r][k] * e2m1(W_s[n][k]) * e4m3(S_s[n][k / 16]) * outer_s[n] )
//
// Arguments: (X, W0, W1, W2, Y0, Y1, Y2, k, n0, n1, n2, rows). X is BF16 [rows][k]. Up to three segments share X:
// segment s has n_s output rows (n_s % 16 == 0, 0 for an unused segment), its matrix in one buffer W_s and its BF16
// output Y_s [rows][n_s]. k % 256 == 0.
//
// One matrix buffer (dflash2_nvfp4.zig writes it, and its tests pin every offset):
//  - codes at 0, n * k / 2 bytes, in 16-row tiles of 128-column chunks. Chunk c of tile t is 1024 bytes at
//    (t * k / 128 + c) * 1024: dword j (columns 8 j .. 8 j + 7 of the chunk) of the tile's row l is at j * 64 + 4 l.
//    One 256-byte block load is then 4 registers, register j holding dword j of all 16 rows.
//  - scales at n * k / 2, n * k / 16 bytes: chunk c of tile t is 128 bytes at (t * k / 128 + c) * 128, dword h (the
//    E4M3 bytes of blocks 4 h .. 4 h + 3 of the chunk) of row l at h * 64 + 4 l.
//  - outer at n * k * 9 / 16: one FP32 a row (row amax / 2688).
//
// Grid (sum n_s / 16, ceil(rows / 8), 1). Work-group: KSG = 4 sub-groups of 16 lanes over one 16-row tile; sub-group
// sg decodes chunks sg, sg + 4, ... of k. Lane l owns output row tile * 16 + l. The group's batch rows are
// r0 = group_id(1) * 8 .. r0 + live - 1, live = min(8, rows - r0). Batch rows at or past live read row r0 + live - 1
// again (no out-of-bounds read) and are never stored.
//
// A chunk (16 rows x 128 columns = 8 blocks of 16): the W, S and X loads of the next chunk go to the other register
// buffer first. Then the 8 scales decode to FP32, and each block u:
//  - unpacks to 8 FP16 B registers with no multiply (WP-1A): each weight is e2m1 * 2^-14 (the FP16 exponent bias
//    trick, so cr0 keeps FP16 denormals);
//  - the 8 batch rows' 16 columns go BF16 -> FP32 (word move) -> * 2^-4 -> FP16 into the 4-register DPAS A tile; the
//    2^-4 keeps every |x| < 2^20 finite in FP16;
//  - one dpas.8x8 gives the 8 rows' block sums for the 16 output rows;
//  - 8 FMAs add sum * scale to the rows' FP32 accumulators.
// After the loop the 4 sub-groups meet in 1536 bytes of local memory (sub-groups 1-3 store their 8 accumulators, one
// barrier), and sub-group 0 adds them in sub-group order, multiplies by outer * 2^18 (the 2^14 and 2^4 back) and stores
// the live rows as BF16.
//
// Xe2 rules (docs/wp1a-nvfp4-receipt.md, docs/wp3b2-nvfp4-mr-receipt.md): every SIMD8 or SIMD16 32-bit operand starts
// at subregister 0, no strided or odd-subregister 32-bit region, 256 GRF, no spill, no address register.
#pragma once
#include <cstdint>

#include "ngen_elf.hpp"

namespace ink2 {
using namespace ngen;

template <HW hw>
class DenseNvfp4 : public ELFCodeGenerator<hw> {
    NGEN_FORWARD_ELF(hw)

public:
    static constexpr int KSG = 4;               // sub-groups a work-group: the k slices of one tile
    static constexpr int MAXR = 8;              // batch rows a work-group (the dpas repeat count)
    static constexpr int PART = 16 * MAXR * 4;  // local bytes of one sub-group's 8 accumulators
    static constexpr int SLM_BYTES = (KSG - 1) * PART;

private:
    // Registers. r0 is the thread header, r1 the local IDs, the arguments start at r4. r252 to r254: epilogue().
    static constexpr int rS = 8, rS2 = 9, rQ = 10;
    static constexpr int rLANE = 11, rTMP = 12;
    static constexpr int rSH0 = 13, rSH1 = 14;          // word shift counts (12, 8) and (4, 0)
    static constexpr int rWA = 15;                      // 4 registers: W block-load addresses (scalar uq)
    static constexpr int rSA = 19;                      // S block-load address
    static constexpr int rXA = 20;                      // 8 registers: batch row m's X address
    static constexpr int rT64 = 28;                     // 2 registers: 64-bit lane addresses
    static constexpr int rBAR = 30, rFENCE = 31;
    static constexpr int rSC = 32;                      // 8 registers: the E4M3 scales as FP32 (pairs j, j + 4)
    static constexpr int rT = 40;                       // 8 registers: batch row m's 16 columns, BF16 << 16
    static constexpr int rU = 48;                       // 8 registers: row pairs as FP32 * 2^-4
    static constexpr int rA = 56;                       // 2 x 4 registers: the DPAS A tile (8 rows x 16 FP16)
    static constexpr int rBB = 64;                      // 2 x 8 registers: the DPAS B registers of one block
    static constexpr int rD = 80;                       // 2 x 8 registers: dpas results (8 rows)
    static constexpr int rACC = 96;                     // 8 registers: the batch rows' FP32 sums
    static constexpr int rOA = 104, rOUT = 105, rOSC = 106, rYA = 107;   // rYA: 2 registers
    static constexpr int rW0 = 110, rS0 = 126, rX0 = 128;  // buffer 0: W 16, S 2, X 4 a batch row
    static constexpr int rW1 = 160, rS1 = 176, rX1 = 178;  // buffer 1, to r209
    static constexpr int rP = rW0;                      // sub-group 0's reduce: 3 x 8 registers, after the loop
    static_assert(rX1 + 4 * MAXR <= 252, "registers");
    static_assert(rP + (KSG - 1) * MAXR <= rX1 + 4 * MAXR, "reduce registers");

    struct Buf {
        int w, s, x;
    };

    // The lane addresses (two uq registers) of base + the lane's ud value in `off`.
    void laneAddr(const GRF &dst, const GRF &off, const Subregister &base) {
        mov(16, GRF(rT64).ud(0)(2), off.ud());
        mov(16, GRF(rT64).ud(1)(2), 0);
        add(16, dst.uq(), GRF(rT64).uq(), base(0, 1, 0));
    }

    // The W, S and X loads of the next chunk into `buf`, then every address steps KSG chunks.
    void loadChunk(const Buf &buf) {
        for (int q = 0; q < 4; q++) load.ugm(1, GRF(buf.w + 4 * q), block(DataSizeLSC::D32, 64), A64, GRF(rWA + q));
        load.ugm(1, GRF(buf.s), block(DataSizeLSC::D32, 32), A64, GRF(rSA));
        for (int m = 0; m < MAXR; m++) load.ugm(1, GRF(buf.x + 4 * m), block(DataSizeLSC::D32, 64), A64, GRF(rXA + m));
        for (int q = 0; q < 4; q++) add(1, GRF(rWA + q).uq(0), GRF(rWA + q).uq(0), 1024 * KSG);
        add(1, GRF(rSA).uq(0), GRF(rSA).uq(0), 128 * KSG);
        for (int m = 0; m < MAXR; m++) add(1, GRF(rXA + m).uq(0), GRF(rXA + m).uq(0), 256 * KSG);
    }

    // Block u's 8 B registers into set `set` (the WP-1A nibble unpack: e2m1 * 2^-14 as FP16, no multiply).
    void unpackB(const Buf &buf, int u, int set) {
        const int bb = rBB + 8 * set;
        const GRF w0 = GRF(buf.w + 2 * u), w1 = GRF(buf.w + 2 * u + 1);
        for (int q = 0; q < 8; q++) {
            const GRF w = q < 4 ? w0 : w1;
            const int qq = q & 3;
            shl(32, GRF(bb + q).uw(), w.uw(qq >> 1)(2, 2, 0), GRF((qq & 1) ? rSH1 : rSH0).uw());
        }
        for (int q = 0; q < 8; q++) asr(32, GRF(bb + q).w(), GRF(bb + q).w(), 3);
        for (int q = 0; q < 8; q += 2) and_(32, GRF(bb + q).ud(), GRF(bb + q).ud(), 0x8E008E00u);
    }

    // Block u's columns of the 8 batch rows into A set `set`: row 2p in the low half of register p, row 2p + 1 in
    // the high half. Each row: BF16 -> FP32 by a word move (rT low words stay zero), * 2^-4 into rU, FP32 -> FP16.
    // B70 silicon fix (ink-arch 2026-12-01): a SIMD32 FP32 -> FP16 move into one register corrupts the high half
    // (the odd rows). Every step is SIMD16 now, and every FP32 -> FP16 move writes subregister 0 (the MR kernels'
    // proven form). Row 2p + 1 converts into rU + 2p (free after row 2p's move), then a 16-bit move puts it in the
    // high half.
    void packA(const Buf &buf, int u, int set) {
        for (int p = 0; p < MAXR / 2; p++) {
            const GRF a = GRF(rA + 4 * set + p), u0 = GRF(rU + 2 * p), u1 = GRF(rU + 2 * p + 1);
            for (int h = 0; h < 2; h++) {
                const int m = 2 * p + h;
                mov(16, GRF(rT + m).uw(1)(2), GRF(buf.x + 4 * m + u / 2).uw((u & 1) * 16)(1));
            }
            mul(16, u0.f(), GRF(rT + 2 * p).f(), 0.0625f);
            mul(16, u1.f(), GRF(rT + 2 * p + 1).f(), 0.0625f);
            mov(16, a.hf(0)(1), u0.f());
            mov(16, u0.hf(0)(1), u1.f());
            mov(16, a.uw(16)(1), u0.uw(0)(1));
        }
    }

    // Block u's 8 FMAs: acc[m] += dpas row m * the block's scale.
    void scaleAdd(int u) {
        const GRF sc = GRF(rSC + 2 * (u & 3) + u / 4);
        for (int m = 0; m < MAXR; m++)
            mad(16, GRF(rACC + m).f(), GRF(rACC + m).f(), sc.f(), GRF(rD + 8 * (u & 1) + m).f());
    }

    // One chunk from `buf`: the scales, then the 8 blocks, the FMAs of block u - 1 after the dpas of block u.
    void decodeChunk(const Buf &buf) {
        // Scale byte j of S dword h is block j + 4h: (byte & 0x7f) << 20 is e4m3 * 2^-120 as FP32 bits.
        // SIMD16, one register a step (no SIMD32 outside the unpack, which is the MR kernels' exact form).
        for (int j = 0; j < 4; j++)
            for (int h = 0; h < 2; h++) {
                const GRF sc = GRF(rSC + 2 * j + h);
                if (j < 3)
                    shl(16, sc.ud(), GRF(buf.s + h).ud(), 20 - 8 * j);
                else
                    shr(16, sc.ud(), GRF(buf.s + h).ud(), 4);
                and_(16, sc.ud(), sc.ud(), 0x07F00000u);
                mul(16, sc.f(), sc.f(), 0x1p120f);
            }
        for (int u = 0; u < 8; u++) {
            const int set = u & 1;
            unpackB(buf, u, set);
            packA(buf, u, set);
            dpas(16, 8, MAXR, GRF(rD + 8 * set).f(), null.f(), GRF(rBB + 8 * set).hf(), GRF(rA + 4 * set).hf());
            if (u > 0) scaleAdd(u - 1);
        }
        scaleAdd(7);
    }

public:
    explicit DenseNvfp4(Product product) : ELFCodeGenerator<hw>(product) {
        newArgument("X", ExternalArgumentType::GlobalPtr);
        newArgument("W0", ExternalArgumentType::GlobalPtr);
        newArgument("W1", ExternalArgumentType::GlobalPtr);
        newArgument("W2", ExternalArgumentType::GlobalPtr);
        newArgument("Y0", ExternalArgumentType::GlobalPtr);
        newArgument("Y1", ExternalArgumentType::GlobalPtr);
        newArgument("Y2", ExternalArgumentType::GlobalPtr);
        newArgument("k", DataType::ud);
        newArgument("n0", DataType::ud);
        newArgument("n1", DataType::ud);
        newArgument("n2", DataType::ud);
        newArgument("rows", DataType::ud);
        externalName("tf_ink2_dense_nvfp4_ngen");
        requireSIMD(16);
        requireGRF(256);
        requireLocalID(1);
        requireDPAS();
        requireSLM(SLM_BYTES);
        requireBarrier();
        requireWorkgroup(16 * KSG, 1, 1);
        finalizeInterface();

        setDefaultNoMask();
        setDefaultAutoSWSB(true);
        prologue();
        or_(1, cr0, cr0, uint16_t(0x14C0));            // IEEE rounding, f16/f32/f64 denormals kept (like oneDNN)

        const auto X = getArgument("X"), W0 = getArgument("W0"), W1 = getArgument("W1"), W2 = getArgument("W2"),
                   Y0 = getArgument("Y0"), Y1 = getArgument("Y1"), Y2 = getArgument("Y2"), K = getArgument("k"),
                   N0 = getArgument("n0"), N1 = getArgument("n1"), N2 = getArgument("n2"), ROWS = getArgument("rows");

        const GRF s = GRF(rS), s2 = GRF(rS2), q = GRF(rQ);
        const Subregister tile = s.ud(0), gy = s.ud(1), sg = s.ud(2), chunks = s.ud(3), c = s.ud(4), cn = s.ud(5);
        const Subregister r0row = s.ud(6), live = s.ud(7), t0 = s.ud(8), t1 = s.ud(9), local = s.ud(10);
        const Subregister nsel = s.ud(11), nk = s.ud(12), tbase = s.ud(13), xstride = s.ud(14), lm1 = s.ud(15);
        const Subregister m1 = s2.ud(0), t2 = s2.ud(1);
        const Subregister wsel = q.uq(0), ysel = q.uq(1), ystep = q.uq(2);
        const GRF lane = GRF(rLANE), tmp = GRF(rTMP);
        const Buf buf0{rW0, rS0, rX0}, buf1{rW1, rS1, rX1};
        Label lSeg, lLoop, lSkip0, lSkip1, lReduce, lBar, lEnd;

        mov(1, tile, r0.ud(1));
        mov(1, gy, r0.ud(6));
        shr(1, sg, getLocalID(0).uw(0), 4);
        mov(16, lane.ud(), getLocalID(0).uw(0)(1));
        and_(16, lane.ud(), lane.ud(), 15);

        // The segment of this tile: rows tile * 16 .. + 15 of the concatenation n0 | n1 | n2.
        shl(1, local, tile, 4);
        mov(1, wsel, W0);
        mov(1, ysel, Y0);
        mov(1, nsel, N0);
        cmp(1 | lt | f0[0], local, N0);
        jmpi(1 | f0[0], lSeg);
        add(1, local, local, -N0);
        mov(1, wsel, W1);
        mov(1, ysel, Y1);
        mov(1, nsel, N1);
        cmp(1 | lt | f0[0], local, N1);
        jmpi(1 | f0[0], lSeg);
        add(1, local, local, -N1);
        mov(1, wsel, W2);
        mov(1, ysel, Y2);
        mov(1, nsel, N2);
        mark(lSeg);

        // Batch rows r0 .. r0 + live - 1.
        shl(1, r0row, gy, 3);
        add(1, t0, ROWS, -r0row);
        sel(1 | lt, live, t0, MAXR);
        add(1, lm1, live, int32_t(-1));

        shr(1, chunks, K, 7);
        mul(1, nk, K, nsel.uw(0));                     // n * k < 2^32 (n < 2^16)

        // The outer scales of the tile's 16 rows: one 64-byte load, in flight through the loop.
        shr(1, t0, nk, 1);
        shr(1, t1, nk, 4);
        add(1, t0, t0, t1);                            // n k / 2 + n k / 16
        shl(1, t1, local, 2);
        add(1, t0, t0, t1);
        add(1, GRF(rOA).uq(0), wsel, t0);
        load.ugm(1, GRF(rOUT), block(DataSizeLSC::D32, 16), A64, GRF(rOA));

        // Chunk sg of tile local / 16: W at tbase * 1024 (4 loads of 256 bytes), S at n k / 2 + tbase * 128.
        shr(1, t0, local, 4);
        mul(1, tbase, chunks, t0.uw(0));
        add(1, tbase, tbase, sg);
        shl(1, t0, tbase, 10);
        add(1, GRF(rWA).uq(0), wsel, t0);
        for (int i = 1; i < 4; i++) add(1, GRF(rWA + i).uq(0), GRF(rWA).uq(0), 256 * i);
        shr(1, t0, nk, 1);
        shl(1, t1, tbase, 7);
        add(1, t0, t0, t1);
        add(1, GRF(rSA).uq(0), wsel, t0);

        // X: batch row m reads row r0 + min(m, live - 1); a row is 2k bytes, sub-group sg starts at chunk sg.
        shl(1, xstride, K, 1);
        shl(1, t2, sg, 8);
        for (int m = 0; m < MAXR; m++) {
            sel(1 | lt, m1, lm1, m);
            add(1, m1, m1, r0row);
            mul(1, t0, xstride, m1.uw(0));
            add(1, t0, t0, t2);
            add(1, GRF(rXA + m).uq(0), X, t0);
        }

        // Word shift counts for the nibble pairs: (12, 8) for bytes 0 and 2 of a dword, (4, 0) for bytes 1 and 3.
        mov(16, GRF(rSH0).ud(), 0x0008000Cu);
        mov(16, GRF(rSH1).ud(), 0x00000004u);
        for (int m = 0; m < MAXR; m++) mov(16, GRF(rT + m).ud(), 0u);
        for (int m = 0; m < MAXR; m++) mov(16, GRF(rACC + m).f(), 0.0f);

        // The pipeline: chunk c decodes from one buffer while chunk c + KSG loads into the other.
        mov(1, c, sg);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        loadChunk(buf0);
        mark(lLoop);
        add(1, cn, c, KSG);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip0);
        loadChunk(buf1);
        mark(lSkip0);
        decodeChunk(buf0);
        mov(1, c, cn);
        cmp(1 | ge | f0[0], c, chunks);
        jmpi(1 | f0[0], lReduce);
        add(1, cn, c, KSG);
        cmp(1 | lt | f0[0], cn, chunks);
        jmpi(1 | ~f0[0], lSkip1);
        loadChunk(buf0);
        mark(lSkip1);
        decodeChunk(buf1);
        mov(1, c, cn);
        cmp(1 | lt | f0[0], c, chunks);
        jmpi(1 | f0[0], lLoop);

        // The slices meet: sub-group sg >= 1 stores its 8 sums at (sg - 1) * 512 + 32 lane (row m at + 4 m), one
        // barrier, then sub-group 0 adds them in sub-group order.
        mark(lReduce);
        cmp(1 | eq | f0[0], sg, 0);
        jmpi(1 | f0[0], lBar);
        shl(16, tmp.ud(), lane.ud(), 5);
        add(1, t0, sg, int32_t(-1));
        shl(1, t0, t0, 9);
        add(16, tmp.ud(), tmp.ud(), t0);
        store.slm(16, scattered(DataSizeLSC::D32, MAXR), SLM, tmp, GRF(rACC));
        mark(lBar);
        // The store above sits on one side of a jump: wait for every send's source read before the join.
        sync(SyncFunction::allrd);
        slmfence(GRF(rFENCE), r0);
        wrdep(GRF(rFENCE));
        barrier(GRF(rBAR), r0);
        cmp(1 | ne | f0[0], sg, 0);
        jmpi(1 | f0[0], lEnd);

        // Sub-group 0: the three partial sets, row m of set i in rP + 8 i + m.
        shl(16, tmp.ud(), lane.ud(), 5);
        for (int i = 0; i < KSG - 1; i++) {
            if (i > 0) add(16, tmp.ud(), tmp.ud(), PART);
            load.slm(16, GRF(rP + MAXR * i), scattered(DataSizeLSC::D32, MAXR), SLM, tmp);
        }
        // outer * 2^18: the 2^14 of the FP16 weights and the 2^4 of the FP16 activations, both exact.
        mul(16, GRF(rOSC).f(), GRF(rOUT).f(), 262144.0f);

        // Y_s[(r0 + m) * n + local + lane], BF16: the lane offsets once, then n * 2 bytes a row.
        mul(1, t0, nsel, r0row.uw(0));
        add(1, t0, t0, local);
        add(16, tmp.ud(), lane.ud(), t0);
        shl(16, tmp.ud(), tmp.ud(), 1);
        laneAddr(GRF(rYA), tmp, ysel);
        shl(1, t1, nsel, 1);
        mov(1, ystep, t1);
        for (int m = 0; m < MAXR; m++) {
            const GRF sum = GRF(rD + m), qb = GRF(rBB + m), data = GRF(rBB + 8 + m);
            if (m > 0) {
                cmp(1 | le | f1[1], live, m);
                jmpi(1 | f1[1], lEnd);
                add(16, GRF(rYA).uq(), GRF(rYA).uq(), ystep);
            }
            add(16, sum.f(), GRF(rACC + m).f(), GRF(rP + m).f());
            for (int i = 1; i < KSG - 1; i++) add(16, sum.f(), sum.f(), GRF(rP + MAXR * i + m).f());
            mul(16, sum.f(), sum.f(), GRF(rOSC).f());
            mov(16, qb.bf(0)(1), sum.f());
            mov(16, data.ud(), qb.uw(0)(1));
            store.ugm(16, D16U32, A64, GRF(rYA), data);
        }

        mark(lEnd);
        epilogue();
    }
};

}  // namespace ink2
