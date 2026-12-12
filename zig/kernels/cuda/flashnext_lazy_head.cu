// WP-3B: Certified Q8-row lazy lm_head (TF_FLASHNEXT_LAZY_HEAD=1):
//   - Per-row symmetric INT8 proxy (`wq` [V, 2048] = 508.6 MB, `scale` [V] = 1.0 MB, `err` [V] = 1.0 MB)
//   - Streaming L1::evict_first + L2::evict_first + L2::256B loads so lm_head never evicts dense/KV from L2
//   - Certified BF16-rounded pruning + exact BF16 rescore (0-ULP bit-exact vs qmmf_kernel + fn_row_best_sum)
//   - Fast 680-block parallel fallback (~1.0 ms if ever triggered, < 1.5 us early-out when not triggered)
//   - Q8-row BF16 DFlash2 draft-logits kernel reusing the same weights (0 extra VRAM)
//
// Layout invariants (mirrored byte-for-byte by zig/src/families/flashnext/cuda_lazy_head.zig):
//   wq:      [V, 128] uint4   (2048 B/row: 2048 signed int8_t weights)
//   scale:   [V]      float   (4 B/row: max_j |w[v,j]| / 127.0f)
//   err:     [V]      float   (4 B/row: exact FP64 ||w - scale*q||_2 * 1.005 + 5e-4)
//   tiled_w: qmmf.packBf16 layout (128-row padded, 64x64 tiles, 1-to-1 with packOffset()).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "flashnext_pdl.cuh"

namespace flashnext_lazy_head {

constexpr int kDim = 2048;
constexpr int kMaxRows = 16;
constexpr int kMaxCand = 4096;
constexpr int kScanGrid = 680;     // 4 x 170 SMs on sm_120
constexpr int kScanBlock = 256;    // 8 warps per block
constexpr int kScanWarps = kScanGrid * (kScanBlock / 32);  // 5440 warps

__device__ __forceinline__ uint32_t ordered(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ float unorder(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o ^ 0x80000000u) : ~o);
}

__device__ __forceinline__ float bflo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bfhi(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
__device__ __forceinline__ float bf16_round(float s) { return __bfloat162float(__float2bfloat16_rn(s)); }

// Covers BF16 7-bit mantissa (1/128 = 0.0078125) rounding gap so ties never get falsely pruned.
__device__ __forceinline__ float bf16_slack(float val) {
    return 0.008f * fabsf(val) + 1.0e-3f;
}

__device__ __forceinline__ uint4 ld_stream_v4_pol(const uint4* p, uint64_t pol) {
    uint4 r;
#if __CUDA_ARCH__ >= 900
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
    (void)pol;
    r = __ldg(p);
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_stream_v4(const uint4* p) {
    uint64_t pol = 0ull;
#if __CUDA_ARCH__ >= 900
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
    return ld_stream_v4_pol(p, pol);
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t (&r)[4], const void* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_s8_m16n8k32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 1-to-1 index formula matching cuda.qmmf.packBf16 (zig/src/cuda/qmmf.zig).
__device__ __forceinline__ size_t packOffset(unsigned row, unsigned col, unsigned k) {
    const size_t kg = static_cast<size_t>(k >> 6);
    const size_t tg = static_cast<size_t>(row >> 6) * kg + static_cast<size_t>(col >> 6);
    const size_t jj = static_cast<size_t>((row >> 3) & 7u);
    const size_t lane = static_cast<size_t>(((row & 7u) << 2) | ((col >> 1) & 3u));
    const size_t kt = static_cast<size_t>((col >> 4) & 3u);
    const size_t e = static_cast<size_t>((col & 1u) | (((col >> 3) & 1u) << 1));
    return tg * 4096u + jj * 512u + kt * 128u + lane * 4u + e;
}

__device__ __forceinline__ float bf16At(const uint16_t* tiled, unsigned row, unsigned col, unsigned k) {
    const uint16_t bits = tiled[packOffset(row, col, k)];
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float sum_warp_down(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int sum_warp_down_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float max_warp_down(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ int clamp127(float x) {
    int q = __float2int_rn(x);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

__device__ __forceinline__ uint32_t pack4_s8(int q0, int q1, int q2, int q3) {
    return (static_cast<uint32_t>(q0 & 0xff)) |
           (static_cast<uint32_t>(q1 & 0xff) << 8) |
           (static_cast<uint32_t>(q2 & 0xff) << 16) |
           (static_cast<uint32_t>(q3 & 0xff) << 24);
}

__device__ __forceinline__ float dot4_f32_bf16(float w0, float w1, float w2, float w3, uint32_t x01, uint32_t x23, float d) {
    d = fmaf(w0, bflo(x01), d);
    d = fmaf(w1, bfhi(x01), d);
    d = fmaf(w2, bflo(x23), d);
    d = fmaf(w3, bfhi(x23), d);
    return d;
}

__device__ __forceinline__ void load_x_swizzled(const uint16_t* __restrict__ x, uint2* __restrict__ xs_u2, int rows, int tid) {
    // 256 uint4s per row -> 512 uint2s laid out as [row][j=0..3][idx=0..127] so lane reads have 0 SMEM bank conflicts.
    const int total_u4 = rows * (kDim / 8);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < total_u4; i += kScanBlock) {
        const int r = i >> 8;
        const int local = i & 255;
        const int idx = local >> 1;
        const int half = local & 1;
        const uint4 v = x_u4[i];
        xs_u2[(r * 4 + half * 2) * 128 + idx] = make_uint2(v.x, v.y);
        xs_u2[(r * 4 + half * 2 + 1) * 128 + idx] = make_uint2(v.z, v.w);
    }
}

__device__ __forceinline__ float exact_col64(const uint16_t* tiled, unsigned v, unsigned base, const float* xs) {
    float s = 0.0f;
#pragma unroll 4
    for (int j = 0; j < 64; ++j) s = fmaf(bf16At(tiled, v, base + static_cast<unsigned>(j), kDim), xs[base + static_cast<size_t>(j)], s);
    return s;
}

// Device scratch mirrored byte-for-byte by LazyHeadScratch in cuda_lazy_head.zig (590,720 B).
struct LazyHeadScratch {
    uint32_t x_nonfinite[kMaxRows];           // offset 0
    float    x_norm[kMaxRows];                // offset 64
    uint32_t g_best_lb[kMaxRows];             // offset 128
    uint64_t g_best_sq[kMaxRows];             // offset 192
    uint64_t fallback_best[kMaxRows];         // offset 320
    uint32_t cand_cnt[kMaxRows];              // offset 448
    uint32_t fallback_flag[kMaxRows];         // offset 512
    uint32_t out_id[kMaxRows];                // offset 576
    float    out_val[kMaxRows];               // offset 640
    uint32_t cand_ids[kMaxRows * kMaxCand];   // offset 704
    float    cand_ub[kMaxRows * kMaxCand];    // offset 262848
    float    x_scale_hi[kMaxRows];            // offset 524992
    float    x_scale_lo[kMaxRows];            // offset 525056
    float    x_err[kMaxRows];                 // offset 525120
    uint32_t xq_hi[kMaxRows * (kDim / 4)];    // offset 525184
    uint32_t xq_lo[kMaxRows * (kDim / 4)];    // offset 557952
};

static_assert(offsetof(LazyHeadScratch, fallback_best) == 320, "fallback_best offset");
static_assert(offsetof(LazyHeadScratch, cand_cnt) == 448, "cand_cnt offset");
static_assert(offsetof(LazyHeadScratch, out_id) == 576, "out_id offset");
static_assert(offsetof(LazyHeadScratch, out_val) == 640, "out_val offset");
static_assert(offsetof(LazyHeadScratch, cand_ids) == 704, "cand_ids offset");
static_assert(offsetof(LazyHeadScratch, cand_ub) == 262848, "cand_ub offset");
static_assert(offsetof(LazyHeadScratch, x_scale_hi) == 524992, "x_scale_hi offset");
static_assert(offsetof(LazyHeadScratch, xq_hi) == 525184, "xq_hi offset");
static_assert(offsetof(LazyHeadScratch, xq_lo) == 557952, "xq_lo offset");
static_assert(sizeof(LazyHeadScratch) == 590720, "LazyHeadScratch size");

__device__ __forceinline__ void load_xq_swizzled(const uint32_t* __restrict__ xq_hi,
                                                 const uint32_t* __restrict__ xq_lo,
                                                 uint2* __restrict__ xs_hl, int rows, int tid) {
    // 128 uint4s per row -> 512 uint2s laid out as [row][j=0..3][idx=0..127] (0 SMEM bank conflicts on LDS.64).
    const int total_u4 = rows * (kDim / 16);
    const uint4* hi_u4 = reinterpret_cast<const uint4*>(xq_hi);
    const uint4* lo_u4 = reinterpret_cast<const uint4*>(xq_lo);
    for (int i = tid; i < total_u4; i += kScanBlock) {
        const int r = i >> 7;
        const int idx = i & 127;
        const uint4 h4 = hi_u4[i];
        const uint4 l4 = lo_u4[i];
        xs_hl[(r * 4 + 0) * 128 + idx] = make_uint2(h4.x, l4.x);
        xs_hl[(r * 4 + 1) * 128 + idx] = make_uint2(h4.y, l4.y);
        xs_hl[(r * 4 + 2) * 128 + idx] = make_uint2(h4.z, l4.z);
        xs_hl[(r * 4 + 3) * 128 + idx] = make_uint2(h4.w, l4.w);
    }
}

template <int R_MAX>
__device__ __forceinline__ void scan_q8_body(const uint4* __restrict__ wq,
                                             const float* __restrict__ scale, const float* __restrict__ err,
                                             const float* __restrict__ wnorm,
                                             LazyHeadScratch* __restrict__ sc, int rows, int vocab) {
    extern __shared__ __align__(16) uint2 xs_hl[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    load_xq_swizzled(sc->xq_hi, sc->xq_lo, xs_hl, rows, tid);

    __shared__ float s_xnorm[kMaxRows];
    __shared__ float s_sx_hi[kMaxRows];
    __shared__ float s_sx_lo[kMaxRows];
    __shared__ float s_xerr[kMaxRows];
    __shared__ uint32_t s_skip[kMaxRows];
    __shared__ uint32_t s_cur_lb[kScanBlock / 32][R_MAX];
    __shared__ uint64_t s_wsq[kScanBlock / 32][R_MAX];
    if (tid < rows) {
        const float xn = sc->x_norm[tid];
        s_xnorm[tid] = xn;
        s_sx_hi[tid] = sc->x_scale_hi[tid];
        s_sx_lo[tid] = sc->x_scale_lo[tid];
        s_xerr[tid] = sc->x_err[tid];
        s_skip[tid] = (sc->x_nonfinite[tid] != 0u || xn == 0.0f) ? 1u : 0u;
    }
    __syncthreads();

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            s_cur_lb[wid][r] = (r < rows && s_skip[r] == 0u) ? __ldcg(&sc->g_best_lb[r]) : ordered(-INFINITY);
            s_wsq[wid][r] = 0ull;
        }
    }

    const int gw = blockIdx.x * (kScanBlock / 32) + wid;
    const int vlo = static_cast<int>((static_cast<int64_t>(gw) * vocab) / kScanWarps);
    const int vhi = static_cast<int>((static_cast<int64_t>(gw + 1) * vocab) / kScanWarps);

    for (int v = vlo; v < vhi; ++v) {
        const float sv = __ldg(scale + v);
        const float ev = __ldg(err + v);
        const float wnv = __ldg(wnorm + v);
        int idot_hi[R_MAX];
        int idot_lo[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            idot_hi[r] = 0;
            idot_lo[r] = 0;
        }

        const uint4* wrow = wq + static_cast<size_t>(v) * 128u;
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 32 + lane;
            const uint4 q4 = ld_stream_v4(wrow + static_cast<size_t>(idx));
            const uint32_t qwords[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t qw = qwords[j];
#pragma unroll
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rows) {
                        const uint2 xhl = xs_hl[(r * 4 + j) * 128 + idx];
                        idot_hi[r] = __dp4a(static_cast<int>(qw), static_cast<int>(xhl.x), idot_hi[r]);
                        idot_lo[r] = __dp4a(static_cast<int>(qw), static_cast<int>(xhl.y), idot_lo[r]);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rows && s_skip[r] == 0u) {
                const int shi = sum_warp_down_i32(idot_hi[r]);
                const int slo = sum_warp_down_i32(idot_lo[r]);
                if (lane == 0) {
                    const float sq = sv * fmaf(static_cast<float>(shi), s_sx_hi[r], static_cast<float>(slo) * s_sx_lo[r]);
                    const float m = ev * s_xnorm[r] + wnv * s_xerr[r] + 1.0e-4f * fabsf(sq);
                    const float lb = sq - m;
                    const float ub = sq + m;
                    const uint32_t lb_ord = ordered(lb);
                    uint32_t clb = s_cur_lb[wid][r];
                    if (lb_ord > clb) {
                        const uint32_t prev_ord = atomicMax(&sc->g_best_lb[r], lb_ord);
                        clb = prev_ord > lb_ord ? prev_ord : lb_ord;
                        s_cur_lb[wid][r] = clb;
                    }
                    const uint64_t sq_pack = (static_cast<uint64_t>(ordered(sq)) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(v));
                    if (sq_pack > s_wsq[wid][r]) s_wsq[wid][r] = sq_pack;

                    float cur_f = unorder(clb);
                    if (!(ub < cur_f - bf16_slack(cur_f))) {
                        const uint32_t g_ord = __ldcg(&sc->g_best_lb[r]);
                        if (g_ord > clb) {
                            clb = g_ord;
                            s_cur_lb[wid][r] = clb;
                        }
                        cur_f = unorder(clb);
                        if (!(ub < cur_f - bf16_slack(cur_f))) {
                            const uint32_t idx_c = atomicAdd(&sc->cand_cnt[r], 1u);
                            if (idx_c < static_cast<uint32_t>(kMaxCand)) {
                                sc->cand_ids[static_cast<size_t>(r) * kMaxCand + idx_c] = static_cast<uint32_t>(v);
                                sc->cand_ub[static_cast<size_t>(r) * kMaxCand + idx_c] = ub;
                            }
                        }
                    }
                }
            }
        }
    }

    // Flush per-warp best proxy pivot once per block via SMEM reduction (680 atomics total instead of 2M).
    __syncthreads();
    if (tid < R_MAX && tid < rows && s_skip[tid] == 0u) {
        uint64_t b = 0ull;
#pragma unroll
        for (int w = 0; w < (kScanBlock / 32); ++w) {
            if (s_wsq[w][tid] > b) b = s_wsq[w][tid];
        }
        if (b != 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&sc->g_best_sq[tid]),
                      static_cast<unsigned long long>(b));
        }
    }
}

__device__ __forceinline__ void eval_tc_elem(int v, int r, int shi, int slo, float sv, float ev, float wnv,
                                             uint32_t& cur_lb, uint64_t& best_sq, LazyHeadScratch* __restrict__ sc,
                                             const float* s_xnorm, const float* s_sx_hi, const float* s_sx_lo,
                                             const float* s_xerr) {
    const float sq = sv * fmaf(static_cast<float>(shi), s_sx_hi[r], static_cast<float>(slo) * s_sx_lo[r]);
    const float m = ev * s_xnorm[r] + wnv * s_xerr[r] + 1.0e-4f * fabsf(sq);
    const float lb = sq - m;
    const float ub = sq + m;
    const uint32_t lb_ord = ordered(lb);
    if (lb_ord > cur_lb) {
        const uint32_t prev_ord = atomicMax(&sc->g_best_lb[r], lb_ord);
        cur_lb = prev_ord > lb_ord ? prev_ord : lb_ord;
    }
    const uint64_t sq_pack = (static_cast<uint64_t>(ordered(sq)) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(v));
    if (sq_pack > best_sq) best_sq = sq_pack;

    float cur_f = unorder(cur_lb);
    if (!(ub < cur_f - bf16_slack(cur_f))) {
        const uint32_t g_ord = __ldcg(&sc->g_best_lb[r]);
        if (g_ord > cur_lb) cur_lb = g_ord;
        cur_f = unorder(cur_lb);
        if (!(ub < cur_f - bf16_slack(cur_f))) {
            const uint32_t idx_c = atomicAdd(&sc->cand_cnt[r], 1u);
            if (idx_c < static_cast<uint32_t>(kMaxCand)) {
                sc->cand_ids[static_cast<size_t>(r) * kMaxCand + idx_c] = static_cast<uint32_t>(v);
                sc->cand_ub[static_cast<size_t>(r) * kMaxCand + idx_c] = ub;
            }
        }
    }
}

// Certified 2-term Q8xQ8 Tensor-Core proxy scan (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32).
// Exact integer dot products for rows = 1..16 (zero spills, 25.3 KiB static SMEM, 0 bank conflicts).
__device__ __forceinline__ void scan_q8_tc_body(const uint4* __restrict__ wq,
                                                const float* __restrict__ scale, const float* __restrict__ err,
                                                const float* __restrict__ wnorm,
                                                LazyHeadScratch* __restrict__ sc, int rows, int vocab) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint4 s_a[2][2][16 * 8];  // [buf][hi/lo][row * 8 + (col ^ (row & 7))]
    __shared__ __align__(16) uint4 s_b[8][2][8 * 8];   // [wid][tile 0/1][row * 8 + (col ^ row)]
    __shared__ float s_xnorm[kMaxRows];
    __shared__ float s_sx_hi[kMaxRows];
    __shared__ float s_sx_lo[kMaxRows];
    __shared__ float s_xerr[kMaxRows];
    __shared__ uint32_t s_skip[kMaxRows];
    __shared__ uint64_t s_wsq[kScanBlock / 32][kMaxRows];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < kMaxRows) {
        if (tid < rows) {
            const float xn = sc->x_norm[tid];
            s_xnorm[tid] = xn;
            s_sx_hi[tid] = sc->x_scale_hi[tid];
            s_sx_lo[tid] = sc->x_scale_lo[tid];
            s_xerr[tid] = sc->x_err[tid];
            s_skip[tid] = (sc->x_nonfinite[tid] != 0u || xn == 0.0f) ? 1u : 0u;
        } else {
            s_xnorm[tid] = 0.0f;
            s_sx_hi[tid] = 0.0f;
            s_sx_lo[tid] = 0.0f;
            s_xerr[tid] = 0.0f;
            s_skip[tid] = 1u;
        }
    }
    __syncthreads();

    const int r0 = lane >> 2;          // 0..7
    const int r1 = r0 + 8;             // 8..15
    const int c_off = (lane & 3) * 2;  // 0, 2, 4, 6
    const bool en0 = (r0 < rows) && (s_skip[r0] == 0u);
    const bool en1 = (r1 < rows) && (s_skip[r1] == 0u);

    uint32_t cur_lb0 = en0 ? __ldcg(&sc->g_best_lb[r0]) : ordered(-INFINITY);
    uint32_t cur_lb1 = en1 ? __ldcg(&sc->g_best_lb[r1]) : ordered(-INFINITY);
    uint64_t best_sq0 = 0ull;
    uint64_t best_sq1 = 0ull;

    uint64_t evict_pol = 0ull;
#if __CUDA_ARCH__ >= 900
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_pol));
#endif

    const uint4* xq_hi_u4 = reinterpret_cast<const uint4*>(sc->xq_hi);
    const uint4* xq_lo_u4 = reinterpret_cast<const uint4*>(sc->xq_lo);
    const int a_term = tid >> 7;        // 0 = hi, 1 = lo
    const int a_loc = tid & 127;
    const int a_ld_r = a_loc >> 3;      // 0..15
    const int a_ld_c = a_loc & 7;       // 0..7
    const int a_ld_swz = a_ld_r * 8 + (a_ld_c ^ (a_ld_r & 7));

    const int b_ld_r = lane >> 3;       // 0..3
    const int b_ld_c = lane & 7;        // 0..7
    const int b_swz0 = b_ld_r * 8 + (b_ld_c ^ b_ld_r);
    const int b_swz4 = (b_ld_r + 4) * 8 + (b_ld_c ^ (b_ld_r + 4));

    const int a_row_lm = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_col_half = lane >> 4;
    const int b_row_lm = lane & 7;
    const int b_col_q = lane >> 3;

    const int total_vg = (vocab + 127) / 128;
    const int vg_lo = static_cast<int>((static_cast<int64_t>(blockIdx.x) * total_vg) / gridDim.x);
    const int vg_hi = static_cast<int>((static_cast<int64_t>(blockIdx.x + 1) * total_vg) / gridDim.x);

    for (int vg = vg_lo; vg < vg_hi; ++vg) {
        int d_hi0[4] = {0, 0, 0, 0}, d_lo0[4] = {0, 0, 0, 0};
        int d_hi1[4] = {0, 0, 0, 0}, d_lo1[4] = {0, 0, 0, 0};
        const int vbase0 = vg * 128 + wid * 16;
        const int vbase1 = vbase0 + 8;
        const int vr00 = vbase0 + b_ld_r;
        const int vr04 = vbase0 + b_ld_r + 4;
        const int vr10 = vbase1 + b_ld_r;
        const int vr14 = vbase1 + b_ld_r + 4;

#pragma unroll 1
        for (int kc = 0; kc < 16; ++kc) {
            const int buf = kc & 1;
            // All 256 threads load one uint4 each -> populates s_a[buf][0] (hi) and s_a[buf][1] (lo).
            const uint4* src_a = (a_term == 0) ? xq_hi_u4 : xq_lo_u4;
            s_a[buf][a_term][a_ld_swz] = (a_ld_r < rows)
                ? __ldg(src_a + static_cast<size_t>(a_ld_r) * 128u + kc * 8 + a_ld_c)
                : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            // Issue all 4 streaming 128-bit weight loads per lane for both N8 tiles (max GDDR7 MLP).
            const size_t k_off = static_cast<size_t>(kc * 8 + b_ld_c);
            const uint4 q00 = (vr00 < vocab) ? ld_stream_v4_pol(wq + static_cast<size_t>(vr00) * 128u + k_off, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q04 = (vr04 < vocab) ? ld_stream_v4_pol(wq + static_cast<size_t>(vr04) * 128u + k_off, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q10 = (vr10 < vocab) ? ld_stream_v4_pol(wq + static_cast<size_t>(vr10) * 128u + k_off, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q14 = (vr14 < vocab) ? ld_stream_v4_pol(wq + static_cast<size_t>(vr14) * 128u + k_off, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
            s_b[wid][0][b_swz0] = q00;
            s_b[wid][0][b_swz4] = q04;
            s_b[wid][1][b_swz0] = q10;
            s_b[wid][1][b_swz4] = q14;
            __syncwarp();

#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t b0[4], b1[4];
                const int b_col = pair * 4 + b_col_q;
                const int b_idx = b_row_lm * 8 + (b_col ^ b_row_lm);
                ldmatrix_x4_u32(b0, &s_b[wid][0][b_idx]);
                ldmatrix_x4_u32(b1, &s_b[wid][1][b_idx]);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = pair * 2 + sub;
                    const int a_col = ks * 2 + a_col_half;
                    const int a_idx = a_row_lm * 8 + (a_col ^ (a_row_lm & 7));
                    uint32_t af[4];
                    const uint32_t bb0 = sub == 0 ? b0[0] : b0[2];
                    const uint32_t bb1 = sub == 0 ? b0[1] : b0[3];
                    const uint32_t cc0 = sub == 0 ? b1[0] : b1[2];
                    const uint32_t cc1 = sub == 0 ? b1[1] : b1[3];
                    ldmatrix_x4_u32(af, &s_a[buf][0][a_idx]);
                    mma_s8_m16n8k32(d_hi0, af, bb0, bb1);
                    mma_s8_m16n8k32(d_hi1, af, cc0, cc1);
                    ldmatrix_x4_u32(af, &s_a[buf][1][a_idx]);
                    mma_s8_m16n8k32(d_lo0, af, bb0, bb1);
                    mma_s8_m16n8k32(d_lo1, af, cc0, cc1);
                }
            }
        }

        // Epilogue: evaluate both N8 tiles (4 vocab columns per lane, reused across r0 and r1).
        const int vs[4] = {vbase0 + c_off, vbase0 + c_off + 1, vbase1 + c_off, vbase1 + c_off + 1};
        const int hi_r0[4] = {d_hi0[0], d_hi0[1], d_hi1[0], d_hi1[1]};
        const int lo_r0[4] = {d_lo0[0], d_lo0[1], d_lo1[0], d_lo1[1]};
        const int hi_r1[4] = {d_hi0[2], d_hi0[3], d_hi1[2], d_hi1[3]};
        const int lo_r1[4] = {d_lo0[2], d_lo0[3], d_lo1[2], d_lo1[3]};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = vs[e];
            if (v < vocab) {
                const float sv = __ldg(scale + v);
                const float ev = __ldg(err + v);
                const float wnv = __ldg(wnorm + v);
                if (en0) eval_tc_elem(v, r0, hi_r0[e], lo_r0[e], sv, ev, wnv, cur_lb0, best_sq0, sc, s_xnorm, s_sx_hi, s_sx_lo, s_xerr);
                if (en1) eval_tc_elem(v, r1, hi_r1[e], lo_r1[e], sv, ev, wnv, cur_lb1, best_sq1, sc, s_xnorm, s_sx_hi, s_sx_lo, s_xerr);
            }
        }
    }

    // Reduce best proxy pivot across the 4 lanes sharing (r0, r1), then across warps once per block.
    unsigned long long b0 = static_cast<unsigned long long>(best_sq0);
    unsigned long long b1 = static_cast<unsigned long long>(best_sq1);
    {
        unsigned long long o0 = __shfl_xor_sync(0xffffffffu, b0, 1);
        if (o0 > b0) b0 = o0;
        o0 = __shfl_xor_sync(0xffffffffu, b0, 2);
        if (o0 > b0) b0 = o0;
        unsigned long long o1 = __shfl_xor_sync(0xffffffffu, b1, 1);
        if (o1 > b1) b1 = o1;
        o1 = __shfl_xor_sync(0xffffffffu, b1, 2);
        if (o1 > b1) b1 = o1;
    }
    if ((lane & 3) == 0) {
        s_wsq[wid][r0] = static_cast<uint64_t>(b0);
        s_wsq[wid][r1] = static_cast<uint64_t>(b1);
    }
    __syncthreads();
    if (tid < kMaxRows && tid < rows && s_skip[tid] == 0u) {
        uint64_t b = 0ull;
#pragma unroll
        for (int w = 0; w < (kScanBlock / 32); ++w) {
            if (s_wsq[w][tid] > b) b = s_wsq[w][tid];
        }
        if (b != 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&sc->g_best_sq[tid]),
                      static_cast<unsigned long long>(b));
        }
    }
#else
    scan_q8_body<16>(wq, scale, err, wnorm, sc, rows, vocab);
#endif
}

template <int R_MAX>
__device__ __forceinline__ void draft_q8_body(const uint16_t* __restrict__ x, const uint4* __restrict__ wq,
                                              const float* __restrict__ scale, __nv_bfloat16* __restrict__ out,
                                              int rows, int vocab) {
    extern __shared__ __align__(16) uint2 xs_u2[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    load_x_swizzled(x, xs_u2, rows, tid);
    __syncthreads();

    const int gw = blockIdx.x * (kScanBlock / 32) + wid;
    const int vlo = static_cast<int>((static_cast<int64_t>(gw) * vocab) / kScanWarps);
    const int vhi = static_cast<int>((static_cast<int64_t>(gw + 1) * vocab) / kScanWarps);

    for (int v = vlo; v < vhi; ++v) {
        const float sv = __ldg(scale + v);
        float dot[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) dot[r] = 0.0f;

        const uint4* wrow = wq + static_cast<size_t>(v) * 128u;
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int idx = k * 32 + lane;
            const uint4 q4 = ld_stream_v4(wrow + static_cast<size_t>(idx));
            const uint32_t qwords[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t qw = qwords[j];
                const float w0 = static_cast<float>(static_cast<int8_t>(qw));
                const float w1 = static_cast<float>(static_cast<int8_t>(qw >> 8));
                const float w2 = static_cast<float>(static_cast<int8_t>(qw >> 16));
                const float w3 = static_cast<float>(static_cast<int8_t>(qw >> 24));
#pragma unroll
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rows) {
                        const uint2 xp = xs_u2[(r * 4 + j) * 128 + idx];
                        dot[r] = dot4_f32_bf16(w0, w1, w2, w3, xp.x, xp.y, dot[r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rows) {
                const float sum = sum_warp_down(dot[r]);
                if (lane == 0) out[static_cast<size_t>(r) * vocab + v] = __float2bfloat16_rn(sum * sv);
            }
        }
    }
}

}  // namespace flashnext_lazy_head

using namespace flashnext_lazy_head;

// Kernel 0: per-row ||x||_2, non-finite check, 2-term INT8 activation quantizer (xq_hi + xq_lo), and scratch resets.
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_prep(const uint16_t* __restrict__ x,
                                                                    LazyHeadScratch* __restrict__ sc, int rows) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float part[kScanBlock / 32];
    __shared__ float part_mx[kScanBlock / 32];
    __shared__ uint32_t flags[kScanBlock / 32];
    __shared__ float s_sx_hi;
    __shared__ float s_sx_lo;
    __shared__ uint32_t s_done;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* xrow = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kDim);
    const uint4 x4 = xrow[tid];
    const uint32_t words[4] = {x4.x, x4.y, x4.z, x4.w};
    float xf[8];
    float sq = 0.0f;
    float mx = 0.0f;
    uint32_t nf = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = bflo(words[i]);
        const float b = bfhi(words[i]);
        xf[2 * i] = a;
        xf[2 * i + 1] = b;
        if (!isfinite(a) || !isfinite(b)) nf = 1u;
        sq = fmaf(a, a, sq);
        sq = fmaf(b, b, sq);
        mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
    }
    sq = sum_warp_down(sq);
    mx = max_warp_down(mx);
    nf = __any_sync(0xffffffffu, nf != 0u) ? 1u : 0u;
    if (lane == 0) {
        part[wid] = sq;
        part_mx[wid] = mx;
        flags[wid] = nf;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (kScanBlock / 32)) ? part[lane] : 0.0f;
        float gmx = (lane < (kScanBlock / 32)) ? part_mx[lane] : 0.0f;
        uint32_t any_nf = (lane < (kScanBlock / 32)) ? flags[lane] : 0u;
        tot = sum_warp_down(tot);
        gmx = max_warp_down(gmx);
        any_nf = __any_sync(0xffffffffu, any_nf != 0u) ? 1u : 0u;
        if (lane == 0) {
            const float norm = sqrtf(tot);
            if (!isfinite(norm) || !isfinite(gmx)) any_nf = 1u;
            sc->x_nonfinite[r] = any_nf;
            sc->x_norm[r] = any_nf ? 0.0f : norm;
            sc->g_best_lb[r] = ordered(-INFINITY);
            sc->g_best_sq[r] = 0ull;
            sc->fallback_best[r] = 0ull;
            sc->cand_cnt[r] = 0u;
            sc->fallback_flag[r] = any_nf;
            sc->out_id[r] = 0u;
            sc->out_val[r] = any_nf ? NAN : -INFINITY;
            const uint32_t skip = (any_nf != 0u || norm == 0.0f || gmx == 0.0f) ? 1u : 0u;
            s_done = skip;
            const float sx_hi = skip ? 0.0f : (gmx / 127.0f);
            s_sx_hi = sx_hi;
            sc->x_scale_hi[r] = sx_hi;
            if (skip) {
                sc->x_scale_lo[r] = 0.0f;
                sc->x_err[r] = 0.0f;
            }
        }
    }
    __syncthreads();
    if (s_done != 0u) return;

    // Pass 1: quantize hi INT8 term and compute exact residual max.
    const float sx_hi = s_sx_hi;
    const float inv_hi = 1.0f / sx_hi;
    int qh[8];
    float rem[8];
    float rmx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qh[i] = clamp127(xf[i] * inv_hi);
        rem[i] = xf[i] - sx_hi * static_cast<float>(qh[i]);
        rmx = fmaxf(rmx, fabsf(rem[i]));
    }
    const size_t xq_base = static_cast<size_t>(r) * (kDim / 4) + static_cast<size_t>(tid) * 2u;
    sc->xq_hi[xq_base] = pack4_s8(qh[0], qh[1], qh[2], qh[3]);
    sc->xq_hi[xq_base + 1] = pack4_s8(qh[4], qh[5], qh[6], qh[7]);

    rmx = max_warp_down(rmx);
    if (lane == 0) part_mx[wid] = rmx;
    __syncthreads();
    if (wid == 0) {
        float grmx = (lane < (kScanBlock / 32)) ? part_mx[lane] : 0.0f;
        grmx = max_warp_down(grmx);
        if (lane == 0) {
            const float sx_lo = (grmx > 0.0f) ? (grmx / 127.0f) : 0.0f;
            s_sx_lo = sx_lo;
            sc->x_scale_lo[r] = sx_lo;
        }
    }
    __syncthreads();

    // Pass 2: quantize lo INT8 residual term and accumulate exact residual L2 norm ||x - x_q||_2.
    const float sx_lo = s_sx_lo;
    const float inv_lo = (sx_lo > 0.0f) ? (1.0f / sx_lo) : 0.0f;
    int ql[8];
    float dx_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ql[i] = (inv_lo > 0.0f) ? clamp127(rem[i] * inv_lo) : 0;
        const float dx = rem[i] - sx_lo * static_cast<float>(ql[i]);
        dx_sq = fmaf(dx, dx, dx_sq);
    }
    sc->xq_lo[xq_base] = pack4_s8(ql[0], ql[1], ql[2], ql[3]);
    sc->xq_lo[xq_base + 1] = pack4_s8(ql[4], ql[5], ql[6], ql[7]);

    dx_sq = sum_warp_down(dx_sq);
    if (lane == 0) part[wid] = dx_sq;
    __syncthreads();
    if (wid == 0) {
        float tot_dx = (lane < (kScanBlock / 32)) ? part[lane] : 0.0f;
        tot_dx = sum_warp_down(tot_dx);
        if (lane == 0) sc->x_err[r] = sqrtf(tot_dx) * 1.005f + 1.0e-5f;
    }
}

// Kernel 1: certified Q8xQ8 __dp4a proxy scan (specialized for rows=1, <=8, <=16 -> 0 spills).
extern "C" __global__ void __launch_bounds__(256, 3) fn_lazy_head_scan_q8(const uint4* __restrict__ wq,
                                                                          const float* __restrict__ scale,
                                                                          const float* __restrict__ err,
                                                                          const float* __restrict__ wnorm,
                                                                          LazyHeadScratch* __restrict__ sc,
                                                                          int rows, int vocab) {
    flashnext_pdl::enter();
    if (rows == 1)
        scan_q8_body<1>(wq, scale, err, wnorm, sc, 1, vocab);
    else if (rows <= 8)
        scan_q8_body<8>(wq, scale, err, wnorm, sc, rows, vocab);
    else
        scan_q8_body<16>(wq, scale, err, wnorm, sc, rows, vocab);
}

// Kernel 1b: certified Q8xQ8 INT8 Tensor-Core proxy scan (m16n8k32, rows=1..16 -> ~100% GDDR7 roof).
extern "C" __global__ void __launch_bounds__(256, 3) fn_lazy_head_scan_q8_tc(const uint4* __restrict__ wq,
                                                                             const float* __restrict__ scale,
                                                                             const float* __restrict__ err,
                                                                             const float* __restrict__ wnorm,
                                                                             LazyHeadScratch* __restrict__ sc,
                                                                             int rows, int vocab) {
    flashnext_pdl::enter();
    scan_q8_tc_body(wq, scale, err, wnorm, sc, rows, vocab);
}

// Kernel 2: exact top-1 pivot + certified BF16-rounded rescore (0-ULP tie-break vs qmmf + fn_row_best_sum).
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_rescore_bf16(const uint16_t* __restrict__ tiled_w,
                                                                            const uint16_t* __restrict__ x,
                                                                            LazyHeadScratch* __restrict__ sc,
                                                                            int rows, int vocab) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (sc->x_nonfinite[r] != 0u || sc->fallback_flag[r] != 0u) return;
    if (sc->x_norm[r] == 0.0f) {
        if (tid == 0) {
            sc->out_id[r] = 0u;
            sc->out_val[r] = 0.0f;
        }
        return;
    }
    const uint32_t cnt = sc->cand_cnt[r];
    if (cnt == 0u || cnt > static_cast<uint32_t>(kMaxCand)) {
        if (tid == 0) sc->fallback_flag[r] = 1u;
        return;
    }

    __shared__ float xs[kDim];
    const uint16_t* xrow = x + static_cast<size_t>(r) * kDim;
    for (int i = tid; i < kDim; i += kScanBlock) {
        xs[i] = __uint_as_float(static_cast<uint32_t>(xrow[i]) << 16);
    }
    __syncthreads();

    // Compute exact FP32 + BF16-rounded pivot v_star from warp 0 first.
    const uint32_t v_star = ~static_cast<uint32_t>(sc->g_best_sq[r] & 0xffffffffull);
    __shared__ float s_star_f32;
    __shared__ float s_star_bf;
    __shared__ uint32_t s_star_id;
    if (wid == 0) {
        const uint32_t vv = (v_star < static_cast<uint32_t>(vocab)) ? v_star : 0u;
        const float part = exact_col64(tiled_w, vv, static_cast<unsigned>(lane * 64), xs);
        const float exact = sum_warp_down(part);
        if (lane == 0) {
            s_star_f32 = exact;
            s_star_bf = bf16_round(exact);
            s_star_id = vv;
        }
    }
    __syncthreads();

    const float star_f32 = s_star_f32;
    const float prune_thresh = star_f32 - bf16_slack(star_f32);
    float best_bf = s_star_bf;
    uint32_t best_id = s_star_id;

    const uint32_t* ids = sc->cand_ids + static_cast<size_t>(r) * kMaxCand;
    const float* ubs = sc->cand_ub + static_cast<size_t>(r) * kMaxCand;

    for (uint32_t i = static_cast<uint32_t>(wid); i < cnt; i += (kScanBlock / 32)) {
        const float ub = ubs[i];
        if (ub < prune_thresh) continue;
        const uint32_t v = ids[i];
        if (v >= static_cast<uint32_t>(vocab)) continue;
        const float part = exact_col64(tiled_w, v, static_cast<unsigned>(lane * 64), xs);
        const float exact = sum_warp_down(part);
        if (lane == 0) {
            const float sb = bf16_round(exact);
            if (!isfinite(sb)) {
                sc->fallback_flag[r] = 1u;
                sc->out_val[r] = NAN;
            } else if (sb > best_bf || (sb == best_bf && v < best_id)) {
                best_bf = sb;
                best_id = v;
            }
        }
    }

    __shared__ float w_bf[kScanBlock / 32];
    __shared__ uint32_t w_id[kScanBlock / 32];
    if (lane == 0) {
        w_bf[wid] = best_bf;
        w_id[wid] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        if (sc->fallback_flag[r] == 0u) {
            float fb = w_bf[0];
            uint32_t fi = w_id[0];
            for (int w = 1; w < (kScanBlock / 32); ++w) {
                if (w_bf[w] > fb || (w_bf[w] == fb && w_id[w] < fi)) {
                    fb = w_bf[w];
                    fi = w_id[w];
                }
            }
            sc->out_id[r] = fi;
            sc->out_val[r] = fb;
        }
    }
}

// Kernel 3a: parallel 680-block fail-closed exact BF16 fallback (~1.0 ms if triggered, < 1.5 us early-out).
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_fallback_bf16(const uint16_t* __restrict__ tiled_w,
                                                                             const uint16_t* __restrict__ x,
                                                                             LazyHeadScratch* __restrict__ sc,
                                                                             int rows, int vocab) {
    flashnext_pdl::enter();
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t any_fb;
    if (tid == 0) {
        uint32_t a = 0u;
        for (int r = 0; r < rows; ++r) {
            if (sc->fallback_flag[r] != 0u && sc->x_nonfinite[r] == 0u) a = 1u;
        }
        any_fb = a;
    }
    __syncthreads();
    if (any_fb == 0u) return;

    __shared__ float xs[kDim];
    const int gw = blockIdx.x * (kScanBlock / 32) + wid;
    const int vlo = static_cast<int>((static_cast<int64_t>(gw) * vocab) / kScanWarps);
    const int vhi = static_cast<int>((static_cast<int64_t>(gw + 1) * vocab) / kScanWarps);

    for (int r = 0; r < rows; ++r) {
        if (sc->fallback_flag[r] == 0u || sc->x_nonfinite[r] != 0u) continue;
        const uint16_t* xrow = x + static_cast<size_t>(r) * kDim;
        for (int i = tid; i < kDim; i += kScanBlock) {
            xs[i] = __uint_as_float(static_cast<uint32_t>(xrow[i]) << 16);
        }
        __syncthreads();

        float best_bf = -INFINITY;
        uint32_t best_id = 0xffffffffu;
        for (int v = vlo; v < vhi; ++v) {
            const float part = exact_col64(tiled_w, static_cast<unsigned>(v), static_cast<unsigned>(lane * 64), xs);
            const float exact = sum_warp_down(part);
            if (lane == 0) {
                const float sb = bf16_round(exact);
                if (sb > best_bf || (sb == best_bf && static_cast<uint32_t>(v) < best_id)) {
                    best_bf = sb;
                    best_id = static_cast<uint32_t>(v);
                }
            }
        }
        if (lane == 0 && best_id != 0xffffffffu) {
            const uint64_t pack = (static_cast<uint64_t>(ordered(best_bf)) << 32) | static_cast<uint64_t>(~best_id);
            atomicMax(reinterpret_cast<unsigned long long*>(&sc->fallback_best[r]), static_cast<unsigned long long>(pack));
        }
        __syncthreads();
    }
}

// Kernel 3b: unpack parallel fallback winner into out_id / out_val (grid=(rows,1,1), block=32).
extern "C" __global__ void __launch_bounds__(32) fn_lazy_head_fallback_finish(LazyHeadScratch* __restrict__ sc, int rows) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    if (sc->fallback_flag[r] != 0u && sc->x_nonfinite[r] == 0u) {
        const uint64_t pack = sc->fallback_best[r];
        sc->out_id[r] = ~static_cast<uint32_t>(pack & 0xffffffffull);
        sc->out_val[r] = unorder(static_cast<uint32_t>(pack >> 32));
    }
}

// Kernel 4: Q8-row DFlash2 draft logits writing BF16 [rows, V] (reuses wq/scale, 0 extra VRAM).
extern "C" __global__ void __launch_bounds__(256, 3) fn_lazy_head_draft_logits_q8(const uint16_t* __restrict__ x,
                                                                                  const uint4* __restrict__ wq,
                                                                                  const float* __restrict__ scale,
                                                                                  __nv_bfloat16* __restrict__ out,
                                                                                  int rows, int vocab) {
    flashnext_pdl::enter();
    if (rows == 1)
        draft_q8_body<1>(x, wq, scale, out, 1, vocab);
    else if (rows <= 8)
        draft_q8_body<8>(x, wq, scale, out, rows, vocab);
    else
        draft_q8_body<16>(x, wq, scale, out, rows, vocab);
}
