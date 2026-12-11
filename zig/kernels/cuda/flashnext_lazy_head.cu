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

__device__ __forceinline__ uint4 ld_stream_v4(const uint4* p) {
    uint4 r;
#if __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
    r = __ldg(p);
#endif
    return r;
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

// Device scratch mirrored byte-for-byte by LazyHeadScratch in cuda_lazy_head.zig (524,992 B).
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
};

static_assert(offsetof(LazyHeadScratch, fallback_best) == 320, "fallback_best offset");
static_assert(offsetof(LazyHeadScratch, cand_cnt) == 448, "cand_cnt offset");
static_assert(offsetof(LazyHeadScratch, out_id) == 576, "out_id offset");
static_assert(offsetof(LazyHeadScratch, out_val) == 640, "out_val offset");
static_assert(offsetof(LazyHeadScratch, cand_ids) == 704, "cand_ids offset");
static_assert(offsetof(LazyHeadScratch, cand_ub) == 262848, "cand_ub offset");
static_assert(sizeof(LazyHeadScratch) == 524992, "LazyHeadScratch size");

template <int R_MAX>
__device__ __forceinline__ void scan_q8_body(const uint16_t* __restrict__ x, const uint4* __restrict__ wq,
                                             const float* __restrict__ scale, const float* __restrict__ err,
                                             LazyHeadScratch* __restrict__ sc, int rows, int vocab) {
    extern __shared__ __align__(16) uint2 xs_u2[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    load_x_swizzled(x, xs_u2, rows, tid);

    __shared__ float s_xnorm[kMaxRows];
    __shared__ uint32_t s_skip[kMaxRows];
    __shared__ uint32_t s_cur_lb[kScanBlock / 32][R_MAX];
    __shared__ uint64_t s_wsq[kScanBlock / 32][R_MAX];
    if (tid < rows) {
        const float xn = sc->x_norm[tid];
        s_xnorm[tid] = xn;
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
            if (r < rows && s_skip[r] == 0u) {
                const float sum = sum_warp_down(dot[r]);
                if (lane == 0) {
                    const float sq = sum * sv;
                    const float m = ev * s_xnorm[r];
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

// Kernel 0: per-row ||x||_2, non-finite check, and CUDA-graph-safe scratch resets.
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_prep(const uint16_t* __restrict__ x,
                                                                    LazyHeadScratch* __restrict__ sc, int rows) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float part[kScanBlock / 32];
    __shared__ uint32_t flags[kScanBlock / 32];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* xrow = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kDim);
    const uint4 x4 = xrow[tid];
    const uint32_t words[4] = {x4.x, x4.y, x4.z, x4.w};
    float sq = 0.0f;
    uint32_t nf = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = bflo(words[i]);
        const float b = bfhi(words[i]);
        if (!isfinite(a) || !isfinite(b)) nf = 1u;
        sq = fmaf(a, a, sq);
        sq = fmaf(b, b, sq);
    }
    sq = sum_warp_down(sq);
    nf = __any_sync(0xffffffffu, nf != 0u) ? 1u : 0u;
    if (lane == 0) {
        part[wid] = sq;
        flags[wid] = nf;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (kScanBlock / 32)) ? part[lane] : 0.0f;
        uint32_t any_nf = (lane < (kScanBlock / 32)) ? flags[lane] : 0u;
        tot = sum_warp_down(tot);
        any_nf = __any_sync(0xffffffffu, any_nf != 0u) ? 1u : 0u;
        if (lane == 0) {
            const float norm = sqrtf(tot);
            if (!isfinite(norm)) any_nf = 1u;
            sc->x_nonfinite[r] = any_nf;
            sc->x_norm[r] = any_nf ? 0.0f : norm;
            sc->g_best_lb[r] = ordered(-INFINITY);
            sc->g_best_sq[r] = 0ull;
            sc->fallback_best[r] = 0ull;
            sc->cand_cnt[r] = 0u;
            sc->fallback_flag[r] = any_nf;
            sc->out_id[r] = 0u;
            sc->out_val[r] = any_nf ? NAN : -INFINITY;
        }
    }
}

// Kernel 1: certified Q8-row proxy scan (specialized for rows=1, <=8, <=16 -> 0 spills).
extern "C" __global__ void __launch_bounds__(256, 3) fn_lazy_head_scan_q8(const uint16_t* __restrict__ x,
                                                                          const uint4* __restrict__ wq,
                                                                          const float* __restrict__ scale,
                                                                          const float* __restrict__ err,
                                                                          LazyHeadScratch* __restrict__ sc,
                                                                          int rows, int vocab) {
    flashnext_pdl::enter();
    if (rows == 1)
        scan_q8_body<1>(x, wq, scale, err, sc, 1, vocab);
    else if (rows <= 8)
        scan_q8_body<8>(x, wq, scale, err, sc, rows, vocab);
    else
        scan_q8_body<16>(x, wq, scale, err, sc, rows, vocab);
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
