// WP-2B1 lazy lm_head (TF_FLASHNEXT_LAZY_HEAD): certified Q4-G32 asymmetric proxy scan, exact BF16
// rescore of surviving candidates (seeded by exact top-1 proxy pivot), fail-closed device fallback,
// and BF16 DFlash2 draft-logits variant reusing the same Q4-G32 codes (0 extra VRAM).
//
// Layout invariants (mirrored byte-for-byte by zig/src/families/flashnext/cuda_lazy_head.zig):
//   wq:  [V, 64] uint4    (1024 B/row; group g holds 32 4-bit nibbles packed 2/byte, low nibble first)
//   sz:  [V, 64] uint32_t (256 B/row; half2 with low 16b = scale, high 16b = zero)
//   err: [V]     float    (4 B/row; certified residual L2 bound: ||w - w_hat||_2 * 1.005 + 5e-4)
//   tiled_w: qmmf.packBf16 layout (128-row padded, 64x64 tiles, 1-to-1 with packOffset()).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include "flashnext_pdl.cuh"

namespace flashnext_lazy_head {

constexpr int kDim = 2048;
constexpr int kGroups = 64;        // kDim / 32
constexpr int kMaxRows = 16;       // supports plain c=1..16, DFlash2 c=1 (8) and c=2 (16), draft (7)
constexpr int kMaxCand = 4096;     // overflow triggers device-side fail-closed exact BF16 rescan
constexpr int kScanGrid = 680;     // 4 x 170 SMs on sm_120
constexpr int kScanBlock = 256;    // 8 warps per block
constexpr int kScanWarps = kScanGrid * (kScanBlock / 32);  // 5440 contiguous row slices

// Order-preserving float -> u32 map for atomicMax (larger ordered u32 <=> larger float).
__device__ __forceinline__ uint32_t ordered(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ float unorder(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o ^ 0x80000000u) : ~o);
}

// Fast bit-exact BF16 pair unpack from a packed u32 (low 16b = element 0, high 16b = element 1).
__device__ __forceinline__ float bflo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bfhi(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }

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

__device__ __forceinline__ float sum_bfly(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Dot product of 32 unsigned 4-bit nibbles (in uint4 `u`) against 32 BF16 values (4 uint4 loads).
// Factored identity: sum_j (z + s*q_j)*x_j = z*sum_j(x_j) + s*sum_j(q_j*x_j) halves inner FFMAs.
// Unroll-1 keeps one uint4 tile live at a time so ptxas stays <= 56 regs with 0 spills and 0 call overhead.
__device__ __forceinline__ float group_dot32(const uint4 u, const uint4* xr4) {
    float d = 0.0f;
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        uint32_t w = (i == 0) ? u.x : (i == 1) ? u.y : (i == 2) ? u.z : u.w;
        const uint4 x4 = xr4[i];
        d = fmaf(static_cast<float>(w & 0xFu), bflo(x4.x), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bfhi(x4.x), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bflo(x4.y), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bfhi(x4.y), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bflo(x4.z), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bfhi(x4.z), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bflo(x4.w), d); w >>= 4;
        d = fmaf(static_cast<float>(w & 0xFu), bfhi(x4.w), d);
    }
    return d;
}

// Exact BF16 dot for 64 contiguous columns of packed row `v` against shared float `xs`.
__device__ __forceinline__ float exact_col64(const uint16_t* tiled, unsigned v, unsigned base, const float* xs) {
    float s = 0.0f;
#pragma unroll 4
    for (int j = 0; j < 64; ++j) s = fmaf(bf16At(tiled, v, base + static_cast<unsigned>(j), kDim), xs[base + static_cast<size_t>(j)], s);
    return s;
}

// Device scratch mirrored byte-for-byte by LazyHeadScratch in cuda_lazy_head.zig (528,960 B).
struct LazyHeadScratch {
    uint32_t x_nonfinite[kMaxRows];           // offset 0
    float    x_norm[kMaxRows];                // offset 64
    uint32_t g_best_lb[kMaxRows];             // offset 128
    uint64_t g_best_sq[kMaxRows];             // offset 192
    uint32_t cand_cnt[kMaxRows];              // offset 320
    uint32_t fallback_flag[kMaxRows];         // offset 384
    uint32_t out_id[kMaxRows];                // offset 448
    float    out_val[kMaxRows];               // offset 512
    float    x_sum[kMaxRows * kGroups];       // offset 576 (4,096 B: precomputed sum of x per 32-elem group)
    uint32_t cand_ids[kMaxRows * kMaxCand];   // offset 4672
    float    cand_ub[kMaxRows * kMaxCand];    // offset 266816
};

}  // namespace flashnext_lazy_head

using namespace flashnext_lazy_head;

// Kernel 0: per-row ||x||_2, per-group x_sum[r][g], non-finite check, and CUDA-graph-safe resets.
// Launch: grid=(rows, 1, 1), block=(256, 1, 1). 4 consecutive threads cover each 32-elem group (8 BF16/thread).
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_prep(const uint16_t* x,
                                                                    LazyHeadScratch* sc, int rows) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float part[kScanBlock / 32];
    __shared__ uint32_t flags[kScanBlock / 32];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = tid >> 2;    // group 0..63
    const int sub = tid & 3;   // 8-element slice 0..3 inside group g

    const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * kDim);
    const uint4 x4 = xr4[g * 4 + sub];
    const float vals[8] = {
        bflo(x4.x), bfhi(x4.x), bflo(x4.y), bfhi(x4.y),
        bflo(x4.z), bfhi(x4.z), bflo(x4.w), bfhi(x4.w),
    };
    float gsum = 0.0f;
    float nsq = 0.0f;
    unsigned bad = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xf = vals[i];
        gsum += xf;
        nsq = fmaf(xf, xf, nsq);
        bad |= (!isfinite(xf)) ? 1u : 0u;
    }
    // Reduce 4 consecutive lanes in the same warp for group sum.
    gsum += __shfl_xor_sync(0xffffffffu, gsum, 1);
    gsum += __shfl_xor_sync(0xffffffffu, gsum, 2);
    if (sub == 0) sc->x_sum[r * kGroups + g] = gsum;

    const float wnsq = sum_warp_down(nsq);
    const unsigned badw = __reduce_or_sync(0xffffffffu, bad);
    if (lane == 0) {
        part[wid] = wnsq;
        flags[wid] = badw;  // unconditional write (zeroes when clean)
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        unsigned badb = 0u;
#pragma unroll
        for (int w = 0; w < kScanBlock / 32; ++w) {
            s += part[w];
            badb |= flags[w];
        }
        const float norm = sqrtf(s);
        const unsigned nf = (badb != 0u || !isfinite(norm)) ? 1u : 0u;
        sc->x_norm[r] = norm;
        sc->g_best_lb[r] = 0x007FFFFFu;  // ordered(-INFINITY)
        sc->g_best_sq[r] = 0ull;
        sc->cand_cnt[r] = 0u;
        sc->x_nonfinite[r] = nf;
        sc->fallback_flag[r] = nf;
        sc->out_id[r] = 0u;
        sc->out_val[r] = (nf != 0u) ? NAN : -INFINITY;
    }
}

// Kernel 1: certified Q4-G32 proxy scan. Each warp scans a contiguous slice of V; for each v it loads
// both 32-element nibble groups + half2 (scale, zero) once and scores all rows [0..rows-1] from shared x.
// Launch: grid=(680, 1, 1), block=(256, 1, 1), shared=rows * 4096 B.
extern "C" __global__ void __launch_bounds__(256, 4) fn_lazy_head_scan_q4(const uint16_t* x,
                                                                          const uint4* wq,
                                                                          const uint32_t* sz,
                                                                          const float* err,
                                                                          LazyHeadScratch* sc,
                                                                          int rows, int V) {
    flashnext_pdl::enter();
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t* xs = reinterpret_cast<uint16_t*>(smem);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* xs4_out = reinterpret_cast<uint4*>(xs);
    const int total_u4 = (rows * kDim) >> 3;
    for (int i = tid; i < total_u4; i += kScanBlock) xs4_out[i] = x4_in[i];
    __syncthreads();

    const int gw = blockIdx.x * (kScanBlock / 32) + wid;
    const long long vlo = (static_cast<long long>(gw) * V) / kScanWarps;
    const long long vhi = ((static_cast<long long>(gw) + 1) * V) / kScanWarps;

    for (long long v = vlo; v < vhi; ++v) {
        const size_t vb = static_cast<size_t>(v) * kGroups;
        const uint4 u0 = wq[vb + lane];
        const uint4 u1 = wq[vb + 32 + lane];
        union { uint32_t u; half2 h; } h0, h1;
        h0.u = sz[vb + lane];
        h1.u = sz[vb + 32 + lane];
        const float s0 = __half2float(h0.h.x), z0 = __half2float(h0.h.y);
        const float s1 = __half2float(h1.h.x), z1 = __half2float(h1.h.y);
        const float ev = (lane == 0) ? err[v] : 0.0f;

        for (int r = 0; r < rows; ++r) {
            if (sc->x_nonfinite[r] != 0u) continue;
            const uint4* xr4 = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r) * kDim);
            const float d0 = group_dot32(u0, xr4 + lane * 4);
            const float d1 = group_dot32(u1, xr4 + (32 + lane) * 4);
            const float xsum0 = sc->x_sum[r * kGroups + lane];
            const float xsum1 = sc->x_sum[r * kGroups + 32 + lane];
            const float acc = fmaf(z0, xsum0, fmaf(s0, d0, fmaf(z1, xsum1, s1 * d1)));
            const float sq = sum_warp_down(acc);

            if (lane == 0) {
                const float m = ev * sc->x_norm[r];
                const float lb = sq - m;
                const float ub = sq + m;
                if (!isfinite(sq) || !isfinite(m) || !isfinite(lb) || !isfinite(ub)) {
                    atomicExch(&sc->fallback_flag[r], 1u);
                    continue;
                }
                const uint32_t lb_ord = ordered(lb);
                uint32_t cur_lb_ord = __ldcg(&sc->g_best_lb[r]);
                if (lb_ord > cur_lb_ord) {
                    const uint32_t prev = atomicMax(&sc->g_best_lb[r], lb_ord);
                    cur_lb_ord = (prev > lb_ord) ? prev : lb_ord;
                }
                const float best_lb = unorder(cur_lb_ord);
                const uint64_t sq_key = (static_cast<uint64_t>(ordered(sq)) << 32) |
                                        (~static_cast<uint64_t>(static_cast<uint32_t>(v)));
                if (sq_key > __ldcg(&sc->g_best_sq[r])) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&sc->g_best_sq[r]),
                              static_cast<unsigned long long>(sq_key));
                }
                if (!(ub < best_lb)) {
                    const uint32_t idx = atomicAdd(&sc->cand_cnt[r], 1u);
                    if (idx < static_cast<uint32_t>(kMaxCand)) {
                        sc->cand_ids[static_cast<size_t>(r) * kMaxCand + idx] = static_cast<uint32_t>(v);
                        sc->cand_ub[static_cast<size_t>(r) * kMaxCand + idx] = ub;
                    }
                }
            }
        }
    }
}

// Kernel 2: exact BF16 rescore of surviving candidates, seeded with exact top-1 proxy pivot (warp 0).
// Launch: grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_rescore_bf16(const uint16_t* tiled_w,
                                                                            const uint16_t* x,
                                                                            LazyHeadScratch* sc,
                                                                            int rows, int V) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t cnt = sc->cand_cnt[r];
    if (sc->x_nonfinite[r] != 0u || sc->fallback_flag[r] != 0u || cnt == 0u || cnt > static_cast<uint32_t>(kMaxCand)) {
        if (threadIdx.x == 0) sc->fallback_flag[r] = 1u;
        return;
    }

    __shared__ float xs[kDim];
    __shared__ float star_val;
    __shared__ uint32_t star_id;
    __shared__ uint32_t star_bad;
    __shared__ uint32_t badw[kScanBlock / 32];
    __shared__ float wpart[kScanBlock / 32];
    __shared__ uint32_t wpart_id[kScanBlock / 32];

    for (int k = threadIdx.x; k < kDim; k += kScanBlock) {
        xs[k] = __uint_as_float(static_cast<uint32_t>(x[static_cast<size_t>(r) * kDim + k]) << 16);
    }
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Step A: exact BF16 dot of top-1 proxy pivot v_star (all 32 lanes of warp 0 -> identical reduction order).
    if (wid == 0) {
        const uint64_t key = sc->g_best_sq[r];
        const uint32_t v_star = ~static_cast<uint32_t>(key & 0xffffffffull);
        if (key != 0ull && v_star < static_cast<uint32_t>(V)) {
            const float s = sum_bfly(exact_col64(tiled_w, v_star, static_cast<unsigned>(lane << 6), xs));
            if (lane == 0) {
                if (isfinite(s)) {
                    star_val = s;
                    star_id = v_star;
                    star_bad = 0u;
                } else {
                    star_val = -INFINITY;
                    star_id = 0u;
                    star_bad = 1u;
                }
            }
        } else if (lane == 0) {
            star_val = -INFINITY;
            star_id = 0u;
            star_bad = 0u;
        }
    }
    __syncthreads();

    // Step B: certified filter + exact rescore across all 8 warps with low-ID tie-break.
    float best_val = star_val;
    uint32_t best_id = star_id;
    uint32_t bad = 0u;
    for (uint32_t i = static_cast<uint32_t>(wid); i < cnt; i += static_cast<uint32_t>(kScanBlock / 32)) {
        const float ub = sc->cand_ub[static_cast<size_t>(r) * kMaxCand + i];
        if (ub < best_val) continue;  // strict fail-closed: !(ub < best_val) rescores
        const uint32_t v = sc->cand_ids[static_cast<size_t>(r) * kMaxCand + i];
        const float s = sum_bfly(exact_col64(tiled_w, v, static_cast<unsigned>(lane << 6), xs));
        if (!isfinite(s)) {
            bad = 1u;
            continue;
        }
        if (s > best_val || (s == best_val && v < best_id)) {
            best_val = s;
            best_id = v;
        }
    }
    if (lane == 0) {
        badw[wid] = bad;
        wpart[wid] = best_val;
        wpart_id[wid] = best_id;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = star_val;
        uint32_t bi = star_id;
        uint32_t anybad = star_bad;
#pragma unroll
        for (int w = 0; w < (kScanBlock / 32); ++w) {
            anybad |= badw[w];
            const float s2 = wpart[w];
            const uint32_t id2 = wpart_id[w];
            if (isfinite(s2) && (s2 > bv || (s2 == bv && id2 < bi))) {
                bv = s2;
                bi = id2;
            }
        }
        if (anybad != 0u || !isfinite(bv)) {
            sc->fallback_flag[r] = 1u;
            sc->out_val[r] = NAN;
            sc->out_id[r] = 0u;
        } else {
            sc->out_val[r] = bv;
            sc->out_id[r] = bi;
        }
    }
}

// Kernel 3: always-launched fail-closed fallback (~1.5 us early-out when fallback_flag == 0).
// On trigger, rescans all V rows directly from qmmf-packed BF16 `tiled_w` using exact_col64.
// Launch: grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) fn_lazy_head_fallback_bf16(const uint16_t* tiled_w,
                                                                             const uint16_t* x,
                                                                             LazyHeadScratch* sc,
                                                                             int rows, int V) {
    flashnext_pdl::enter();
    const int r = blockIdx.x;
    if (r >= rows || sc->fallback_flag[r] == 0u) return;
    const int tid = threadIdx.x;
    if (sc->x_nonfinite[r] != 0u) {
        if (tid == 0) {
            sc->out_val[r] = NAN;
            sc->out_id[r] = 0u;
        }
        return;
    }

    __shared__ float xs[kDim];
    __shared__ float wpart[kScanBlock / 32];
    __shared__ uint32_t wpart_id[kScanBlock / 32];
    __shared__ uint32_t badw[kScanBlock / 32];

    for (int k = tid; k < kDim; k += kScanBlock) {
        xs[k] = __uint_as_float(static_cast<uint32_t>(x[static_cast<size_t>(r) * kDim + k]) << 16);
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warps = kScanBlock / 32;
    const int slice = (V + warps - 1) / warps;
    const int wstart = wid * slice;
    const int wend = min(V, wstart + slice);

    float best_val = -INFINITY;
    uint32_t best_id = 0u;
    uint32_t bad = 0u;
    for (int v = wstart; v < wend; ++v) {
        const float s = sum_bfly(exact_col64(tiled_w, static_cast<unsigned>(v), static_cast<unsigned>(lane << 6), xs));
        if (!isfinite(s)) {
            bad = 1u;
            continue;
        }
        if (s > best_val || (s == best_val && static_cast<uint32_t>(v) < best_id)) {
            best_val = s;
            best_id = static_cast<uint32_t>(v);
        }
    }
    if (lane == 0) {
        wpart[wid] = best_val;
        wpart_id[wid] = best_id;
        badw[wid] = bad;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = -INFINITY;
        uint32_t bi = 0u;
        uint32_t anybad = 0u;
#pragma unroll
        for (int w = 0; w < kScanBlock / 32; ++w) {
            anybad |= badw[w];
            const float s2 = wpart[w];
            const uint32_t id2 = wpart_id[w];
            if (isfinite(s2) && (s2 > bv || (s2 == bv && id2 < bi))) {
                bv = s2;
                bi = id2;
            }
        }
        if (anybad == 0u && isfinite(bv)) {
            sc->out_val[r] = bv;
            sc->out_id[r] = bi;
        } else {
            sc->out_val[r] = NAN;
            sc->out_id[r] = 0u;
        }
    }
}

// Kernel 4: DFlash2 draft-logits variant reusing the exact same Q4-G32 codes (0 extra VRAM).
// Writes BF16 logits [rows, V] directly into DFlash2's scratch logits buffer for tf_fn_df2_topk16_part.
// Launch: grid=(680, 1, 1), block=(256, 1, 1), shared=rows * (4096 + 256) B.
extern "C" __global__ void __launch_bounds__(256, 4) fn_lazy_head_draft_logits_q4(const uint16_t* x,
                                                                                  const uint4* wq,
                                                                                  const uint32_t* sz,
                                                                                  uint16_t* logits,
                                                                                  int rows, int V) {
    flashnext_pdl::enter();
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t* xs = reinterpret_cast<uint16_t*>(smem);
    float* xsum = reinterpret_cast<float*>(smem + static_cast<size_t>(rows) * kDim * sizeof(uint16_t));

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4_in = reinterpret_cast<const uint4*>(x);
    uint4* xs4_out = reinterpret_cast<uint4*>(xs);
    const int total_u4 = (rows * kDim) >> 3;
    for (int i = tid; i < total_u4; i += kScanBlock) xs4_out[i] = x4_in[i];
    __syncthreads();

    // Compute per-row, per-group xsum in shared memory (4 threads per group, 1 pass per row).
    const int g = tid >> 2;
    const int sub = tid & 3;
    for (int r = 0; r < rows; ++r) {
        const uint4* xr4 = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r) * kDim);
        const uint4 x4 = xr4[g * 4 + sub];
        float gs = bflo(x4.x) + bfhi(x4.x) + bflo(x4.y) + bfhi(x4.y) +
                   bflo(x4.z) + bfhi(x4.z) + bflo(x4.w) + bfhi(x4.w);
        gs += __shfl_xor_sync(0xffffffffu, gs, 1);
        gs += __shfl_xor_sync(0xffffffffu, gs, 2);
        if (sub == 0) xsum[r * kGroups + g] = gs;
    }
    __syncthreads();

    const int gw = blockIdx.x * (kScanBlock / 32) + wid;
    const long long vlo = (static_cast<long long>(gw) * V) / kScanWarps;
    const long long vhi = ((static_cast<long long>(gw) + 1) * V) / kScanWarps;

    for (long long v = vlo; v < vhi; ++v) {
        const size_t vb = static_cast<size_t>(v) * kGroups;
        const uint4 u0 = wq[vb + lane];
        const uint4 u1 = wq[vb + 32 + lane];
        union { uint32_t u; half2 h; } h0, h1;
        h0.u = sz[vb + lane];
        h1.u = sz[vb + 32 + lane];
        const float s0 = __half2float(h0.h.x), z0 = __half2float(h0.h.y);
        const float s1 = __half2float(h1.h.x), z1 = __half2float(h1.h.y);

        for (int r = 0; r < rows; ++r) {
            const uint4* xr4 = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(r) * kDim);
            const float d0 = group_dot32(u0, xr4 + lane * 4);
            const float d1 = group_dot32(u1, xr4 + (32 + lane) * 4);
            const float xsum0 = xsum[r * kGroups + lane];
            const float xsum1 = xsum[r * kGroups + 32 + lane];
            const float acc = fmaf(z0, xsum0, fmaf(s0, d0, fmaf(z1, xsum1, s1 * d1)));
            const float s = sum_warp_down(acc);
            if (lane == 0) {
                *reinterpret_cast<__nv_bfloat16*>(logits + static_cast<size_t>(r) * V + v) = __float2bfloat16(s);
            }
        }
    }
}
