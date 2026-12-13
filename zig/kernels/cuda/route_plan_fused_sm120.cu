// WP4-D4: SM120 high-occupancy 0-ULP decode router GEMM + fused Top-K & MoE plan for Qwen4-35B-A3B.
//
// 1. tf_route_logits_q4: grid = (1, ceil(E / 2), 1) = 129 CTAs (vs 33 CTAs in tf_route_logits_slice -> 3.9x
//    higher SM utilization on RTX 5090 170 SMs), block = 32 (1 warp), 4-stage BK=64 cp.async ring (10.4 KiB
//    static SMEM, hoisted L2::evict_first on cold W_router, hot L2 on X). Executes the exact same 128
//    k-ascending mma.sync.aligned.m16n8k16 steps from zero for 0-ULP bit-exact parity with tf_route_logits_slice.
// 2. tf_topk_plan_fused_q4: PDL-chained single-CTA (512 threads = 16 warps) fusion of tf_route_topk_warp +
//    tf_plan_kernel_wm for M <= 16, NE <= 512, E_plan <= 512, M * SLOTS <= 512. Keeps picks in SMEM between
//    warp-per-row Top-K and warp-match Plan (zero global round-trip of picks, 0-ULP bit/integer-exact).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "flashnext_pdl.cuh"
#include "route_topk_exceptional.cuh"

using namespace tf_glue;

namespace tf_route_q4 {

constexpr int BK = 64;
constexpr int STAGES = 4;
constexpr int LD = BK + 8;  // 72 bf16 = 144 B (16B aligned, bank-conflict-free ldmatrix)
constexpr int MAX_M = 16;
constexpr int PLAN_THREADS = 512;
constexpr int PLAN_WARPS = PLAN_THREADS / 32;  // 16 warps
constexpr int EMAX = 512;
constexpr int PMAX = 512;

// Identical order_key to route_rows.cu: non-NaN float -> order-preserving uint32 (-0 and +0 share one key).
__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned u = __float_as_uint(__fadd_rn(v, 0.0f));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void cp16_w_evict(void* dst, const void* src, uint64_t pol, bool read) {
#if __CUDA_ARCH__ >= 900
    if (read) {
        tf_common::cp16_cg_hint(dst, src, pol);
    } else {
        tf_common::cp16z(dst, src, false);
    }
#else
    (void)pol;
    tf_common::cp16z(dst, src, read);
#endif
}

__device__ __forceinline__ int place_items_512(int c, int E, int T, int* __restrict__ items, int* __restrict__ counts) {
    __shared__ int wsum[3][PLAN_WARPS];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tiles = (c + T - 1) / T;
    int a = c, b = tiles, u = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int ua = __shfl_up_sync(0xffffffffu, a, o);
        const int ub = __shfl_up_sync(0xffffffffu, b, o);
        const int uu = __shfl_up_sync(0xffffffffu, u, o);
        if (lane >= o) {
            a += ua;
            b += ub;
            u += uu;
        }
    }
    if (lane == 31) {
        wsum[0][warp] = a;
        wsum[1][warp] = b;
        wsum[2][warp] = u;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int v = lane < PLAN_WARPS ? wsum[s][lane] : 0;
#pragma unroll
            for (int o = 1; o < PLAN_WARPS; o <<= 1) {
                const int w = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += w;
            }
            if (lane < PLAN_WARPS) wsum[s][lane] = v;
        }
    }
    __syncthreads();
    const int off = (warp ? wsum[0][warp - 1] : 0) + a - c;
    const int ioff = (warp ? wsum[1][warp - 1] : 0) + b - tiles;
    if (tid == 0) {
        counts[0] = wsum[1][PLAN_WARPS - 1];
        counts[1] = wsum[2][PLAN_WARPS - 1];
    }
    if (tid < E) {
        for (int j = 0; j < tiles; ++j) {
            int* it = items + 3 * (ioff + j);
            it[0] = tid;
            it[1] = off + T * j;
            it[2] = min(T, c - T * j);
        }
    }
    return off;
}

}  // namespace tf_route_q4

// High-occupancy 2-expert/CTA router GEMM: grid = (1, ceil(E / 2), 1), block = (32, 1, 1).
// Requires M in 1..16, D % 64 == 0, x_ld % 8 == 0, 16-byte aligned X and W.
extern "C" __global__ void __launch_bounds__(32)
    tf_route_logits_q4(const __nv_bfloat16* __restrict__ X, int x_ld,
                       const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                       int M, int D, int E) {
    flashnext_pdl::enter();
    using namespace tf_route_q4;

    __shared__ __align__(16) __nv_bfloat16 xs[STAGES][MAX_M][LD];
    __shared__ __align__(16) __nv_bfloat16 ws[STAGES][2][LD];
    __shared__ __align__(16) uint4 zero_line;

    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int e0 = static_cast<int>(blockIdx.y) * 2;
    if (e0 >= E) return;

    if (lane == 0) zero_line = make_uint4(0u, 0u, 0u, 0u);

    const uint64_t ev_pol = tf_common::l2_evict_first_policy();
    const int num_k = D / BK;
    const int x_chunks = M * (BK / 8);  // 8 16B chunks per row

    auto issue_stage = [&](int s_idx, int k0) {
        for (int c = lane; c < x_chunks; c += 32) {
            const int r = c >> 3;
            const int ch = c & 7;
            tf_common::cp16(&xs[s_idx][r][ch * 8], X + static_cast<long long>(r) * x_ld + k0 + ch * 8);
        }
        if (lane < 16) {
            const int er = lane >> 3;  // 0 or 1
            const int ch = lane & 7;
            const int e = e0 + er;
            const bool ok = e < E;
            cp16_w_evict(&ws[s_idx][er][ch * 8], W + static_cast<long long>(ok ? e : 0) * D + k0 + ch * 8, ev_pol, ok);
        }
        tf_common::cp_commit();
    };

#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) {
        if (p < num_k) issue_stage(p, p * BK);
        else tf_common::cp_commit();
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int a_row = min(lane & 15, M - 1);
    const int a_col = (lane >> 4) * 8;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 8;

    for (int st = 0; st < num_k; ++st) {
        const int next = st + STAGES - 1;
        if (next < num_k) {
            issue_stage(next & (STAGES - 1), next * BK);
        } else {
            tf_common::cp_commit();
        }
        tf_common::cp_wait<STAGES - 1>();
        __syncwarp();

        const int cur = st & (STAGES - 1);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t b[2], a[4];
            const void* bp = (b_row < 2)
                ? static_cast<const void*>(&ws[cur][b_row][kk * 16 + b_col])
                : static_cast<const void*>(&zero_line);
            qmm_frag::ldmatrix2(b, bp);
            qmm_frag::ldmatrix4(a, &xs[cur][a_row][kk * 16 + a_col]);
            qmm_frag::mma(acc, a, b[0], b[1]);
        }
        __syncwarp();
    }

    if (t == 0) {
        if (g < M) {
            OUT[static_cast<long long>(g) * E + e0] = acc[0];
            if (e0 + 1 < E) OUT[static_cast<long long>(g) * E + e0 + 1] = acc[1];
        }
        if (g + 8 < M) {
            OUT[static_cast<long long>(g + 8) * E + e0] = acc[2];
            if (e0 + 1 < E) OUT[static_cast<long long>(g + 8) * E + e0 + 1] = acc[3];
        }
    }
}

// Single-CTA fused warp-per-row Top-K + warp-match MoE plan: grid = (1, 1, 1), block = (512, 1, 1).
// Requires M <= 16, NE <= 512, TOPK <= 32, E_plan <= 512, M * SLOTS <= 512.
// 0-ULP bit-exact to tf_route_topk_warp + tf_plan_kernel_wm.
extern "C" __global__ void __launch_bounds__(512)
    tf_topk_plan_fused_q4(const float* __restrict__ L, int NL, int NE, int TOPK,
                          int* __restrict__ PICK, float* __restrict__ WTS,
                          int SLOTS, int shared, int M, int E_plan, int T_tile,
                          int* __restrict__ members, int* __restrict__ items, int* __restrict__ counts) {
    // Wait for tf_route_logits_wide via PDL, but do NOT launch_dependents at entry:
    // this 1-CTA kernel runs ~20 us while the shared-expert side stream fills idle SMs;
    // releasing 510-CTA nvfp4_expert_half early squats all 170 SMs in grid_wait and serializes the side stream.
    qmm_frag::grid_wait();
    using namespace tf_route_q4;
    constexpr int WV = 16;

    __shared__ int picks_sh[PMAX];
    __shared__ int cnt[EMAX];
    __shared__ int off[EMAX];
    __shared__ int run[EMAX];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    cnt[tid] = 0;
    run[tid] = 0;

    // Phase 1: warp-per-row exact Top-K for rows 0..M-1 (16 warps in parallel).
    if (warp < M) {
        const int r = warp;
        const float* row = L + static_cast<long long>(r) * NL;
        bool exceptional = false;
        unsigned kv[WV];
#pragma unroll
        for (int j = 0; j < WV; ++j) {
            const int i = lane + 32 * j;
            const float v = i < NE ? row[i] : 0.0f;
            exceptional |= i < NE && tf_route::topk_nonfinite(v);
            kv[j] = i < NE ? order_key(v) : 0u;
        }
        float top = 0.0f, mv = 0.0f;
        int pick = 0;
        if (__any_sync(0xffffffffu, exceptional)) {
            tf_route::topk_exceptional(row, NE, TOPK, lane, top, mv, pick);
        } else {
            for (int k = 0; k < TOPK; ++k) {
                unsigned bk = 0u;
                int bj = 0;
#pragma unroll
                for (int j = 0; j < WV; ++j) {
                    if (kv[j] > bk) {
                        bk = kv[j];
                        bj = j;
                    }
                }
                const int bi = bk != 0u ? lane + 32 * bj : 0x7fffffff;
                const unsigned most = __reduce_max_sync(0xffffffffu, bk);
                const int wi = static_cast<int>(__reduce_min_sync(0xffffffffu, bk == most ? static_cast<unsigned>(bi) : 0xffffffffu));
                const float bv = __uint_as_float((most & 0x80000000u) ? (most & 0x7fffffffu) : ~most);
                if (k == 0) top = bv;
#pragma unroll
                for (int j = 0; j < WV; ++j) {
                    if (lane + 32 * j == wi) kv[j] = 0u;
                }
                if (lane == k) {
                    mv = bv;
                    pick = wi;
                }
            }
        }
        const float mine = tf_exp(__fsub_rn(mv, top));
        float total = 0.0f;
        for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
        if (lane < TOPK) {
            const int pos = r * SLOTS + lane;
            PICK[pos] = pick;
            WTS[pos] = rbf(__fdiv_rn(mine, total));
            picks_sh[pos] = pick;
        }
        if (shared && lane == 0) {
            const int pos = r * SLOTS + TOPK;
            PICK[pos] = NE;
            WTS[pos] = rbf(tf_sigmoid(rbf(row[NE])));
            picks_sh[pos] = NE;
        }
    }
    __syncthreads();

    // Phase 2: exact warp-match MoE plan from picks_sh (identical to tf_plan_kernel_wm).
    const int P = M * SLOTS;
    const bool active = tid < P;
    const int e = active ? picks_sh[tid] : -1 - lane;
    const bool valid = active && e >= 0 && e < E_plan;
    if (valid) atomicAdd(&cnt[e], 1);
    __syncthreads();

    const int o = place_items_512(tid < E_plan ? cnt[tid] : 0, E_plan, T_tile, items, counts);
    if (tid < E_plan) off[tid] = o;
    __syncthreads();

    const int nw = (P + 31) >> 5;
    if (warp >= nw) return;
    const unsigned same = __match_any_sync(0xffffffffu, e);
    const int below = __popc(same & ((1u << lane) - 1u));
    for (int w = 0; w < nw; ++w) {
        if (warp == w) {
            const int base = valid ? run[e] : 0;
            __syncwarp();
            if (valid && below == 0) run[e] = base + __popc(same);
            if (valid) members[off[e] + base + below] = tid;
        }
        asm volatile("bar.sync 1, %0;" ::"r"(32 * nw) : "memory");
    }
    qmm_frag::grid_launch();
}
