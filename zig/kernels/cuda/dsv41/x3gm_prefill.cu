// TF_DS_X3GM_PREFILL=1: a prompt chunk's routed EXL3 experts through x3gm (x3gm/, vendored unchanged but for include
// paths) in place of experts_cb's grouped_mma + gateup_epilogue + grouped_rows + down_combine.
//
// Five launches a layer: plan (pair order and passes of 64 member rows by expert, one CTA), rot (gate and up's rotated
// inputs, rot_in's arithmetic), gate / up (both matrices' K chains, the Hadamard and the clamped SiLU epilogue, xd
// fp16), down (the K chain, the Hadamard and svh_d, y fp32 a pair) and combine (each row's slots in order, an fma
// chain from 0: down_combine's slot sum). Each output element is one mma chain over ascending k from +0.0, so the bits
// do not depend on the tiling or the grid; they differ from grouped_rows (K split over warps, summed in order) at the
// fp32 rounding of the K sum, so this path is an A/B switch, not a bit-identical replacement.
//
// Trellis layout (the rank cache's, weights.zig experts()): every expert matrix its own [K/16, N/16, 4 K2] uint32
// words (pack_trellises), an int64 pointer a matrix in gate_ptr / up_ptr / down_ptr, K2 (t[2] / 8, half-bits a value)
// in gate_k2 / up_k2 / down_k2: x3gm's ragged stack (Args.tp0 / tp1 / k2e), the same tile order (k tile outer, n tile
// inner) and the same codebook (mul1, cb_pair<2>).
//
// Registers: x3gm v2's gm2_kernel switches over all seven widths it builds (3-8, 10), and the widest paths (K2 7 and
// 10: two 64-bit merges a lane) set every width's register budget; on sm_90 (nvcc 12.0) its GU1 instance spills 2.9 KB
// and GU0 / DN0 sit at 255 registers with 64-72 B of stack. These kernels run gm2_item (x3gm v2's item body, the same
// bits) over only the widths a rank cache holds, all one-merge widths: {5, 8} (the 2.5 bpw cache: routed 2.5, shared
// 4) and {4, 5, 6, 8} (the 2.9 bpw pack). The host takes the narrowest set holding every expert's width, else the
// served kernels. tools/dsv41-zig/build_p1c_sm121.sh fails the build on any stack frame or local memory.

#define DSV41_X3GM_NO_INSTANCES
#include "x3gm/x3gm.cuh"
#include "x3gm/x3gm_plan.cuh"

namespace dsv41_x3gm {

// gm2_kernel's item loop at widths K2S only (the host checks every expert's width is one of them)
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int... K2S>
__device__ __forceinline__ void gmw_body(const Args& a, unsigned char* smem, int* rows_sh, int* item_sh) {
    constexpr int BM = NG * 8, THREADS = Cfg<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::THREADS;
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    for (;;) {
        __syncthreads();                                      // the last item is done with rows_sh and shared memory
        if (threadIdx.x == 0) *item_sh = a.ticket ? atomicAdd(a.ticket, 1) : next;
        next += gridDim.x;
        __syncthreads();
        const int item = *item_sh;
        if (item >= total) break;
        const int tt = item / NBLK, nb = item % NBLK;
        const int e = a.pe[tt], off = a.poff[tt], cnt = a.pcnt[tt];
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[i] = i < cnt ? a.order[off + i] : -1;
        __syncthreads();
        const int k2 = a.k2e[e];                              // block-uniform
        (void)((k2 == K2S ? (gm2_item<MATS, XM, K2S, MTL, NG, KS, NSA, NGR>(a, smem, rows_sh, e, cnt, nb), true)
                          : false) || ...);
    }
}

}  // namespace dsv41_x3gm

// gate / up: GM_GU0 (MTL 2, 64 members, K stages of 64, 3 in flight), two rotated inputs, 8 warps, 1 CTA an SM
// down: GM_DN1 (MTL 1, 64 members, K stages of 64, 4 in flight), 8 warps; 2 CTAs an SM at {5, 8} (49,152 B of ring)
#define X3GM_ENTRY(NAME, MINB, MATS, XM, CFG, ...)                                                                    \
    extern "C" __global__ void __launch_bounds__(256, MINB) NAME(const dsv41_x3gm::Args a) {                         \
        extern __shared__ __align__(16) unsigned char smem[];                                                         \
        __shared__ int rows_sh[64];                                                                                   \
        __shared__ int item_sh;                                                                                       \
        dsv41_x3gm::gmw_body<MATS, XM, CFG, __VA_ARGS__>(a, smem, rows_sh, &item_sh);                                \
    }
X3GM_ENTRY(dsv41_x3gm_gu_w58, 1, 2, 2, GM_GU0, 5, 8)
X3GM_ENTRY(dsv41_x3gm_dn_w58, 2, 1, 1, GM_DN1, 5, 8)
X3GM_ENTRY(dsv41_x3gm_gu_w4568, 1, 2, 2, GM_GU0, 4, 5, 6, 8)
X3GM_ENTRY(dsv41_x3gm_dn_w4568, 1, 1, 1, GM_DN1, 4, 5, 6, 8)
#undef X3GM_ENTRY

static_assert(dsv41_x3gm::Cfg<2, 2, 4, GM_GU0>::THREADS == 256 && dsv41_x3gm::Cfg<1, 1, 4, GM_DN1>::THREADS == 256,
              "the entries' launch bounds");
static_assert(dsv41_x3gm::Cfg<2, 2, 8, GM_GU0>::SMEM == 73728 && dsv41_x3gm::Cfg<1, 1, 8, GM_DN1>::SMEM == 49152,
              "exl3_experts.zig X3gm.smem");

// dsv41_x3gm_plan::plan_kernel (x3gm_plan.cuh, compiled as included): order = stable argsort(pick) in passes of
// `bm` members by expert; grid 1, 512 threads, E < 512

// out_m[p] = fp16((x[p / slots] * suh_m[pick[p]]) H / sqrt 128), m = gate, up: grid ceil(P K / 128 / 8), 256 threads
template __global__ void dsv41_x3gm::rot_kernel<__nv_bfloat16, 2>(const __nv_bfloat16* __restrict__, int,
    const int* __restrict__, const half* __restrict__, const half* __restrict__, half* __restrict__,
    half* __restrict__, int, int, int);

// tests: one trellis through the gm kernels' decode, at every width the entries dispatch
template __global__ void dsv41_x3gm::dequant_kernel<4>(const uint32_t* __restrict__, half* __restrict__, int);
template __global__ void dsv41_x3gm::dequant_kernel<5>(const uint32_t* __restrict__, half* __restrict__, int);
template __global__ void dsv41_x3gm::dequant_kernel<6>(const uint32_t* __restrict__, half* __restrict__, int);
template __global__ void dsv41_x3gm::dequant_kernel<8>(const uint32_t* __restrict__, half* __restrict__, int);

// out[r][d] = sum over slots in order of wts[r][k] * y[r * slots + k][d]: fp32, an fma chain from 0 (the experts
// extension's combine_kernel, and the slot sum of down_combine). Grid (rows, ceil(D / 256)), 256 threads.
extern "C" __global__ void __launch_bounds__(256) dsv41_x3gm_combine(const float* __restrict__ y,
        const float* __restrict__ wts, float* __restrict__ out, int D, int slots) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int k = 0; k < slots; ++k) acc = fmaf(wts[r * slots + k], y[((size_t)r * slots + k) * D + d], acc);
    out[(size_t)r * D + d] = acc;
}
