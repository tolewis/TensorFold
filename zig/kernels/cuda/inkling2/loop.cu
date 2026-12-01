// Inkling 2 Mini's loop (inkling2_loop): the cross-pass message mixes and the rank-r gates on the core's inputs.
// C2 stand-in: the arithmetic #4337's Metal loop.metal runs (H3/C2 are other slices); fp32 sums, fixed orders.
#include <cstdint>
#include <cuda_bf16.h>

namespace ink2l {

constexpr int kMaxBlocks = 8;    // finished blocks a mix reads beside the partial state
constexpr int kMaxQueries = 4;   // queries of one mix: a message's q, k, v and mlp, or an input's 1 or 3
constexpr int kMaxGates = 3;     // gates one launch runs: the attention's q, k and v inputs
constexpr int kMaxRank = 128;    // gate rank (config.max_gate_rank)
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v in one order: warp shuffles, then the warps' partials in warp order; every thread gets it.
__device__ __forceinline__ float blockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warpSum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kWarps; ++i) t += sh[i];
    return t;
}

}  // namespace ink2l

using namespace ink2l;

// An attention-residual mix without the norm: sources are the blocks then the partial; queries attend over them.
struct LoopMixArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, H] each
    const void* partial;                 // [rows, H]: fp32 when partial_f32, else bf16
    const float* query[kMaxQueries];     // fp32 [H] each
    float* out;                          // fp32 [nq][rows, H], planes out_stride elements apart
    long long out_stride;
    int n_blocks, partial_f32, nq, rows, H;
    float eps, scale;  // eps: the sources' rms; scale: H^-0.5 on the scores
};

// Per row: each source's 1/rms, each query's softmax over (q . source) / rms * scale, then the fp32 mixes.
__device__ __forceinline__ void loopMixRow(const LoopMixArgs& a, size_t row);

extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix(const LoopMixArgs a) { loopMixRow(a, blockIdx.x); }

// tf_ink2_loop_mix for several layers at once (blockIdx.y): layer y's queries sit query_step bytes past layer 0's,
// its output planes out_step floats past. Each (row, layer) block does exactly what tf_ink2_loop_mix's would.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_mix_layers(const LoopMixArgs a0, long long query_step, long long out_step) {
    LoopMixArgs a = a0;
    for (int q = 0; q < kMaxQueries; ++q)
        if (a.query[q]) a.query[q] = reinterpret_cast<const float*>(reinterpret_cast<const char*>(a.query[q]) + blockIdx.y * query_step);
    a.out = a.out + blockIdx.y * out_step;
    loopMixRow(a, blockIdx.x);
}

__device__ __forceinline__ void loopMixRow(const LoopMixArgs& a, size_t row) {
    __shared__ float sh[kWarps];
    __shared__ float inv[kMaxBlocks + 1];
    __shared__ float coef[kMaxQueries][kMaxBlocks + 1];
    const int H = a.H, S = a.n_blocks + 1;
    auto src = [&](int s, int i) -> float {
        if (s < a.n_blocks) return bf(a.blocks[s][row * H + i]);
        if (a.partial_f32) return static_cast<const float*>(a.partial)[row * H + i];
        return bf(static_cast<const uint16_t*>(a.partial)[row * H + i]);
    };
    for (int s = 0; s < S; ++s) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < H; i += kThreads) {
            const float v = src(s, i);
            acc = fmaf(v, v, acc);
        }
        const float t = blockSum(acc, sh);
        if (threadIdx.x == 0) inv[s] = rsqrtf(t / static_cast<float>(H) + a.eps);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float score[kMaxBlocks + 1];
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            for (int i = threadIdx.x; i < H; i += kThreads) acc = fmaf(a.query[q][i], src(s, i), acc);
            score[s] = blockSum(acc, sh) * inv[s] * a.scale;
        }
        if (threadIdx.x == 0) {
            float m = -INFINITY, l = 0.0f;
            for (int s = 0; s < S; ++s) m = fmaxf(m, score[s]);
            for (int s = 0; s < S; ++s) {
                score[s] = expf(score[s] - m);
                l += score[s];
            }
            for (int s = 0; s < S; ++s) coef[q][s] = (score[s] / l) * inv[s];
        }
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* dst = a.out + q * a.out_stride + row * H;
        for (int i = threadIdx.x; i < H; i += kThreads) {
            float u = 0.0f;
            for (int s = 0; s < S; ++s) u = fmaf(coef[q][s], src(s, i), u);
            dst[i] = u;
        }
    }
}

// The gates of one launch: gate g reads state h[g] (fp32 [rows, H]) and message plane slot[g] of msg.
struct LoopGateArgs {
    const float* h[kMaxGates];
    const float* msg;            // fp32 [planes][rows, H]
    long long msg_stride;        // elements between the message planes
    int slot[kMaxGates];
    const uint16_t* down_w[kMaxGates];   // bf16 [rank][2 H]: [state, message]
    const uint16_t* forget[kMaxGates];   // bf16 [H][rank]
    const uint16_t* gain[kMaxGates];     // bf16 [H][rank]
    const uint16_t* norm[kMaxGates];     // bf16 [H]
    uint16_t* down;              // bf16 [gates][rows][rank]
    uint16_t* out;               // bf16 [gates][rows, H], planes out_stride elements apart
    long long out_stride;
    int rows, H, rank;
    float eps_unit, eps;  // eps_unit: the unweighted norms of state and message; eps: the gated output's norm
    float* ys;            // fp32 [gates][rows, H]: the gated rows before their norm
};

// down[g][row] = bf16(W_down [unit(h) bf16, unit(m) bf16]) for gate blockIdx.y of row blockIdx.x; block z takes
// rank rows [8 z, 8 z + 8), one a warp. Every block forms the same norms in the same order.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down(const LoopGateArgs a) {
    extern __shared__ float xs[];  // [2 H]: the normed state, then the normed message, each rounded to bf16
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    float sh_acc = 0.0f, sm_acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        sh_acc = fmaf(h[i], h[i], sh_acc);
        sm_acc = fmaf(m[i], m[i], sm_acc);
    }
    const float ih = rsqrtf(blockSum(sh_acc, sh) / static_cast<float>(H) + a.eps_unit);
    const float im = rsqrtf(blockSum(sm_acc, sh) / static_cast<float>(H) + a.eps_unit);
    for (int i = threadIdx.x; i < H; i += kThreads) {
        xs[i] = bf(tobf(h[i] * ih));
        xs[H + i] = bf(tobf(m[i] * im));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r = blockIdx.z * kWarps + w;
    if (r >= a.rank) return;
    const uint16_t* wr = a.down_w[g] + static_cast<size_t>(r) * 2 * H;
    float acc = 0.0f;
    for (int i = lane; i < 2 * H; i += 32) acc = fmaf(bf(wr[i]), xs[i], acc);
    acc = warpSum(acc);
    if (lane == 0) a.down[(static_cast<size_t>(g) * a.rows + row) * a.rank + r] = tobf(acc);
}

// ys[g][row][i] = (1 - tanh(Wf d)) h + tanh(Wg d) m, d the gate's bf16 down row: kLin outputs a block (z).
constexpr int kLin = 128;
extern "C" __global__ void __launch_bounds__(kLin) tf_ink2_loop_gate_lin(const LoopGateArgs a) {
    __shared__ float dn[kMaxRank];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H, R = a.rank;
    if (threadIdx.x < R) dn[threadIdx.x] = bf(a.down[(static_cast<size_t>(g) * a.rows + row) * R + threadIdx.x]);
    if (threadIdx.x + kLin < R) dn[threadIdx.x + kLin] = bf(a.down[(static_cast<size_t>(g) * a.rows + row) * R + threadIdx.x + kLin]);
    __syncthreads();
    const int i = blockIdx.z * kLin + threadIdx.x;
    if (i >= H) return;
    const uint16_t* wf = a.forget[g] + static_cast<size_t>(i) * R;
    const uint16_t* wg = a.gain[g] + static_cast<size_t>(i) * R;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < R; ++r) {
        f = fmaf(bf(wf[r]), dn[r], f);
        gn = fmaf(bf(wg[r]), dn[r], gn);
    }
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    a.ys[(static_cast<size_t>(g) * a.rows + row) * H + i] = (1.0f - tanhf(f)) * h[i] + tanhf(gn) * m[i];
}

// out[g][row] = norm * rms(ys[g][row]): the squares summed in the order a 256-thread block strides them.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_mix(const LoopGateArgs a) {
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* ys = a.ys + (static_cast<size_t>(g) * a.rows + row) * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) ss = fmaf(ys[i], ys[i], ss);
    const float inv = rsqrtf(blockSum(ss, sh) / static_cast<float>(H) + a.eps);
    uint16_t* dst = a.out + g * a.out_stride + row * H;
    for (int i = threadIdx.x; i < H; i += kThreads) dst[i] = tobf(bf(a.norm[g][i]) * (ys[i] * inv));
}

// ---- Row-tiled, coalesced gates (bitwise the same as gate_down / gate_lin above: every output keeps its order). ----

// The normed, bf16-rounded [state, message] inputs of gate_down, once per (row, gate): xs[g][row][2H] bf16 into `xs`
// (the ys scratch, free until gate_lin writes it). Same 256-thread strides and block sums as gate_down.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_prep(const LoopGateArgs a, uint16_t* xs) {
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H;
    const float* h = a.h[g] + row * H;
    const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
    float sh_acc = 0.0f, sm_acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        sh_acc = fmaf(h[i], h[i], sh_acc);
        sm_acc = fmaf(m[i], m[i], sm_acc);
    }
    const float ih = rsqrtf(blockSum(sh_acc, sh) / static_cast<float>(H) + a.eps_unit);
    const float im = rsqrtf(blockSum(sm_acc, sh) / static_cast<float>(H) + a.eps_unit);
    uint16_t* dst = xs + (static_cast<size_t>(g) * a.rows + row) * 2 * H;
    for (int i = threadIdx.x; i < H; i += kThreads) {
        dst[i] = tobf(h[i] * ih);
        dst[H + i] = tobf(m[i] * im);
    }
}

// down for a tile of kDR rows: warp w owns rank rows [8 w, 8 w + 8); lane l accumulates i = l + 32 k over 2H in ascending
// order as gate_down's warps do (chunks of kDC staged in shared memory with 16-byte loads), then the same XOR tree.
constexpr int kDR = 8;
constexpr int kDK = 8;
constexpr int kDC = 256;
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down_rows(const LoopGateArgs a, const uint16_t* xs) {
    __shared__ __align__(16) uint16_t sx[kDR][kDC];
    __shared__ __align__(16) uint16_t sw[kWarps * kDK][kDC];
    const int g = blockIdx.y, H = a.H, R = a.rank, H2 = 2 * H;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * kDR;
    const int nr = min(kDR, a.rows - static_cast<int>(row0));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int rb = blockIdx.z * kWarps * kDK;  // the block's first rank
    const int nrk = min(kWarps * kDK, R - rb);
    float acc[kDK][kDR];
#pragma unroll
    for (int k = 0; k < kDK; ++k)
#pragma unroll
        for (int j = 0; j < kDR; ++j) acc[k][j] = 0.0f;
    const uint16_t* x0 = xs + (static_cast<size_t>(g) * a.rows + row0) * H2;
    const uint16_t* w0 = a.down_w[g] + static_cast<size_t>(rb) * H2;
    constexpr int V = kDC / 8;  // uint4 per staged row
    for (int c0 = 0; c0 < H2; c0 += kDC) {
        __syncthreads();
        for (int e = threadIdx.x; e < kDR * V; e += kThreads) {
            const int j = e / V, v = e - j * V;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (j < nr) val = *reinterpret_cast<const uint4*>(x0 + static_cast<size_t>(j) * H2 + c0 + v * 8);
            *reinterpret_cast<uint4*>(&sx[j][v * 8]) = val;
        }
        for (int e = threadIdx.x; e < kWarps * kDK * V; e += kThreads) {
            const int k = e / V, v = e - k * V;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (k < nrk) val = *reinterpret_cast<const uint4*>(w0 + static_cast<size_t>(k) * H2 + c0 + v * 8);
            *reinterpret_cast<uint4*>(&sw[k][v * 8]) = val;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kDC / 32; ++c) {
            const int i = lane + 32 * c;
            float xv[kDR];
#pragma unroll
            for (int j = 0; j < kDR; ++j) xv[j] = bf(sx[j][i]);
#pragma unroll
            for (int k = 0; k < kDK; ++k) {
                const float wv = bf(sw[w * kDK + k][i]);
#pragma unroll
                for (int j = 0; j < kDR; ++j) acc[k][j] = fmaf(wv, xv[j], acc[k][j]);
            }
        }
    }
    const int r0 = rb + w * kDK;
#pragma unroll
    for (int k = 0; k < kDK; ++k)
#pragma unroll
        for (int j = 0; j < kDR; ++j) {
            const float v = warpSum(acc[k][j]);
            if (lane == 0 && r0 + k < R && j < nr) a.down[(static_cast<size_t>(g) * a.rows + row0 + j) * R + r0 + k] = tobf(v);
        }
}

// gate_lin for a tile of kLR rows: thread t owns output i0 + t with its forget and gain rows in registers (R = 64 only),
// the tile's down rows in shared memory; each output's ascending-rank chain per row, as gate_lin.
constexpr int kLR = 64;
constexpr int kLRank = 64;
extern "C" __global__ void __launch_bounds__(kLin) tf_ink2_loop_gate_lin_rows(const LoopGateArgs a) {
    __shared__ float dn[kLR][kLRank];
    const int g = blockIdx.y, H = a.H;
    const int i = blockIdx.z * kLin + threadIdx.x;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * kLR;
    const int nr = min(kLR, a.rows - static_cast<int>(row0));
    const uint16_t* dsrc = a.down + (static_cast<size_t>(g) * a.rows + row0) * kLRank;
    for (int e = threadIdx.x; e < nr * kLRank; e += kLin) dn[e / kLRank][e % kLRank] = bf(dsrc[e]);
    uint32_t wf[kLRank / 2], wg[kLRank / 2];
    if (i < H) {
        const uint4* pf = reinterpret_cast<const uint4*>(a.forget[g] + static_cast<size_t>(i) * kLRank);
        const uint4* pg = reinterpret_cast<const uint4*>(a.gain[g] + static_cast<size_t>(i) * kLRank);
#pragma unroll
        for (int v = 0; v < kLRank / 8; ++v) {
            const uint4 f = pf[v], q = pg[v];
            wf[4 * v] = f.x; wf[4 * v + 1] = f.y; wf[4 * v + 2] = f.z; wf[4 * v + 3] = f.w;
            wg[4 * v] = q.x; wg[4 * v + 1] = q.y; wg[4 * v + 2] = q.z; wg[4 * v + 3] = q.w;
        }
    }
    __syncthreads();
    if (i >= H) return;
    for (int j = 0; j < nr; ++j) {
        float f = 0.0f, gn = 0.0f;
#pragma unroll
        for (int r = 0; r < kLRank; ++r) {
            const uint32_t pf = wf[r >> 1], pg = wg[r >> 1];
            const float fw = (r & 1) ? __uint_as_float(pf & 0xFFFF0000u) : __uint_as_float(pf << 16);
            const float gw = (r & 1) ? __uint_as_float(pg & 0xFFFF0000u) : __uint_as_float(pg << 16);
            f = fmaf(fw, dn[j][r], f);
            gn = fmaf(gw, dn[j][r], gn);
        }
        const size_t row = row0 + j;
        const float* h = a.h[g] + row * H;
        const float* m = a.msg + a.slot[g] * a.msg_stride + row * H;
        a.ys[(static_cast<size_t>(g) * a.rows + row) * H + i] = (1.0f - tanhf(f)) * h[i] + tanhf(gn) * m[i];
    }
}

// ---- Tier 2 fast paths (TF_INKLING2_FAST_MIX / TF_INKLING2_FAST_CTL): the same arithmetic in other fp32 sum orders. ----

namespace ink2l {

constexpr int kFastThreads = 384;  // H / 8 threads rounded to whole warps: H <= 3,072 (loop.zig; Mini 2,304)
constexpr int kFastWarps = kFastThreads / 32;
constexpr int kFastRows = 8;       // rows one fast gate launch holds (decode and verify rounds)

__device__ __forceinline__ void unpack8(const uint4 v, float (&f)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(u[i] << 16);
        f[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
    uint32_t u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = static_cast<uint32_t>(tobf(f[2 * i])) | (static_cast<uint32_t>(tobf(f[2 * i + 1])) << 16);
    return make_uint4(u[0], u[1], u[2], u[3]);
}

__device__ __forceinline__ uint4 ld16(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void ld8f(const float* p, float (&f)[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}
__device__ __forceinline__ void st8f(float* p, const float (&f)[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(f[0], f[1], f[2], f[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(f[4], f[5], f[6], f[7]);
}

// loopMixRow in one pass: thread t owns columns [8 t, 8 t + 8) of every source, loaded once (16 bytes a bf16 block);
// the square and query sums reduce by warp shuffles and one barrier, every warp forms the softmax itself (lane s:
// source s), and the fp32 mixes leave as 16-byte stores.
__device__ __forceinline__ void loopMixFast(const LoopMixArgs& a, size_t row) {
    constexpr int kSlots = 1 + kMaxQueries;
    __shared__ float red[kFastWarps][(kMaxBlocks + 1) * kSlots];
    const int H = a.H, nb = a.n_blocks, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int c0 = threadIdx.x * 8;
    const bool on = c0 < H;
    const size_t at = row * H + c0;
    uint4 xb[kMaxBlocks];
#pragma unroll
    for (int j = 0; j < kMaxBlocks; ++j) xb[j] = on && j < nb ? ld16(a.blocks[j] + at) : make_uint4(0, 0, 0, 0);
    float xp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (on) {
        if (a.partial_f32) ld8f(static_cast<const float*>(a.partial) + at, xp);
        else unpack8(ld16(static_cast<const uint16_t*>(a.partial) + at), xp);
    }
    float qv[kMaxQueries][8];
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
#pragma unroll
        for (int e = 0; e < 8; ++e) qv[q][e] = 0.0f;
        if (on && q < a.nq) ld8f(a.query[q] + c0, qv[q]);
    }
    auto sums = [&](const float (&x)[8], int src) {
        float v[kSlots];
        v[0] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[0] = fmaf(x[e], x[e], v[0]);
#pragma unroll
        for (int q = 0; q < kMaxQueries; ++q) {
            v[1 + q] = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[1 + q] = fmaf(qv[q][e], x[e], v[1 + q]);
        }
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            v[i] = warpSum(v[i]);
            if (lane == 0) red[w][src * kSlots + i] = v[i];
        }
    };
#pragma unroll
    for (int j = 0; j < kMaxBlocks; ++j)
        if (j < nb) {
            float x[8];
            unpack8(xb[j], x);
            sums(x, j);
        }
    sums(xp, nb);
    __syncthreads();
    const bool src = lane <= nb;
    float t[kSlots] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (src)
        for (int i = 0; i < nw; ++i)
#pragma unroll
            for (int k = 0; k < kSlots; ++k) t[k] += red[i][lane * kSlots + k];
    const float inv = src ? rsqrtf(t[0] / static_cast<float>(H) + a.eps) : 0.0f;
    float coef[kMaxQueries];
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        const float sc = src ? t[1 + q] * inv * a.scale : -INFINITY;
        float m = sc;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float ex = src ? expf(sc - m) : 0.0f;
        coef[q] = (ex / warpSum(ex)) * inv;
    }
    float u[kMaxQueries][8];
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q)
#pragma unroll
        for (int e = 0; e < 8; ++e) u[q][e] = 0.0f;
    auto add = [&](const float (&x)[8], int j) {
#pragma unroll
        for (int q = 0; q < kMaxQueries; ++q) {
            const float c = __shfl_sync(0xffffffffu, coef[q], j);
#pragma unroll
            for (int e = 0; e < 8; ++e) u[q][e] = fmaf(c, x[e], u[q][e]);
        }
    };
#pragma unroll
    for (int j = 0; j < kMaxBlocks; ++j)
        if (j < nb) {
            float x[8];
            unpack8(xb[j], x);
            add(x, j);
        }
    add(xp, nb);
    if (!on) return;
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q)
        if (q < a.nq) st8f(a.out + q * a.out_stride + at, u[q]);
}

// The gates' down rows for up to 8 rows, RB rank rows a block (grid: rank / RB, gates): the block's weight rows in
// registers (KC 16-byte chunks a thread over [state, message]), every row's two norms (one barrier), then each row's
// bf16-rounded unit inputs against them; the dots meet by warp shuffles and a second barrier.
template <int RB, int KC>
__device__ __forceinline__ void gateDownFast(const LoopGateArgs& a) {
    __shared__ float red[kWarps][2 * kFastRows];
    __shared__ float red2[kWarps][RB * kFastRows];
    const int g = blockIdx.y, r0 = blockIdx.x * RB, H = a.H, H8 = H / 8, chunks = 2 * H8, R = a.rank, rows = a.rows;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float* hb = a.h[g];
    const float* mb = a.msg + a.slot[g] * a.msg_stride;
    uint4 wv[RB][KC];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = threadIdx.x + k * kThreads;
            wv[r][k] = c < chunks && r0 + r < R ? ld16(a.down_w[g] + static_cast<size_t>(r0 + r) * 2 * H + c * 8) : make_uint4(0, 0, 0, 0);
        }
    auto src = [&](int j, int c) -> const float* { return c < H8 ? hb + static_cast<size_t>(j) * H + c * 8 : mb + static_cast<size_t>(j) * H + (c - H8) * 8; };
    // every row's squares of state and message
#pragma unroll
    for (int j = 0; j < kFastRows; ++j) {
        float sh_ = 0.0f, sm_ = 0.0f;
        if (j < rows)
#pragma unroll
            for (int k = 0; k < KC; ++k) {
                const int c = threadIdx.x + k * kThreads;
                if (c >= chunks) continue;
                float x[8];
                ld8f(src(j, c), x);
                float s = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) s = fmaf(x[e], x[e], s);
                if (c < H8) sh_ += s;
                else sm_ += s;
            }
        sh_ = warpSum(sh_);
        sm_ = warpSum(sm_);
        if (lane == 0) red[w][2 * j] = sh_, red[w][2 * j + 1] = sm_;
    }
    __syncthreads();
    float inv = 0.0f;  // lane 2 j: row j's state 1/rms, lane 2 j + 1: its message's
    if (lane < 2 * kFastRows) {
        float t = 0.0f;
        for (int i = 0; i < kWarps; ++i) t += red[i][lane];
        inv = rsqrtf(t / static_cast<float>(H) + a.eps_unit);
    }
    float acc[RB][kFastRows];
#pragma unroll
    for (int j = 0; j < kFastRows; ++j) {
        const float ih = __shfl_sync(0xffffffffu, inv, 2 * j), im = __shfl_sync(0xffffffffu, inv, 2 * j + 1);
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r][j] = 0.0f;
        if (j >= rows) continue;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = threadIdx.x + k * kThreads;
            if (c >= chunks) continue;
            float x[8];
            ld8f(src(j, c), x);
            const float sc = c < H8 ? ih : im;
#pragma unroll
            for (int e = 0; e < 8; ++e) x[e] = bf(tobf(x[e] * sc));
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                float wf[8];
                unpack8(wv[r][k], wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][j] = fmaf(wf[e], x[e], acc[r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int j = 0; j < kFastRows; ++j) {
            if (j >= rows) continue;
            const float v = warpSum(acc[r][j]);
            if (lane == 0) red2[w][r * kFastRows + j] = v;
        }
    __syncthreads();
    if (threadIdx.x >= RB * kFastRows) return;
    const int r = threadIdx.x / kFastRows, j = threadIdx.x % kFastRows;
    if (j >= rows || r0 + r >= R) return;
    float t = 0.0f;
    for (int i = 0; i < kWarps; ++i) t += red2[i][threadIdx.x];
    a.down[(static_cast<size_t>(g) * rows + j) * R + r0 + r] = tobf(t);
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(kFastThreads) tf_ink2_loop_mix_fast(const LoopMixArgs a) { loopMixFast(a, blockIdx.x); }

extern "C" __global__ void __launch_bounds__(kFastThreads) tf_ink2_loop_mix_layers_fast(const LoopMixArgs a0, long long query_step, long long out_step) {
    LoopMixArgs a = a0;
    for (int q = 0; q < kMaxQueries; ++q)
        if (a.query[q]) a.query[q] = reinterpret_cast<const float*>(reinterpret_cast<const char*>(a.query[q]) + blockIdx.y * query_step);
    a.out = a.out + blockIdx.y * out_step;
    loopMixFast(a, blockIdx.x);
}

// H <= 3,072: 2 H / 8 chunks <= 3 a thread. 1 rank row a block for up to 2 rows (192 blocks at rank 64 x 3 gates), 2
// rank rows a block past that (96 blocks): the rows' state and message reads repeat per block, from L2.
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down_fast1(const LoopGateArgs a) { gateDownFast<1, 3>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_down_fast2(const LoopGateArgs a) { gateDownFast<2, 3>(a); }

// ys for up to 8 rows (grid: H / 32, gates): 8 lanes an output, lane s holding ranks [8 s, 8 s + 8) of its forget and gain
// rows (rank 64: one 16-byte load each); the 8 partials meet by shuffles and lane s finishes row s.
constexpr int kLinFastOut = kThreads / 8;
extern "C" __global__ void __launch_bounds__(kThreads) tf_ink2_loop_gate_lin_fast(const LoopGateArgs a) {
    constexpr int kR = 64;
    __shared__ float dn[kFastRows][kR];
    const int g = blockIdx.y, H = a.H, rows = a.rows, sub = threadIdx.x & 7;
    const int i = blockIdx.x * kLinFastOut + (threadIdx.x >> 3);
    uint4 fv = make_uint4(0, 0, 0, 0), gv = make_uint4(0, 0, 0, 0);
    if (i < H) {
        fv = ld16(a.forget[g] + static_cast<size_t>(i) * kR + sub * 8);
        gv = ld16(a.gain[g] + static_cast<size_t>(i) * kR + sub * 8);
    }
    if (threadIdx.x < rows * (kR / 8)) {  // the gate's down rows, 16 bytes a thread
        float d[8];
        unpack8(*reinterpret_cast<const uint4*>(a.down + static_cast<size_t>(g) * rows * kR + threadIdx.x * 8), d);
#pragma unroll
        for (int e = 0; e < 8; ++e) dn[threadIdx.x / (kR / 8)][(threadIdx.x % (kR / 8)) * 8 + e] = d[e];
    }
    __syncthreads();
    float wf[8], wg[8];
    unpack8(fv, wf);
    unpack8(gv, wg);
    float f_mine = 0.0f, g_mine = 0.0f;
#pragma unroll
    for (int j = 0; j < kFastRows; ++j) {
        if (j >= rows) continue;
        float f = 0.0f, gn = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float d = dn[j][sub * 8 + e];
            f = fmaf(wf[e], d, f);
            gn = fmaf(wg[e], d, gn);
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            f += __shfl_xor_sync(0xffffffffu, f, o);
            gn += __shfl_xor_sync(0xffffffffu, gn, o);
        }
        if (sub == j) f_mine = f, g_mine = gn;
    }
    if (i >= H || sub >= rows) return;
    const size_t row = sub;
    const float h = a.h[g][row * H + i];
    const float m = a.msg[a.slot[g] * a.msg_stride + row * H + i];
    a.ys[(static_cast<size_t>(g) * rows + row) * H + i] = (1.0f - tanhf(f_mine)) * h + tanhf(g_mine) * m;
}

// out[g][row] = norm * rms(ys[g][row]) in one pass (grid: rows, gates): 8 columns a thread, one barrier.
extern "C" __global__ void __launch_bounds__(kFastThreads) tf_ink2_loop_gate_mix_fast(const LoopGateArgs a) {
    __shared__ float red[kFastWarps];
    const size_t row = blockIdx.x;
    const int g = blockIdx.y, H = a.H, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int c0 = threadIdx.x * 8;
    const bool on = c0 < H;
    float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint4 nv = make_uint4(0, 0, 0, 0);
    if (on) {
        ld8f(a.ys + (static_cast<size_t>(g) * a.rows + row) * H + c0, y);
        nv = ld16(a.norm[g] + c0);
    }
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(y[e], y[e], ss);
    ss = warpSum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    if (!on) return;
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    const float inv = rsqrtf(t / static_cast<float>(H) + a.eps);
    float nf[8], o[8];
    unpack8(nv, nf);
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = nf[e] * (y[e] * inv);
    *reinterpret_cast<uint4*>(a.out + g * a.out_stride + row * H + c0) = pack8(o);
}
