// TF_DS_LOOP_ADAPTER: the sushi-dsv41-loop-v1 adapter's device math (loop_kernels.zig launches it, loop_adapter.zig
// loads the bundle). Reference: dsv41_loop/math_ops.py (entry_apply, loop_cd, lora_delta), DESIGN.md 2.4.
//
// Sites (one LoRA of A [k, r] fp32, B [r, n] fp32, r <= 32):
//
//     lora_down    zp[s, row, j] = sum_{k in split s} float(x[row, k]) * A[k, j]        (k split over grid.x)
//     lora_up_add  d = scale * mask[row] * sum_j (sum_s zp[s, row, j]) * B[j, col]
//                  bf16 / fp16 out: out = round(float(out) + float(round(d)))   (lora_round: trainer, delta.to(dtype))
//                  fp32 out:        out += d
//                  mask[row] == 0: no write (the row's bits do not change)
//
// The entry (WorkspaceEntry a hc stream row m = 4 row + stream; a = anchor, s = the pass's state, both bf16 [M, D]):
//
//     entry_stats  st[m] = (ra = rms(a), rs = rms(s), rns = rms(s / rs), 0),  rms(x) = sqrt(mean(x^2) + 1e-6)
//     entry_down   zp[split, m, j] = sum_k ns[k] A[k, j] + sum_k na[k] A[D + k, j]   ns = s / rs, na = a / ra
//                  (anchor only: the ns half is skipped; mixer: the ns half alone, A [D, r])
//     entry_out    o = a + tanh(gs) (ns (ra / rns) - a) + gm delta,  delta = z @ B;  out = bf16(o), mask 0: a bitwise
//     entry_mixer_out (v2)  o = x + dk x + g delta;  out = bf16(o), mask 0: x bitwise
//
// loop_cd: pushed = mf + w (mf - rf); out = bf16(pushed (rms(mf) / rms(pushed))), mask 0: mf bitwise.
// rot_add_f16: xb[blk] = fp16(float(xb[blk]) + ((float(du[blk]) * suh[blk]) @ H_128)) a 128-column block.
// shared_act: h = silu(min(g, lim)) * clamp(u, -lim, lim) in fp32 (exl3_experts' ACT_F32 epilogue), g = g + dg.
// mask_slot: wsh[row] = mw[row, slot]; mw[row, slot] = 0 where mask != 0.  add_scaled_f32: pm += wsh y where mask != 0.
//
// Every kernel: a fixed grid from the shapes alone, no host synchronization, no allocation, no atomics, every sum in
// a fixed order (both ranks make the same bits from the same inputs; CUDA-graph safe); no stack frame or local memory
// (tools/dsv41-zig/build_loop_sm121.sh fails the build on any). A mask pointer of 0 means every row on; a row is on
// when its mask is not 0 (the masks are 0 / 1 row flags).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace dsv41_loop {

constexpr int THREADS = 256;
constexpr int KC = 64;             // k a staged chunk of the down kernels
constexpr int MAX_STAGE_ROWS = 128;  // rows a down CTA stages (8 RG)
constexpr float EPS = 1e-6f;       // math_ops.ENTRY_EPS
constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)

enum Dt : int { BF16 = 0, F16 = 1, F32 = 2 };

__device__ __forceinline__ bool row_on(const float* mask, int row) {
    return mask == nullptr || mask[row] != 0.f;
}

__device__ __forceinline__ float mask_of(const float* mask, int row) {
    return mask == nullptr ? 1.f : mask[row];
}

template <int DT>
__device__ __forceinline__ float ld(const void* p, size_t i) {
    if constexpr (DT == BF16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
    else if constexpr (DT == F16) return __half2float(reinterpret_cast<const half*>(p)[i]);
    else return reinterpret_cast<const float*>(p)[i];
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, size_t i) {
    return __bfloat162float(p[i]);
}

// Fixed-order sum of a 256-thread block: xor tree in each warp, then the 8 warp sums in order. Every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* red /* [8] shared */) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();   // red's last readers are done
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int w = 1; w < THREADS / 32; ++w) s += red[w];
    return s;
}

// ---- the down GEMV: zp[split, row, j] = sum_{k in split} x[row, k] A[k, j] ------------------------------------------
//
// Thread layout from the host (powers of two, rpad KP RG = 256): j = tid % rpad (rpad >= r), kph = (tid / rpad) % KP
// (the k phase), rg = tid / (rpad KP) (a group of 8 rows). A CTA holds 8 RG rows; grid.x the k splits of kc values
// (kc a multiple of KC), grid.y the row blocks. Each chunk of KC k values stages its rows' inputs in shared memory as
// fp32; each thread sums 8 rows of its (j, kph) part in k order; the KP phases are summed in phase order at the end.
// A row the mask turns off stages zeros and writes zeros.

struct DownShape {
    int r, rlog, kplog, rglog;
    int rows, k0, k1;   // this CTA's k range [k0, k1)
    int row0;
};

__device__ __forceinline__ DownShape down_shape(int r, int rlog, int kplog, int rows, int k, int kc) {
    DownShape s;
    s.r = r;
    s.rlog = rlog;
    s.kplog = kplog;
    s.rglog = 8 - rlog - kplog;
    s.rows = rows;
    s.k0 = blockIdx.x * kc;
    s.k1 = min(k, s.k0 + kc);
    s.row0 = blockIdx.y * (8 << s.rglog);
    return s;
}

// The staged chunk: xs[lr][kk] = load(row0 + lr, kc0 + kk), 0 past the rows, past k1 or on a row turned off.
template <class Load>
__device__ __forceinline__ void stage(float (*xs)[KC + 1], const DownShape& s, int kc0, const float* mask,
                                      const Load& load) {
    const int nrows = 8 << s.rglog;
    for (int e = threadIdx.x; e < nrows * KC; e += THREADS) {
        const int lr = e / KC, kk = e % KC;
        const int row = s.row0 + lr, k = kc0 + kk;
        float v = 0.f;
        if (row < s.rows && k < s.k1 && row_on(mask, row)) v = load(row, k);
        xs[lr][kk] = v;
    }
}

template <class Load>
__device__ __forceinline__ void down(const DownShape& s, const float* __restrict__ A, int lda, const float* mask,
                                     float* __restrict__ zp, const Load& load) {
    __shared__ float xs[MAX_STAGE_ROWS][KC + 1];
    __shared__ float red[THREADS * 8];
    const int tid = threadIdx.x;
    const int rpad = 1 << s.rlog, KP = 1 << s.kplog;
    const int j = tid & (rpad - 1);
    const int kph = (tid >> s.rlog) & (KP - 1);
    const int rg = tid >> (s.rlog + s.kplog);
    const bool jl = j < s.r;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll 1
    for (int kc0 = s.k0; kc0 < s.k1; kc0 += KC) {
        __syncthreads();   // the last chunk is read
        stage(xs, s, kc0, mask, load);
        __syncthreads();
        const int kn = min(KC, s.k1 - kc0);
#pragma unroll 4
        for (int kk = kph; kk < kn; kk += KP) {
            const float a = jl ? __ldg(A + static_cast<size_t>(kc0 + kk) * lda + j) : 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(xs[rg * 8 + i][kk], a, acc[i]);
        }
    }
    // the phases in order: red[((kph RG + rg) 8 + i) rpad + j]
    const int RG = 1 << s.rglog;
#pragma unroll
    for (int i = 0; i < 8; ++i) red[((kph * RG + rg) * 8 + i) * rpad + j] = acc[i];
    __syncthreads();
    if (kph != 0 || !jl) return;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const int row = s.row0 + rg * 8 + i;
        if (row >= s.rows) break;
        float v = red[((0 * RG + rg) * 8 + i) * rpad + j];
        for (int p = 1; p < KP; ++p) v += red[((p * RG + rg) * 8 + i) * rpad + j];
        if (!row_on(mask, row)) v = 0.f;
        zp[(static_cast<size_t>(blockIdx.x) * s.rows + row) * s.r + j] = v;
    }
}

// The split sums of zp for one row into zs[0 .. r): split order.
__device__ __forceinline__ void gather_z(const float* __restrict__ zp, int splits, int rows, int row, int r,
                                         float* zs) {
    if (threadIdx.x < r) {
        float v = 0.f;
        for (int sp = 0; sp < splits; ++sp) v += zp[(static_cast<size_t>(sp) * rows + row) * r + threadIdx.x];
        zs[threadIdx.x] = v;
    }
    __syncthreads();
}

template <int XDT>
__device__ __forceinline__ void lora_down(const void* x, int ldx, const float* A, int k, int r, int rlog, int kplog,
                                          int kc, const float* mask, int rows, float* zp) {
    const DownShape s = down_shape(r, rlog, kplog, rows, k, kc);
    if (s.row0 >= rows) return;
    down(s, A, r, mask, zp, [&](int row, int kk) { return ld<XDT>(x, static_cast<size_t>(row) * ldx + kk); });
}

template <int ODT>
__device__ __forceinline__ void lora_up_add(const float* zp, int splits, const float* B, int ldb, int n, int r,
                                            void* out, int ldo, float scale, const float* mask, int rows) {
    __shared__ float zs[32];
    const int row = blockIdx.x;
    if (!row_on(mask, row)) return;   // the row's bits stay
    gather_z(zp, splits, rows, row, r, zs);
    const int col = blockIdx.y * THREADS + threadIdx.x;
    if (col >= n) return;
    float acc = 0.f;
    for (int j = 0; j < r; ++j) acc = fmaf(zs[j], __ldg(B + static_cast<size_t>(j) * ldb + col), acc);
    const float d = acc * scale * mask_of(mask, row);
    const size_t o = static_cast<size_t>(row) * ldo + col;
    if constexpr (ODT == BF16) {
        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(out);
        p[o] = __float2bfloat16_rn(__bfloat162float(p[o]) + __bfloat162float(__float2bfloat16_rn(d)));
    } else if constexpr (ODT == F16) {
        half* p = reinterpret_cast<half*>(out);
        p[o] = __float2half_rn(__half2float(p[o]) + __half2float(__float2half_rn(d)));
    } else {
        float* p = reinterpret_cast<float*>(out);
        p[o] = p[o] + d;
    }
}

// ---- the entry ------------------------------------------------------------------------------------------------------

// st[m] = (ra, rs, rns, 0) for stream row m of a and s (bf16 [M, D], row stride ld).
__device__ __forceinline__ void entry_stats(const __nv_bfloat16* a, const __nv_bfloat16* s, int ld, int D,
                                            float* st) {
    __shared__ float red[THREADS / 32];
    const int m = blockIdx.x;
    const __nv_bfloat16* ar = a + static_cast<size_t>(m) * ld;
    const __nv_bfloat16* sr = s + static_cast<size_t>(m) * ld;
    float qa = 0.f, qs = 0.f;
    for (int k = threadIdx.x; k < D; k += THREADS) {
        const float va = bf(ar, k), vs = bf(sr, k);
        qa = fmaf(va, va, qa);
        qs = fmaf(vs, vs, qs);
    }
    const float ra = sqrtf(block_sum(qa, red) / static_cast<float>(D) + EPS);
    const float rs = sqrtf(block_sum(qs, red) / static_cast<float>(D) + EPS);
    float qn = 0.f;
    for (int k = threadIdx.x; k < D; k += THREADS) {
        const float ns = bf(sr, k) / rs;
        qn = fmaf(ns, ns, qn);
    }
    const float rns = sqrtf(block_sum(qn, red) / static_cast<float>(D) + EPS);
    if (threadIdx.x == 0) {
        st[4 * m + 0] = ra;
        st[4 * m + 1] = rs;
        st[4 * m + 2] = rns;
        st[4 * m + 3] = 0.f;
    }
}

// mode 0 full: k < D the state half (s / rs), k >= D the anchor half (a / ra); 1 anchor only: the state half is 0;
// 2 mixer: k < D alone (s / rs, A [D, r]). The mask is a token row's: stream row m is token m / hc.
enum EntryMode : int { FULL = 0, ANCHOR_ONLY = 1, MIXER = 2 };

__device__ __forceinline__ void entry_down(const __nv_bfloat16* a, const __nv_bfloat16* s, int ld, const float* st,
                                           const float* A, int D, int r, int rlog, int kplog, int kc, int mode,
                                           const float* mask, int hc, int M, float* zp) {
    const int k = mode == MIXER ? D : 2 * D;
    const DownShape sh = down_shape(r, rlog, kplog, M, k, kc);
    if (sh.row0 >= M) return;
    const int nrows = 8 << sh.rglog;
    if (mode == ANCHOR_ONLY && sh.k1 <= D) {   // a split wholly in the zeroed state half: its partials are 0
        for (int e = threadIdx.x; e < nrows * r; e += THREADS) {
            const int m = sh.row0 + e / r;
            if (m < M) zp[(static_cast<size_t>(blockIdx.x) * M + m) * r + e % r] = 0.f;
        }
        return;
    }
    // the token mask a stream row: stage() calls row_on(mask, row) with the stream row, so read through a shim
    __shared__ float rmask[MAX_STAGE_ROWS];
    for (int i = threadIdx.x; i < nrows; i += THREADS) {
        const int m = sh.row0 + i;
        rmask[i] = m < M ? mask_of(mask, m / hc) : 0.f;
    }
    __syncthreads();
    // the anchor-only state half: zeros (math_ops.anchor_only: a[:D] zeroed); its chunks stage zeros
    down(sh, A, r, nullptr, zp, [&](int m, int kk) {
        if (rmask[m - sh.row0] == 0.f) return 0.f;
        if (kk < D) {
            if (mode == ANCHOR_ONLY) return 0.f;
            return bf(s, static_cast<size_t>(m) * ld + kk) / st[4 * m + 1];
        }
        return bf(a, static_cast<size_t>(m) * ld + (kk - D)) / st[4 * m + 0];
    });
}

// grid (M, D / 256): out[m] = bf16(a + tanh(gs) (s_hat - a) + gm delta) (anchor only: gs taken as 0); mask 0: a.
__device__ __forceinline__ void entry_out(const __nv_bfloat16* a, const __nv_bfloat16* s, int ld, const float* st,
                                          const float* zp, int splits, const float* B, const float* gs,
                                          const float* gm, int D, int r, int mode, const float* mask, int hc, int M,
                                          __nv_bfloat16* out, int ldo) {
    __shared__ float zs[128];
    const int m = blockIdx.x;
    const int col = blockIdx.y * THREADS + threadIdx.x;
    const bool on = row_on(mask, m / hc);
    if (on) {
        for (int j = threadIdx.x; j < r; j += THREADS) {
            float v = 0.f;
            for (int sp = 0; sp < splits; ++sp) v += zp[(static_cast<size_t>(sp) * M + m) * r + j];
            zs[j] = v;
        }
    }
    __syncthreads();
    if (col >= D) return;
    const size_t ia = static_cast<size_t>(m) * ld + col;
    const size_t io = static_cast<size_t>(m) * ldo + col;
    if (!on) {
        out[io] = a[ia];
        return;
    }
    const int stream = m % hc;
    const float af = bf(a, ia);
    float delta = 0.f;
    for (int j = 0; j < r; ++j) delta = fmaf(zs[j], __ldg(B + static_cast<size_t>(j) * D + col), delta);
    const float g = gm[static_cast<size_t>(stream) * D + col];
    float o;
    if (mode == ANCHOR_ONLY) {
        o = af + g * delta;
    } else {
        const float ra = st[4 * m + 0], rs = st[4 * m + 1], rns = st[4 * m + 2];
        const float ns = bf(s, ia) / rs;
        const float s_hat = ns * (ra / rns);
        o = af + tanhf(gs[static_cast<size_t>(stream) * D + col]) * (s_hat - af) + g * delta;
    }
    out[io] = __float2bfloat16_rn(o);
}

// v2 cross-pass mixer, grid (M, D / 256): x = bf16(x + dk x + g delta), delta = z @ B (z from entry_down's MIXER mode on
// m_prev), in place; mask 0: no write.
__device__ __forceinline__ void entry_mixer_out(__nv_bfloat16* x, int ld, const float* zp, int splits, const float* B,
                                                const float* g, const float* dk, int D, int r, const float* mask,
                                                int hc, int M) {
    __shared__ float zs[32];
    const int m = blockIdx.x;
    if (!row_on(mask, m / hc)) return;
    gather_z(zp, splits, M, m, r, zs);
    const int col = blockIdx.y * THREADS + threadIdx.x;
    if (col >= D) return;
    const int stream = m % hc;
    const size_t i = static_cast<size_t>(m) * ld + col;
    float delta = 0.f;
    for (int j = 0; j < r; ++j) delta = fmaf(zs[j], __ldg(B + static_cast<size_t>(j) * D + col), delta);
    const float xf = bf(x, i);
    const size_t gi = static_cast<size_t>(stream) * D + col;
    x[i] = __float2bfloat16_rn(xf + dk[gi] * xf + g[gi] * delta);
}

// ---- LoopCD-Hidden: grid (M), out = bf16(pushed (rms(mf) / rms(pushed))); mask 0: mf ---------------------------------
__device__ __forceinline__ void loop_cd(const __nv_bfloat16* f, const __nv_bfloat16* rf, int ld, float omega, int D,
                                        const float* mask, int hc, __nv_bfloat16* out, int ldo) {
    __shared__ float red[THREADS / 32];
    const int m = blockIdx.x;
    const __nv_bfloat16* fr = f + static_cast<size_t>(m) * ld;
    const __nv_bfloat16* rr = rf + static_cast<size_t>(m) * ld;
    __nv_bfloat16* orow = out + static_cast<size_t>(m) * ldo;
    if (!row_on(mask, m / hc)) {
        if (orow != fr)
            for (int k = threadIdx.x; k < D; k += THREADS) orow[k] = fr[k];
        return;
    }
    float qf = 0.f, qp = 0.f;
    for (int k = threadIdx.x; k < D; k += THREADS) {
        const float mf = bf(fr, k);
        const float p = mf + omega * (mf - bf(rr, k));
        qf = fmaf(mf, mf, qf);
        qp = fmaf(p, p, qp);
    }
    const float rmf = sqrtf(block_sum(qf, red) / static_cast<float>(D) + EPS);
    const float rmp = sqrtf(block_sum(qp, red) / static_cast<float>(D) + EPS);
    const float ratio = rmf / rmp;
    for (int k = threadIdx.x; k < D; k += THREADS) {
        const float mf = bf(fr, k);
        const float p = mf + omega * (mf - bf(rr, k));
        orow[k] = __float2bfloat16_rn(p * ratio);
    }
}

// ---- small glue ----------------------------------------------------------------------------------------------------

// Unscaled Walsh-Hadamard transform of 128 values, 4 a lane (index 4 lane + q), x3gm's exl3_decode.cuh order.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

// grid (rows, cols / 512), 128 threads (a warp a 128-column block): xb[row, off + c] (fp16, ldx) +=
// ((du[row, c] * suh[off + c]) @ H_128) / sqrt(128), rounded once; mask 0: no write.
__device__ __forceinline__ void rot_add_f16(const __nv_bfloat16* du, int ldd, const half* suh, half* xb, int ldx,
                                            int off, int cols, int rows, const float* mask) {
    const int row = blockIdx.x;
    if (row >= rows || !row_on(mask, row)) return;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (blk * 128 >= cols) return;
    const int c0 = blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
        v[q] = bf(du, static_cast<size_t>(row) * ldd + c0 + q) * __half2float(suh[off + c0 + q]);
    fwht128(v, lane);
    half* o = xb + static_cast<size_t>(row) * ldx + off + c0;
#pragma unroll
    for (int q = 0; q < 4; ++q) o[q] = __float2half_rn(__half2float(o[q]) + v[q] * HAD_SCALE);
}

}  // namespace dsv41_loop

using namespace dsv41_loop;

// ---- exported kernels ----------------------------------------------------------------------------------------------

// grid (cdiv(k, kc), cdiv(rows, 8 RG)), 256 threads; rlog + kplog + rglog = 8, rpad = 1 << rlog >= r, r <= 32, kc a
// multiple of 64; zp fp32 [cdiv(k, kc), rows, r].
#define DSV41_LOOP_DOWN(NAME, DT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_lora_down_##NAME(                             \
        const void* __restrict__ x, int ldx, const float* __restrict__ A, int k, int r, int rlog, int kplog, int kc, \
        const float* __restrict__ mask, int rows, float* __restrict__ zp) {                                         \
        lora_down<DT>(x, ldx, A, k, r, rlog, kplog, kc, mask, rows, zp);                                           \
    }
DSV41_LOOP_DOWN(bf16, BF16)
DSV41_LOOP_DOWN(f16, F16)
DSV41_LOOP_DOWN(f32, F32)

// grid (rows, cdiv(n, 256)), 256 threads; r <= 32
#define DSV41_LOOP_UP(NAME, DT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_lora_up_add_##NAME(                           \
        const float* __restrict__ zp, int splits, const float* __restrict__ B, int ldb, int n, int r, void* out,   \
        int ldo, float scale, const float* __restrict__ mask, int rows) {                                         \
        lora_up_add<DT>(zp, splits, B, ldb, n, r, out, ldo, scale, mask, rows);                                    \
    }
DSV41_LOOP_UP(bf16, BF16)
DSV41_LOOP_UP(f16, F16)
DSV41_LOOP_UP(f32, F32)

// grid (M), 256 threads; st fp32 [M, 4]
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_entry_stats(const __nv_bfloat16* __restrict__ a,
                                                                            const __nv_bfloat16* __restrict__ s,
                                                                            int ld, int D, float* __restrict__ st) {
    entry_stats(a, s, ld, D, st);
}

// grid (cdiv(K, kc), cdiv(M, 8 RG)), 256 threads; K = 2 D (MIXER: D); r <= 128 (rpad = 1 << rlog)
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_entry_down(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ s, int ld, const float* __restrict__ st,
    const float* __restrict__ A, int D, int r, int rlog, int kplog, int kc, int mode, const float* __restrict__ mask,
    int hc, int M, float* __restrict__ zp) {
    entry_down(a, s, ld, st, A, D, r, rlog, kplog, kc, mode, mask, hc, M, zp);
}

// grid (M, cdiv(D, 256)), 256 threads; r <= 128
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_entry_out(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* s, int ld, const float* __restrict__ st,
    const float* __restrict__ zp, int splits, const float* __restrict__ B, const float* __restrict__ gs,
    const float* __restrict__ gm, int D, int r, int mode, const float* __restrict__ mask, int hc, int M,
    __nv_bfloat16* out, int ldo) {
    entry_out(a, s, ld, st, zp, splits, B, gs, gm, D, r, mode, mask, hc, M, out, ldo);
}

// grid (M, cdiv(D, 256)), 256 threads; r <= 32
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_entry_mixer_out(
    __nv_bfloat16* x, int ld, const float* __restrict__ zp, int splits, const float* __restrict__ B,
    const float* __restrict__ g, const float* __restrict__ dk, int D, int r, const float* __restrict__ mask, int hc,
    int M) {
    entry_mixer_out(x, ld, zp, splits, B, g, dk, D, r, mask, hc, M);
}

// grid (M), 256 threads; out may be f (in place)
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_cd(const __nv_bfloat16* f,
                                                                   const __nv_bfloat16* __restrict__ rf, int ld,
                                                                   float omega, int D, const float* __restrict__ mask,
                                                                   int hc, __nv_bfloat16* out, int ldo) {
    loop_cd(f, rf, ld, omega, D, mask, hc, out, ldo);
}

// grid (rows, cdiv(cols, 512)), 128 threads; cols a multiple of 128
extern "C" __global__ void __launch_bounds__(128) dsv41_loop_rot_add_f16(const __nv_bfloat16* __restrict__ du,
                                                                        int ldd, const half* __restrict__ suh,
                                                                        half* __restrict__ xb, int ldx, int off,
                                                                        int cols, int rows,
                                                                        const float* __restrict__ mask) {
    rot_add_f16(du, ldd, suh, xb, ldx, off, cols, rows, mask);
}

// grid (rows, cdiv(n, 256)), 256 threads: dst = bf16(float(dst) + float(src)) where mask != 0
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_add_masked_bf16(__nv_bfloat16* __restrict__ dst,
                                                                                int ldd,
                                                                                const __nv_bfloat16* __restrict__ src,
                                                                                int lds, int n, int rows,
                                                                                const float* __restrict__ mask) {
    const int row = blockIdx.x, col = blockIdx.y * THREADS + threadIdx.x;
    if (row >= rows || col >= n || !row_on(mask, row)) return;
    const size_t i = static_cast<size_t>(row) * ldd + col;
    dst[i] = __float2bfloat16_rn(bf(dst, i) + bf(src, static_cast<size_t>(row) * lds + col));
}

// grid (rows, cdiv(n, 256)), 256 threads: dst = mask != 0 ? a : b, bit for bit (u16 copies)
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_select_rows_bf16(
    uint16_t* __restrict__ dst, const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, int ld, int n,
    int rows, const float* __restrict__ mask) {
    const int row = blockIdx.x, col = blockIdx.y * THREADS + threadIdx.x;
    if (row >= rows || col >= n) return;
    const size_t i = static_cast<size_t>(row) * ld + col;
    dst[i] = row_on(mask, row) ? a[i] : b[i];
}

// grid (rows, cdiv(n, 256)), 256 threads: h[row, c] = act(g + dg, u + du) (dg, du may be 0); out_dt 0 bf16, 1 f16,
// 2 f32. exl3_experts' ACT_F32: gg = min(g, lim), uu = clamp(u, -lim, lim), gg / (1 + exp(-gg)) uu. Rows the mask turns
// off write 0.
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_shared_act(
    const float* __restrict__ g, const float* __restrict__ u, const float* __restrict__ dg,
    const float* __restrict__ du, int ld, float lim, void* __restrict__ h, int ldh, int out_dt, int n, int rows,
    const float* __restrict__ mask) {
    const int row = blockIdx.x, col = blockIdx.y * THREADS + threadIdx.x;
    if (row >= rows || col >= n) return;
    const size_t i = static_cast<size_t>(row) * ld + col;
    float act = 0.f;
    if (row_on(mask, row)) {
        float gv = g[i], uv = u[i];
        if (dg != nullptr) gv += dg[i];
        if (du != nullptr) uv += du[i];
        const float gg = fminf(gv, lim);
        const float uu = fminf(fmaxf(uv, -lim), lim);
        act = gg / (1.f + expf(-gg)) * uu;
    }
    const size_t o = static_cast<size_t>(row) * ldh + col;
    if (out_dt == BF16) reinterpret_cast<__nv_bfloat16*>(h)[o] = __float2bfloat16_rn(act);
    else if (out_dt == F16) reinterpret_cast<half*>(h)[o] = __float2half_rn(act);
    else reinterpret_cast<float*>(h)[o] = act;
}

// grid (cdiv(rows, 256)), 256 threads: wsh[row] = mw[row, slot]; mw[row, slot] = 0 where mask != 0 (mw fp32 [rows, sl])
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_mask_slot(float* __restrict__ mw, int sl, int slot,
                                                                          float* __restrict__ wsh, int rows,
                                                                          const float* __restrict__ mask) {
    const int row = blockIdx.x * THREADS + threadIdx.x;
    if (row >= rows) return;
    float* p = mw + static_cast<size_t>(row) * sl + slot;
    wsh[row] = *p;
    if (row_on(mask, row)) *p = 0.f;
}

// grid (rows, cdiv(n, 256)), 256 threads: pm[row, c] += mask wsh[row] y[row, c] where mask != 0
extern "C" __global__ void __launch_bounds__(THREADS) dsv41_loop_add_scaled_f32(float* __restrict__ pm, int ldp,
                                                                               const float* __restrict__ y, int ldy,
                                                                               const float* __restrict__ wsh, int n,
                                                                               int rows,
                                                                               const float* __restrict__ mask) {
    const int row = blockIdx.x, col = blockIdx.y * THREADS + threadIdx.x;
    if (row >= rows || col >= n || !row_on(mask, row)) return;
    const size_t i = static_cast<size_t>(row) * ldp + col;
    pm[i] = pm[i] + mask_of(mask, row) * wsh[row] * y[static_cast<size_t>(row) * ldy + col];
}
