// WP-L1 checks of the loop adapter kernels (loop.cu) on one GPU, no model, against fp64 host references written
// from dsv41_loop/math_ops.py (lora_delta, entry_apply, anchor_only, loop_cd) and exl3_experts' ACT_F32 epilogue.
//
//  T2  lora_down + lora_up_add at rows {1, 7, 24, 129}, (k, n) in {(5120, 1280), (5120, 512), (1280, 16384),
//      (4096, 1024), (4096, 5120), (2304, 5120)}, r {16, 32}, out bf16 / f16 / f32, a mask with zeros: masked rows
//      bit-identical, the rest within 1 ulp of round(base + round(d)) plus d's own rounding step (f32: the fp32 dot
//      products' error, 1e-5 of the terms' magnitude), two launches and a CUDA graph replay bit-equal.
//  T3  A_rot: o bf16 [R, 4096], xh = fp16((o * suh) @ H_128) a block; lora_down(xh, A_rot) against o @ A: rel < 2e-3.
//  T4  entry (stats, down, out) full and anchor only against entry_apply in fp64: <= 1 bf16 ulp (or within fp32
//      rounding of its terms); mask 0 rows and gs = gm = 0 give the anchor bitwise.
//  T5  loop_cd, omega 0.3 against loop_cd in fp64 (refs prev / first): <= 1 ulp; omega 0 gives f bitwise; mask 0 rows f.
//  T7  rot_add_f16: xb = fp16(rot(u)), += rot(du): within 1 fp16 ulp of xb + rot(du) in fp64 (= rot(u + du) from the
//      stored rot(u)); other columns and mask 0 rows unchanged.
//  T8  shared_act against ACT_F32 in fp64, mask_slot (wsh, mw zeroed where on, bitwise elsewhere), add_scaled_f32.
//  T9  the v2 mixer (entry_down MIXER, entry_mixer_out) against fp64; add_masked_bf16, select_rows_bf16.
//
// Build and run (sm_121 node, CUDA 13 container; also runs on any sm_61+ GPU):
//   nvcc -O3 -arch=sm_121 -std=c++20 --expt-relaxed-constexpr -D__CUDA_NO_HALF_OPERATORS__ \
//     -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
//     -Izig/kernels/cuda/dsv41 -o /tmp/test_loop tools/dsv41-zig/test_loop_kernels.cu && /tmp/test_loop
// Exit 0: every check under its bound.

#include "loop.cu"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// ---- host number formats -------------------------------------------------------------------------------------------

uint16_t f2bf(float f) {   // round to nearest even (no NaN inputs here)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2h(float f) {
    const half h = __float2half_rn(f);
    return static_cast<__half_raw>(h).x;
}
float h2f(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(half(r));
}
double ulp_bf(double x) { return x == 0 ? std::ldexp(1.0, -133) : std::ldexp(1.0, std::ilogb(x) - 7); }
double ulp_h(double x) { return std::ldexp(1.0, std::max(std::ilogb(x == 0 ? 1e-8 : x), -14) - 10); }

double rms64(const double* x, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    return std::sqrt(s / n + 1e-6);
}

// H_128 (Sylvester) / sqrt(128) applied to a row block: y[c] = sum_k x[k] H[k, c]
void had128(const double* x, double* y) {
    for (int c = 0; c < 128; ++c) {
        double s = 0;
        for (int k = 0; k < 128; ++k) s += (__builtin_popcount(k & c) & 1 ? -x[k] : x[k]);
        y[c] = s / std::sqrt(128.0);
    }
}

// ---- device helpers ------------------------------------------------------------------------------------------------

template <class T>
T* dev(const std::vector<T>& h) {
    T* p;
    CK(cudaMalloc(&p, h.size() * sizeof(T)));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// loop_kernels.zig's plan: rpad = the power of two >= r, RG row groups of 8 (<= 16, as few as hold the rows), the k
// phases the rest of 256 threads; kc k values a split.
struct DownPlan {
    int rlog, kplog, rglog, kc, splits, row_blocks;
};
DownPlan plan_down(int r, int rows, int k, int kc) {
    DownPlan p{};
    while ((1 << p.rlog) < r) ++p.rlog;
    const int need = (rows + 7) / 8;
    while ((1 << p.rglog) < need && p.rglog < 4 && p.rlog + p.rglog < 8) ++p.rglog;
    p.kplog = 8 - p.rlog - p.rglog;
    p.kc = kc;
    p.splits = (k + kc - 1) / kc;
    p.row_blocks = (rows + (8 << p.rglog) - 1) / (8 << p.rglog);
    return p;
}
constexpr int LORA_KC = 128;
constexpr int ENTRY_KC = 256;

void lora_add(cudaStream_t st, const void* x, int ldx, int xdt, const float* A, const float* B, int ldb, int k, int n,
              int r, void* out, int ldo, int odt, float scale, const float* mask, int rows, float* zp) {
    const DownPlan p = plan_down(r, rows, k, LORA_KC);
    dim3 gd(p.splits, p.row_blocks);
    if (xdt == 0)
        dsv41_loop_lora_down_bf16<<<gd, 256, 0, st>>>(x, ldx, A, k, r, p.rlog, p.kplog, p.kc, mask, rows, zp);
    else if (xdt == 1)
        dsv41_loop_lora_down_f16<<<gd, 256, 0, st>>>(x, ldx, A, k, r, p.rlog, p.kplog, p.kc, mask, rows, zp);
    else
        dsv41_loop_lora_down_f32<<<gd, 256, 0, st>>>(x, ldx, A, k, r, p.rlog, p.kplog, p.kc, mask, rows, zp);
    dim3 gu(rows, (n + 255) / 256);
    if (odt == 0)
        dsv41_loop_lora_up_add_bf16<<<gu, 256, 0, st>>>(zp, p.splits, B, ldb, n, r, out, ldo, scale, mask, rows);
    else if (odt == 1)
        dsv41_loop_lora_up_add_f16<<<gu, 256, 0, st>>>(zp, p.splits, B, ldb, n, r, out, ldo, scale, mask, rows);
    else
        dsv41_loop_lora_up_add_f32<<<gu, 256, 0, st>>>(zp, p.splits, B, ldb, n, r, out, ldo, scale, mask, rows);
    CK(cudaGetLastError());
}

std::mt19937 rng(20261202);
std::vector<float> randn(size_t n, double sd) {
    std::normal_distribution<double> d(0, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(d(rng));
    return v;
}
std::vector<uint16_t> randbf(size_t n, double sd) {
    auto f = randn(n, sd);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf(f[i]);
    return v;
}
std::vector<float> mask_for(int rows) {   // every third row off (row 0 on)
    std::vector<float> m(rows);
    for (int i = 0; i < rows; ++i) m[i] = (i % 3 == 2) ? 0.f : 1.f;
    return m;
}

// ---- T2 ------------------------------------------------------------------------------------------------------------

void t2() {
    std::printf("T2 lora_add\n");
    struct KN { int k, n; };
    const KN kns[] = {{5120, 1280}, {5120, 512}, {1280, 16384}, {4096, 1024}, {4096, 5120}, {2304, 5120}};
    const int rowss[] = {1, 7, 24, 129};
    float* zp;
    CK(cudaMalloc(&zp, 64 * 129 * 32 * 4));
    for (int r : {16, 32})
        for (const KN& kn : kns)
            for (int rows : rowss)
                for (int odt = 0; odt < 3; ++odt) {
                    const int k = kn.k, n = kn.n, xdt = (k == 1280 ? 0 : (odt + rows) % 3);
                    const float scale = 2.f;
                    auto A = randn(static_cast<size_t>(k) * r, 0.02);
                    auto B = randn(static_cast<size_t>(r) * n, 0.02);
                    const size_t xs = static_cast<size_t>(rows) * k;
                    std::vector<double> xv(xs);
                    std::vector<uint16_t> x16(xs);
                    std::vector<float> x32(xs);
                    {
                        auto f = randn(xs, 1.0);
                        for (size_t i = 0; i < xs; ++i) {
                            if (xdt == 0) { x16[i] = f2bf(f[i]); xv[i] = bf2f(x16[i]); }
                            else if (xdt == 1) { x16[i] = f2h(f[i]); xv[i] = h2f(x16[i]); }
                            else { x32[i] = f[i]; xv[i] = f[i]; }
                        }
                    }
                    const size_t os = static_cast<size_t>(rows) * n;
                    std::vector<uint16_t> o16(os);
                    std::vector<float> o32 = randn(os, 0.5);
                    for (size_t i = 0; i < os; ++i) o16[i] = odt == 0 ? f2bf(o32[i]) : f2h(o32[i]);
                    auto mask = mask_for(rows);
                    float *dA = dev(A), *dB = dev(B), *dm = dev(mask);
                    void* dx = xdt == 2 ? static_cast<void*>(dev(x32)) : static_cast<void*>(dev(x16));
                    void* dout = odt == 2 ? static_cast<void*>(dev(o32)) : static_cast<void*>(dev(o16));
                    lora_add(0, dx, k, xdt, dA, dB, n, k, n, r, dout, n, odt, scale, dm, rows, zp);
                    CK(cudaDeviceSynchronize());
                    std::vector<uint16_t> g16;
                    std::vector<float> g32;
                    if (odt == 2) g32 = host(static_cast<float*>(dout), os);
                    else g16 = host(static_cast<uint16_t*>(dout), os);
                    // fp64 reference
                    bool masked_ok = true;
                    double worst = 0;
                    long bad = 0;
                    std::vector<double> z(r), zm(r);
                    for (int row = 0; row < rows; ++row) {
                        if (mask[row] == 0.f) {
                            for (int c = 0; c < n; ++c) {
                                const size_t i = static_cast<size_t>(row) * n + c;
                                if (odt == 2 ? std::memcmp(&g32[i], &o32[i], 4) != 0 : g16[i] != o16[i]) masked_ok = false;
                            }
                            continue;
                        }
                        for (int j = 0; j < r; ++j) {
                            double s = 0, sm = 0;
                            for (int kk = 0; kk < k; ++kk) {
                                const double t = xv[static_cast<size_t>(row) * k + kk] * A[static_cast<size_t>(kk) * r + j];
                                s += t;
                                sm += std::fabs(t);
                            }
                            z[j] = s;
                            zm[j] = sm;
                        }
                        for (int c = 0; c < n; ++c) {
                            double d = 0, dm = 0;
                            for (int j = 0; j < r; ++j) {
                                d += z[j] * B[static_cast<size_t>(j) * n + c];
                                dm += zm[j] * std::fabs(B[static_cast<size_t>(j) * n + c]);
                            }
                            d *= scale;
                            dm *= scale;
                            // fp32 dot products of k terms: within 1e-5 of the terms' magnitude (sqrt(k) eps, k <= 5120)
                            const double acc = 1e-5 * dm;
                            const size_t i = static_cast<size_t>(row) * n + c;
                            if (odt == 2) {
                                const double want = static_cast<double>(o32[i]) + d;
                                // fp32 sum: d within 1e-5 of itself, then the add's rounding
                                const double err = std::fabs(g32[i] - want) / (acc + std::ldexp(std::fabs(want), -23) + 1e-30);
                                worst = std::max(worst, err);
                                if (err > 1.0) ++bad;
                            } else {
                                const double base = odt == 0 ? bf2f(o16[i]) : h2f(o16[i]);
                                // round(base + round(d)): 1 ulp of the result, d's own rounding step when d is the larger, and
                                // the fp32 sums' error
                                const double dr = odt == 0 ? bf2f(f2bf(static_cast<float>(d))) : h2f(f2h(static_cast<float>(d)));
                                const double want = odt == 0 ? bf2f(f2bf(static_cast<float>(base + dr))) : h2f(f2h(static_cast<float>(base + dr)));
                                const double got = odt == 0 ? bf2f(g16[i]) : h2f(g16[i]);
                                const double u = (odt == 0 ? ulp_bf(want) + ulp_bf(d) : ulp_h(want) + ulp_h(d)) + acc;
                                const double e = std::fabs(got - want) / u;
                                worst = std::max(worst, e);
                                if (e > 1.0) ++bad;
                            }
                        }
                    }
                    // determinism: a second launch from the same base, then a graph replay
                    bool same = true;
                    if (rows == 24 || rows == 129) {
                        void* d2 = odt == 2 ? static_cast<void*>(dev(o32)) : static_cast<void*>(dev(o16));
                        lora_add(0, dx, k, xdt, dA, dB, n, k, n, r, d2, n, odt, scale, dm, rows, zp);
                        CK(cudaDeviceSynchronize());
                        const size_t bytes = os * (odt == 2 ? 4 : 2);
                        std::vector<uint8_t> a1(bytes), a2(bytes);
                        CK(cudaMemcpy(a1.data(), dout, bytes, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(a2.data(), d2, bytes, cudaMemcpyDeviceToHost));
                        same = a1 == a2;
                        // graph: capture one lora_add on a fresh base, replay, compare
                        CK(cudaMemcpy(d2, odt == 2 ? static_cast<const void*>(o32.data()) : static_cast<const void*>(o16.data()), bytes, cudaMemcpyHostToDevice));
                        cudaStream_t s;
                        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                        cudaGraph_t gph;
                        cudaGraphExec_t ex;
                        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                        lora_add(s, dx, k, xdt, dA, dB, n, k, n, r, d2, n, odt, scale, dm, rows, zp);
                        CK(cudaStreamEndCapture(s, &gph));
                        CK(cudaGraphInstantiate(&ex, gph, 0));
                        CK(cudaGraphLaunch(ex, s));
                        CK(cudaStreamSynchronize(s));
                        CK(cudaMemcpy(a2.data(), d2, bytes, cudaMemcpyDeviceToHost));
                        same = same && a1 == a2;
                        CK(cudaGraphExecDestroy(ex));
                        CK(cudaGraphDestroy(gph));
                        CK(cudaStreamDestroy(s));
                        CK(cudaFree(d2));
                    }
                    char what[200];
                    std::snprintf(what, sizeof what, "r %2d k %5d n %5d rows %3d x %s out %s: worst %.3f %s, %ld over, masked %s, repeat %s",
                                  r, k, n, rows, xdt == 0 ? "bf16" : xdt == 1 ? "f16 " : "f32 ", odt == 0 ? "bf16" : odt == 1 ? "f16 " : "f32 ",
                                  worst, odt == 2 ? "rel" : "ulp", bad, masked_ok ? "bitwise" : "CHANGED", same ? "bitwise" : "DIFFERS");
                    check(bad == 0 && masked_ok && same, what);
                    CK(cudaFree(dA));
                    CK(cudaFree(dB));
                    CK(cudaFree(dm));
                    CK(cudaFree(dx));
                    CK(cudaFree(dout));
                }
    CK(cudaFree(zp));
}

// ---- T3 ------------------------------------------------------------------------------------------------------------

void t3() {
    std::printf("T3 A_rot (decode wo_a)\n");
    const int K = 4096, r = 16;
    for (int R : {1, 5, 24}) {
        auto of = randn(static_cast<size_t>(R) * K, 1.0);
        std::vector<double> o(of.size());
        for (size_t i = 0; i < of.size(); ++i) o[i] = bf2f(f2bf(of[i]));
        std::vector<double> suh(K);
        std::uniform_real_distribution<double> mag(0.5, 2.0);
        for (int i = 0; i < K; ++i) suh[i] = h2f(f2h(static_cast<float>((rng() & 1 ? -1 : 1) * mag(rng))));
        auto A = randn(static_cast<size_t>(K) * r, 0.02);
        // xh = fp16((o * suh) @ H) a block
        std::vector<uint16_t> xh(static_cast<size_t>(R) * K);
        double in[128], out[128];
        for (int row = 0; row < R; ++row)
            for (int b = 0; b < K / 128; ++b) {
                for (int i = 0; i < 128; ++i) in[i] = o[static_cast<size_t>(row) * K + b * 128 + i] * suh[b * 128 + i];
                had128(in, out);
                for (int i = 0; i < 128; ++i) xh[static_cast<size_t>(row) * K + b * 128 + i] = f2h(static_cast<float>(out[i]));
            }
        // A_rot[b] = H diag(1 / suh[b]) A[b]: row i of A_rot = sum_k H[i, k] A[k, :] / suh[k]
        std::vector<float> Ar(A.size());
        for (int b = 0; b < K / 128; ++b)
            for (int j = 0; j < r; ++j) {
                for (int kk = 0; kk < 128; ++kk) in[kk] = A[static_cast<size_t>(b * 128 + kk) * r + j] / suh[b * 128 + kk];
                had128(in, out);   // H symmetric: (H v)[i] = sum_k v[k] H[k, i]
                for (int i = 0; i < 128; ++i) Ar[static_cast<size_t>(b * 128 + i) * r + j] = static_cast<float>(out[i]);
            }
        // z = xh @ A_rot on the device (lora_down), o @ A in fp64
        float *dA = dev(Ar), *zp;
        uint16_t* dx = dev(xh);
        const DownPlan p = plan_down(r, R, K, LORA_KC);
        CK(cudaMalloc(&zp, static_cast<size_t>(p.splits) * R * r * 4));
        dsv41_loop_lora_down_f16<<<dim3(p.splits, p.row_blocks), 256>>>(dx, K, dA, K, r, p.rlog, p.kplog, p.kc, nullptr, R, zp);
        CK(cudaDeviceSynchronize());
        auto zh = host(zp, static_cast<size_t>(p.splits) * R * r);
        double num = 0, den = 0;
        for (int row = 0; row < R; ++row)
            for (int j = 0; j < r; ++j) {
                double want = 0, got = 0;
                for (int kk = 0; kk < K; ++kk) want += o[static_cast<size_t>(row) * K + kk] * A[static_cast<size_t>(kk) * r + j];
                for (int s = 0; s < p.splits; ++s) got += zh[(static_cast<size_t>(s) * R + row) * r + j];
                num += (got - want) * (got - want);
                den += want * want;
            }
        const double rel = std::sqrt(num / den);
        char what[120];
        std::snprintf(what, sizeof what, "R %2d: |xh A_rot - o A| / |o A| = %.2e (< 2e-3)", R, rel);
        check(rel < 2e-3, what);
        CK(cudaFree(dA));
        CK(cudaFree(zp));
        CK(cudaFree(dx));
    }
}

// ---- T4 ------------------------------------------------------------------------------------------------------------

struct EntryW {
    std::vector<float> a, b, gs, gm;
};

// entry_apply in fp64 for one stream row m (stream = m % hc); anchor_only: math_ops.anchor_only (gs 0, a[:D] 0, s = a)
void entry_ref(const std::vector<uint16_t>& an, const std::vector<uint16_t>& s, const EntryW& w, int D, int r, int hc,
               int m, bool anchor_only, std::vector<double>& out, std::vector<double>& mag) {
    std::vector<double> af(D), sf(D), ns(D), na(D), z(r, 0.0);
    for (int k = 0; k < D; ++k) {
        af[k] = bf2f(an[static_cast<size_t>(m) * D + k]);
        sf[k] = anchor_only ? af[k] : bf2f(s[static_cast<size_t>(m) * D + k]);
    }
    const double ra = rms64(af.data(), D), rs = rms64(sf.data(), D);
    for (int k = 0; k < D; ++k) { ns[k] = sf[k] / rs; na[k] = af[k] / ra; }
    const double rns = rms64(ns.data(), D);
    for (int j = 0; j < r; ++j) {
        double v = 0;
        if (!anchor_only)
            for (int k = 0; k < D; ++k) v += ns[k] * w.a[static_cast<size_t>(k) * r + j];
        for (int k = 0; k < D; ++k) v += na[k] * w.a[static_cast<size_t>(D + k) * r + j];
        z[j] = v;
    }
    const int st = m % hc;
    out.resize(D);
    mag.resize(D);
    for (int c = 0; c < D; ++c) {
        double delta = 0;
        for (int j = 0; j < r; ++j) delta += z[j] * w.b[static_cast<size_t>(j) * D + c];
        const double s_hat = ns[c] * (ra / rns);
        const double g = anchor_only ? 0.0 : std::tanh(static_cast<double>(w.gs[static_cast<size_t>(st) * D + c]));
        const double t2 = g * (s_hat - af[c]), t3 = w.gm[static_cast<size_t>(st) * D + c] * delta;
        out[c] = af[c] + t2 + t3;
        mag[c] = std::fabs(af[c]) + std::fabs(t2) + std::fabs(t3);
    }
}

void entry_launch(const uint16_t* da, const uint16_t* ds, const EntryW& w, const float* dA, const float* dB,
                  const float* dgs, const float* dgm, int D, int r, int mode, const float* mask, int hc, int M,
                  float* st, float* zp, uint16_t* dout) {
    auto a = reinterpret_cast<const __nv_bfloat16*>(da);
    auto s = reinterpret_cast<const __nv_bfloat16*>(ds);
    dsv41_loop_entry_stats<<<M, 256>>>(a, s, D, D, st);
    const int K = mode == MIXER ? D : 2 * D;
    const DownPlan p = plan_down(r, M, K, ENTRY_KC);
    dsv41_loop_entry_down<<<dim3(p.splits, p.row_blocks), 256>>>(a, s, D, st, dA, D, r, p.rlog, p.kplog, p.kc, mode, mask, hc, M, zp);
    dsv41_loop_entry_out<<<dim3(M, (D + 255) / 256), 256>>>(a, s, D, st, zp, p.splits, dB, dgs, dgm, D, r, mode, mask, hc, M,
                                                          reinterpret_cast<__nv_bfloat16*>(dout), D);
    CK(cudaGetLastError());
    (void)w;
}

void t4() {
    std::printf("T4 entry\n");
    const int D = 5120, r = 128, hc = 4;
    EntryW w{randn(static_cast<size_t>(2 * D) * r, 0.01), randn(static_cast<size_t>(r) * D, 0.01), randn(static_cast<size_t>(hc) * D, 0.7),
             randn(static_cast<size_t>(hc) * D, 0.2)};
    float *dA = dev(w.a), *dB = dev(w.b), *dgs = dev(w.gs), *dgm = dev(w.gm);
    std::vector<float> zeros(static_cast<size_t>(hc) * D, 0.f);
    float* dz = dev(zeros);
    for (int R : {1, 5, 24}) {
        const int M = R * hc;
        auto an = randbf(static_cast<size_t>(M) * D, 1.5);
        auto s = randbf(static_cast<size_t>(M) * D, 3.0);
        auto mask = mask_for(R);
        uint16_t *da = dev(an), *ds = dev(s), *dout;
        float *dm = dev(mask), *st, *zp;
        CK(cudaMalloc(&dout, static_cast<size_t>(M) * D * 2));
        CK(cudaMalloc(&st, static_cast<size_t>(M) * 16));
        CK(cudaMalloc(&zp, static_cast<size_t>(2 * D / ENTRY_KC) * M * r * 4));
        for (int mode : {FULL, ANCHOR_ONLY}) {
            // anchor only feeds (anchor, anchor)
            entry_launch(da, mode == ANCHOR_ONLY ? da : ds, w, dA, dB, dgs, dgm, D, r, mode, dm, hc, M, st, zp, dout);
            CK(cudaDeviceSynchronize());
            auto got = host(dout, static_cast<size_t>(M) * D);
            double worst = 0;
            long over = 0, bad = 0;
            bool masked_ok = true;
            std::vector<double> ref, mag;
            for (int m = 0; m < M; ++m) {
                if (mask[m / hc] == 0.f) {
                    if (std::memcmp(&got[static_cast<size_t>(m) * D], &an[static_cast<size_t>(m) * D], D * 2) != 0) masked_ok = false;
                    continue;
                }
                entry_ref(an, s, w, D, r, hc, m, mode == ANCHOR_ONLY, ref, mag);
                for (int c = 0; c < D; ++c) {
                    const double g = bf2f(got[static_cast<size_t>(m) * D + c]);
                    const double e = std::fabs(g - ref[c]) / ulp_bf(ref[c]);
                    worst = std::max(worst, e);
                    if (e > 1.0) {
                        ++over;
                        // past 1 ulp only where the terms cancel: the error within fp32 rounding of their size
                        if (std::fabs(g - ref[c]) > ulp_bf(ref[c]) + 1e-5 * mag[c]) ++bad;
                    }
                }
            }
            char what[160];
            std::snprintf(what, sizeof what, "R %2d %s: worst %.3f ulp, %ld past 1 ulp (cancellation), %ld bad, mask-0 rows %s", R,
                          mode == FULL ? "full       " : "anchor_only", worst, over, bad, masked_ok ? "bitwise anchor" : "CHANGED");
            check(bad == 0 && masked_ok && over * 1000 <= static_cast<long>(M) * D, what);
        }
        // gs = gm = 0: the anchor bitwise (what the host's short-circuit copy gives)
        entry_launch(da, ds, w, dA, dB, dz, dz, D, r, FULL, nullptr, hc, M, st, zp, dout);
        CK(cudaDeviceSynchronize());
        auto got = host(dout, static_cast<size_t>(M) * D);
        char what[96];
        std::snprintf(what, sizeof what, "R %2d gs = gm = 0: the anchor bitwise", R);
        check(std::memcmp(got.data(), an.data(), got.size() * 2) == 0, what);
        CK(cudaFree(da));
        CK(cudaFree(ds));
        CK(cudaFree(dout));
        CK(cudaFree(dm));
        CK(cudaFree(st));
        CK(cudaFree(zp));
    }
    CK(cudaFree(dA));
    CK(cudaFree(dB));
    CK(cudaFree(dgs));
    CK(cudaFree(dgm));
    CK(cudaFree(dz));
}

// ---- T5 ------------------------------------------------------------------------------------------------------------

void t5() {
    std::printf("T5 loop_cd\n");
    const int D = 5120, hc = 4;
    for (int R : {1, 24}) {
        const int M = R * hc;
        auto f = randbf(static_cast<size_t>(M) * D, 2.0);
        auto prev = randbf(static_cast<size_t>(M) * D, 2.0);
        auto first = randbf(static_cast<size_t>(M) * D, 1.0);
        auto mask = mask_for(R);
        uint16_t *df = dev(f), *dp = dev(prev), *d0 = dev(first), *dout;
        float* dm = dev(mask);
        CK(cudaMalloc(&dout, static_cast<size_t>(M) * D * 2));
        for (int ref = 0; ref < 2; ++ref) {
            const auto& rf = ref == 0 ? prev : first;
            const float omega = 0.3f;
            dsv41_loop_cd<<<M, 256>>>(reinterpret_cast<__nv_bfloat16*>(df), reinterpret_cast<__nv_bfloat16*>(ref == 0 ? dp : d0), D,
                                      omega, D, dm, hc, reinterpret_cast<__nv_bfloat16*>(dout), D);
            CK(cudaDeviceSynchronize());
            auto got = host(dout, static_cast<size_t>(M) * D);
            double worst = 0;
            bool masked_ok = true;
            std::vector<double> mf(D), pu(D);
            for (int m = 0; m < M; ++m) {
                if (mask[m / hc] == 0.f) {
                    if (std::memcmp(&got[static_cast<size_t>(m) * D], &f[static_cast<size_t>(m) * D], D * 2) != 0) masked_ok = false;
                    continue;
                }
                for (int c = 0; c < D; ++c) {
                    mf[c] = bf2f(f[static_cast<size_t>(m) * D + c]);
                    pu[c] = mf[c] + static_cast<double>(omega) * (mf[c] - bf2f(rf[static_cast<size_t>(m) * D + c]));
                }
                const double ratio = rms64(mf.data(), D) / rms64(pu.data(), D);
                for (int c = 0; c < D; ++c) {
                    const double want = pu[c] * ratio;
                    worst = std::max(worst, std::fabs(bf2f(got[static_cast<size_t>(m) * D + c]) - want) / ulp_bf(want));
                }
            }
            char what[120];
            std::snprintf(what, sizeof what, "R %2d ref %s omega 0.3: worst %.3f ulp, mask-0 rows %s", R, ref == 0 ? "prev " : "first", worst,
                          masked_ok ? "bitwise" : "CHANGED");
            check(worst <= 1.0 && masked_ok, what);
        }
        // omega 0 (the host issues no launch): the kernel gives f bitwise, in place too
        dsv41_loop_cd<<<M, 256>>>(reinterpret_cast<__nv_bfloat16*>(df), reinterpret_cast<__nv_bfloat16*>(dp), D, 0.f, D, nullptr, hc,
                                  reinterpret_cast<__nv_bfloat16*>(df), D);
        CK(cudaDeviceSynchronize());
        auto got = host(df, static_cast<size_t>(M) * D);
        char what[80];
        std::snprintf(what, sizeof what, "R %2d omega 0 in place: f bitwise", R);
        check(std::memcmp(got.data(), f.data(), got.size() * 2) == 0, what);
        CK(cudaFree(df));
        CK(cudaFree(dp));
        CK(cudaFree(d0));
        CK(cudaFree(dout));
        CK(cudaFree(dm));
    }
}

// ---- T7 ------------------------------------------------------------------------------------------------------------

void t7() {
    std::printf("T7 rot_add_f16\n");
    const int W = 4096, cols = 1024, R = 24;   // xb [R, 4096] (wo_b's local K), one group's 1024 columns at off
    for (int off : {0, 3072}) {
        auto u = randbf(static_cast<size_t>(R) * cols, 1.0);
        auto du = randbf(static_cast<size_t>(R) * cols, 0.05);
        std::vector<uint16_t> suh(W);
        std::uniform_real_distribution<double> mag(0.5, 2.0);
        for (auto& x : suh) x = f2h(static_cast<float>((rng() & 1 ? -1 : 1) * mag(rng)));
        std::vector<uint16_t> xb(static_cast<size_t>(R) * W);
        for (auto& x : xb) x = f2h(static_cast<float>(rng() % 1000) / 500.f);   // other columns: untouched
        double in[128], out[128];
        std::vector<double> exact(static_cast<size_t>(R) * cols);
        for (int row = 0; row < R; ++row)
            for (int b = 0; b < cols / 128; ++b) {
                for (int i = 0; i < 128; ++i) in[i] = bf2f(u[static_cast<size_t>(row) * cols + b * 128 + i]) * h2f(suh[off + b * 128 + i]);
                had128(in, out);
                for (int i = 0; i < 128; ++i) xb[static_cast<size_t>(row) * W + off + b * 128 + i] = f2h(static_cast<float>(out[i]));
                // rot(u + du) = rot(u) + rot(du): xb holds fp16(rot(u)), so the exact sum is xb + rot(du)
                for (int i = 0; i < 128; ++i) in[i] = bf2f(du[static_cast<size_t>(row) * cols + b * 128 + i]) * h2f(suh[off + b * 128 + i]);
                had128(in, out);
                for (int i = 0; i < 128; ++i)
                    exact[static_cast<size_t>(row) * cols + b * 128 + i] = h2f(xb[static_cast<size_t>(row) * W + off + b * 128 + i]) + out[i];
            }
        auto mask = mask_for(R);
        uint16_t *ddu = dev(du), *dsuh = dev(suh), *dxb = dev(xb);
        float* dm = dev(mask);
        dsv41_loop_rot_add_f16<<<dim3(R, (cols + 511) / 512), 128>>>(reinterpret_cast<__nv_bfloat16*>(ddu), cols, reinterpret_cast<half*>(dsuh),
                                                                   reinterpret_cast<half*>(dxb), W, off, cols, R, dm);
        CK(cudaDeviceSynchronize());
        auto got = host(dxb, xb.size());
        double worst = 0;
        bool rest_ok = true;
        for (int row = 0; row < R; ++row)
            for (int c = 0; c < W; ++c) {
                const size_t i = static_cast<size_t>(row) * W + c;
                const bool mine = c >= off && c < off + cols && mask[row] != 0.f;
                if (!mine) {
                    if (got[i] != xb[i]) rest_ok = false;
                    continue;
                }
                const double want = exact[static_cast<size_t>(row) * cols + c - off];
                worst = std::max(worst, std::fabs(h2f(got[i]) - want) / ulp_h(want));
            }
        char what[120];
        std::snprintf(what, sizeof what, "off %4d: worst %.3f fp16 ulp of xb + rot(du), other columns and mask-0 rows %s", off, worst,
                      rest_ok ? "bitwise" : "CHANGED");
        check(worst <= 1.0 && rest_ok, what);
        CK(cudaFree(ddu));
        CK(cudaFree(dsuh));
        CK(cudaFree(dxb));
        CK(cudaFree(dm));
    }
}

// ---- T8 ------------------------------------------------------------------------------------------------------------

void t8() {
    std::printf("T8 shared_act, mask_slot, add_scaled_f32\n");
    const int R = 24, I = 1152, D = 5120, sl = 7, slot = 6;
    const float lim = 10.f;
    auto g = randn(static_cast<size_t>(R) * I, 6.0), u = randn(static_cast<size_t>(R) * I, 6.0);
    auto dg = randn(static_cast<size_t>(R) * I, 0.5), du = randn(static_cast<size_t>(R) * I, 0.5);
    auto mask = mask_for(R);
    float *dgp = dev(g), *dup = dev(u), *ddg = dev(dg), *ddu = dev(du), *dm = dev(mask);
    for (int odt = 0; odt < 3; ++odt) {
        void* dh;
        CK(cudaMalloc(&dh, static_cast<size_t>(R) * I * 4));
        dsv41_loop_shared_act<<<dim3(R, (I + 255) / 256), 256>>>(dgp, dup, ddg, ddu, I, lim, dh, I, odt, I, R, dm);
        CK(cudaDeviceSynchronize());
        double worst = 0;
        bool off_zero = true;
        std::vector<uint16_t> h16;
        std::vector<float> h32;
        if (odt == 2) h32 = host(static_cast<float*>(dh), static_cast<size_t>(R) * I);
        else h16 = host(static_cast<uint16_t*>(dh), static_cast<size_t>(R) * I);
        for (int row = 0; row < R; ++row)
            for (int c = 0; c < I; ++c) {
                const size_t i = static_cast<size_t>(row) * I + c;
                const double got = odt == 2 ? h32[i] : odt == 0 ? bf2f(h16[i]) : h2f(h16[i]);
                if (mask[row] == 0.f) {
                    if (got != 0.0) off_zero = false;
                    continue;
                }
                const double gv = static_cast<double>(static_cast<float>(g[i] + dg[i])), uv = static_cast<double>(static_cast<float>(u[i] + du[i]));
                const double gg = std::min(gv, 10.0), uu = std::min(std::max(uv, -10.0), 10.0);
                const double want = gg / (1.0 + std::exp(-gg)) * uu;
                const double un = odt == 2 ? std::fabs(want) * 1e-6 + 1e-30 : odt == 0 ? ulp_bf(want) : ulp_h(want);
                worst = std::max(worst, std::fabs(got - want) / un);
            }
        char what[120];
        std::snprintf(what, sizeof what, "shared_act out %s: worst %.3f %s, mask-0 rows 0", odt == 0 ? "bf16" : odt == 1 ? "f16 " : "f32 ", worst,
                      odt == 2 ? "x 1e-6 rel" : "ulp");
        check(worst <= 1.0 && off_zero, what);
        CK(cudaFree(dh));
    }
    // mask_slot
    auto mw = randn(static_cast<size_t>(R) * sl, 0.3);
    float* dmw = dev(mw);
    float* dwsh;
    CK(cudaMalloc(&dwsh, R * 4));
    dsv41_loop_mask_slot<<<(R + 255) / 256, 256>>>(dmw, sl, slot, dwsh, R, dm);
    CK(cudaDeviceSynchronize());
    auto mw2 = host(dmw, mw.size());
    auto wsh = host(dwsh, R);
    bool ok = true;
    for (int row = 0; row < R; ++row)
        for (int e = 0; e < sl; ++e) {
            const size_t i = static_cast<size_t>(row) * sl + e;
            const bool zeroed = e == slot && mask[row] != 0.f;
            if (zeroed ? mw2[i] != 0.f : std::memcmp(&mw2[i], &mw[i], 4) != 0) ok = false;
            if (e == slot && std::memcmp(&wsh[row], &mw[i], 4) != 0) ok = false;
        }
    check(ok, "mask_slot: wsh = mw[:, 6]; mw[:, 6] = 0 on mask rows; every other weight and mask-0 row bitwise");
    // add_scaled_f32
    auto pm = randn(static_cast<size_t>(R) * D, 1.0), y = randn(static_cast<size_t>(R) * D, 1.0);
    float *dpm = dev(pm), *dy = dev(y);
    dsv41_loop_add_scaled_f32<<<dim3(R, (D + 255) / 256), 256>>>(dpm, D, dy, D, dwsh, D, R, dm);
    CK(cudaDeviceSynchronize());
    auto pm2 = host(dpm, pm.size());
    ok = true;
    double worst = 0;
    for (int row = 0; row < R; ++row)
        for (int c = 0; c < D; ++c) {
            const size_t i = static_cast<size_t>(row) * D + c;
            if (mask[row] == 0.f) {
                if (std::memcmp(&pm2[i], &pm[i], 4) != 0) ok = false;
                continue;
            }
            const double want = static_cast<double>(pm[i]) + static_cast<double>(wsh[row]) * y[i];
            worst = std::max(worst, std::fabs(pm2[i] - want) / (std::fabs(want) + 1e-3));
        }
    char what[100];
    std::snprintf(what, sizeof what, "add_scaled_f32: worst rel %.2e, mask-0 rows bitwise", worst);
    check(ok && worst < 1e-6, what);
    for (float* p : {dgp, dup, ddg, ddu, dm, dmw, dwsh, dpm, dy}) CK(cudaFree(p));
}

// ---- T9 ------------------------------------------------------------------------------------------------------------

void t9() {
    std::printf("T9 v2 mixer, add_masked_bf16, select_rows_bf16\n");
    const int D = 5120, r = 32, hc = 4, R = 5, M = R * hc;
    auto x = randbf(static_cast<size_t>(M) * D, 1.0), mp = randbf(static_cast<size_t>(M) * D, 2.0);
    auto A = randn(static_cast<size_t>(D) * r, 0.02), B = randn(static_cast<size_t>(r) * D, 0.02);
    auto g = randn(static_cast<size_t>(hc) * D, 0.2), dk = randn(static_cast<size_t>(hc) * D, 0.05);
    auto mask = mask_for(R);
    uint16_t *dx = dev(x), *dmp = dev(mp);
    float *dA = dev(A), *dB = dev(B), *dg = dev(g), *ddk = dev(dk), *dm = dev(mask), *st, *zp;
    CK(cudaMalloc(&st, M * 16));
    const DownPlan p = plan_down(r, M, D, ENTRY_KC);
    CK(cudaMalloc(&zp, static_cast<size_t>(p.splits) * M * r * 4));
    auto bx = reinterpret_cast<__nv_bfloat16*>(dx);
    auto bmp = reinterpret_cast<const __nv_bfloat16*>(dmp);
    dsv41_loop_entry_stats<<<M, 256>>>(bmp, bmp, D, D, st);
    dsv41_loop_entry_down<<<dim3(p.splits, p.row_blocks), 256>>>(bmp, bmp, D, st, dA, D, r, p.rlog, p.kplog, p.kc, MIXER, dm, hc, M, zp);
    dsv41_loop_entry_mixer_out<<<dim3(M, (D + 255) / 256), 256>>>(bx, D, zp, p.splits, dB, dg, ddk, D, r, dm, hc, M);
    CK(cudaDeviceSynchronize());
    auto got = host(dx, x.size());
    double worst = 0;
    bool masked_ok = true;
    std::vector<double> ns(D);
    for (int m = 0; m < M; ++m) {
        if (mask[m / hc] == 0.f) {
            if (std::memcmp(&got[static_cast<size_t>(m) * D], &x[static_cast<size_t>(m) * D], D * 2) != 0) masked_ok = false;
            continue;
        }
        for (int k = 0; k < D; ++k) ns[k] = bf2f(mp[static_cast<size_t>(m) * D + k]);
        const double rs = rms64(ns.data(), D);
        for (auto& v : ns) v /= rs;
        double z[32];
        for (int j = 0; j < r; ++j) {
            z[j] = 0;
            for (int k = 0; k < D; ++k) z[j] += ns[k] * A[static_cast<size_t>(k) * r + j];
        }
        for (int c = 0; c < D; ++c) {
            double delta = 0;
            for (int j = 0; j < r; ++j) delta += z[j] * B[static_cast<size_t>(j) * D + c];
            const double xf = bf2f(x[static_cast<size_t>(m) * D + c]);
            const size_t gi = static_cast<size_t>(m % hc) * D + c;
            const double want = xf + dk[gi] * xf + g[gi] * delta;
            const double tol = ulp_bf(want) + 1e-5 * (std::fabs(xf) + std::fabs(dk[gi] * xf) + std::fabs(g[gi] * delta));
            worst = std::max(worst, std::fabs(bf2f(got[static_cast<size_t>(m) * D + c]) - want) / tol);
        }
    }
    char what[100];
    std::snprintf(what, sizeof what, "mixer: worst %.3f of (1 ulp + fp32 term rounding), mask-0 rows %s", worst, masked_ok ? "bitwise" : "CHANGED");
    check(worst <= 1.0 && masked_ok, what);
    // add_masked_bf16 and select_rows_bf16 on [R, D]
    auto a = randbf(static_cast<size_t>(R) * D, 1.0), b = randbf(static_cast<size_t>(R) * D, 0.1);
    uint16_t *da = dev(a), *db = dev(b), *dd;
    CK(cudaMalloc(&dd, a.size() * 2));
    dsv41_loop_add_masked_bf16<<<dim3(R, (D + 255) / 256), 256>>>(reinterpret_cast<__nv_bfloat16*>(da), D, reinterpret_cast<__nv_bfloat16*>(db), D, D,
                                                                 R, dm);
    dsv41_loop_select_rows_bf16<<<dim3(R, (D + 255) / 256), 256>>>(dd, da, db, D, D, R, dm);
    CK(cudaDeviceSynchronize());
    auto sum = host(da, a.size()), sel = host(dd, a.size());
    bool add_ok = true, sel_ok = true;
    for (int row = 0; row < R; ++row)
        for (int c = 0; c < D; ++c) {
            const size_t i = static_cast<size_t>(row) * D + c;
            const uint16_t want = mask[row] != 0.f ? f2bf(bf2f(a[i]) + bf2f(b[i])) : a[i];
            if (sum[i] != want) add_ok = false;
            if (sel[i] != (mask[row] != 0.f ? sum[i] : b[i])) sel_ok = false;
        }
    check(add_ok, "add_masked_bf16: bf16(a + b) on mask rows, a bitwise elsewhere (exact)");
    check(sel_ok, "select_rows_bf16: a on mask rows, b elsewhere, bitwise");
    for (void* q : {static_cast<void*>(dx), static_cast<void*>(dmp), static_cast<void*>(dA), static_cast<void*>(dB), static_cast<void*>(dg),
                    static_cast<void*>(ddk), static_cast<void*>(dm), static_cast<void*>(st), static_cast<void*>(zp), static_cast<void*>(da),
                    static_cast<void*>(db), static_cast<void*>(dd)})
        CK(cudaFree(q));
}

}  // namespace

int main() {
    int dev_id = 0;
    CK(cudaGetDevice(&dev_id));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev_id));
    std::printf("device %d: %s (sm_%d%d)\n", dev_id, prop.name, prop.major, prop.minor);
    t2();
    t3();
    t4();
    t5();
    t7();
    t8();
    t9();
    if (failures) {
        std::printf("loop kernels: %d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("loop kernels: every check PASS\n");
    return 0;
}
