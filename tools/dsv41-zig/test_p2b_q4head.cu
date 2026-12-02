// P2B checks of the Q4 drafter head (q4_head.cu) on one GPU, no model: random 6 bpw EXL3 trellises (mul1), the
// load pipeline (unpack_had + quantize_rows in 8-block chunks, as q4_head.zig runs it) and the decode GEMV.
//
//  1. unpack_had against a host decoder written from docs/recipes/exl3.md (bit by bit: the stream, E(p), mul1, the
//     tile placement, the strips layout), H_N and svh in double: max abs error over max |W_eff|.
//  2. quantize_rows against the same formula on the host from the device's W_eff: scales and words bit-equal.
//  3. The GEMV at R in {1, 5, 6, 12, 20, 24, 32} against the Q4 weights' product in double (max rel error), a CUDA
//     graph replay bit-equal to the direct launch, and against the exact EXL3 product: top-1 and top-5 agreement, the
//     exact argmax's place in the Q4 top-256, and how many 128-column blocks the Q4 top-256 touches. (An exact
//     rescore of one column needs its whole block: y = (xh W_q) H_N svh mixes a block's 128 columns.) Random weights
//     and inputs: the agreement is a floor, real heads have wider top gaps.
//  4. Timing at the serving shape (N 64640, K 5120, one TP2 rank's head): the load pipeline's ms, the GEMV's mean µs
//     a call (CUDA graph of 20 calls, the 170.65 MB of words and scales over DRAM each call) and GB/s.
//
// Build and run (sm_121 node, CUDA 13 container; sm_90 builds on server for syntax):
//   nvcc -O3 -arch=sm_121 -std=c++20 --expt-relaxed-constexpr -D__CUDA_NO_HALF_OPERATORS__ \
//     -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
//     -Izig/kernels/cuda/dsv41 -o /tmp/test_p2b tools/dsv41-zig/test_p2b_q4head.cu && /tmp/test_p2b
// Arguments: [N_check [K]] (default 4224 5120: 264 tiles, so the GEMV's last block is half dead, as block 252 at the
// serving N 64640); "time" as the last argument skips the checks.
// Exit 0: every check under its bound.

#include "q4_head.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr int K2 = 12;            // the head's width: 6 bits a value
constexpr int BITS = K2 / 2;
constexpr int TW = 4 * K2;        // 32-bit words a tile
constexpr int CHUNK_BLOCKS = 8;   // q4_head.zig chunk_blocks
constexpr double kHad = 0.08838834764831845;

float h2f(half h) { return __half2float(h); }
// fp16 bits on the host (CUDA 12.0's __ushort_as_half / __half_as_ushort are device-only)
half hbits(unsigned short b) {
    __half_raw r;
    r.x = b;
    return half(r);
}
unsigned short bits_of(half h) { return static_cast<__half_raw>(h).x; }

// ---- the host decoder (docs/recipes/exl3.md, integer bits) ---------------------------------------------------------

uint32_t stream_bit(const uint32_t* tile, uint32_t i) { return (tile[i / 32] >> (31 - i % 32)) & 1u; }

float mul1(uint32_t s) {
    const uint32_t x = s * 0x83DCD12Du;
    const uint32_t h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    // h * fp16(0x1EEE) + fp16(0xC931): both terms multiples of 2^-18 under 2^4, so the float sum is exact; one rounding
    const float v = static_cast<float>(h) * h2f(hbits(0x1eee)) + h2f(hbits(0xc931));
    return h2f(__float2half_rn(v));
}

// W_q [K, N] (row k, column n) from strips words [N / 128, K / 16, 8, TW]
void host_unpack(const std::vector<uint32_t>& words, int K, int N, std::vector<float>& wq) {
    wq.assign(static_cast<size_t>(K) * N, 0.f);
    const uint32_t ring = 256 * BITS;
    for (int nt = 0; nt < N / 16; ++nt)
        for (int kt = 0; kt < K / 16; ++kt) {
            const uint32_t* tile = &words[((static_cast<size_t>(nt / 8) * (K / 16) + kt) * 8 + nt % 8) * TW];
            for (int p = 0; p < 256; ++p) {
                const uint32_t end = (p + 1) * BITS, start = (end + ring - 16) % ring;
                uint32_t s = 0;
                for (uint32_t b = 0; b < 16; ++b) s = (s << 1) | stream_bit(tile, (start + b) % ring);
                const int lane = p / 8, j = p % 8;
                const int row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1), col = lane / 4 + 8 * (j >> 2);
                wq[static_cast<size_t>(kt * 16 + row) * N + nt * 16 + col] = mul1(s);
            }
        }
}

// W_eff [N, K] = svh[n] (W_q H_N)[k, n] in double
void host_weff(const std::vector<float>& wq, const std::vector<half>& svh, int K, int N, std::vector<double>& weff) {
    weff.assign(static_cast<size_t>(N) * K, 0.0);
    std::vector<double> v(128);
    for (int k = 0; k < K; ++k)
        for (int nb = 0; nb < N / 128; ++nb) {
            for (int j = 0; j < 128; ++j) v[j] = wq[static_cast<size_t>(k) * N + nb * 128 + j];
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) {
                        const double a = v[j], b = v[j + h];
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
            for (int j = 0; j < 128; ++j) {
                const int n = nb * 128 + j;
                weff[static_cast<size_t>(n) * K + k] = v[j] * kHad * h2f(svh[n]);
            }
        }
}

// quantize_rows on the host from W_eff fp32 rows [N, K]: scales and words in q4_head.cu's layouts
void host_quantize(const std::vector<float>& w, int K, int N, std::vector<uint32_t>& q, std::vector<uint32_t>& sc) {
    const int G = K / 128, S4 = K / 64;
    q.assign(static_cast<size_t>(N) * K / 8, 0u);
    sc.assign(static_cast<size_t>(N / 16) * G * 8, 0u);
    std::vector<float> sf(16);
    std::vector<unsigned short> sh(16);
    for (int t = 0; t < N / 16; ++t)
        for (int g = 0; g < G; ++g) {
            for (int r = 0; r < 16; ++r) {
                float m = 0.f;
                for (int k = 0; k < 128; ++k) m = std::max(m, std::fabs(w[static_cast<size_t>(t * 16 + r) * K + g * 128 + k]));
                const half s = __float2half_rn(std::fmin(m / 7.f, 65504.f));
                sh[r] = bits_of(s);
                sf[r] = h2f(s);
            }
            for (int p = 0; p < 8; ++p) sc[(static_cast<size_t>(t) * G + g) * 8 + p] = sh[p] | (static_cast<uint32_t>(sh[p + 8]) << 16);
            for (int s4o = 0; s4o < 2; ++s4o)
                for (int ln = 0; ln < 32; ++ln)
                    for (int j = 0; j < 4; ++j) {
                        const int gr = ln >> 2, c = ln & 3, kb = (s4o * 4 + j) * 16;
                        uint32_t word = 0;
                        for (int jj = 0; jj < 4; ++jj)
                            for (int h = 0; h < 2; ++h) {
                                const int row = gr + 8 * (jj & 1), kk = kb + 2 * c + h + 8 * (jj >> 1);
                                const float v = w[static_cast<size_t>(t * 16 + row) * K + g * 128 + kk];
                                int qi = sf[row] > 0.f ? static_cast<int>(std::nearbyint(v / sf[row])) : 0;
                                qi = std::min(7, std::max(-8, qi));
                                word |= static_cast<uint32_t>(qi + 8) << (4 * (jj + 4 * h));
                            }
                        q[((static_cast<size_t>(t) * S4 + 2 * g + s4o) * 32 + ln) * 4 + j] = word;
                    }
        }
}

// the Q4 weight (n, k) back from the layouts
double q4_weight(const std::vector<uint32_t>& q, const std::vector<uint32_t>& sc, int K, int n, int k) {
    const int G = K / 128, S4 = K / 64;
    const int t = n / 16, r = n % 16, s = k / 16, kk = k % 16;
    const int g = r % 8, rh = r / 8;
    const int c = (kk % 8) / 2, h = kk % 2, kh = kk / 8;
    const int ln = g * 4 + c, jj = rh + 2 * kh;
    const uint32_t word = q[((static_cast<size_t>(t) * S4 + s / 4) * 32 + ln) * 4 + s % 4];
    const int qi = static_cast<int>((word >> (4 * (jj + 4 * h))) & 15u) - 8;
    const uint32_t pair = sc[(static_cast<size_t>(t) * G + k / 128) * 8 + g];
    const unsigned short bits = static_cast<unsigned short>(rh ? pair >> 16 : pair & 0xffffu);
    return qi * static_cast<double>(h2f(hbits(bits)));
}

// ---- the device pipeline (q4_head.zig Head.build and forward) -------------------------------------------------

struct Dev {
    uint32_t* words;
    half* svh;
    float* ws;
    uint32_t* q;
    uint32_t* sc;
    int N, K;
};

void build(const Dev& d, std::vector<std::vector<float>>* weff_chunks) {
    const int NB = d.N / 128;
    for (int nb0 = 0; nb0 < NB; nb0 += CHUNK_BLOCKS) {
        const int nbc = std::min(CHUNK_BLOCKS, NB - nb0);
        dsv41_q4_unpack_had_k12<<<dim3(d.K / 16, nbc), 32>>>(d.words, d.svh, d.ws, d.K, nb0);
        CK(cudaGetLastError());
        if (weff_chunks) {
            std::vector<float> h(static_cast<size_t>(nbc) * 128 * d.K);
            CK(cudaMemcpy(h.data(), d.ws, h.size() * 4, cudaMemcpyDeviceToHost));
            weff_chunks->push_back(std::move(h));
        }
        dsv41_q4_quantize_rows<<<dim3(d.K / 128, nbc * 8), 256>>>(d.ws, d.K, nb0 * 8, d.q, d.sc);
        CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
}

void gemv(const Dev& d, const half* xh, int R, float* y, cudaStream_t s) {
    const dim3 grid((d.N / 16 + 15) / 16);
    const uint4* q = reinterpret_cast<const uint4*>(d.q);
    switch ((R + 7) / 8) {
        case 1: dsv41_q4_head_gemv_r1<<<grid, 256, 0, s>>>(xh, d.K, R, q, d.sc, y, d.N, d.N, d.K); break;
        case 2: dsv41_q4_head_gemv_r2<<<grid, 256, 0, s>>>(xh, d.K, R, q, d.sc, y, d.N, d.N, d.K); break;
        case 3: dsv41_q4_head_gemv_r3<<<grid, 256, 0, s>>>(xh, d.K, R, q, d.sc, y, d.N, d.N, d.K); break;
        case 4: dsv41_q4_head_gemv_r4<<<grid, 256, 0, s>>>(xh, d.K, R, q, d.sc, y, d.N, d.N, d.K); break;
        default: std::fprintf(stderr, "R %d over 32\n", R); std::exit(2);
    }
    CK(cudaGetLastError());
}

Dev make(int N, int K, std::mt19937& rng, std::vector<uint32_t>* words_out, std::vector<half>* svh_out) {
    Dev d{};
    d.N = N;
    d.K = K;
    std::vector<uint32_t> words(static_cast<size_t>(N) * K / 256 * TW);
    for (auto& w : words) w = rng();
    std::uniform_real_distribution<float> us(0.004f, 0.02f);
    std::vector<half> svh(N);
    for (auto& v : svh) v = __float2half_rn(us(rng));
    CK(cudaMalloc(&d.words, words.size() * 4));
    CK(cudaMemcpy(d.words, words.data(), words.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d.svh, N * 2));
    CK(cudaMemcpy(d.svh, svh.data(), N * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d.ws, static_cast<size_t>(CHUNK_BLOCKS) * 128 * K * 4));
    CK(cudaMalloc(&d.q, static_cast<size_t>(N) * K / 2));
    CK(cudaMalloc(&d.sc, static_cast<size_t>(N) * (K / 128) * 2));
    if (words_out) *words_out = std::move(words);
    if (svh_out) *svh_out = std::move(svh);
    return d;
}

void release(Dev& d) {
    CK(cudaFree(d.words));
    CK(cudaFree(d.svh));
    CK(cudaFree(d.ws));
    CK(cudaFree(d.q));
    CK(cudaFree(d.sc));
}

std::vector<half> random_x(int R, int K, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<half> x(static_cast<size_t>(R) * K);
    for (auto& v : x) v = __float2half_rn(nd(rng));
    return x;
}

std::vector<int> topk(const double* v, int n, int k) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    idx.resize(k);
    return idx;
}

int checks(int N, int K) {
    std::mt19937 rng(20261201);
    std::vector<uint32_t> words;
    std::vector<half> svh;
    Dev d = make(N, K, rng, &words, &svh);
    int fail = 0;

    // 1. unpack_had against the host decoder
    std::vector<std::vector<float>> chunks;
    build(d, &chunks);
    std::vector<float> wq;
    host_unpack(words, K, N, wq);
    std::vector<double> weff;
    host_weff(wq, svh, K, N, weff);
    std::vector<float> dev_w(static_cast<size_t>(N) * K);
    {
        size_t at = 0;
        for (auto& c : chunks) {
            std::memcpy(&dev_w[at], c.data(), c.size() * 4);
            at += c.size();
        }
    }
    double wmax = 0, werr = 0;
    for (size_t i = 0; i < weff.size(); ++i) {
        wmax = std::max(wmax, std::fabs(weff[i]));
        werr = std::max(werr, std::fabs(weff[i] - dev_w[i]));
    }
    const bool ok1 = werr <= 1e-5 * wmax;
    fail |= !ok1;
    std::printf("unpack_had  N %d K %d: max |W_eff| %.4g, max abs err %.3g (%.3g of max) %s\n", N, K, wmax, werr, werr / wmax, ok1 ? "ok" : "FAIL");

    // 2. quantize_rows bit-equal to the host's formula on the device's W_eff
    std::vector<uint32_t> hq, hs;
    host_quantize(dev_w, K, N, hq, hs);
    std::vector<uint32_t> dq(hq.size()), ds(hs.size());
    CK(cudaMemcpy(dq.data(), d.q, dq.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ds.data(), d.sc, ds.size() * 4, cudaMemcpyDeviceToHost));
    size_t qdiff = 0, sdiff = 0;
    for (size_t i = 0; i < hq.size(); ++i) qdiff += hq[i] != dq[i];
    for (size_t i = 0; i < hs.size(); ++i) sdiff += hs[i] != ds[i];
    const bool ok2 = qdiff == 0 && sdiff == 0;
    fail |= !ok2;
    // the quantization error itself (W_eff vs its Q4 copy), relative to max |W_eff|
    double qerr = 0, qsum = 0;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const double e = std::fabs(q4_weight(dq, ds, K, n, k) - dev_w[static_cast<size_t>(n) * K + k]);
            qerr = std::max(qerr, e);
            qsum += e * e;
        }
    std::printf("quantize    words %zu differ, scales %zu differ; Q4 error max %.3g rms %.3g (of max |W_eff|) %s\n", qdiff, sdiff,
                qerr / wmax, std::sqrt(qsum / (static_cast<double>(N) * K)) / wmax, ok2 ? "ok" : "FAIL");

    // dense Q4 weights in double for the references
    std::vector<double> wq4(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) wq4[static_cast<size_t>(n) * K + k] = q4_weight(dq, ds, K, n, k);

    // 3. the GEMV
    const int Rs[] = {1, 5, 6, 12, 20, 24, 32};
    half* xd;
    float* yd;
    float* yg;
    CK(cudaMalloc(&xd, static_cast<size_t>(32) * K * 2));
    CK(cudaMalloc(&yd, static_cast<size_t>(32) * N * 4));
    CK(cudaMalloc(&yg, static_cast<size_t>(32) * N * 4));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int R : Rs) {
        std::vector<half> x = random_x(R, K, rng);
        CK(cudaMemcpy(xd, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(yd, 0xff, static_cast<size_t>(32) * N * 4));   // NaN: a row past R must stay NaN
        gemv(d, xd, R, yd, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> y(static_cast<size_t>(32) * N);
        CK(cudaMemcpy(y.data(), yd, y.size() * 4, cudaMemcpyDeviceToHost));
        // the graph replay
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaMemset(yg, 0xff, static_cast<size_t>(32) * N * 4));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        gemv(d, xd, R, yg, s);
        CK(cudaStreamEndCapture(s, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        std::vector<float> y2(y.size());
        CK(cudaMemcpy(y2.data(), yg, y2.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
        const bool same = std::memcmp(y.data(), y2.data(), static_cast<size_t>(R) * N * 4) == 0;
        bool tail_nan = true;
        for (size_t i = static_cast<size_t>(R) * N; i < static_cast<size_t>(32) * N; ++i) tail_nan &= std::isnan(y[i]);
        double rerr = 0, ymax = 0;
        int top1 = 0, top5 = 0, in256 = 0;
        double blocks = 0;
        std::vector<double> yq(N), ye(N);
        for (int r = 0; r < R; ++r) {
            for (int n = 0; n < N; ++n) {
                double aq = 0, ae = 0;
                const double* wqn = &wq4[static_cast<size_t>(n) * K];
                const double* wen = &weff[static_cast<size_t>(n) * K];
                for (int k = 0; k < K; ++k) {
                    const double xv = h2f(x[static_cast<size_t>(r) * K + k]);
                    aq += xv * wqn[k];
                    ae += xv * wen[k];
                }
                yq[n] = aq;
                ye[n] = ae;
                ymax = std::max(ymax, std::fabs(aq));
                rerr = std::max(rerr, std::fabs(aq - y[static_cast<size_t>(r) * N + n]));
            }
            std::vector<double> yk(N);
            for (int n = 0; n < N; ++n) yk[n] = y[static_cast<size_t>(r) * N + n];
            const int exact = topk(ye.data(), N, 1)[0];
            const std::vector<int> t5 = topk(yk.data(), N, 5);
            const std::vector<int> t256 = topk(yk.data(), N, std::min(256, N));
            top1 += t5[0] == exact;
            top5 += std::find(t5.begin(), t5.end(), exact) != t5.end();
            in256 += std::find(t256.begin(), t256.end(), exact) != t256.end();
            std::set<int> bl;
            for (int n : t256) bl.insert(n / 128);
            blocks += bl.size();
        }
        const bool ok3 = rerr <= 2e-5 * ymax && same && tail_nan;
        fail |= !ok3;
        std::printf("gemv R %2d   max abs err %.3g (%.3g of max |y|), graph %s, rows past R %s; vs exact EXL3: top-1 %d/%d, "
                    "in Q4 top-5 %d/%d, in Q4 top-256 %d/%d, top-256 blocks %.1f of %d %s\n",
                    R, rerr, rerr / ymax, same ? "bit-equal" : "DIFFERS", tail_nan ? "untouched" : "WRITTEN", top1, R, top5, R,
                    in256, R, blocks / R, N / 128, ok3 ? "ok" : "FAIL");
    }
    CK(cudaStreamDestroy(s));
    CK(cudaFree(xd));
    CK(cudaFree(yd));
    CK(cudaFree(yg));
    release(d);
    return fail;
}

void timing() {
    const int N = 64640, K = 5120;
    std::mt19937 rng(7);
    Dev d = make(N, K, rng, nullptr, nullptr);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    build(d, nullptr);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double bytes = static_cast<double>(N) * K / 2 + static_cast<double>(N) * (K / 128) * 2;
    std::printf("timing N %d K %d: load (unpack_had + quantize_rows, %d chunks) %.1f ms; Q4 words + scales %.2f MB, "
                "workspace %.2f MB\n", N, K, (N / 128 + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS, ms, bytes / 1e6,
                static_cast<double>(CHUNK_BLOCKS) * 128 * K * 4 / 1e6);
    half* xd;
    float* yd;
    CK(cudaMalloc(&xd, static_cast<size_t>(32) * K * 2));
    CK(cudaMalloc(&yd, static_cast<size_t>(32) * N * 4));
    std::vector<half> x = random_x(32, K, rng);
    CK(cudaMemcpy(xd, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int Rs[] = {1, 5, 6, 12, 20, 24, 32};
    constexpr int CALLS = 20;
    for (int R : Rs) {
        for (int i = 0; i < 3; ++i) gemv(d, xd, R, yd, s);   // warm
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < CALLS; ++i) gemv(d, xd, R, yd, s);
        CK(cudaStreamEndCapture(s, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        float best = 1e30f, sum = 0;
        constexpr int REPS = 9;
        for (int rep = 0; rep < REPS; ++rep) {
            CK(cudaEventRecord(a, s));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float t = 0;
            CK(cudaEventElapsedTime(&t, a, b));
            best = std::min(best, t);
            sum += t;
        }
        const double us = 1000.0 * best / CALLS, mean = 1000.0 * sum / REPS / CALLS;
        std::printf("gemv R %2d: %.1f us a call (best of %d graphs of %d; mean %.1f us), %.1f GB/s %s\n", R, us, REPS, CALLS,
                    mean, bytes / (us * 1e-6) / 1e9, R == 5 ? (us <= 900.0 ? "(target <= 900 us at R 5: met)" : "(target <= 900 us at R 5: MISSED)") : "");
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
    CK(cudaStreamDestroy(s));
    CK(cudaFree(xd));
    CK(cudaFree(yd));
    release(d);
}

}  // namespace

int main(int argc, char** argv) {
    const bool time_only = argc > 1 && std::strcmp(argv[argc - 1], "time") == 0;
    const int nargs = time_only ? argc - 1 : argc;
    const int N = nargs > 1 ? std::atoi(argv[1]) : 4224;   // 264 tiles: the GEMV's last block has warps 4-7 dead
    const int K = nargs > 2 ? std::atoi(argv[2]) : 5120;
    if (N % 128 != 0 || K % 256 != 0) {
        std::fprintf(stderr, "N a multiple of 128, K of 256\n");
        return 2;
    }
    int fail = 0;
    if (!time_only) fail = checks(N, K);
    timing();
    std::printf("P2B q4 head checks %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
