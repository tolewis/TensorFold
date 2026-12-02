// P1C kernel checks: max abs error against a reference and launch timing, on one GPU, no model.
//
//  1. TF_DS_X3GM_PREFILL (x3gm_prefill.cu): plan, rot, gate / up, down and combine on random trellises (every routed
//     expert's width drawn from the entry's set, gate = up; the shared expert, last, the set's widest or K2 10) against
//     an fp32 CPU reference of the same arithmetic: the weights from the kernels' own decode (dequant_kernel<K2>), the
//     input rotation, the clamped SiLU epilogue, xd rounded to fp16, down's Hadamard and svh_d, the slot sum. A K2 10
//     id range (the shared expert, or routed ids [E/2, E/2+3)) takes the w10 entries after the set's, gate / up's and
//     down's ranges apart (exl3_experts.zig X3gm.partOf, X3gm.gm). Mean µs of the launches. With the default shape,
//     one more run at R=2048, E=129 puts more than 256 passes through the set launch's count loop.
//  2. TF_DS_RDMA_FUSE (rdma_gather.cu): dsv41_rdma_fused against dsv41_rdma_stage + dsv41_rdma_collect, world 2, the
//     peer simulated (its flags already at the sequence, its ring slot filled). Bit-equal output, the same doorbell,
//     sequence, size and staging counter; mean µs a gather each way.
//
// Build and run (sm_121 node, CUDA 13 container):
//   nvcc -O3 -arch=sm_121 -std=c++20 --expt-relaxed-constexpr -D__CUDA_NO_HALF_OPERATORS__ \
//     -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
//     -Izig/kernels/cuda/dsv41 -o /tmp/test_p1c tools/dsv41-zig/test_p1c_kernels.cu && /tmp/test_p1c
// Arguments: [rows experts D I [time]] (default 256 33 1024 256). A fifth argument times without the CPU reference
// (the serving shape, 4096 385 5120 1152 time, needs about 7 GB).
// Exit 0: every check under its bound.

#include "x3gm_prefill.cu"
#include "rdma_gather.cu"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

constexpr float kHad = 0.08838834764831845f;

float h2f(half h) { return __half2float(h); }
half f2h(float f) { return __float2half_rn(f); }

// Sylvester Hadamard of 128 values in place, unnormalized (tf_exl3::fwht128's order)
void fwht(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

template <typename T>
T* dev(const std::vector<T>& h) {
    T* p;
    CK(cudaMalloc(&p, h.size() * sizeof(T) + 16));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

void dequant(int k2, const uint32_t* t, half* w, int K, int N) {
    const dim3 g(K / 16, N / 16);
    switch (k2) {
        case 4: dsv41_x3gm::dequant_kernel<4><<<g, 32>>>(t, w, N); break;
        case 5: dsv41_x3gm::dequant_kernel<5><<<g, 32>>>(t, w, N); break;
        case 6: dsv41_x3gm::dequant_kernel<6><<<g, 32>>>(t, w, N); break;
        case 8: dsv41_x3gm::dequant_kernel<8><<<g, 32>>>(t, w, N); break;
        case 10: dsv41_x3gm::dequant_kernel<10><<<g, 32>>>(t, w, N); break;
        default: std::fprintf(stderr, "no dequant for K2 %d\n", k2); std::exit(2);
    }
    CK(cudaGetLastError());
}

struct Mat {
    std::vector<int64_t> ptr;                 // device address of each expert's words
    std::vector<std::vector<float>> w;        // each expert's decoded [K, N]
};

Mat trellises(std::mt19937& rng, const std::vector<int>& k2, int K, int N, std::vector<void*>& owned) {
    Mat m;
    half* wd;
    CK(cudaMalloc(&wd, (size_t)K * N * sizeof(half)));
    for (int k : k2) {
        std::vector<uint32_t> t((size_t)(K / 16) * (N / 16) * 4 * k);
        for (auto& x : t) x = rng();
        uint32_t* td = dev(t);
        owned.push_back(td);
        m.ptr.push_back((int64_t)(uintptr_t)td);
        dequant(k, td, wd, K, N);
        auto wh = host(wd, (size_t)K * N);
        std::vector<float> wf(wh.size());
        for (size_t i = 0; i < wh.size(); ++i) wf[i] = h2f(wh[i]);
        m.w.push_back(std::move(wf));
    }
    CK(cudaFree(wd));
    return m;
}

std::vector<half> scales(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2h((rng() & 1 ? 1.f : -1.f) * u(rng));
    return v;
}

using GmEntry = void (*)(const dsv41_x3gm::Args, int, int);
struct Entry {
    GmEntry gu, dn;
    std::vector<int> widths;
    const char* name;
    int shared = 0;   // gate / up's shared expert width (0: the set's widest); 10: through the w10 entries
    int dn_shared = -1;   // down's shared expert width (-1: as gate / up's)
    bool mid = false;     // routed ids [E/2, E/2+3) K2 10 in gate / up and down (passes on both sides of the range)
};

// The K2 10 experts' id range [lo, hi) (exl3_experts.zig X3gm.partOf; empty: 0, 0); exits if not one range.
void wideRange(const std::vector<int>& k2, int& lo, int& hi) {
    lo = (int)k2.size();
    hi = 0;
    for (int e = 0; e < (int)k2.size(); ++e)
        if (k2[e] == 10) lo = std::min(lo, e), hi = e + 1;
    if (hi == 0) lo = 0;
    for (int e = lo; e < hi; ++e)
        if (k2[e] != 10) std::fprintf(stderr, "K2 10 ids not one range\n"), std::exit(2);
}

int occupancy(const void* f, int smem) {
    int n = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, 256, smem));
    return n;
}

int smemOf(int mats, int xm, int k2, int mtl, int ng, int ks, int nsa, int ngr) {
    (void)mtl;
    const int a = xm * ng * 8 * ks * 16 * 2, w = mats * ks * 8 * 4 * k2 * 4, ring = nsa * (a + w), epi = mats * ngr * 8 * 132 * 4;
    return ring > epi ? ring : epi;
}

bool x3gmCheck(const Entry& en, int R, int E, int D, int I, int sms, bool check) {
    constexpr int slots = 7, top = 6;
    const int P = R * slots;
    const float limit = 10.f;
    std::mt19937 rng(1234 + en.widths.size() + en.shared + (en.dn_shared + 1) * 3 + en.mid * 17);
    std::vector<void*> owned;

    // widths: every routed expert one of the entry's (gate = up), the shared expert (last) the widest or en.shared
    // (down: en.dn_shared), routed ids [E/2, E/2+3) K2 10 with en.mid
    const int sw = en.shared ? en.shared : en.widths.back();
    const int sd = en.dn_shared < 0 ? sw : en.dn_shared ? en.dn_shared : en.widths.back();
    std::vector<int> k2g(E), k2d(E);
    for (int e = 0; e < E; ++e) {
        const bool mid = en.mid && e >= E / 2 && e < E / 2 + 3;
        k2g[e] = e == E - 1 ? sw : en.widths[rng() % en.widths.size()];
        k2d[e] = e == E - 1 ? sd : en.widths[rng() % en.widths.size()];
        if (mid) k2g[e] = k2d[e] = 10;
    }
    Mat g = trellises(rng, k2g, D, I, owned), u = trellises(rng, k2g, D, I, owned), dn = trellises(rng, k2d, I, D, owned);

    // routing: top distinct routed experts a row, the shared one in the last slot; weights in (0, 1)
    std::vector<int> pick(P);
    std::vector<float> wts(P);
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < top; ++k) {
            int e;
            bool dup;
            do {
                e = rng() % (E - 1);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= pick[r * slots + j] == e;
            } while (dup);
            pick[r * slots + k] = e;
        }
        pick[r * slots + top] = E - 1;
        for (int k = 0; k < slots; ++k) wts[r * slots + k] = std::uniform_real_distribution<float>(0.05f, 1.f)(rng);
    }
    std::vector<__nv_bfloat16> x((size_t)R * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
    auto suh_g = scales(rng, (size_t)E * D, 0.5f, 1.5f), suh_u = scales(rng, (size_t)E * D, 0.5f, 1.5f);
    auto svh_g = scales(rng, (size_t)E * I, 0.002f, 0.01f), svh_u = scales(rng, (size_t)E * I, 0.002f, 0.01f);
    auto suh_d = scales(rng, (size_t)E * I, 0.5f, 1.5f), svh_d = scales(rng, (size_t)E * D, 0.002f, 0.01f);

    // device
    auto xd_ = dev(x);
    auto pick_ = dev(pick);
    auto wts_ = dev(wts);
    auto sg_ = dev(suh_g), su_ = dev(suh_u), vg_ = dev(svh_g), vu_ = dev(svh_u), sd_ = dev(suh_d), vd_ = dev(svh_d);
    int64_t *gp_ = dev(g.ptr), *up_ = dev(u.ptr), *dp_ = dev(dn.ptr);
    int *kg_ = dev(k2g), *kd_ = dev(k2d);
    const int tl = P / 64 + E + 1;
    int *order, *tables;
    CK(cudaMalloc(&order, P * 4));
    CK(cudaMalloc(&tables, (3 * tl + 1) * 4));
    int *pe = tables, *poff = pe + tl, *pcnt = poff + tl, *npass = pcnt + tl;
    half *xg, *xu, *xdd;
    float *y, *out;
    CK(cudaMalloc(&xg, (size_t)P * D * 2));
    CK(cudaMalloc(&xu, (size_t)P * D * 2));
    CK(cudaMalloc(&xdd, (size_t)P * I * 2));
    CK(cudaMalloc(&y, (size_t)P * D * 4));
    CK(cudaMalloc(&out, (size_t)R * D * 4));

    int gs = 0, ds = 0;
    for (int w : en.widths) {
        gs = std::max(gs, smemOf(2, 2, w, GM_GU0));
        ds = std::max(ds, smemOf(1, 1, w, GM_DN1));
    }
    CK(cudaFuncSetAttribute((const void*)en.gu, cudaFuncAttributeMaxDynamicSharedMemorySize, gs));
    CK(cudaFuncSetAttribute((const void*)en.dn, cudaFuncAttributeMaxDynamicSharedMemorySize, ds));
    const int ggrid = sms * occupancy((const void*)en.gu, gs), dgrid = sms * occupancy((const void*)en.dn, ds);
    const int gs10 = smemOf(2, 2, 10, GM_GU0), ds10 = smemOf(1, 1, 10, GM_DN1);
    CK(cudaFuncSetAttribute((const void*)dsv41_x3gm_gu_w10, cudaFuncAttributeMaxDynamicSharedMemorySize, gs10));
    CK(cudaFuncSetAttribute((const void*)dsv41_x3gm_dn_w10, cudaFuncAttributeMaxDynamicSharedMemorySize, ds10));
    const int ggrid10 = sms * occupancy((const void*)dsv41_x3gm_gu_w10, gs10);
    const int dgrid10 = sms * occupancy((const void*)dsv41_x3gm_dn_w10, ds10);
    int glo, ghi, dlo, dhi;   // the K2 10 experts' ids, gate / up and down (exl3_experts.zig X3gm.partOf)
    wideRange(k2g, glo, ghi);
    wideRange(k2d, dlo, dhi);

    dsv41_x3gm::Args ga{}, da{};
    ga.x0 = xg; ga.x1 = xu; ga.tp0 = gp_; ga.tp1 = up_; ga.k2e = kg_;
    ga.order = order; ga.pe = pe; ga.poff = poff; ga.pcnt = pcnt; ga.npass = npass;
    ga.sv0 = vg_; ga.sv1 = vu_; ga.sd = sd_; ga.xd = xdd; ga.K = D; ga.N = I; ga.limit = limit;
    da = ga;
    da.x0 = xdd; da.x1 = xdd; da.tp0 = dp_; da.tp1 = dp_; da.k2e = kd_; da.sv0 = vd_; da.sv1 = nullptr; da.sd = nullptr;
    da.xd = nullptr; da.y = y; da.K = I; da.N = D; da.limit = 0.f;
    const int items = P * (D / 128);
    auto run = [&] {
        dsv41_x3gm_plan::plan_kernel<<<1, 512>>>(pick_, P, E, 64, order, pe, poff, pcnt, npass);
        dsv41_x3gm::rot_kernel<__nv_bfloat16, 2><<<(items + 7) / 8, 256>>>(xd_, D, pick_, sg_, su_, xg, xu, D, slots, items);
        en.gu<<<ggrid, 256, gs>>>(ga, glo, ghi);
        if (glo < ghi) dsv41_x3gm_gu_w10<<<ggrid10, 256, gs10>>>(ga, glo, ghi);
        en.dn<<<dgrid, 256, ds>>>(da, dlo, dhi);
        if (dlo < dhi) dsv41_x3gm_dn_w10<<<dgrid10, 256, ds10>>>(da, dlo, dhi);
        dsv41_x3gm_combine<<<dim3(R, (D + 255) / 256), 256>>>(y, wts_, out, D, slots);
    };
    run();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto got = host(out, (size_t)R * D);
    auto got_xd = host(xdd, (size_t)P * I);
    const int np = host(npass, 1)[0];   // passes through the set launch's count loop (256 a trip)

    // reference (fp32, the kernels' rounding points: xg / xu and xd fp16)
    std::vector<float> ref((size_t)R * D, 0.f);
    double xd_err = 0, xd_max = 0;
    std::vector<float> a(D), b(D), acc_g(I), acc_u(I), xdv(I), yv(D);
    for (int p = 0; check && p < P; ++p) {
        const int r = p / slots, e = pick[p];
        for (int m = 0; m < 2; ++m) {
            const auto& s = m ? suh_u : suh_g;
            auto& o = m ? b : a;
            for (int k = 0; k < D; ++k) o[k] = __bfloat162float(x[(size_t)r * D + k]) * h2f(s[(size_t)e * D + k]);
            for (int blk = 0; blk < D; blk += 128) {
                fwht(&o[blk]);
                for (int j = 0; j < 128; ++j) o[blk + j] = h2f(f2h(o[blk + j] * kHad));
            }
        }
        std::fill(acc_g.begin(), acc_g.end(), 0.f);
        std::fill(acc_u.begin(), acc_u.end(), 0.f);
        const float* wg = g.w[e].data();
        const float* wu = u.w[e].data();
        for (int k = 0; k < D; ++k) {
            const float ak = a[k], bk = b[k];
            for (int n = 0; n < I; ++n) {
                acc_g[n] += ak * wg[(size_t)k * I + n];
                acc_u[n] += bk * wu[(size_t)k * I + n];
            }
        }
        for (int blk = 0; blk < I; blk += 128) {
            fwht(&acc_g[blk]);
            fwht(&acc_u[blk]);
            for (int j = 0; j < 128; ++j) {
                const size_t c = (size_t)e * I + blk + j;
                const float gg = std::fmin(acc_g[blk + j] * kHad * h2f(svh_g[c]), limit);
                const float uu = std::fmin(std::fmax(acc_u[blk + j] * kHad * h2f(svh_u[c]), -limit), limit);
                xdv[blk + j] = gg / (1.f + std::exp(-gg)) * uu * h2f(suh_d[c]);
            }
            fwht(&xdv[blk]);
            for (int j = 0; j < 128; ++j) {
                xdv[blk + j] = h2f(f2h(xdv[blk + j] * kHad));
                xd_err = std::max(xd_err, (double)std::fabs(xdv[blk + j] - h2f(got_xd[(size_t)p * I + blk + j])));
                xd_max = std::max(xd_max, (double)std::fabs(xdv[blk + j]));
            }
        }
        std::fill(yv.begin(), yv.end(), 0.f);
        const float* wd = dn.w[e].data();
        for (int k = 0; k < I; ++k) {
            const float xk = xdv[k];
            for (int n = 0; n < D; ++n) yv[n] += xk * wd[(size_t)k * D + n];
        }
        for (int blk = 0; blk < D; blk += 128) {
            fwht(&yv[blk]);
            for (int j = 0; j < 128; ++j) {
                const float yy = yv[blk + j] * kHad * h2f(svh_d[(size_t)e * D + blk + j]);
                ref[(size_t)r * D + blk + j] = std::fma(wts[p], yy, ref[(size_t)r * D + blk + j]);
            }
        }
    }
    double err = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        err = std::max(err, (double)std::fabs(ref[i] - got[i]));
        mx = std::max(mx, (double)std::fabs(ref[i]));
    }

    // timing
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    const int iters = 20;
    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) run();
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));

    const bool ok = !check || err <= 2e-3 * mx + 1e-6 && xd_err <= 2e-2 * xd_max + 1e-6 && std::isfinite(err);
    std::printf("x3gm %-12s R=%d E=%d D=%d I=%d passes %d K2 10 gu [%d,%d) dn [%d,%d) grids gu %d dn %d smem %d/%d: xd "
                "max|err| %.3g (max %.3g), out max|err| %.3g (max %.3g), %.1f us / layer  %s\n",
                en.name, R, E, D, I, np, glo, ghi, dlo, dhi, ggrid, dgrid, gs, ds, xd_err, xd_max, err, mx,
                1000.f * ms / iters, ok ? "PASS" : "FAIL");
    for (void* p : owned) CK(cudaFree(p));
    return ok;
}

// The fused gather against the pair, world 2, this rank 0; the peer's flag and ring slot set by the host.
bool rdmaCheck(int n4) {
    const int world = 2, rank = 0, slots = 4;
    const uint64_t max_bytes = 1 << 20;
    if ((uint64_t)n4 * 16 > max_bytes) return false;
    std::vector<float> h((size_t)n4 * 4), peer((size_t)n4 * 4);
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = (float)(i % 977) * 0.5f - 3.f;
        peer[i] = (float)(i % 311) * -0.25f + 7.f;
    }
    float4* src = (float4*)dev(h);
    char *send_ring, *recv_ring;
    uint64_t* meta;   // sizes[slots], doorbell, sent[slots], flags[slots * world], abort
    CK(cudaHostAlloc(&send_ring, slots * max_bytes, cudaHostAllocMapped));
    CK(cudaHostAlloc(&recv_ring, (size_t)slots * world * max_bytes, cudaHostAllocMapped));
    CK(cudaHostAlloc(&meta, 64 * 8, cudaHostAllocMapped));
    std::memset(meta, 0, 64 * 8);
    uint64_t *sizes = meta, *doorbell = meta + 8, *sent = meta + 16, *flags = meta + 24, *abort_w = meta + 40;
    uint64_t* scal;   // seq, staged
    CK(cudaMalloc(&scal, 16));
    CK(cudaMemset(scal, 0, 16));
    float4 *dst_pair, *dst_fused;
    CK(cudaMalloc(&dst_pair, (size_t)world * n4 * 16));
    CK(cudaMalloc(&dst_fused, (size_t)world * n4 * 16));
    for (int s = 0; s < slots; ++s) {
        std::memcpy(recv_ring + ((size_t)s * world + 1) * max_bytes, peer.data(), (size_t)n4 * 16);
        sent[s] = 1u << 30;            // every slot free
        for (int p = 0; p < world; ++p) flags[s * world + p] = 1u << 30;   // every peer already in
    }
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int per = 256 * 4;
    const int cblocks = std::min<long long>(std::max<long long>(((long long)n4 * world + per - 1) / per, 1), std::min(48, sms));
    const int sblocks = std::min(std::max((n4 + 1023) / 1024, 1), 16);
    uint64_t* seq = scal;
    unsigned* staged = (unsigned*)(scal + 1);
    auto pair = [&] {
        dsv41_rdma_stage<<<sblocks, 512>>>(src, n4, send_ring, sizes, doorbell, sent, seq, slots, max_bytes, nullptr,
                                           abort_w, staged, 1, dst_pair + (size_t)rank * n4, n4, n4, 0);
        dsv41_rdma_collect<<<cblocks, 256>>>(src, dst_pair, n4, recv_ring, flags, seq, rank, world, slots, max_bytes,
                                             nullptr, abort_w, 1, 1, 0);
    };
    auto fused = [&] {
        dsv41_rdma_fused<<<cblocks, 256>>>(src, n4, send_ring, sizes, doorbell, sent, seq, slots, max_bytes, nullptr,
                                           abort_w, staged, dst_fused, recv_ring, flags, rank, world, 0);
    };
    pair();
    CK(cudaDeviceSynchronize());
    const uint64_t db1 = *doorbell, sz1 = sizes[1];
    fused();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const uint64_t db2 = *doorbell, sz2 = sizes[2];
    auto a = host((const float*)dst_pair, (size_t)world * n4 * 4), b = host((const float*)dst_fused, (size_t)world * n4 * 4);
    auto sc = host(scal, 2);
    const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    const bool ring_same = std::memcmp(send_ring + 2 * max_bytes, h.data(), (size_t)n4 * 16) == 0;
    const bool ok = same && ring_same && db1 == 1 && db2 == 2 && sz1 == (uint64_t)n4 * 16 && sz2 == sz1 && sc[0] == 2 &&
                    (sc[1] & 0xffffffffu) == 0 && std::memcmp(a.data(), h.data(), (size_t)n4 * 16) == 0 &&
                    std::memcmp(a.data() + (size_t)n4 * 4, peer.data(), (size_t)n4 * 16) == 0;
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    const int iters = 200;
    float ms_pair = 0, ms_fused = 0;
    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) pair();
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms_pair, t0, t1));
    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fused();
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms_fused, t0, t1));
    const float up = 1000.f * ms_pair / iters, uf = 1000.f * ms_fused / iters;
    std::printf("rdma n4=%d (%d KB) blocks %d: fused == pair bits %s, doorbell %llu/%llu, seq %llu; pair %.2f us, fused %.2f us, "
                "saved %.2f us a hop (x76 = %.1f us a round)  %s\n",
                n4, n4 * 16 / 1024, cblocks, same ? "yes" : "NO", (unsigned long long)db1, (unsigned long long)db2,
                (unsigned long long)sc[0], up, uf, up - uf, 76 * (up - uf), ok ? "PASS" : "FAIL");
    CK(cudaFreeHost(send_ring));
    CK(cudaFreeHost(recv_ring));
    CK(cudaFreeHost(meta));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    int R = 256, E = 33, D = 1024, I = 256;
    const bool check = argc < 6;
    if (argc >= 5) {
        R = std::atoi(argv[1]);
        E = std::atoi(argv[2]);
        D = std::atoi(argv[3]);
        I = std::atoi(argv[4]);
    }
    if (E < 8 || E >= 512 || D % 128 || I % 128 || R < 1) {
        std::fprintf(stderr, "rows experts D I: experts 8-511, D and I multiples of 128\n");
        return 2;
    }
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    bool ok = true;
    const Entry entries[] = {{dsv41_x3gm_gu_w58, dsv41_x3gm_dn_w58, {5, 8}, "{5,8}"},
                             {dsv41_x3gm_gu_w4568, dsv41_x3gm_dn_w4568, {4, 5, 6, 8}, "{4-8}"},
                             {dsv41_x3gm_gu_w4, dsv41_x3gm_dn_w4, {4}, "{4}"},
                             {dsv41_x3gm_gu_w6, dsv41_x3gm_dn_w6, {6}, "{6}"},
                             {dsv41_x3gm_gu_w4, dsv41_x3gm_dn_w4, {4}, "{4}+10", 10},
                             {dsv41_x3gm_gu_w6, dsv41_x3gm_dn_w6, {6}, "{6}+10", 10},
                             {dsv41_x3gm_gu_w4568, dsv41_x3gm_dn_w4568, {6, 8}, "{6,8}+10", 10},
                             {dsv41_x3gm_gu_w58, dsv41_x3gm_dn_w58, {5, 8}, "{5,8}+10", 10},
                             // a routed K2 10 range mid-ids: the set launch's passes on both sides (tt + skip)
                             {dsv41_x3gm_gu_w6, dsv41_x3gm_dn_w6, {6}, "{6}+mid10", 0, -1, true},
                             {dsv41_x3gm_gu_w58, dsv41_x3gm_dn_w58, {5, 8}, "{5,8}+mid10", 0, -1, true},
                             // gate / up's shared expert K2 10, down's K2 6: the w10 launch on gate / up only
                             {dsv41_x3gm_gu_w6, dsv41_x3gm_dn_w6, {6}, "{6}+10gu", 10, 6}};
    for (const auto& en : entries) ok &= x3gmCheck(en, R, E, D, I, sms, check);
    // more than 256 passes (about 290 at 2,048 rows, 129 experts): the count loop's later trips
    if (argc < 5) ok &= x3gmCheck({dsv41_x3gm_gu_w6, dsv41_x3gm_dn_w6, {6}, "{6}+10 trips", 10}, 2048, 129, D, I, sms, check);
    for (int n4 : {1280, 7680, 30720}) ok &= rdmaCheck(n4);   // 20 KB, 120 KB (a 6-row window), 480 KB
    std::printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
