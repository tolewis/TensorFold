// attn_chunks<2, false, false, PAGED, true> (a decode round's few rows on FP8 E4M3 caches) with its codes in flight:
// each tile's key and value rows go out by cp.async STAGES - 1 tiles ahead as raw codes and scales, and a warp a key
// row unpacks them into one bf16 tile (keys, then values) as kv8_tile does. Every product, sum and store after that is
// attn_chunks': the same partials, bit for bit. Included by flashnext_attn.cu after attn_chunks; dynamic shared memory
// within attn_chunks<2>'s (the host's chunk size is unchanged).
#pragma once

namespace fn_attn_fp8 {
constexpr int NT = 128;                                // threads a block (the kernels' launch bound)
constexpr int KW = 512;                                // keys a window's ids hold: a chunk of CH <= KW is one window
constexpr int STAGES = 3;                              // tiles of codes a block holds: two in flight while one unpacks
constexpr int CODES = TK * HD;                         // a tile's key (or value) codes, a byte each
constexpr int STAGE_BYTES = 2 * CODES + 2 * TK * 4;    // key codes, value codes, key scales, value scales
constexpr int ROW_BYTES = (HD + 8) * 2;                // a bf16 tile row, padded as attn_chunks'
static_assert((QR + TK) * ROW_BYTES + STAGES * STAGE_BYTES + QR * (TK + 8) * 2 <= (QR + 2 * 2 * TK) * ROW_BYTES + QR * (TK + 8) * 2,
              "within attn_chunks<2>'s dynamic shared memory");
static_assert(TK * (HD / 16) % NT == 0 && 2 * TK <= NT && TK % 4 == 0, "whole copies and rows a thread");
}  // namespace fn_attn_fp8

template <bool PAGED>
__device__ __forceinline__ void attn_chunks_fp8_ahead(const __nv_bfloat16* Q, const uint8_t* KC,
                                                      const uint8_t* VC, const int* POS0,
                                                      float* PO, float* PM, float* PL,
                                                      const int* IDS, const int* NKR,
                                                      const int* SPR, int H, int HK, int G, int CH, int NCH,
                                                      float SCALE, int IDW, int QSA, Pg pg = {}) {
    using namespace fn_attn_fp8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);                      // [QR] the row's query heads
    Row* tb = qs + QR;                                               // [TK] the tile's keys, then its values
    unsigned char* raw = reinterpret_cast<unsigned char*>(tb + TK);  // [STAGES] codes and scales
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(raw + STAGES * STAGE_BYTES);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ int key_ids[KW];
    __shared__ long long key_at[PAGED ? KW : 1];
    const int r = blockIdx.x, hk = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    if (c * CH >= n) return;
    const int start = c * CH;
    const bool upper = G > 8;  // query rows 8 to 15 hold heads; else they are zeros whose sums are never stored
    for (int e = threadIdx.x; e < QR * HD / 8; e += NT) {  // joins the first tile's copies
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    const long long row_bytes = kv8_row_bytes(HK);
    // window tile it's codes and scales into stage it % STAGES: half a warp a key row, 16 bytes a copy; a missing key
    // copies nothing (unpack writes its zeros)
    auto issue = [&](int it) {
        unsigned char* st = raw + (it % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < TK * (HD / 16) / NT; ++i) {
            const int k = (threadIdx.x >> 4) + (NT / 16) * i, piece = 16 * (threadIdx.x & 15);
            const int key = key_ids[it * TK + k];
            if (key < 0) continue;
            const long long at = (PAGED ? key_at[it * TK + k] : static_cast<long long>(key) * row_bytes) + hk * HD + piece;
            qmm_frag::cp16(st + k * HD + piece, KC + at);
            qmm_frag::cp16(st + CODES + k * HD + piece, VC + at);
        }
        if (threadIdx.x < 2 * TK) {
            const int k = threadIdx.x % TK, key = key_ids[it * TK + k];
            if (key >= 0) {
                const long long at = (PAGED ? key_at[it * TK + k] : static_cast<long long>(key) * row_bytes) + HK * HD + hk * 4;
                qmm_frag::cp4(st + 2 * CODES + 4 * threadIdx.x, (threadIdx.x < TK ? KC : VC) + at);
            }
        }
    };
    // window tile it's keys (or values) into tb: a warp a key row, 8 codes a lane, each code times its row's scale
    // rounded once, as kv8_tile; a missing key's row is zeros
    auto unpack = [&](int it, bool values) {
        const unsigned char* codes = raw + (it % STAGES) * STAGE_BYTES + (values ? CODES : 0);
        const float* scales = reinterpret_cast<const float*>(raw + (it % STAGES) * STAGE_BYTES + 2 * CODES) + (values ? TK : 0);
#pragma unroll 2
        for (int i = 0; i < TK / 4; ++i) {
            const int k = warp + 4 * i;
            uint32_t w[4] = {};
            if (key_ids[it * TK + k] >= 0) {
                const uint2 q = *reinterpret_cast<const uint2*>(codes + k * HD + 8 * lane);
                const float sc = scales[k];
                const uint32_t cw[2] = {q.x, q.y};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(cw[j / 2] >> (16 * (j % 2))), __NV_E4M3);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(f.x, sc), __fmul_rn(f.y, sc));
                    w[j] = *reinterpret_cast<const uint32_t*>(&b);
                }
            }
            *reinterpret_cast<uint4*>(&tb[k][8 * lane]) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    };
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[8][4] = {};
    const int tiles = min(n - start, CH);
    for (int w0 = 0; w0 < tiles; w0 += KW) {
        const int nt = (min(tiles - w0, KW) + TK - 1) / TK;
        // the window's key ids (a key past the row's keys is missing, as attn_chunks' load), then its first copies
        for (int i = threadIdx.x; i < nt * TK; i += NT) {
            const int ki = start + w0 + i;
            const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
            key_ids[i] = key;
            if constexpr (PAGED) key_at[i] = page_row_bytes(pg, max(key, 0), pg.ptok, row_bytes);
        }
        __syncthreads();
        issue(0);
        qmm_frag::commit();
        if (nt > 1) issue(1);
        qmm_frag::commit();
        for (int it = 0; it < nt; ++it) {
            qmm_frag::wait<STAGES - 2>();
            __syncthreads();  // tile it's codes are in; every thread is done with the last tile (and its stage)
            if (it + STAGES - 1 < nt) issue(it + STAGES - 1);
            qmm_frag::commit();
            unpack(it, false);
            __syncthreads();
            const int* keys = key_ids + it * TK;
            constexpr int JT = TK / 32;  // a warp's 8-key tiles
            float s[JT][4] = {};
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int jt = 0; jt < JT; ++jt) {
                    uint32_t b[4];  // two k16 steps of the tile's 8 keys
                    qmm_frag::ldmatrix4(b, &tb[warp * 8 * JT + jt * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
                    qmm_frag::mma(s[jt], a0, b[0], b[1]);
                    qmm_frag::mma(s[jt], a1, b[2], b[3]);
                }
            }
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int jt = 0; jt < JT; ++jt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const bool valid = keys[warp * 8 * JT + jt * 8 + 2 * t + (e & 1)] >= 0;
                    s[jt][e] = valid ? __fmul_rn(s[jt][e], SCALE) : -INFINITY;
                    tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[jt][e]);
                }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();  // the tile maxima are in; every warp has read the keys: the values take their place
            unpack(it, true);
            float next_m[2], alpha[2], rows[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows[h] = 0.0f;
            }
#pragma unroll
            for (int jt = 0; jt < JT; ++jt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int h = e >> 1;
                    const bool skip = s[jt][e] == -INFINITY || (h == 1 && !upper);
                    const float p = skip ? 0.0f : tf_exp(__fsub_rn(s[jt][e], next_m[h]));
                    rows[h] = __fadd_rn(rows[h], p);
                    ps[g + 8 * h][warp * 8 * JT + jt * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
                }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                if (t == 0) red_l[warp][g + 8 * h] = rows[h];
            }
            __syncthreads();  // the values, probabilities and row sums are in
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
            for (int ks = 0; ks < TK / 16; ++ks) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int q = 0; q < 8; q += 2) {
                    uint32_t b[4];  // two 8-column tiles of the values, transposed into the B layout
                    ldmatrix4t(b, &tb[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                    qmm_frag::mma(o[q], a, b[0], b[1]);
                    qmm_frag::mma(o[q + 1], a, b[2], b[3]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // the chunk's partials for fn_attn_merge
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float2 v = make_float2(o[q][2 * h], o[q][2 * h + 1]);
            *reinterpret_cast<float2*>(PO + base * HD + warp * 64 + q * 8 + 2 * t) = v;
        }
        if (warp == 0 && t == 0) {
            PM[base] = m[h];
            PL[base] = l[h];
        }
    }
}

namespace fn_attn_fp8 {
// WP4-P4 packed-8-bit-V fused prefill tile (TF_FLASHNEXT_ATTN_V8=1):
//   qs[QR][HD+8] (8448 B) + v_codes[TK][HD+16] (8704 B) + ps[QR][TK+8] (1280 B) + v_sc[TK] (128 B) = 18560 B dynamic.
//   With <= 896 B static SMEM, total SMEM <= 19456 B/CTA -> 4 CTAs/SM on sm_120 (vs 3 CTAs/SM for 26624 B oneSmem).
constexpr int V8_STD = HD + 16;  // 272 B/row: 16-byte aligned for cp16 and +4-bank stride per row (0 bank conflicts)
constexpr int V8_SMEM = QR * ROW_BYTES + TK * V8_STD + QR * (TK + 8) * 2 + TK * 4;
static_assert(V8_SMEM == 18560, "WP4-P4 packed-V dynamic SMEM matches cuda_glue_fp8.v8Smem()");

// Unpack two E4M3 codes (lo byte -> lo bf16, hi byte -> hi bf16). Every finite E4M3 value is exact in bf16.
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(uint16_t u) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}
}  // namespace fn_attn_fp8

// WP4-P4 fused FP8 prefill attention with 8-bit packed V in SMEM overlapped via cp.async against direct __ldg Q@K^T.
// Preserves reverse causal CTA scheduling (r = gridDim.x - 1 - blockIdx.x) and chunk-order merge semantics.
template <bool PAGED>
__device__ __forceinline__ void attn_fused_fp8_v8_body(const __nv_bfloat16* Q, const uint8_t* KC,
                                                       const uint8_t* VC, const int* POS0, float* PO,
                                                       const int* IDS, const int* NKR, const int* SPR,
                                                       int H, int HK, int G, int CH, float SCALE, int IDW, int QSA,
                                                       Pg pg = {}) {
    using namespace fn_attn_fp8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);
    uint8_t* v_codes = reinterpret_cast<uint8_t*>(qs + QR);
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(v_codes + TK * V8_STD);
    float* v_sc = reinterpret_cast<float*>(ps + QR);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ int key_ids[TK];
    __shared__ long long key_at[PAGED ? TK : 1];
    const int r = gridDim.x - 1 - blockIdx.x, hk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    if (n <= 0) return;
    const int c_end = (n + CH - 1) / CH;
    const long long row_bytes = kv8_row_bytes(HK);
    for (int e = threadIdx.x; e < QR * HD / 8; e += NT) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[8][4] = {};
    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[8][4] = {};
        const int tiles = min(n - start, CH);
        for (int t0 = 0; t0 < tiles; t0 += TK) {
            if (threadIdx.x < TK) {
                const int ki = start + t0 + threadIdx.x;
                const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
                key_ids[threadIdx.x] = key;
                if constexpr (PAGED) key_at[threadIdx.x] = page_row_bytes(pg, max(key, 0), pg.ptok, row_bytes);
            }
            __syncthreads();
            // Stage 8-bit packed V codes and scales via cp.async while warps execute Q @ K^T from __ldg.
            for (int e = threadIdx.x; e < TK * (HD / 16); e += NT) {
                const int k = e / (HD / 16), v = e % (HD / 16), key = key_ids[k];
                const long long at = (PAGED ? key_at[k] : static_cast<long long>(max(key, 0)) * row_bytes) + hk * HD + 16 * v;
                qmm_frag::cp16z(v_codes + k * V8_STD + 16 * v, VC + at, key >= 0);
            }
            if (threadIdx.x < TK) {
                const int key = key_ids[threadIdx.x];
                if (key >= 0) {
                    const long long at = (PAGED ? key_at[threadIdx.x] : static_cast<long long>(key) * row_bytes) + HK * HD + hk * 4;
                    qmm_frag::cp4(reinterpret_cast<unsigned char*>(v_sc + threadIdx.x), VC + at);
                } else {
                    v_sc[threadIdx.x] = 0.0f;
                }
            }
            qmm_frag::commit();

            // Q @ K^T: each warp owns 8 keys (warp*8 + g); k_scale folded once after MMA via warp shuffle.
            const int my_k = key_ids[warp * 8 + g];
            const long long k_base = my_k >= 0 ? (PAGED ? key_at[warp * 8 + g] : static_cast<long long>(my_k) * row_bytes) : 0;
            const uint8_t* krow = my_k >= 0 ? (KC + k_base + hk * HD) : nullptr;
            const float ksc = my_k >= 0 ? __ldg(reinterpret_cast<const float*>(KC + k_base + HK * HD + hk * 4)) : 0.0f;
            float s[4] = {};
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (krow) {
                    b0 = fp8x2_to_bf16x2_u32(__ldg(reinterpret_cast<const uint16_t*>(krow + ks * 16 + 2 * t)));
                    b1 = fp8x2_to_bf16x2_u32(__ldg(reinterpret_cast<const uint16_t*>(krow + ks * 16 + 2 * t + 8)));
                    b2 = fp8x2_to_bf16x2_u32(__ldg(reinterpret_cast<const uint16_t*>(krow + ks * 16 + 16 + 2 * t)));
                    b3 = fp8x2_to_bf16x2_u32(__ldg(reinterpret_cast<const uint16_t*>(krow + ks * 16 + 16 + 2 * t + 8)));
                }
                qmm_frag::mma(s, a0, b0, b1);
                qmm_frag::mma(s, a1, b2, b3);
            }
            const float ksc0 = __shfl_sync(0xffffffffu, ksc, (2 * t) * 4);
            const float ksc1 = __shfl_sync(0xffffffffu, ksc, (2 * t + 1) * 4);
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = key_ids[warp * 8 + 2 * t + (e & 1)] >= 0;
                const float sc_e = (e & 1) ? ksc1 : ksc0;
                s[e] = valid ? __fmul_rn(s[e], __fmul_rn(SCALE, sc_e)) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();  // red_m, v_codes, and v_sc are all ready

            float next_m[2], alpha[2], rows[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rows[h] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int k_idx = warp * 8 + 2 * t + (e & 1);
                const float p = s[e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[e], next_m[h]));
                rows[h] = __fadd_rn(rows[h], p);
                // Absorb v_scale into ps so P @ V performs zero per-element scale multiplies.
                ps[g + 8 * h][k_idx] = __float2bfloat16_rn(__fmul_rn(p, v_sc[k_idx]));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                if (t == 0) red_l[warp][g + 8 * h] = rows[h];
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
            for (int ks = 0; ks < TK / 16; ++ks) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
                const int k0 = ks * 16 + 2 * t;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int col = warp * 64 + q * 8 + g;
                    const uint16_t u0 = static_cast<uint16_t>(v_codes[k0 * V8_STD + col]) |
                                        (static_cast<uint16_t>(v_codes[(k0 + 1) * V8_STD + col]) << 8);
                    const uint16_t u1 = static_cast<uint16_t>(v_codes[(k0 + 8) * V8_STD + col]) |
                                        (static_cast<uint16_t>(v_codes[(k0 + 9) * V8_STD + col]) << 8);
                    qmm_frag::mma(o[q], a, fp8x2_to_bf16x2_u32(u0), fp8x2_to_bf16x2_u32(u1));
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e) oo[q][2 * h + e] = __fmaf_rn(o[q][2 * h + e], bb, __fmul_rn(oo[q][2 * h + e], a));
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }
    __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long row = (static_cast<long long>(r) * H + hk * G + i) * HD;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                OUT[row + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][2 * h + e], ll[h]));
    }
}
