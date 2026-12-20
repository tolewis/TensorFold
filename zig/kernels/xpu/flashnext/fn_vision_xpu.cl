// Qwen4-VL Vision Tower + MRoPE/Splice Xe2 XPU Kernels (BF16 XMX DPAS, 0-spill).

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define UNROLL __attribute__((opencl_unroll_hint))

static inline float bf(ushort u) { return as_float((uint)u << 16); }

static inline ushort to_bf(float x) {
  const uint u = as_uint(x);
  return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline float rbf(float x) { return bf(to_bf(x)); }

static inline float wg_sum(float v, local float *red, int n_sg) {
  v = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < n_sg; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

// ============================================================================
// 1. Xe2 XMX DPAS BF16 GEMM: C[M, N] = A[M, K] * B[N, K]^T + bias[N] + epilogue
//    Grid: (ceil(N / 64), ceil(M / 32), 1), WG = 128 (8 subgroups: 2 in M x 4 in N)
//    K and N must be multiples of 16.
//    epilogue: 0=none, 1=gelu_tanh, 2=gelu_exact, 3=residual_add
// ============================================================================
KERNEL(128) void fn_vis_gemm_dpas(
    global const ushort *A,
    global const ushort *B,
    global const ushort *bias,
    global ushort *C,
    int M, int N, int K,
    int has_bias, int epilogue) {
  local ushort As[32][34];
  local ushort Bs[64][34];

  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int sg_m = sg >> 2;   // 0..1 (16 rows each)
  const int sg_n = sg & 3;    // 0..3 (16 cols each)

  const int m0 = get_group_id(1) * 32;
  const int n0 = get_group_id(0) * 64;

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  const bool vec_ok = ((K & 7) == 0);
  const int ar0 = sg_m * 16;
  const int br0 = sg_n * 16;

  for (int k0 = 0; k0 < K; k0 += 32) {
    const int k_rem = K - k0;
    const int k_steps = (k_rem >= 32) ? 2 : 1;

    if (vec_ok && k_rem >= 32) {
      // Load A[m0..m0+31, k0..k0+31] via uint4 (8 BF16s per load: 32*4 = 128 loads, 1 per thread)
      const int r = lid >> 2;
      const int c4 = lid & 3;
      const int gm = m0 + r;
      uint4 v = (gm < M) ? vload4(0, (global const uint *)(A + (long)gm * K + k0 + c4 * 8)) : (uint4)(0);
      vstore4(v, 0, (local uint *)(&As[r][c4 * 8]));

      // Load B[n0..n0+63, k0..k0+31] via uint4 (64*4 = 256 loads, 2 per thread)
      UNROLL for (int i = 0; i < 2; i++) {
        const int idx = lid + i * 128;
        const int rb = idx >> 2;
        const int cb4 = idx & 3;
        const int gn = n0 + rb;
        uint4 vb = (gn < N) ? vload4(0, (global const uint *)(B + (long)gn * K + k0 + cb4 * 8)) : (uint4)(0);
        vstore4(vb, 0, (local uint *)(&Bs[rb][cb4 * 8]));
      }
    } else {
      // Scalar fallback for tail k_rem < 32 or unaligned K
      UNROLL for (int i = 0; i < 8; i++) {
        const int idx = lid + i * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        const int gm = m0 + r;
        As[r][c] = (gm < M && c < k_rem) ? A[(long)gm * K + k0 + c] : (ushort)0;
      }
      UNROLL for (int i = 0; i < 16; i++) {
        const int idx = lid + i * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        const int gn = n0 + r;
        Bs[r][c] = (gn < N && c < k_rem) ? B[(long)gn * K + k0 + c] : (ushort)0;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    UNROLL for (int ks = 0; ks < 2; ks++) {
      if (ks >= k_steps) break;
      const int ko = ks * 16;
      short8 a0, a1;
      int8 b0;
      UNROLL for (int r = 0; r < 8; r++) {
        a0[r] = (short)As[ar0 + r][ko + lane];
        a1[r] = (short)As[ar0 + 8 + r][ko + lane];
      }
      UNROLL for (int p = 0; p < 8; p++) {
        const ushort lo = Bs[br0 + lane][ko + p * 2];
        const ushort hi = Bs[br0 + lane][ko + p * 2 + 1];
        b0[p] = (int)((uint)lo | ((uint)hi << 16));
      }
      acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, acc0);
      acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b0, acc1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  const int gn = n0 + sg_n * 16 + lane;
  if (gn >= N) return;
  const float bv = has_bias ? bf(bias[gn]) : 0.0f;

  UNROLL for (int r = 0; r < 8; r++) {
    const int gm0 = m0 + sg_m * 16 + r;
    if (gm0 < M) {
      float v = acc0[r] + bv;
      if (epilogue == 1) {
        v = 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
      } else if (epilogue == 2) {
        v = 0.5f * v * (1.0f + erf(v * 0.7071067811865475f));
      } else if (epilogue == 3) {
        v += bf(C[(long)gm0 * N + gn]);
      }
      C[(long)gm0 * N + gn] = to_bf(v);
    }
    const int gm1 = m0 + sg_m * 16 + 8 + r;
    if (gm1 < M) {
      float v = acc1[r] + bv;
      if (epilogue == 1) {
        v = 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
      } else if (epilogue == 2) {
        v = 0.5f * v * (1.0f + erf(v * 0.7071067811865475f));
      } else if (epilogue == 3) {
        v += bf(C[(long)gm1 * N + gn]);
      }
      C[(long)gm1 * N + gn] = to_bf(v);
    }
  }
}

// ============================================================================
// 2. Xe2 XMX DPAS Non-Causal FlashAttention for head_dim = 72 (padded to 80)
//    Q, K, V: [H, N, 72] BF16 -> O: [H, N, 72] BF16
//    Grid: (ceil(N / 32), H, 1), WG = 64 (4 subgroups, 8 Q rows each)
// ============================================================================
KERNEL(64) void fn_vis_flash_attn_dpas(
    global const ushort *Q,
    global const ushort *K,
    global const ushort *V,
    global ushort *O,
    int N, int H) {
  local ushort Qs[32][80];
  local ushort Ks[32][80];
  local ushort Vs[32][80];

  const int lid = get_local_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int h = get_group_id(1);
  const int q0 = get_group_id(0) * 32 + sg * 8;
  const int q_wg0 = get_group_id(0) * 32;
  const float scale = 0.11785113019775793f; // 1 / sqrt(72)

  // Load Q[h, q_wg0..q_wg0+31, 0..71] into SLM using vectorized uint4 loads (9 vecs per row)
  const long q_base = (long)h * N * 72;
  for (int idx = lid; idx < 32 * 10; idx += 64) {
    const int qr = idx / 10;
    const int qc = idx % 10;
    const int gq = q_wg0 + qr;
    uint4 vq = (gq < N && qc < 9) ? vload4(0, (global const uint *)(Q + q_base + (long)gq * 72 + qc * 8)) : (uint4)(0);
    vstore4(vq, 0, (local uint *)(&Qs[qr][qc * 8]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float row_m[8];
  float row_l[8];
  float8 out_reg[5];
  UNROLL for (int r = 0; r < 8; r++) {
    row_m[r] = -1e30f;
    row_l[r] = 0.0f;
  }
  UNROLL for (int c = 0; c < 5; c++) out_reg[c] = (float8)(0.0f);

  for (int k0 = 0; k0 < N; k0 += 32) {
    // Load K[h, k0..k0+31, 0..71] and V[h, k0..k0+31, 0..71] into SLM using uint4
    for (int idx = lid; idx < 32 * 10; idx += 64) {
      const int kr = idx / 10;
      const int kc = idx % 10;
      const int gk = k0 + kr;
      if (gk < N && kc < 9) {
        vstore4(vload4(0, (global const uint *)(K + q_base + (long)gk * 72 + kc * 8)), 0, (local uint *)(&Ks[kr][kc * 8]));
        vstore4(vload4(0, (global const uint *)(V + q_base + (long)gk * 72 + kc * 8)), 0, (local uint *)(&Vs[kr][kc * 8]));
      } else {
        vstore4((uint4)(0), 0, (local uint *)(&Ks[kr][kc * 8]));
        vstore4((uint4)(0), 0, (local uint *)(&Vs[kr][kc * 8]));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Run 2x k16 DPAS sub-tiles per KV tile (halving barrier count)
    for (int kt = 0; kt < 2; kt++) {
      const int k_sub = k0 + kt * 16;
      if (k_sub >= N) break;
      const int k_slm = kt * 16;

      // S = Q * K^T (8x16)
      float8 s_acc = (float8)(0.0f);
      UNROLL for (int c = 0; c < 5; c++) {
        short8 q_c;
        const int d = c * 16 + lane;
        UNROLL for (int r = 0; r < 8; r++) {
          q_c[r] = (short)Qs[sg * 8 + r][d];
        }
        int8 k_b;
        UNROLL for (int p = 0; p < 8; p++) {
          const ushort lo = Ks[k_slm + lane][c * 16 + p * 2];
          const ushort hi = Ks[k_slm + lane][c * 16 + p * 2 + 1];
          k_b[p] = (int)((uint)lo | ((uint)hi << 16));
        }
        s_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(q_c, k_b, s_acc);
      }

      // Online softmax per row
      short8 p_reg;
      const int gk_lane = k_sub + lane;
      UNROLL for (int r = 0; r < 8; r++) {
        float s_val = (gk_lane < N) ? (s_acc[r] * scale) : -1e30f;
        float m_cur = sub_group_reduce_max(s_val);
        float m_new = fmax(row_m[r], m_cur);
        float alpha = exp(row_m[r] - m_new);
        float p_val = (gk_lane < N) ? exp(s_val - m_new) : 0.0f;
        float l_cur = sub_group_reduce_add(p_val);
        row_l[r] = row_l[r] * alpha + l_cur;
        row_m[r] = m_new;
        UNROLL for (int c = 0; c < 5; c++) out_reg[c][r] *= alpha;
        p_reg[r] = (short)to_bf(p_val);
      }

      // O += P * V
      UNROLL for (int c = 0; c < 5; c++) {
        int8 v_b;
        UNROLL for (int p = 0; p < 8; p++) {
          const ushort lo = Vs[k_slm + p * 2][c * 16 + lane];
          const ushort hi = Vs[k_slm + p * 2 + 1][c * 16 + lane];
          v_b[p] = (int)((uint)lo | ((uint)hi << 16));
        }
        out_reg[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p_reg, v_b, out_reg[c]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Normalize and store O[qr, h, 0..71] in token-major [N, 1152]
  UNROLL for (int r = 0; r < 8; r++) {
    const int qr = q0 + r;
    if (qr >= N) break;
    const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
    UNROLL for (int c = 0; c < 5; c++) {
      const int d = c * 16 + lane;
      if (d < 72) {
        O[(long)qr * 1152 + (long)h * 72 + d] = to_bf(out_reg[c][r] * inv_l);
      }
    }
  }
}

// ============================================================================
// 3. Bilinear PosEmbed Add in 2x2 merge-block order
//    pos_embed: [2304, 1152] (48x48 grid), h: [N, 1152]
//    Grid: (N, ceil(1152 / 256)), WG = 256
// ============================================================================
KERNEL(256) void fn_vis_pos_embed(
    global ushort *h,
    global const ushort *pos_embed,
    int gh, int gw, int dim) {
  const int p = get_group_id(0);
  const int d = get_group_id(1) * 256 + get_local_id(0);
  if (d >= dim) return;

  // Map merge-block index p -> (r, c)
  const int gw2 = gw >> 1;
  const int blk = p >> 2;
  const int sub = p & 3;
  const int br = blk / gw2;
  const int bc = blk % gw2;
  const int r = (br << 1) + (sub >> 1);
  const int c = (bc << 1) + (sub & 1);

  const float h_idx = (gh > 1) ? ((float)r * 47.0f / (float)(gh - 1)) : 0.0f;
  const float w_idx = (gw > 1) ? ((float)c * 47.0f / (float)(gw - 1)) : 0.0f;
  const int h0 = (int)floor(h_idx);
  const int w0 = (int)floor(w_idx);
  const int h1 = min(h0 + 1, 47);
  const int w1 = min(w0 + 1, 47);
  const float dh = h_idx - (float)h0;
  const float dw = w_idx - (float)w0;

  const float v00 = bf(pos_embed[(long)(h0 * 48 + w0) * dim + d]);
  const float v01 = bf(pos_embed[(long)(h0 * 48 + w1) * dim + d]);
  const float v10 = bf(pos_embed[(long)(h1 * 48 + w0) * dim + d]);
  const float v11 = bf(pos_embed[(long)(h1 * 48 + w1) * dim + d]);

  const float interp = (v00 * (1.0f - dh) + v10 * dh) * (1.0f - dw) +
                       (v01 * (1.0f - dh) + v11 * dh) * dw;

  const long idx = (long)p * dim + d;
  h[idx] = to_bf(bf(h[idx]) + interp);
}

// ============================================================================
// 4. Fused FP32 LayerNorm -> BF16 (eps = 1e-6)
//    Grid: (N, 1, 1), WG = 256
// ============================================================================
KERNEL(256) void fn_vis_layernorm(
    global const ushort *x,
    global const ushort *w,
    global const ushort *b,
    global ushort *out,
    int dim, float eps) {
  local float red[16];
  const int r = get_group_id(0);
  const int lid = get_local_id(0);
  const long base = (long)r * dim;

  float sum = 0.0f;
  for (int d = lid; d < dim; d += 256) {
    sum += bf(x[base + d]);
  }
  const float mean = wg_sum(sum, red, 16) / (float)dim;

  float var_sum = 0.0f;
  for (int d = lid; d < dim; d += 256) {
    const float diff = bf(x[base + d]) - mean;
    var_sum += diff * diff;
  }
  const float rstd = rsqrt(wg_sum(var_sum, red, 16) / (float)dim + eps);

  for (int d = lid; d < dim; d += 256) {
    const float xn = (bf(x[base + d]) - mean) * rstd;
    out[base + d] = to_bf(xn * bf(w[d]) + bf(b[d]));
  }
}

// ============================================================================
// 5. QKV Unpack + 2D RoPE: [N, 3456] -> head-major Q, K, V [16, N, 72]
//    Grid: (N, 16, 1), WG = 72 -> use WG = 128 (d < 72 active)
// ============================================================================
KERNEL(128) void fn_vis_qkv_rope2d(
    global const ushort *qkv,
    global ushort *Q,
    global ushort *K,
    global ushort *V,
    int N, int gw) {
  const int p = get_group_id(0);
  const int h = get_group_id(1);
  const int d = get_local_id(0);
  if (d >= 72) return;

  const int H = 16;
  const int D = 72;
  const long src_base = (long)p * (3 * H * D);
  const long dst_idx = ((long)h * N + p) * D + d;

  // V is not rotated
  V[dst_idx] = qkv[src_base + 2 * H * D + h * D + d];

  // 2D RoPE for Q and K
  const int gw2 = gw >> 1;
  const int blk = p >> 2;
  const int sub = p & 3;
  const int r = ((blk / gw2) << 1) + (sub >> 1);
  const int c = ((blk % gw2) << 1) + (sub & 1);

  // half = 36: first 18 dims use r, next 18 dims use c (repeated in second half 36..71)
  const int d_mod = d % 36;
  const int coord = (d_mod < 18) ? r : c;
  const int freq_idx = d_mod % 18;
  const float inv_freq = native_powr(10000.0f, -(float)(2 * freq_idx) / 36.0f);
  const float ang = (float)coord * inv_freq;
  const float cs = cos(ang);
  const float sn = sin(ang);
  const int partner = (d < 36) ? (d + 36) : (d - 36);

  const float q0 = bf(qkv[src_base + h * D + d]);
  const float q1 = bf(qkv[src_base + h * D + partner]);
  const float q_out = (d < 36) ? (q0 * cs - q1 * sn) : (q1 * sn + q0 * cs);
  Q[dst_idx] = to_bf(q_out);

  const float k0 = bf(qkv[src_base + H * D + h * D + d]);
  const float k1 = bf(qkv[src_base + H * D + h * D + partner]);
  const float k_out = (d < 36) ? (k0 * cs - k1 * sn) : (k1 * sn + k0 * cs);
  K[dst_idx] = to_bf(k_out);
}

// ============================================================================
// 6. Vision Feature Splice into 4-stream HC hidden [rows, 8192]
//    Grid: (rows, 8, 1), WG = 256 (8 * 256 = 2048)
// ============================================================================
KERNEL(256) void fn_vis_splice(
    global ushort *hidden,
    global const ushort *vis_feats,
    global const int *src_idx,
    int pos0, int wide, int dim, int n_prompt) {
  const int r = get_group_id(0);
  if (pos0 + r >= n_prompt) return;
  const int s = src_idx[pos0 + r];
  if (s < 0) return;

  const int d = get_group_id(1) * 256 + get_local_id(0);
  if (d >= dim) return;

  const ushort val = vis_feats[(long)s * dim + d];
  const long row_base = (long)r * wide;
  hidden[row_base + 0 * dim + d] = val;
  hidden[row_base + 1 * dim + d] = val;
  hidden[row_base + 2 * dim + d] = val;
  hidden[row_base + 3 * dim + d] = val;
}

// ============================================================================
// 7. MRoPE Attention Prep + Indexer Pool (interleaved axis = d % 3 for [11, 11, 10])
// ============================================================================
#define IKC_MASK 16383

static inline int partner_dim(int d, int half_d) { return d < half_d ? d + half_d : d - half_d; }

static inline float apply_mrope(float xn, float xpn, int d, int half_d, int pos_t, int pos_h, int pos_w,
                                global const float *INV) {
  if (d >= 2 * half_d) return xn;
  const int ld = d < half_d ? d : d - half_d;
  const int axis = ld % 3;
  const int pos = (axis == 0) ? pos_t : ((axis == 1) ? pos_h : pos_w);
  const float ang = (float)pos * INV[ld];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

static inline char q8(float x, float inv) {
  const float q = rint(x * inv);
  return (char)clamp((int)q, -127, 127);
}
static inline float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
static inline float q8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 0.0f; }

KERNEL(256) void fn_attn_prep_mrope(
    global const ushort *P, int pos0,
    global const int *rope_pos, int rope_delta, int n_prompt,
    global const float *QW, global const float *KW, global const float *IW, global const float *INV,
    global ushort *Q, global char *KC, global float *KS, global char *VC, global float *VS,
    global ushort *IQ, global ushort *IKC, float eps, int PW, int NQ, int NKV) {
  local float red[16];
  local float red_v[16];
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos = pos0 + r;
  const long row = (long)r * PW;
  if (head >= NQ + NKV + NI) {
    if (d < IHD) IKC[(long)(pos & IKC_MASK) * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
    return;
  }
  const bool index = head >= NQ + NKV;
  const int width = index ? IHD : HD;
  const bool live = d < width;
  const long src = row + (head < NQ ? head * 2 * HD
                                    : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                       : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
  global const float *w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
  const float x = live ? bf(P[src + d]) : 0.0f;
  const float tot = wg_sum(x * x, red, 16);
  const float rinv = rsqrt(tot / (float)width + eps);
  if (!live) return;

  const int pos_t = (pos < n_prompt) ? rope_pos[pos] : (pos + rope_delta);
  const int pos_h = (pos < n_prompt) ? rope_pos[n_prompt + pos] : (pos + rope_delta);
  const int pos_w = (pos < n_prompt) ? rope_pos[2 * n_prompt + pos] : (pos + rope_delta);

  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * w[d]);
  const float xpn = rbf((bf(P[src + p]) * rinv) * w[p]);
  const float out = rbf(apply_mrope(xn, xpn, d, HALF, pos_t, pos_h, pos_w, INV));
  if (head < NQ) {
    Q[((long)r * NQ + head) * HD + d] = to_bf(out);
  } else if (!index) {
    const int hk = head - NQ;
    const float v = bf(P[row + NQ * 2 * HD + NKV * HD + hk * HD + d]);
    const float ka = sub_group_reduce_max(fabs(out));
    const float va = sub_group_reduce_max(fabs(v));
    if (get_sub_group_local_id() == 0) {
      red[get_sub_group_id()] = ka;
      red_v[get_sub_group_id()] = va;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float k_amax = 0.0f, v_amax = 0.0f;
    for (int i = 0; i < 16; i++) {
      k_amax = fmax(k_amax, red[i]);
      v_amax = fmax(v_amax, red_v[i]);
    }
    const long at = (long)pos * NKV + hk;
    KC[at * HD + d] = q8(out, q8_inv(k_amax));
    VC[at * HD + d] = q8(v, q8_inv(v_amax));
    if (d == 0) {
      KS[at] = q8_scale(k_amax);
      VS[at] = q8_scale(v_amax);
    }
  } else {
    IQ[((long)r * NI + (head - NQ - NKV)) * IHD + d] = to_bf(out);
  }
}

KERNEL(128) void fn_idx_pool_mrope(
    global const ushort *IKC, global char *POOLED, global float *PS, int pos0,
    global const int *rope_pos, int rope_delta, int n_prompt,
    global const float *W, global const float *INV, float eps, int R) {
  local float red[8];
  local float xs[128];
  const int DI = 128, HALF = 32, RATIO = 4;
  const int b = pos0 / RATIO + get_group_id(0), d = get_local_id(0);
  if (RATIO * b + RATIO > pos0 + R) return;
  const long first = (long)((RATIO * b) & IKC_MASK);
  float acc = bf(IKC[first * DI + d]);
  for (int k = 1; k < RATIO; k++) acc += bf(IKC[(first + k) * DI + d]);
  const float x = rbf(acc * 0.25f);
  xs[d] = x;
  const float tot = wg_sum(x * x, red, 8);
  const float rinv = rsqrt(tot / (float)DI + eps);

  const int pos = RATIO * b;
  const int pos_t = (pos < n_prompt) ? rope_pos[pos] : (pos + rope_delta);
  const int pos_h = (pos < n_prompt) ? rope_pos[n_prompt + pos] : (pos + rope_delta);
  const int pos_w = (pos < n_prompt) ? rope_pos[2 * n_prompt + pos] : (pos + rope_delta);

  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * W[d]);
  const float xpn = rbf((xs[p] * rinv) * W[p]);
  const float out = rbf(apply_mrope(xn, xpn, d, HALF, pos_t, pos_h, pos_w, INV));

  float amax = sub_group_reduce_max(fabs(out));
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax = 0.0f;
  for (int i = 0; i < 8; i++) amax = fmax(amax, red[i]);

  POOLED[(long)b * DI + d] = q8(out, q8_inv(amax));
  if (d == 0) PS[b] = q8_scale(amax);
}
