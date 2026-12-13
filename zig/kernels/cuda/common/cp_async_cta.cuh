// Hoisted non-uniform CTA shared-memory address helpers for cp.async L2::cache_hint on SM90+/SM120.
// CUDA 13.3 ptxas mis-encodes `LDGSTS [R+UR0+imm], desc[UR1]` (odd uniform descriptor -> 715 illegal instruction)
// when `smem(dst)` or a dynamic stage offset folds a uniform register (`SR_CgaCtaId` or `s * STAGE`) into a cached-hint copy.
// Masking with `0xfffffff0` (every cp16 address is 16-byte aligned) preserves bits 24..31 (`SR_CgaCtaId` required by
// cluster kernels!) while preventing ptxas from folding uniform registers into `[R+UR+imm]` with 0 reg bloat.
#pragma once

#include <stdint.h>

namespace tf_common {

#if defined(__CUDACC__) || defined(__CUDA__)

__device__ __forceinline__ uint64_t l2_evict_policy(bool evict_first) {
    uint64_t policy = 0;
#if __CUDA_ARCH__ >= 800
    if (evict_first) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    else asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
#else
    (void)evict_first;
#endif
    return policy;
}

__device__ __forceinline__ uint32_t smem_cta_nu(uint32_t sd) {
    asm volatile("and.b32 %0, %0, 0xfffffff0;" : "+r"(sd));
    return sd;
}

__device__ __forceinline__ uint32_t smem_cta_add(uint32_t base_r, uint32_t off) {
    uint32_t out;
    asm volatile("add.u32 %0, %1, %2;\n"
                 "and.b32 %0, %0, 0xfffffff0;"
                 : "=r"(out)
                 : "r"(base_r), "r"(off));
    return out;
}

__device__ __forceinline__ void cp16_cg_hint_sd(uint32_t sd, const void* src, uint64_t policy) {
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                 ::"r"(sd), "l"(src), "l"(policy));
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 ::"r"(sd), "l"(src), "l"(policy));
#endif
}

#endif

} // namespace tf_common
