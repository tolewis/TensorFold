// Hoisted non-uniform CTA shared-memory address helpers for cp.async L2::cache_hint on SM90+/SM120.
// CUDA 13.3 ptxas mis-encodes `LDGSTS [R+UR0+imm], desc[UR1]` (odd uniform descriptor -> 715 illegal instruction)
// when `smem(dst)` folds a uniform `SR_CgaCtaId` register into a cached-hint copy. Computing `smem_cta_nu(smem(base + tid * 16))`
// once per thread strips bits 24..31 into a plain R register so unrolled copies emit `[R+imm], desc[UR4]` with 0 reg bloat.
#pragma once

#include <stdint.h>

namespace tf_common {

#if defined(__CUDACC__) || defined(__CUDA__)

__device__ __forceinline__ uint32_t smem_cta_nu(uint32_t sd) {
    asm volatile("and.b32 %0, %0, 0x00ffffff;" : "+r"(sd));
    return sd;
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
