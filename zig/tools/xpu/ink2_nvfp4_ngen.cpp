// nGEN generator of Inkling 2 Mini's NVFP4 decode kernels (XPU_NVFP4_FAST=3): one kernel a zebin, because the nGEN ELF
// writer emits one kernel a file. `gu` writes tf_ink2_nvfp4_gu_ngen, `down` tf_ink2_nvfp4_down_ngen (one row);
// `gu_mr` and `down_mr` write tf_ink2_nvfp4_gu_ngen_mr and tf_ink2_nvfp4_down_ngen_mr (2 to 8 rows, XPU_NVFP4_MR=1).
// `dense_nvfp4` writes tf_ink2_dense_nvfp4_ngen, DFlash 2's NVFP4 dense projections (WP-4A, TF_DFLASH2_Q4=1).
#include <cstdio>
#include <cstring>
#include <fstream>

#include "ink2_dense_nvfp4_ngen.hpp"
#include "ink2_nvfp4_ngen.hpp"
#include "ink2_nvfp4_ngen_mr.hpp"

using namespace ink2;

int main(int argc, char **argv) {
    const char *which = argc == 3 ? argv[1] : "";
    const bool gu = std::strcmp(which, "gu") == 0, down = std::strcmp(which, "down") == 0;
    const bool gu_mr = std::strcmp(which, "gu_mr") == 0, down_mr = std::strcmp(which, "down_mr") == 0;
    const bool dense = std::strcmp(which, "dense_nvfp4") == 0;
    if (!gu && !down && !gu_mr && !down_mr && !dense) {
        std::fprintf(stderr, "usage: %s gu|down|gu_mr|down_mr|dense_nvfp4 OUT.zebin\n", argv[0]);
        return 2;
    }
    const Product product(ProductFamily::GenericXe2, 0, PlatformType::Discrete);
    const std::vector<uint8_t> bin = dense                ? DenseNvfp4<HW::Xe2>(product).getBinary()
                                     : (gu_mr || down_mr) ? Nvfp4DecodeMR<HW::Xe2>(product, gu_mr).getBinary()
                                                          : Nvfp4Decode<HW::Xe2>(product, gu).getBinary();
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char *>(bin.data()), bin.size());
    if (!out) {
        std::fprintf(stderr, "%s: write failed\n", argv[2]);
        return 1;
    }
    std::printf("%s: %zu bytes\n", argv[2], bin.size());
    return 0;
}
