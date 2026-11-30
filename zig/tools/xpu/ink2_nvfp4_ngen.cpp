// nGEN generator of Inkling 2 Mini's NVFP4 one-row decode kernels (XPU_NVFP4_FAST=3): one kernel a zebin, because the
// nGEN ELF writer emits one kernel a file. `gu` writes tf_ink2_nvfp4_gu_ngen, `down` tf_ink2_nvfp4_down_ngen.
#include <cstdio>
#include <cstring>
#include <fstream>

#include "ink2_nvfp4_ngen.hpp"

using namespace ink2;

int main(int argc, char **argv) {
    if (argc != 3 || (std::strcmp(argv[1], "gu") != 0 && std::strcmp(argv[1], "down") != 0)) {
        std::fprintf(stderr, "usage: %s gu|down OUT.zebin\n", argv[0]);
        return 2;
    }
    const bool gu = std::strcmp(argv[1], "gu") == 0;
    const std::vector<uint8_t> bin =
        Nvfp4Decode<HW::Xe2>(Product(ProductFamily::GenericXe2, 0, PlatformType::Discrete), gu).getBinary();
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char *>(bin.data()), bin.size());
    if (!out) {
        std::fprintf(stderr, "%s: write failed\n", argv[2]);
        return 1;
    }
    std::printf("%s: %zu bytes\n", argv[2], bin.size());
    return 0;
}
