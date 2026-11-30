# WP-1A receipt: the factored NVFP4 one-row decode, v2

Date: 2026-11-30. Branch: `wp1a-nvfp4`. Built on `inference1` from the CPU only. No GPU ran.

## Why v2 replaces v1

The first cut used a local byte table (mode 1) and a sub-group shuffle (mode 2). On a real B70 the byte table lost
(gu 63.1 us, down 38.6 us against the baseline's 54.0 and 31.4) and the shuffle lost badly (gu 179.8 us, down 94.6):
the gathers and the indirect register reads, not the instruction count, set the time. v2 keeps every decode step in
registers.

## What the branch adds

- `zig/kernels/xpu/inkling2/experts_fast.cl`: four kernels for the one-row path, `tf_ink2_nvfp4_gu_bf16`,
  `tf_ink2_nvfp4_down_bf16`, `tf_ink2_nvfp4_gu_fp16` and `tf_ink2_nvfp4_down_fp16`.
  - The only local memory is `part[3 * 16]`, 192 bytes, the place the three k slices meet.
  - No local table, no init loop, no init barrier, no sub-group shuffle, no BF16 convert a weight.
  - The E4M3 scale decodes in registers: `as_float((sc & 0x7f) << 20) * 0x1p120f`.
  - Mode 1 builds each weight pair as the BF16 B dword from the nibble bits: E2M1 has one mantissa bit, so
    `nibble_t * 0x1p126f` is exact and its low 16 bits are zero, and `(lo >> 16) | hi` is the pair.
  - Mode 2 builds the pair in packed FP16: the nibble magnitude in bits 9 to 11 under the exponent 2^-14, times
    16384 in one `mul:hf`, which is exact for all 16 nibbles. The activation converts to FP16 once a block.
  - Each block: one DPAS and one FMA with the scale. The per-expert factor multiplies the row once, after the three
    slices meet.
- `zig/build/xpu_inkling2.zig`: the production image `experts_fast`, GRF 128, no correctly rounded divide, no
  `FP_CONTRACT OFF`.
- `zig/build/xpu_contract.zig`: the zebin `inkling2_experts_fast`, so the bench embeds it.
- `zig/src/families/inkling2/xpu/experts.zig`: `nvfp4FastMode()` reads `XPU_NVFP4_FAST` (0 baseline, 1 bf16, 2 fp16),
  the four kernels load from the `experts_fast` module, and only `rows == 1` NVFP4 calls take them.
- `zig/src/families/inkling2/xpu/model.zig`: image 13, one startup info line when the switch is on.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode base|bf16|fp16|all`, with each variant's error against the
  baseline output. The bench now uses bf16 amax and denominator values with a mantissa, so the factor is not 1, and
  E4M3 scales from 0x20 to 0x47, so they are not all powers of two.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp1a/src`:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

`ocloc disasm` of `experts_fast.bin` (device bmg), all four kernels: `grf_count: 128`, `slm_size: 192`,
`barrier_count: 1`, no `spill_mem_size` key (0).

| kernel | asm lines | baseline | ratio | SLM sends |
| --- | --- | --- | --- | --- |
| `nvfp4_gu_bf16` | 1491 | 9135 | 6.1x fewer | 5, all in the finish reduction |
| `nvfp4_down_bf16` | 1137 | 7073 | 6.2x fewer | 5, all in the finish reduction |
| `nvfp4_gu_fp16` | 1871 | 9135 | 4.9x fewer | 5, all in the finish reduction |
| `nvfp4_down_fp16` | 1519 | 7073 | 4.7x fewer | 5, all in the finish reduction |

Every `send.slm` line sits after the last `dpas` line: the decode loop has no local memory traffic. The loop body
holds 8 DPAS for the eight blocks of a 64-byte line, each followed by a `mad` that adds the DPAS product times the
scale to the running FP32 sum.

## Binaries (sha256, built on inference1)

```
e46061583c1251b7b51f0c302bfd6e539608359b1488fe59f83e5ec699c31076  zig-out/bin/tf-xpu-inkling2-experts-bench
952cd349483c7165eac0531c6247a67144249954ac7b6ce8afab9af9689c2d7f  zig-out/bin/tf-xpu-inkling2-logits
42332420ed5d4dd4ec0af2e24dd7000090f190d2ecf0895a073f34d55d3da3a4  zig-out/xpu/bin/tensorfold-native
```

## Not measured here

Latency and the error against the baseline come from `tf-xpu-inkling2-experts-bench --mode all` on a card. This gate
built the bench only. With `XPU_NVFP4_FAST` unset every call takes the baseline kernel, and the baseline image is
unchanged.
