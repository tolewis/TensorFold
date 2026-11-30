# WP-1A receipt: the factored NVFP4 one-row decode

Date: 2026-11-30. Branch: `wp1a-nvfp4`. Built on `inference1` from the CPU only. No GPU ran.

## What the branch adds

- `zig/kernels/xpu/inkling2/experts_fast.cl`: four decode kernels for the one-row path, `tf_ink2_nvfp4_gu_lut`,
  `tf_ink2_nvfp4_down_lut`, `tf_ink2_nvfp4_gu_shuf` and `tf_ink2_nvfp4_down_shuf`. Each block of 16 weights takes one
  DPAS and one FMA with the exact E4M3 scale, and the per-expert factor multiplies the row once.
- `zig/build/xpu_inkling2.zig`: the production image `experts_fast`, GRF 128, no correctly rounded divide, no
  `FP_CONTRACT OFF`.
- `zig/build/xpu_contract.zig`: the zebin `inkling2_experts_fast`, so the bench embeds it.
- `zig/src/families/inkling2/xpu/experts.zig`: `nvfp4FastMode()` reads `XPU_NVFP4_FAST` (0 baseline, 1 lut, 2 shuf),
  the four kernels load from the `experts_fast` module, and only `rows == 1` NVFP4 calls take them.
- `zig/src/families/inkling2/xpu/model.zig`: image 13, one startup info line when the switch is on.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode base|lut|shuf|all`, with error against the baseline output.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp1a/src`:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 12/12 steps
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

`ocloc disasm` of `experts_fast.bin` (device bmg): `grf_count: 128` on all four kernels, no `spill_mem_size` key
(0), `slm_size: 2240` for the two LUT kernels and `1216` for the two shuffle kernels. `barrier_count: 1`.

Instruction lines in the dump, against the baseline `experts.bin` at GRF 256:

| kernel | lines | baseline | ratio |
| --- | --- | --- | --- |
| `nvfp4_gu_lut` | 1004 | 9135 | 9.1x fewer |
| `nvfp4_down_lut` | 651 | 7073 | 10.9x fewer |
| `nvfp4_gu_shuf` | 1669 | 9135 | 5.5x fewer |
| `nvfp4_down_shuf` | 1318 | 7073 | 5.4x fewer |

The loop body holds 8 DPAS and 8 `mad` for the eight blocks of a 64-byte line. Each `mad` adds the DPAS product times
the scale to the running FP32 sum, as the source asks.

## Binaries (sha256, built on inference1)

```
9252c8f7d0815fe7f12d99c7c25182a6c36a96f9c4a70217c9f695ab0e366460  zig-out/bin/tf-xpu-inkling2-experts-bench
122ead4496b55fe2d837b30ce4df90a51e15f995f3fb11cfbd29d3fc55735e82  zig-out/bin/tf-xpu-inkling2-logits
06c4a2b2d45e7ac0fce3f9c4b379b5b1740633f922ba9e17c4fd725191eee803  zig-out/xpu/bin/tensorfold-native
```

## Not measured

Latency and the error against the baseline come from `tf-xpu-inkling2-experts-bench --mode all` on a card. This gate
built the bench only. With `XPU_NVFP4_FAST` unset every call takes the baseline kernel, and the baseline image is
unchanged.
