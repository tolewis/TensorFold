# WP-3B-2 receipt: the grouped nGEN NVFP4 decode, 2 to 8 rows

Date: 2026-12-01. Branch: `wp3b-ngen-mr`, from `main` `5913ba521`. Built on `inference1` from the CPU only. No GPU ran.

## What the branch adds

- `zig/tools/xpu/ink2_nvfp4_ngen_mr.hpp`: `ink2::Nvfp4DecodeMR`, the kernels `tf_ink2_nvfp4_gu_ngen_mr` and
  `tf_ink2_nvfp4_down_ngen_mr`.
  - Arguments: `(X, W, S, amax, den, ids, Y, K, N, topk, experts, routes)`. These are the 1-row arguments plus `routes`.
  - Grid `(N tiles, routes, 1)`, work-group 48 (3 sub-groups of 16), GRF 256, SIMD16, 1 barrier.
  - A work-group reads `e = ids[route]`. If `e >= experts` (unsigned, so -1 also matches), sub-group 0 writes zeros
    through the 1-row `lZero` path and every sub-group exits before a barrier.
  - The work-group loads `ids[0 .. routes-1]` as 4 SIMD16 loads. The lane index clamps to `routes - 1`, so a short
    `ids` buffer is never read past its end. Lanes at `j >= routes` become -1.
  - Two flag masks give the hits `ids[j] == e` and the earlier routes `j < route`. If an earlier route holds `e`,
    the work-group exits: the first route owns the expert.
  - The hits go in batches of 8. `fbl` takes the lowest hit, so batch members are in route order. A batch reads its
    weights and scales once and runs 8 DPAS for each member and block.
  - The arithmetic for each member is the 1-row order: BF16 to FP32 to FP16 a block, 8 DPAS, 4 `mad`, the two
    accumulators, then `(acc0 + acc1) + p1 + p2` and `* phi14`. The gu epilogue keeps the 1-row 5-instruction SLM
    transpose, `roundBf16`, both `softCap`s and the sigmoid.
  - The gu X row is `floor((j + 0.5) / topk)`: `rndd`, `+ 2^23`, then `and 0x7FFFFF` on the dword view. All three
    stay in one pipe each, so the SWSB check sees no float to integer pipe change.
- `zig/tools/xpu/ink2_nvfp4_ngen.cpp`: the generator also takes `gu_mr` and `down_mr`.
- `zig/build/xpu_inkling2.zig`, `zig/build/xpu_contract.zig`: the zebins `ink2_nvfp4_gu_ngen_mr` and
  `ink2_nvfp4_down_ngen_mr`.
- `zig/src/families/inkling2/xpu/model.zig`: images 18 and 19, loaded with `loadNgenMr`. One startup info line when
  `XPU_NVFP4_FAST=3` and `XPU_NVFP4_MR=1` are both set.
- `zig/src/families/inkling2/xpu/experts.zig`:
  - `nvfp4Mr()` reads `XPU_NVFP4_MR`. The default is off.
  - `ngenMrFits` takes NVFP4, 2 to 8 rows, at most 64 routes, `k % 128 == 0`, and the 1-row offset limits.
  - `nvfp4Gu` and `nvfp4Down` dispatch the grouped pair only when `XPU_NVFP4_FAST=3`, `XPU_NVFP4_MR=1`, the shape
    fits and the kernel is loaded. One row keeps the 1-row nGEN pair. The 1-row kernel source
    (`ink2_nvfp4_ngen.hpp`) did not change.
  - Bench mode 4 is the grouped pair. There is one new host test for `ngenMrFits` and the symbols.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode ngen_mr` (and `all`) times the grouped pair at 2, 4 and 8 rows
  against the baseline output.

## Deviation from the spec: local memory

The spec reuses 192 bytes of SLM with 2 barriers for each member. This kernel gives each of the 8 members its own
192-byte slot, plus the 1536-byte gu transpose area: 1600 bytes. A batch needs 1 barrier after the stores, and 1 more
barrier only before the next batch. The work-group count of a call is small (tiles times routes), so 1600 bytes does
not limit occupancy. All 3 sub-groups run the same batch count, so every barrier is uniform.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp3b2/src`, zig 0.17.0:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 65/65 tests
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

| file | sha256 |
| --- | --- |
| `zig-out/xpu/bin/tensorfold-native` | `02bec4fa0b64179f927ec4cacfb58ebb04a64434df53efb55a2581b9bbded771` |
| `zig-out/bin/tf-xpu-inkling2-logits` | `af61814e40f4772cd8da439ff232b3009f5e691f07aa0794f35e439b215d81b8` |
| `ink2_nvfp4_gu_ngen_mr.zebin` | `ddeb3621b2eec774bee7b3fb75262d2f0654c4b9449b872710e423b9229d7dd6` |
| `ink2_nvfp4_down_ngen_mr.zebin` | `69b4fb693d8c88223554b6338354a39d90e154bca74a1243e3661d6b50e8e35c` |
| `ink2_nvfp4_gu_ngen.zebin` (1-row, unchanged) | `d6d396c20ff52204d1973dc7a0436fd53aad57b71deb22d211969b045f4b0789` |
| `ink2_nvfp4_down_ngen.zebin` (1-row, unchanged) | `a22419081aa7ee7cd585116b8f00b176ff284e999555fe11d561f9f1b4ec680f` |

The zebins in the build cache are byte-identical to the zebins that the CPU simulator ran.

`ocloc disasm` (device bmg):

| kernel | asm lines | dpas | grf_count | slm_size | barrier_count | spill |
| --- | --- | --- | --- | --- | --- | --- |
| `gu_ngen_mr` | 1630 | 128 | 256 | 1600 | 1 | none (no scratch, no private) |
| `down_ngen_mr` | 1522 | 128 | 256 | 1600 | 1 | none (no scratch, no private) |

IGA (`libiga64.so.2`, Xe2) assembles both disassemblies with status 0 and no warnings.

### Xe2 operand rules

- `<8;4,2>` regions: 0 in both kernels.
- Vector 32-bit operands at subregister `.8`: 0. All 101 (gu) and 99 (down) `.8` operands have exec size 1. They are
  scalar argument and address reads, the same kind as the 28 in each 1-row kernel.
- Vector 32-bit operands at another nonzero subregister: 8 in each kernel, all `mov (16) rT64.1<2>:ud 0`. That is the
  high dword of the 64-bit lane addresses, the same instruction as the 1-row kernels (4 each), which run on B70.

### CPU simulator

The Xe2 interpreter from WP-1A runs the disassembly. This work adds 256 GRF, 4 KB SLM, flag operands, `xor`, `fbl`,
`rndd`, the scattered `load.ugm.d32.a64` and the `routes` argument. Each case runs tiles 0, 77 and the last tile, for
every route. Shapes: gu K 2304, N 1152; down K 1152, N 2304; 12 experts, topk 8. Y starts as a sentinel.

- vs 1-row: the 1-row nGEN kernel, run one row at a time, compared bit for bit.
- cos: against an FP64 model of the decode, over the valid routes.
- Invalid ids (-1 and 12) must give 0.

| case | rows | member counts | gu: mismatch / cos | down: mismatch / cos |
| --- | --- | --- | --- | --- |
| rows2 | 2 | 1, 2 | 0 / 0.999999474 | 0 / 0.999998487 |
| rows4 | 4 | 2, 3, 4 | 0 / 0.999999498 | 0 / 0.999998684 |
| rows8 | 8 | 3, 4, 5, 8 | 0 / 0.999999456 | 0 / 0.999998592 |
| adv10 | 2 | 1, 10 (2 batches) | 0 / 0.999999498 | 0 / 0.999998738 |
| adv64 | 8 | 64 (8 batches) | 0 / 0.999999472 | 0 / 0.999998650 |
| all | | | 0 / 0.999999473 | 0 / 0.999998629 |

All cases: 0 non-finite values, and every invalid route is 0. Each of rows2, rows4, rows8 and adv10 has both
-1 and `experts` ids.

### SWSB

The dynamic SWSB check runs the simulator trace for rows8 (routes 0, 1, 3, 31, 7, 9, 52) and adv10 (routes 0, 13, 14).
It uses both pipe models (nGEN and IGC hardware pipes). Result: 0 RAW, 0 WAR, 0 WAW in both kernels.

Two fixes were needed to get there:

- WAR on the reduce registers: the 8 SLM stores of a batch join at the break jumps, and nGEN waited on one token
  only. A `sync.allrd` after the stores fixes this.
- RAW across the float to integer `mov` of the gu X row. The fix is the `rndd`, `+ 2^23`, `and` sequence.

The check also prints notes that are not register hazards:

- UNINIT (92 each): partial writes to the address registers, the barrier header and the unused member slots that the
  batch shift copies. The 1-row kernels have the same notes (6 each).
- REUSE (52 gu, 53 down): an SBID is set again while an older use is still open. nGEN treats this as a wait: the
  hardware stalls on a busy SBID. The 1-row gu kernel has 1 such note.

The simulator and the checker are at `inference1:~/b70/inkling2/v2/wp3b2/sim`.

## Not done here

No GPU run. The next step is the bench on a B70 under the GPU lock:
`tf-xpu-inkling2-experts-bench --mode ngen_mr`, then an 8-row verify pass with `XPU_NVFP4_FAST=3 XPU_NVFP4_MR=1`.
