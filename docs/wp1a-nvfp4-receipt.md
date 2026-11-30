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

# WP-1A receipt: the nGEN NVFP4 one-row decode, v3

Date: 2026-11-30. Branch: `wp1a-nvfp4`. Built on `inference1` from the CPU only. No GPU ran.

## Why v3

The v2 disassembly showed two limits that OpenCL C cannot remove. IGC issues 8 separate 32-byte X loads inside the
loop, and it does not prefetch the W and S of the next chunk. v3 writes the kernel in Xe2 assembly with nGEN, so the
schedule is fixed by the generator.

## What v3 adds

- `zig/tools/xpu/ink2_nvfp4_ngen.hpp`: the generator, `ink2::Nvfp4Decode<HW::Xe2>`. It uses the `w4_prompt.hpp`
  idioms: `ELFCodeGenerator`, `GenericXe2`, SIMD16, GRF 128, auto SWSB, `prologue()`, and
  `or_(1, cr0, cr0, 0x14C0)` so FP16 and FP32 denormals stay.
  - Arguments, grid and work-group are the same as `tf_ink2_nvfp4_{gu,down}_fp16`: 3 sub-groups of 16 lanes over
    one 16-row tile of one route.
  - The weights reach the DPAS with no multiply. Each B register takes three integer instructions: a SIMD32 word
    shift, an arithmetic shift right by 3, and a mask with `0x8E00`. The FP16 result is `e2m1(n) * 2^-14`. The
    `2^14` goes back in the per-expert factor, once a row.
  - Two register buffers hold W (16 GRF), S (2 GRF) and X (4 GRF) each: buffer 0 is r73 to r94, buffer 1 is r95 to
    r116. The loads of chunk `c + 3` go into the other buffer before the decode of chunk `c` starts.
  - X is one uniform 256-byte block load a chunk (`d32x64t`).
  - The three slices meet in 192 bytes of local memory after the loop. Then the gu kernel does the cap and SiLU on
    the even (gate) and odd (up) rows, and the down kernel writes the row.
  - An id at or past `experts` writes zero and reads no weight, before the barrier.
- `zig/tools/xpu/ink2_nvfp4_ngen.cpp`: the command `gen gu|down OUT.zebin`.
- `zig/build/xpu_inkling2.zig`: `ngenImages` builds the generator with
  `c++ -std=c++17 -O1 -fno-operator-names -I<ngen-include>` and runs it once a kernel. `productionModule` embeds
  `ink2_nvfp4_gu_ngen` and `ink2_nvfp4_down_ngen`, or empty arrays without ocloc.
- `zig/build/xpu_contract.zig`: the same two zebins in `xpu_contract_images`, with and without `-Dxpu-images`.
- `zig/build/xpu.zig`: passes `-Dngen-include` to both.
- `zig/src/families/inkling2/xpu/experts.zig`: `XPU_NVFP4_FAST=3` picks the nGEN pair. `loadNgen` loads them.
  `ngenFits` sends any shape the kernels do not take to the baseline: more than one row, `k` not a multiple of
  128, `k / 2`, the route count or the expert count at 2^16 or more, or `rows_total * k / 2` at 2^32 or more.
  Mode 0 is unchanged.
- `zig/src/families/inkling2/xpu/model.zig`: images 14 and 15, and the startup line names `ngen` for mode 3.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode ngen`. `--mode all` now times bf16, fp16 and ngen, each with
  its error against the baseline output.

## Differences from the spec

- Two zebins, not one `ink2_nvfp4_ngen.zebin`. The nGEN ELF writer emits one kernel a file.
- `requireSLM(192)`, not 256. The reduction needs `3 * 16 * 4` bytes. The spec accepts any size up to 256.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp1a/src`:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 12/12 steps
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

`ocloc disasm -device bmg` of the two zebins the build wrote:

| kernel | asm lines | grf_count | spill_mem_size | slm_size | barrier_count | dpas | send.slm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tf_ink2_nvfp4_gu_ngen` | 671 | 128 | absent (0) | 192 | 1 | 16, all `dpas.8x1 :f :hf` | 4, all after the loop |
| `tf_ink2_nvfp4_down_ngen` | 620 | 128 | absent (0) | 192 | 1 | 16, all `dpas.8x1 :f :hf` | 4, all after the loop |

Against the baseline (9135 and 7073 lines) and v2 fp16 (1871 and 1519 lines).

- Line 18 of each kernel is `or (1|M0) cr0.0 cr0.0 0x14C0:uw`.
- The loop body (two chunks, unrolled for the two buffers) is 454 instructions in both kernels: 8 `send.ugm`,
  16 `dpas`, 128 word shifts, 128 `asr`, 64 masks, 8 FP32 `mad`, 0 `send.slm`.
- Each half of the loop issues the 4 loads of chunk `c + 3` into the other buffer first: W twice `d32x8`, S once
  `d32x2`, X once `d32x64t` (SIMD1, uniform). The decode of chunk `c` then waits only on its own buffer's tokens.
- In the gu kernel the prefetch into buffer 1 is lines 121 to 124 and the decode of buffer 0 starts at line 130.
  The prefetch into buffer 0 is lines 351 to 354 and the decode of buffer 1 starts at line 360.

Two more checks, without a GPU:

- IGA (`libiga64.so.2`, Xe2, all warnings on) assembles both `.asm` dumps with 0 errors and 0 warnings. IGC's own
  `tf_ink2_nvfp4_down_fp16` gets 6 warnings from the same check. A bad region in a control file gets an error.
- A CPU model of the nibble path matches `e2m1(n) * 2^-14` for all 4 byte positions of 20000 random dwords. The
  scale path matches E4M3 for all 127 codes at all 4 byte positions.

## Binaries (sha256, built on inference1, 2026-11-30T20:48Z)

```
a2338ba019da1cccafa2e52f656e5280ea58f953d4cf5961e8f4565eaf29044d  ink2_nvfp4_gu_ngen.zebin
402d41abd610ea71eeb68a153f3e068ce4da860d199663a5405635855a85b65b  ink2_nvfp4_down_ngen.zebin
06f4dc4440b3fdbba30a4d141f41863388e4c7e3cb366ad357c7bcab66e8dff3  zig-out/bin/tf-xpu-inkling2-experts-bench
660a6dda7f2e02ac80c74dc8d6ba3504580d05d4026071399fe15347414dff90  zig-out/bin/tf-xpu-inkling2-logits
6cc42c2f32030ba3b54e6436ca5a75fcbe39c8502167b53c179c38fcd2c0ff02  zig-out/xpu/bin/tensorfold-native
```

## Not measured here

Latency and the error against the baseline come from `tf-xpu-inkling2-experts-bench --mode ngen` (or `--mode all`)
on a card. With `XPU_NVFP4_FAST` unset every call takes the baseline kernel.

# v3 fix: the gu epilogue read the up caps from the wrong half of a GRF

## Root cause

On a B70 (jubiku, 2026-11-30T21:24Z, bench per-route print), gu had a cosine near 0 on all 8 routes. Every one of
the 32 printed outputs was in [0, 16). 16 is 4 * 4, the gate cap squared. The up cap (C = 25) never got into the
product.

- The v3 gu epilogue kept the 8 gate caps in lanes 0-7 and the 8 up caps in lanes 8-15 of one GRF (r61). It then
  multiplied by the up half with `mul(8, out, out, tc.f(8)(1))`.
- nGEN emitted `mul (8|M0) r64.0<1>:f r64.0<8;8,1>:f r61.8<8;8,1>:f`, bytes `41010c80a00a05400540460a853d4600`.
  The src1 subregister byte is `0x85` (byte offset 32). IGA decodes it as `r61.8`.
- The B70 output fits a read of r61.0-7 (the gate caps) for that operand: cap(g, 4) * sigmoid(g) * cap(g, 4).
- The CPU interpreter follows the IGA decode, so it read r61.8-15 and gave the right answer (cosine 0.999998946 at
  128 experts). That is why the CPU checks did not show the bug.

Rule for nGEN kernels on Xe2: do not use a SIMD8 32-bit operand that starts at the upper half of a GRF (`.8` and
up). Give each 8-lane vector its own GRF from subregister 0.

## Changes

- gu epilogue: gate and up each go to their own GRF at subregister 0, SIMD8. `softCap` and `roundBf16` run once
  for each. The kernel has no SIMD8 or SIMD16 32-bit operand at `.8` or above. The only upper-half reads left are the
  16-bit `r91.16<16;16,1>:uw` X reads, which the down kernel also uses and which are exact on the card.
- The store data is zeroed with `mov(16, data, 0)` and then lanes 0-7 are written. `outIndex` sets lanes 8-15 to
  `n` with `cmp` on lane < 8 and `sel`, not with `mov(8, oidx.ud(8)(1), n)`.
- gu X row is 0 (one token). `ngenFits` refuses gu when the call has more routes than `topk`. The FP32 route / topk
  divide is gone.
- The experts bench prints the cosine and largest error of each route, and the first 16 values of routes 0 and 5,
  when a variant's cosine is under 0.999.

## Checks without a GPU

- Host tests: 12/12 steps, 50/50 tests.
- `ocloc disasm`: gu 678 lines (was 671), down 620 (unchanged, same sha256). grf_count 128, no spill, slm 192,
  line 18 `or cr0 0x14C0`.
- CPU interpreter on the exact disasm against the v2 fp16 model, 128 experts, bench ids: gu cosine 0.999998946, down
  0.999998775. With 4 experts: gu 0.999999428, down 0.999998880.
- Dynamic SWSB check of the same trace (nGEN and IGC pipe rules): 0 hazards in both kernels.

## Binaries (sha256, built on inference1, 2026-11-30T21:30Z)

```
710b4f13133ee75a17c0d5b8a9154b7c526ad0cb6578e4c86baae25df2e36c2a  ink2_nvfp4_gu_ngen.zebin
402d41abd610ea71eeb68a153f3e068ce4da860d199663a5405635855a85b65b  ink2_nvfp4_down_ngen.zebin
01f1a8bd2be0266d3a6397465144bf6ed2aa3af8a2cf4538b0286f7c24873561  zig-out/bin/tf-xpu-inkling2-experts-bench
e3d499d36a4d6f3474e2505e98360128eb2f76ae00b84df1e11f9f0cbba9e88f  zig-out/bin/tf-xpu-inkling2-logits
b69d4f0d17f2c5f6db6e84541fb9c2423069ebee631fea7ba1d8eb1fe581bf79  zig-out/xpu/bin/tensorfold-native
```

Card result (ink-arch, jubiku, 2026-11-30T21:35Z): route 5 output 4 went from 15.8125 to 42.7500, so the C = 25
cap now applies. All printed outputs were still 0 or more: up still had the gate's values. See v5.

# v5: gate and up apart through SLM, not through a strided register read

## Root cause

The v4 card run showed that up still equalled gate in every lane: route 5 output 4 = cap(11.65, 4) * sigmoid(11.65)
* cap(11.65, 25) = 42.75, with no negative output. The down kernel uses the same loop and reduction and is exact, so
the 16 sums in r29 are distinct. The two v4 instructions that split them were:

```
579  mov (8|M0) r49.0<1>:f r29.0<8;4,2>:f   61010c80a00a0531061d440000000000
580  mov (8|M0) r50.0<1>:f r29.1<8;4,2>:f   61000c80a00a0532161d440000000000
```

The only difference in the src0 bytes is the subregister byte, `0x06` against `0x16` (byte offset 0 against 4).
IGA decodes them as `r29.0` and `r29.1`. The B70 output fits a read of r29.0 for both. IGC's v2 kernel does not
use this form: it pairs gate and up with `sub_group_shuffle_xor`.

Rule for nGEN kernels on Xe2: do not read a 32-bit vector through a strided region (`<8;4,2>`), an odd
subregister, or the upper half of a GRF. Move the data through SLM, or give each vector its own GRF from
subregister 0.

## Change

Sub-group 0 stores its 16 sums by lane to its own SLM bytes 0-63, which no other sub-group writes. Then come an SLM
fence and a wait on it. Lanes 0-7 then load bytes 8 i (gate) and 8 i + 4 (up) into two GRFs, and lanes 8-15 load a
copy. The kernel has no `<8;4,2>` region left. The SLM stays at 192 bytes.

## Checks without a GPU

- Host tests: 12/12 steps.
- `ocloc disasm`: gu 684 lines, down 620 (unchanged, same sha256). grf_count 128, no spill, slm 192. The fence
  load is waited on (`{$5.dst}`) before the two SLM loads.
- CPU interpreter, 128 experts and bench ids: gu cosine 0.999998946, down 0.999998775. With 4 experts: gu 0.999999428,
  down 0.999998880.
- Dynamic SWSB check: 0 register hazards. One note: the last `store.ugm` sets token $6, and the SLM store also set
  $6, with no explicit wait between them. The fence that is waited on comes after that SLM store.

## Binaries (sha256, built on inference1, 2026-11-30T21:40Z)

```
4729ed63fd663ac2a48a66f029be8a6ae2bdf33f71723f3d2e6a21e667e375df  ink2_nvfp4_gu_ngen.zebin
402d41abd610ea71eeb68a153f3e068ce4da860d199663a5405635855a85b65b  ink2_nvfp4_down_ngen.zebin
088b300425fd581851da7e3e3aa22cdfb2578c437986ba61ef1f638f45198773  zig-out/bin/tf-xpu-inkling2-experts-bench
0cb7577b04dad101e4f244989c241ee6da39aa1d5cd2f11bf6998898ac138761  zig-out/bin/tf-xpu-inkling2-logits
558bbf75bf5cfb52f2201d6e10a39320a7e9b9ac85c9a3c38217183952486343  zig-out/xpu/bin/tensorfold-native
```

Not measured here: the card result of this build. Run `tf-xpu-inkling2-experts-bench --mode ngen` on a B70.
