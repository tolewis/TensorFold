# WP-4A receipt: DFlash 2 dense projections in NVFP4 on an nGEN kernel (`TF_DFLASH2_Q4=1`)

Date: 2026-12-01. Branch: `wp4a-dflash2-ngen`, from `main` `3095c261e`. Built on `inference1` from the CPU only. No GPU ran.

## What the branch adds

- `zig/src/families/inkling2/xpu/dflash2_nvfp4.zig`: the host encoder, the device layout and the launch math. It uses
  only `std`.
  - Per row: `outer = amax / (448 * 6)`. A zero row gets outer 0, codes 0 and scales 0.
  - Per block of 16: `s = e4m3(block_amax / (6 * outer))`, nearest code, ties to the even code, at most 448 (`0x7E`).
    No NaN code is written.
  - Each value: nearest E2M1 magnitude of `v / (e4m3(s) * outer)`, ties to the even code, plus the sign bit. The even
    column goes in the low nibble.
  - `admits(n, k)`: `n % 16 == 0`, `k % 256 == 0`, `n < 2^16`, `n * k < 2^32`. Other shapes keep Q8 or BF16.
- `zig/src/families/inkling2/xpu/dense_nvfp4.zig`: `Kernels.load`, `deinit` and `project(x, segs[1..3], k, rows)`.
- `zig/tools/xpu/ink2_dense_nvfp4_ngen.hpp`: `ink2::DenseNvfp4`, the kernel `tf_ink2_dense_nvfp4_ngen`. The generator
  `ink2_nvfp4_ngen.cpp` takes the new mode `dense_nvfp4`.
- `zig/build/xpu_inkling2.zig`, `zig/build/xpu_contract.zig`: the zebin `ink2_dense_nvfp4_ngen`, the fifth nGEN image.
  The bench gets the host module `inkling2_dense_nvfp4_host`.
- `zig/src/families/inkling2/xpu/model.zig`: image 20 (21 modules). `Pipelines.dense_nvfp4` loads with the other
  kernels and has its own `errdefer` and `deinit`.
- `zig/src/families/inkling2/xpu/dflash2_weights.zig`: `Tensor.q4`. With `TF_DFLASH2_Q4=1`, every 2-D projection that
  `admits` takes is encoded at load. Q4 comes before Q8, so `TF_DFLASH2_Q8=1` has no effect on those tensors.
- `zig/src/families/inkling2/xpu/dflash2.zig`:
  - `project`: one segment for a `q4` tensor. This covers `attn_kernel`, `mlp_kernel`, `o`, `down`, `fc` and the
    selector.
  - `projectQkv`: q, k and v in one 3-segment launch.
  - `projectGateUp`: gate and up in one 2-segment launch.
  - `absorbRows`: `fc`, then k and v as one 2-segment launch of up to 64 rows (8 work-groups along y).
  - The fused launches follow `TF_DFLASH2_FUSE` (default on). `TF_DFLASH2_FUSE=0` gives one launch for each projection.
  - Startup line: `dflash2: dense weights nvfp4 (ngen)`.
  - `TF_DFLASH2_PROXY4` does not change. It only controls the draft head.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode dflash_q4` (see "Bench").

With `TF_DFLASH2_Q4` unset or not exactly `1`, no tensor has `q4`, so every drafter path is the `main` path. The only
change is that the model also loads the fifth nGEN image, as it loads the other four.

## Device layout and scale

There is one buffer for each matrix `[n][k]`, and every part starts at a 64-byte multiple:

| part | offset | size | layout |
| --- | --- | --- | --- |
| codes | 0 | `n k / 2` | chunk c (128 columns) of tile t (16 rows) at `(t k/128 + c) * 1024`. Dword j (columns 8j to 8j+7) of the tile's row l is at `j * 64 + 4 l`. |
| scales | `n k / 2` | `n k / 16` | chunk c of tile t at `(t k/128 + c) * 128`. Dword h (blocks 4h to 4h+3) of row l is at `h * 64 + 4 l`. |
| outer | `n k * 9 / 16` | `4 n` | one FP32 a row, `amax / 2688` |

A tile chunk is 1024 bytes of codes (4 block loads of 256 bytes) and 128 bytes of scales (1 block load). Every load
is a transposed `d32x64t` or `d32x32t`, so register j holds dword j of all 16 rows.

Unscale: the kernel decodes E2M1 to FP16 without a multiply (shift, `asr 3`, `and 0x8E008E00`), which gives
`e2m1 * 2^-14`. It converts the activations to FP16 as `x * 2^-4`, so a BF16 value stays exact from `2^-10` to `2^20`.
The kernel multiplies each sum by `outer * 2^18` (`kernel_unscale = 262144`). The buffer holds the plain outer.
The host test "nvfp4 kernel unscale" checks the bit path for all 16 nibbles.

Limit: `outer * 2^18` must stay finite in FP32, so a row amax must be under about `3.5e36`. DFlash 2's largest row
amax is far below this. The simulator case `syn_k256_r13` has a row at `3e33`.

## Kernel

- Arguments: `(X, W0, W1, W2, Y0, Y1, Y2, k, n0, n1, n2, rows)`. An unused segment has `n = 0`. The host passes
  segment 0's pointers for it.
- Grid `((n0 + n1 + n2) / 16, ceil(rows / 8), 1)`. Work-group 64: 4 sub-groups of 16 (KSG 4) split the 128-column
  chunks of k, chunk c to sub-group `c % 4`. GRF 256, SIMD16, 1 barrier, 1536 bytes of SLM.
- At entry the work-group finds its segment and its first output row, and sets `live = min(8, rows - 8 gy)`. X rows
  past `live` read row `live - 1`, so no load reads past X. The stores write only the `live` rows.
- The K loop double-buffers W (16 registers), S (2) and X (32: 8 rows of 128 BF16) a chunk. For each of the 8 blocks
  of a chunk: unpack 8 B registers once, convert 8 X rows to the FP16 A tile, `dpas.8x8` (8 rows), then 8 `mad` with
  the block scale into 8 FP32 accumulators. The A tile holds row 2p in the low half of register p and row 2p + 1 in
  the high half (see "B70 silicon fix"). Two DPAS result sets alternate, so a block's `mad`s overlap the next DPAS.
- Epilogue: sub-groups 1 to 3 store 8 accumulator registers to SLM. After the barrier, sub-group 0 adds them in order
  1, 2, 3, multiplies by `outer * 2^18`, rounds to BF16 and stores each live row.
- KSG 4 against the spec's KSG 2: the 576-row projections have 36 tiles. KSG 4 gives 4 threads to each tile, so
  more threads stream weights at 1 to 8 rows. The B70 run decides if KSG 2 or KSG 4 is faster.

## B70 silicon fix (2026-12-01)

The first B70 run (ink-arch, `jubiku-linux`) gave rows 1 exact, rows 7 cos 0.571, rows 8 and 64 cos 0.500. The even
rows were exact. The odd rows had wrong values of the same size (cos 4/7 and 4/8). The odd rows are the high halves
of the A registers. The first packA wrote them with `mov (32) rA.0<1>:hf rU.0<8;8,1>:f`, a SIMD32 FP32 to FP16 move
into one register. IGA and the simulator accept it, but the B70 does not write the high half correctly.

The fix, in `packA`:

```
mul (16) rU+2p   = rT+2p   * 0.0625      row 2p   to FP32 * 2^-4
mul (16) rU+2p+1 = rT+2p+1 * 0.0625      row 2p+1
mov (16) rA.0<1>:hf  = rU+2p:f           row 2p to the low half (the MR kernels' form)
mov (16) rU+2p.0<1>:hf = rU+2p+1:f       row 2p+1 to FP16 at subregister 0 (rU+2p is free now)
mov (16) rA.16<1>:uw = rU+2p.0:uw        a 16-bit move to the high half
```

The scale decode and the register init are SIMD16 now too. The only SIMD32 instructions left are the unpack
(`shl (32) :uw`, `asr (32) :w`, `and (32) :ud 0x8E008E00`). They are the exact forms of the MR kernels, which run on
the B70. They decode B, which all rows share, so they cannot make an error in the odd rows only.

The first kernel was zebin `a4b4c323…`, native `eb1fe976…`, bench `4bc9ac49…`.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp4a/src`, zig 0.17.0:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 70/70 host tests
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

| file | sha256 |
| --- | --- |
| `zig-out/xpu/bin/tensorfold-native` | `e82f2f29da5d848bf4594d809be7ecf562d4bc826e3ad19cebfcd674c3cb6a55` |
| `zig-out/bin/tf-xpu-inkling2-logits` | `72c0863c6af2018b6405ec30278b97661004510f6fecbd8857eb2921e36e0fea` |
| `zig-out/bin/tf-xpu-inkling2-experts-bench` | `69b4377a8f21665477882cc9351e980b063a2931c84f9cfed2490e623d6c5ab9` |
| `ink2_dense_nvfp4_ngen.zebin` | `797afb6e832c7af894da2d1be0259a7eebb5fc4d1968906e0e3d95f3f101f458` |
| the 4 earlier nGEN zebins | unchanged, the hashes in `docs/wp3b2-nvfp4-mr-receipt.md` |

The zebin in the build cache is byte-identical to the zebin that the CPU simulator ran.

New host tests (in `test-inkling2-xpu-host`):

- E4M3 and E2M1 rounding (nearest, ties to even) and decode. The device E4M3 decode `(c << 20) * 2^120` is checked
  for all 127 codes.
- The row encoder against an independent float64 brute-force model in 200 trials. The trials have zero blocks,
  max-magnitude blocks, values at 65000 and exponents from 2^-40 to 2^40. A zero row is also checked.
- Offsets and tiling: every code byte and scale byte is written once. All DFlash 2 shapes are admitted and aligned.
  The dequantized image equals the model.
- Segment dispatch, grid, launch limits, and `TF_DFLASH2_Q4` gating (only `"1"` turns it on).
- The unscale bit path. The launch symbol, 12 arguments and the 64-lane group.

## Disassembly (`ocloc disasm`, device bmg)

| kernel | asm lines | dpas | grf_count | slm_size | barrier_count | spill |
| --- | --- | --- | --- | --- | --- | --- |
| `tf_ink2_dense_nvfp4_ngen` | 1329 | 16, all `dpas.8x8 :f :hf :hf` | 256 | 1536 | 1 | none (no scratch, no private) |

IGA (`libiga64.so.2`, Xe2) assembles the disassembly with status 0 (20880 bytes) and no warnings.

Xe2 operand rules (`opscan.py`):

- `<8;4,2>` regions: 0.
- Vector 32-bit operands at subregister `.8`: 0. The 2 `.8` operands are `<0;1,0>` scalar reads.
- Vector 32-bit operands at another nonzero subregister: 1, `mov (16) r28.1<2>:ud 0`. That is the high dword of the
  64-bit lane addresses of the Y store. The shipped nGEN kernels use the same instruction (4 in each 1-row kernel,
  8 in each MR kernel).
- 16-bit nonzero-subregister forms: `.1<2;2,0>:uw` 64 (unpack), `.1<2>:uw` 128 (BF16 to FP32), `.16<16;16,1>:uw` 64
  (the second X block of a register). These are the proven forms of the MR kernels.
- New form: `.16<1>:uw` 64, the destination of `mov (16) rA.16<1>:uw rU.0<16;16,1>:uw` (odd row to the high half).
- SIMD32: only the 3 MR unpack forms. No SIMD32 FP16 conversion, X scale, scale decode or init.

## CPU simulator

The Xe2 interpreter from WP-3B-2 (`xe2sim.py`) runs the disassembly. This work adds:

- `dpas.8xR` for all R rows.
- SLM `d32xN` scattered loads and stores.
- Work-groups of N threads with group ids x and y.
- A generic argument packer and a parse cache.

`run_dense.py` encodes the weights with the real Zig encoder (`encode.zig`, built against `dflash2_nvfp4.zig`). Real
cases use the DFlash 2 checkpoint (`DFlash2-4f9088ea`, layer 0, `fc` and the selector). Each segment runs its first,
middle and last tile, for every y group. Y starts as a sentinel. Each case checks:

1. "model": a numpy model of the kernel's arithmetic, compared bit for bit. The model covers FP16 `x * 2^-4`, FP16
   `e2m1 * 2^-14`, the block DPAS, the FP32 accumulation of each sub-group, the sub-group sum, `outer * 2^18` and
   the BF16 rounding.
2. "f64": cos against the float64 dot of the BF16 input with the dequantized NVFP4 weights.
3. "bf16": cos against the float64 dot with the BF16 weights.
4. "stray": a write outside the tested tiles, a tested output not written, or a non-finite output where the true
   result fits BF16. `Mem` also stops on any access outside a buffer.

| case | segments (n) | k | rows | model mismatch | stray | cos vs f64 | cos vs bf16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qkv_r1 | 4096, 1024, 1024 | 2304 | 1 | 0 of 144 | 0 | 0.999998643 | 0.994537 |
| qkv_r7 | 4096, 1024, 1024 | 2304 | 7 | 0 of 1008 | 0 | 0.999998607 | 0.995616 |
| qkv_r8 | 4096, 1024, 1024 | 2304 | 8 | 0 of 1152 | 0 | 0.999998595 | 0.995211 |
| qkv_r13 | 4096, 1024, 1024 | 2304 | 13 | 0 of 1872 | 0 | 0.999998755 | 0.995104 |
| gu_r2 | 6912, 6912 | 2304 | 2 | 0 of 192 | 0 | 0.999998244 | 0.996799 |
| gu_r4 | 6912, 6912 | 2304 | 4 | 0 of 384 | 0 | 0.999998759 | 0.995798 |
| o_r8 | 2304 | 4096 | 8 | 0 of 384 | 0 | 0.999998612 | 0.995874 |
| down_r7 | 2304 | 6912 | 7 | 0 of 336 | 0 | 0.999998524 | 0.995542 |
| sel_r7 | 256 | 2304 | 7 | 0 of 336 | 0 | 0.999998470 | 0.996333 |
| ak_r8 | 576 | 2304 | 8 | 0 of 384 | 0 | 0.999998597 | 0.996528 |
| fc_r1 | 2304 | 9216 | 1 | 0 of 48 | 0 | 0.999997546 | 0.997161 |
| kv_r64 | 1024, 1024 | 2304 | 64 | 0 of 6144 | 0 | 0.999998610 | 0.995267 |
| fc_r64 | 2304 | 9216 | 64 | 0 of 3072 | 0 | 0.999998589 | 0.995810 |
| syn_k256_r13 | 32, 16, 48 | 256 | 13 | 0 of 1248 | 0 | 0.999998946 | 0.999951 |
| syn_k512_r2 | 32 | 512 | 2 | 0 of 64 | 0 | 0.999999335 | 0.999999 |
| syn_k1792_r4 | 16, 32 | 1792 | 4 | 0 of 192 | 0 | 0.999999516 | 1.000000 |
| syn_k2304_r1_zero_x | 32 | 2304 | 1 | 0 of 32 | 0 | 1.000000000 | 1.000000 |

All 17 cases: 0 mismatches against the model, 0 stray writes, 0 unwritten outputs, 0 non-finite values. The lowest
cos against float64 is 0.999997546. In `syn_k256_r13`, 2 outputs overflow in the true result (a `3e33` row times a
`1e5` input row) and are left out.

The synthetic weights have:

- A zero row.
- A zero block.
- A block 4000 times the rest of its row (scale 448, the other blocks small).
- A row at `1e30` and a row at `3e33`.
- A row with every value at E2M1 6.
- Values at `1e-38`, where the scales underflow to 0.

k 256 leaves sub-groups 2 and 3 with no chunk. k 1792 gives the sub-groups 4, 4, 3 and 3 chunks. Rows 13 and 64 run
more than one y group with a partial last group.

### Accuracy against BF16 on the full matrices

The table cos against BF16 is over the tested tiles only. qkv_r1 has 144 outputs, and its 0.994537 is a small
sample. `acc_full.py` encodes all 47 DFlash 2 projections with the real encoder (`fc`, the selector, and each layer's
`attn_kernel`, q, k, v, o, `mlp_kernel`, gate, up and down). It compares every output for 8 Gaussian input rows.
The kernel equals the dequantized dot (cos 0.999998 or more above), so these numbers are the kernel's accuracy.

- Output cos against BF16: 0.995330 at worst (`layers.4.attention_conv.kernel_projection`), 0.995330 to 0.995720 for all
  47 projections.
- Weight cos against BF16: 0.99547 to 0.99558.
- A single row of 576 outputs can be lower: 0.994044 at worst (`layers.2.mlp_conv.kernel_projection`).

### SWSB

`swsb_dense.py` runs the dynamic check on every thread of a work-group. It flags every register byte read or written
before the waits prove its producer complete (RAW, WAR, WAW, and token reuse). The check now honours the token list
of `sync.allwr ($a,$b)`, and covers all 8 DPAS rows and both buffer parities.

The cases are k 1792 (rows 13 at gy 1 and rows 8), k 256 (rows 1), k 512 (rows 13) and k 2304 (rows 7). Each case
runs work-groups 0, 2, 3 and 5 (segments 0, 1 and 2).

| pipe model | work-groups | RAW | WAR | WAW | token reuse |
| --- | --- | --- | --- | --- | --- |
| nGEN Xe2 rule | 20 | 0 | 0 | 0 | 0 |
| float source conversion in the float pipe (hwpipe) | 20 | 0 | 0 | 0 | 0 |

The UNINIT notes are not hazards. They are the A64 block-load address registers (the load uses qword 0 only) and the
barrier payload `r30`.

Simulator files: `inference1:~/b70/inkling2/v2/wp4a/sim` (`xe2sim.py`, `run_dense.py`, `swsb_dense.py`, `opscan.py`,
`acc_full.py`, `encode.zig`). The logs are in `out/`.

## Bench (for the B70 run)

`tf-xpu-inkling2-experts-bench --mode dflash_q4` times only the NVFP4 dense kernel. It does not load the expert
kernels.

- Shapes: `attn_kernel`, qkv (3 segments), o, `mlp_kernel`, gate and up (2 segments), down, `fc`, k and v absorb
  (2 segments), the selector, and q and gate alone (1 segment).
- Rows: 1, 7, 8 and 64.
- Each launch reads its own copy of the weights. The copies total at least 256 MB, up to 64 copies.
- It prints the best of 5 rounds of 64 launches: us a launch, and GB/s from weight, X and Y bytes.
- It checks every output against the float64 dot with the dequantized weights (cos, max_abs) and against the BF16
  weights (cos).
- Then it prints the 5-layer total of the per-layer launches (`attn_kernel`, qkv, o, `mlp_kernel`, gate and up,
  down) for each row count.

The spec targets for the B70 run are at least 480 GB/s on the large projections and at most 0.70 ms for the 5 layers
at 8 rows.
