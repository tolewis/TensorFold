# WP-4A2 receipt: fast DFlash 2 kernels (`TF_DFLASH2_FAST=1`)

Date: 2026-12-01. Branch: `wp4a2-dflash2-fast`, from `main` `b0d815921`. Built on `inference1` from the CPU only. No GPU ran.

## What the branch adds

- `zig/kernels/xpu/inkling2/dflash2_fast.cl`, a new image `dflash2_fast` (GRF 256, `-cl-fp32-correctly-rounded-divide-sqrt`).
  `dflash2.cl`, `dspark.cl` and their control files do not change.
  - `tf_ink2_dflash2_attn_fast`: grid `(chunks, 8, 1)`, 128 threads. Sub-group `s` is block row `s`. Lane `l` owns
    dimensions `16k + l`. Tiles of 16 keys: the work-group loads each key and value row once (256 contiguous bytes) into
    8 KB of SLM. Lane `u` keeps key `u`'s score, so a tile has one rescale and one `exp` a lane for each query head.
    Chunks start at row 0's first context position. Row `r` sees key `j` iff `j >= first_r - first0`.
  - `tf_ink2_dflash2_merge_fast`: merges all `chunks` partials and skips a chunk whose max is `-inf`.
  - `tf_ink2_dflash2_conv_residual_norm`: output conv, BF16 rounding of the conv, residual add, RMS norm. One launch.
  - `tf_ink2_dflash2_residual_norm_fast`: dspark `residual_norm` with a 256-thread sum of squares.
  - `tf_ink2_dflash2_block_qk_fast`, `tf_ink2_dflash2_context_kv_fast`: a 128-thread sum of squares and the constant
    table `df_inv_freq[64]` (`10000^(-p/64)`, nearest FP32) in place of `pow`.
- `zig/src/families/inkling2/xpu/dflash2_fast_kernels.zig`: `Kernels.load`, the launches, `enabled` and `inv_freq`.
- `zig/src/families/inkling2/xpu/dflash2.zig`: with `TF_DFLASH2_FAST=1`, `Drafter.init` loads the image (own `errdefer`
  and `deinit`) and logs `dflash2: fast kernels on (coalesced 8-row attn, fused conv+norm, parallel qk)`.
  - `encodeBlock`: layer-0 norm, `block_qk`, attention plus merge, and both conv-out plus residual norm pairs use the
    fast kernels (10 fewer launches a hold).
  - `absorbRows`: `hidden_norm` and `commitContext` use the fast kernels.
  - Unset, or any value other than `1`: the image is not loaded, and every launch is the `main` launch.
- Build: `dflash2_fast` in `production_images`; `inkling2_dflash2_fast` in the contract images for the bench.
- `zig/tests/xpu/inkling2_experts_bench.zig`: `--mode dflash_fast`. Each new kernel against the shipped kernels on
  the same random BF16 inputs. Attention at committed 0, 1, 129, 2048, 5000, 20001 with `from = 0` and
  `from = committed - 10`. Also conv plus norm, residual norm (8 and 64 rows, init on and off), block_qk (positions 37
  and 20001), context_kv (64 rows at 20001). Prints cos, max_abs, non_finite, old_us, new_us, the speedup and the
  5-layer attention time. Exits 1 if `non_finite > 0`, `cos < 0.9999` or `max_abs > 0.05`.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp4a2/src`, zig 0.17.0:

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 82/82 tests (75 + 5 + 2)
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

| file | sha256 |
| --- | --- |
| `zig-out/xpu/bin/tensorfold-native` | `70039931752efd738731d5c27e4212f75fe341a90358876d506f5f491a49b055` |
| `zig-out/bin/tf-xpu-inkling2-experts-bench` | `0a8499b6f1e7cbb62689b6cf9eb1dc5659800d67e460845273b72ab510bfd013` |
| `zig-out/bin/tf-xpu-inkling2-logits` | `f9f3e80e0985e2fd254a287504ea1f7604d2d4dc8ca0ba90d1b15b4cd2610678` |
| `dflash2_fast.bin` (production and contract, byte-identical) | `24e41cb35339697ad066b67cac77d3377e1740d9f20d24d207f16d9dd94892c6` |

New host tests (in `test-inkling2-xpu-host`):

- `TF_DFLASH2_FAST` gating: only `"1"` turns it on (unset, empty, `0`, `11`, `true`, ` 1`, `1 ` stay off).
- `inv_freq`: each entry is the nearest FP32 value of `10000^(-p/64)` (float64 reference, both neighbours checked).
- The table in `dflash2_fast.cl` equals the host table, 64 entries in order.
- Each fast symbol is distinct and its OpenCL parameter count equals the launch's argument count.
- The shared key stream: chunk count equals dflash2's `chunksFor`, and each row's first key is 0 to 7 keys after row 0's.

## Registers (`.ze_info` of the built zebin, device bmg)

| kernel | grf | slm | barriers | spill | scratch | private |
| --- | --- | --- | --- | --- | --- | --- |
| `attn_fast` | 256 | 8192 | 1 | 0 | 0 | 0 |
| `merge_fast` | 256 | 0 | 0 | 0 | 0 | 0 |
| `conv_residual_norm` | 256 | 64 | 1 | 0 | 0 | 0 |
| `residual_norm_fast` | 256 | 64 | 1 | 0 | 0 | 0 |
| `block_qk_fast` | 256 | 32 | 1 | 0 | 0 | 0 |
| `context_kv_fast` | 256 | 32 | 1 | 0 | 0 | 0 |

No kernel has `spill_size`, `per_thread_scratch_size`, `private_size` or `per_thread_memory_buffers`.

## Not done here

No GPU run. ink-arch runs `tf-xpu-inkling2-experts-bench --mode dflash_fast` and the served A/B on the B70.
