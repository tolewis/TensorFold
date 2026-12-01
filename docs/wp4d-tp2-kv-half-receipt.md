# WP-4D receipt: TP=2 rank caches and snapshots hold 4 K/V heads (`place.kvHeads()`)

Date: 2026-12-01. Branch: `wp4d-tp2-kv-half`, from `main` `225ff24e1`. Built on `inference1` from the CPU only. No GPU ran.

## What the branch changes

The attention, prefill and dequant kernels index each slot's `[head][ring][128]` layout with the rank's `kv_heads`.
Before this branch, the host still allocated and copied 8 heads on a TP=2 rank. Now the host uses `place.kvHeads()`.

- `state.zig`: `KvDtype.rowBytesFor`, `scaleBytesFor`, `positionBytesFor`, `slotOffsetsFor`, `kvBytesFor`,
  `cacheBytesFor`. `Cache.kv_heads` (default 8). `Cache.initFor(r, capacity, schedule, kv, heads)` rejects
  `heads == 0` or `heads > 8`, sets `kv_channels = heads * 128` and asserts the total equals `kvBytesFor`.
  `Cache.init` and the old helpers are 8-head wrappers.
- `snapshot.zig`: `slotBytesFor`, `bytesFor`, `Snap.kv_heads`. `encode` copies `cache.kv_heads` heads and asserts the end
  offset equals `bytesFor(rows, kv, heads)`. `save` sizes with `bytesFor` and records `kv_heads`. `accept` rejects a
  snapshot whose `kv_heads` differs from the cache, or whose bytes are short for the cache's head count.
- `backend.zig`: `streamBytesFor`, `scratchBytesFor`. `createCache` and `warm` call `Cache.initFor(..., place.kvHeads())`
  and assert `kv_channels == place.kvWidth()`. `prefillFn` adds `streamBytesFor(n, place.kvHeads())` to `held`.
  `releaseFn` subtracts `streamBytesFor(cache.capacity, cache.kv_heads)`, the same value, so `held` cannot drift.
  `snapBytes` uses `bytesFor(at, kv, place.kvHeads())`, the size `save` allocates.
- `native/xpu_inkling2.zig`: `contextBytes`, `longest` and the `fixed` budget use the rank's head count. The rank-1
  follower builds its slot caches with `Cache.initFor(..., place.kvHeads())`. Its log line now prints
  `kv heads N`. Rank-1 save, restore and drop go through `snapshot.save` / `snapshot.restore` on `caches[e.slot]`,
  so they use the 4-head layout.
- `group.zig` host test double: its fake save records `bytesFor` and `kv_heads` like the real save.

On one card `place.kvHeads()` is 8. Every size, offset and copy is the same as on `main`.

## Byte math (int8 K/V)

Per position and per K/V side: 8 heads take 1024 + 32 = 1056 bytes. 4 heads take 512 + 16 = 528 bytes.

| quantity | 8 heads (one card, old TP=2) | 4 heads (TP=2 rank) |
| --- | --- | --- |
| `kvBytesFor(131072, .int8, h)` = (40 * 1088 + 8 * 131072) * 2 * pos | 2,306,506,752 B (2.148 GiB) | 1,153,253,376 B (1.074 GiB) |
| `snapshot.bytesFor(125795, .int8, h)` | 2,219,369,984 B (2,116.6 MiB) | 1,110,643,456 B (1,059.2 MiB) |

The snapshot KV part halves exactly. `conv_bytes` (1,916,928 B) stays the same. The per-stream fixed part
(conv, taps, backup, logits) of `cacheBytes` stays the same. The int8 bf16 global copy in the scratch
(`int8GlobalBytes(capacity, heads)`) is now budgeted at 4 heads, which is what `prepareInt8Global` already allocated.

## Audit: 9 to 16 rows from several streams (read only, no fix needed)

`decode_rows = 16`. Every path that takes at most 8 rows checks the row count before it runs, and falls back:

- `wqkv` seg4/seg8 MR (`forward.zig:937`): `rows >= 2 and rows <= 8`. Otherwise the per-projection path runs.
  `dense_q8.seg8` asserts `rows <= 8` and only this branch calls it.
- Head-lazy MR (`forward.zig:1512`): `rows >= 2 and rows <= 8 and segments.len == 1`. Several streams make
  `segments.len > 1`, so it falls back. The `*Mr` asserts (`head_lazy.zig:283-314`, `max_rows = 8`) are only reached there.
- NVFP4 MR experts (`experts.zig:121`, `ngenMrFits`): returns false for `rows > 8`, so `mrFor` returns null and the
  one-row kernels run.
- Down epilogue fast (`forward.zig:1135`): `seg_rows <= 8`. Otherwise `fuse.downEpilogue` runs.
  `downEpilogueFast` asserts `rows <= 8` and only this branch calls it.
- Attention (`forward.zig:693`, `844`, `869`): `rows <= decode_rows` (16) takes the decode path, larger takes the prompt path.
- `draftHeadQ4Topk` (`rows <= 7`) runs on the drafter's rows only, not on the batched target rows.

## Gate

Build on `inference1` CPU, `~/b70/inkling2/v2/wp4d/src`, zig 0.17.0 (`~/b70/stack/zig-x86_64-linux-0.17.0`):

```
zig build test-inkling2-xpu-host test-inkling2-xpu-experts-host test-inkling2-xpu-controls \
  -Dxpu=true -Dxpu-contract=true -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen   -> exit 0, 86/86 tests (79 + 5 + 2)
zig build tf-xpu-inkling2-experts-bench xpu-inkling2-tests xpu-native \
  -Doptimize=ReleaseFast -Dcpu=skylake_avx512 -Dxpu=true -Dxpu-contract=true \
  -Dngen-include=$HOME/b70/stack/oneDNN/third_party/ngen                                  -> exit 0
```

| file | sha256 |
| --- | --- |
| `zig-out/xpu/bin/tensorfold-native` | `1958cfef0929955a6761396a260bf67cba6cccfc736ce123b5d6acfd9850834d` |
| `zig-out/bin/tf-xpu-inkling2-experts-bench` | `11591e3e262146fa83b8484d7a669967af29ab7a4b6b7c1315c19b00b7888a63` |
| `zig-out/bin/tf-xpu-inkling2-logits` | `5872c60f54e0fafcb35eb6a304b65ded5a12fc9b4fe54f9f8cff7cd62325b653` |

New host tests:

- `state.zig`: `kvBytesFor(131072, kv, 8) == 2 * kvBytesFor(131072, kv, 4)` (bf16 and int8), exact int8 values, the
  8-head wrappers equal the `*For(8)` forms. `slotOffsetsFor(ring, kv, 4)` at rings 1088, 131072 and 4096: pieces do
  not overlap, every offset is 64-byte aligned, the total is exact, each piece is half the 8-head piece.
- `snapshot.zig`: `bytesFor(125795, kv, 4)` KV part is half of the 8-head KV part, and the int8 value matches the
  formula with K tile padding. `accept` rejects a 4-head snapshot on an 8-head cache and the reverse, and a short snapshot.

## Not done here

No GPU run. ink-arch runs the TP=2 served check on `inference1` (`--parallel 8 --prompt-cache-gib 6`) and reads the
rank-1 `kv heads 4` log line.
