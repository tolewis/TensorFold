// XPU_MOE_CUTOFF=1..512: prefix-safe MoE expert-cutoff kernels of the Flash Next verify pass (xpu_moe_cutoff.zig).
//
// A head-drafted verify window (w.held = rows - 1, no copy tokens, no tree) may cut off a speculative row r whose
// live picks push the per-layer unique routed-expert budget past the cap. Every sequence mixer (GDN recurrence,
// QSA causal attention, PLE causal dilated conv) is strictly causal inside the window, so cutting row r and all
// deeper rows keeps rows 0..r-1 bit-identical: their KV entries, GDN saved projections, PLE saved rows, DFlash2
// taps and sampled tokens never read a cut row. LIVE_MASK bits only go 1 -> 0 (init seeds them, both writer
// kernels only clear), so a row cut at layer l stays cut at every later layer l' >= l.
//
// The kernels are device-driven (zero host syncs) and read the device LIVE_MASK, the picks, and the multislot
// table, so recorded XPU_L0_GRAPH=1 command lists (xpu_graph.zig AND xpu_multislot.zig) replay unchanged. The
// budget counts NEW global expert ids in PICK (top-k ids are distinct within a row; first_e = 0 raw route ids on
// TP without ishard; never local_e, or ranks would disagree about which row got cut). Build: -DFN_SHAPE=35
// (FN_EXPERTS 256, FN_TOPK 8, FN_SLOTS 9) or -DFN_SHAPE=125 (512, 10, 11); both SIMD16, 128 GRF, 0 B spill:
//   fn_moe_cutoff_init        — seeds LIVE_MASK[0] = (1 << total_rows) - 1.
//   fn_moe_cutoff_mr         — 2..16 rows: budget sweep (single-stream or the multislot round-robin depth sweep),
//                             then either the full 2..16-row re-compaction over the live picks
//                             (already_compacted = 0; replaces fn_moe_compact / the clean tail, sentinel lines
//                             clean: a dead row ends with ROW_LIST[r*FN_SLOTS+0] = -1) or the mask-only fast
//                             path: full mask (nothing cut) returns in < 0.5 us without touching
//                             ACTIVE/EXP_GRP/N_ACT/ROW_LIST (already_compacted = 1).
//   fn_moe_cutoff_multi_picks — 17..48 rows: the same multislot sweep and PICK sentinels only; the following
//                             fn_moe_compact64 / fn_moe_compact128 skips every sentinel pick (le = -1 - first_e
//                             < 0) and writes each dead row's -1 tail itself.
//
// total_rows <= 48 < 64 keeps the mask in one u64. Same packing as fn_fuse_fast.cl: PICK/ROW_LIST stride
// FN_SLOTS, ACTIVE = (pr << 14) | (ps << 10) | ple, EXP_GRP = (e << 22) | (c << 16) | p0, N_ACT = (groups,
// pairs), each live ROW_LIST row ends with -1. Anchor row 0 (single) and every anchor row (multislot) are never
// cut, even when the anchors alone exceed cutoff_cap.

#ifndef FN_MOE_ISHARD
#define FN_MOE_ISHARD 1
#endif
#ifndef FN_SHAPE
#define FN_SHAPE 125
#endif
#if FN_SHAPE == 35
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#elif FN_SHAPE == 125
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#else
#error "Unsupported FN_SHAPE"
#endif

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

// MultiSlotMeta byte offsets (xpu_multislot.zig `Meta`, max_multi_slots = 8; the Zig test checks each one).
#define MS_MAX_SLOTS 8
#define MS_BYTES 20544
#define MS_OFF_POS0 0
#define MS_OFF_ROW_START 32
#define MS_OFF_ROW_LEN 64
#define MS_OFF_HEADER 96 // header[0] = slots, [1] = total, [2] = max_len, [3] = pos_end (int entries)

// One budget unit: mark a live pick into the local seen[] array and count ids never seen before. Per-row top-k
// ids are distinct, so per-pick "not seen" adds the exact new count. Sentinel (-1) never budgets.
static inline int moe_cutoff_mark(local uint *seen, const int fill) {
  if (fill < 0 || fill >= FN_EXPERTS) return 0;
  const uint bit = 1u << (fill % 32);
  if ((seen[fill / 32] & bit) == 0) {
    seen[fill / 32] |= bit;
    return 1;
  }
  return 0;
}

static inline int moe_cutoff_count_row(local const uint *seen, global const int *row_picks) {
  int added = 0;
  for (int k = 0; k < FN_TOPK; k++) {
    const int fill = row_picks[k];
    if (fill < 0 || fill >= FN_EXPERTS) continue;
    bool dup = false;
    for (int j = 0; j < k; j++) {
      if (row_picks[j] == fill) dup = true;
    }
    if (!dup && (seen[fill / 32] & (1u << (fill % 32))) == 0u) added += 1;
  }
  return added;
}

static inline void moe_cutoff_mark_row(local uint *seen, global const int *row_picks) {
  for (int k = 0; k < FN_TOPK; k++) (void)moe_cutoff_mark(seen, row_picks[k]);
}

// Clear mask bits lo..hi (inclusive). total_rows <= 48 < 64, so hi <= 47.
static inline ulong moe_cutoff_clear(ulong mask, int lo, int hi) {
  if (lo < 0) lo = 0;
  if (hi < lo) return mask;
  if (hi > 63) hi = 63;
  if (lo == 0) return mask & ~(((ulong)1 << (hi + 1)) - 1UL);
  return mask & ~(((ulong)1 << (hi + 1)) - (1UL << lo));
}

// fn_moe_cutoff_init: seed LIVE_MASK[0] = (1 << total_rows) - 1; every layer keeps only shrinking live counts.
KERNEL(16) void fn_moe_cutoff_init(global ulong *LIVE_MASK, int total_rows) {
  const int lane = get_sub_group_local_id();
  if (lane == 0) LIVE_MASK[0] = total_rows >= 64 ? ~0UL : ((1UL << total_rows) - 1UL);
}

// FN_MS_I32(off, i): the i-th int starting at byte offset `off` of MS_META.
#define MS_MS_I32(off, i) (MS_META[((off) >> 2) + (i)])

// fn_moe_cutoff_mr: phase A (tid 0): walk LIVE_MASK, decide the cut mask (single-stream: rows 0..R-1, anchor =
// row 0; multislot: anchors marked then the round-robin depth sweep d = 1..max_len - 1), write LIVE_MASK once,
// sentinel-clear PICK on every cut row, barrier = device round-trip. Phase B: already_compacted = 0 runs the
// exact fn_route_topk_compact_mr_fast tail over the live picks in PICK; already_compacted = 1 returns at once
// (< 0.5 us) when every row stayed live, or re-compacts when any speculative row was cut.
KERNEL(256) void fn_moe_cutoff_mr(global int *restrict PICK, global int *restrict ACTIVE, global int *restrict EXP_GRP, global int *restrict N_ACT,
                                  global int *restrict ROW_LIST, global ulong *restrict LIVE_MASK, global const int *restrict MS_META, int R, int first_e,
                                  int local_e, int cutoff_cap, int is_multislot, int already_compacted) {
  local uint seen[FN_EXPERTS / 32]; // 64 B: 8 uints on 35B, 16 uints on 125B
  local ulong mask_seen;
  const int tid = get_local_id(0);
  if (R <= 0) return;
  const ulong full_mask = (R >= 64) ? ~0UL : ((1UL << R) - 1UL);
  if (tid == 0) {
    for (int x = 0; x < FN_EXPERTS / 32; x++) seen[x] = 0u;
    ulong mask = LIVE_MASK[0] & full_mask;
    if (cutoff_cap < 0) cutoff_cap = 0;
    if (is_multislot == 1) {
      const int slots = MS_MS_I32(MS_OFF_HEADER, 0);
      if (slots > 0 && slots <= MS_MAX_SLOTS) {
        int unique = 0;
        for (int s = 0; s < slots; s++) { // anchor rows: marked and counted, never cut
          const int r = MS_MS_I32(MS_OFF_ROW_START, s);
          if (r < 0 || r >= R) continue;
          mask |= (1UL << r);
          for (int k = 0; k < FN_TOPK; k++) unique += moe_cutoff_mark(seen, PICK[(long)r * FN_SLOTS + k]);
        }
        const int maxlen = MS_MS_I32(MS_OFF_HEADER, 2);
        uint slot_cut = 0u;
        for (int d = 1; d < maxlen && d < 48; d++) {
          for (int s = 0; s < slots; s++) {
            const int rs = MS_MS_I32(MS_OFF_ROW_START, s), len = MS_MS_I32(MS_OFF_ROW_LEN, s);
            if (d >= len || ((slot_cut >> s) & 1u) != 0u || rs < 0 || len <= 0 || rs + len > R) continue;
            const int r = rs + d;
            if (((mask >> (long)r) & 1UL) == 0UL) { // killed at an earlier layer: keep the tail cut, end the slot
              slot_cut |= 1u << s;
              mask = moe_cutoff_clear(mask, rs + d, rs + len - 1);
              continue;
            }
            const int added = moe_cutoff_count_row(seen, PICK + (long)r * FN_SLOTS);
            if (unique + added > cutoff_cap) {
              slot_cut |= 1u << s;
              mask = moe_cutoff_clear(mask, rs + d, rs + len - 1);
            } else {
              moe_cutoff_mark_row(seen, PICK + (long)r * FN_SLOTS);
              mask |= (1UL << r);
              unique += added;
            }
          }
        }
      }
    } else if (is_multislot == 2) {
      // Subtree-closed DDTree cutoff (MS_META points to fn_tree_meta; bytes 0..32 hold ushort anc_mask[16]):
      // pruning a node kills only that node and its descendants, preserving live sibling helper branches.
      global const ushort *anc = (global const ushort *)MS_META;
      int unique = 0;
      mask |= 1UL;
      for (int k = 0; k < FN_TOPK; k++) unique += moe_cutoff_mark(seen, PICK[k]); // root 0 = mandatory anchor
      for (int r = 1; r < R && r < 16; r++) {
        const ulong req = (ulong)(anc[r] & (ushort)~(1u << r));
        if (((mask >> (long)r) & 1UL) == 0UL || (mask & req) != req) {
          mask &= ~(1UL << r);
          continue;
        }
        const int added = moe_cutoff_count_row(seen, PICK + (long)r * FN_SLOTS);
        if (unique + added > cutoff_cap) {
          mask &= ~(1UL << r);
          continue;
        }
        moe_cutoff_mark_row(seen, PICK + (long)r * FN_SLOTS);
        mask |= (1UL << r);
        unique += added;
      }
    } else {
      int unique = 0;
      mask |= 1UL;
      for (int k = 0; k < FN_TOPK; k++) unique += moe_cutoff_mark(seen, PICK[k]); // row 0 = mandatory anchor
      for (int r = 1; r < R && r < 64; r++) {
        if (((mask >> (long)r) & 1UL) == 0UL) { // killed in an earlier layer: clear the rest, stop
          mask &= (1UL << r) - 1UL;
          break;
        }
        const int added = moe_cutoff_count_row(seen, PICK + (long)r * FN_SLOTS);
        if (unique + added > cutoff_cap) {
          mask &= (1UL << r) - 1UL;
          break;
        }
        moe_cutoff_mark_row(seen, PICK + (long)r * FN_SLOTS);
        mask |= (1UL << r);
        unique += added;
      }
    }
    if (mask != full_mask) {
      for (int r = 0; r < R && r < 64; r++) {
        if (((mask >> (long)r) & 1UL) == 0UL) {
          for (int k = 0; k < FN_TOPK; k++) PICK[(long)r * FN_SLOTS + k] = -1;
        }
      }
    }
    LIVE_MASK[0] = mask;
    mask_seen = mask;
  }
  barrier(CLK_LOCAL_MEM_FENCE); // device round-trip: every sub-group reads the new mask & updated PICK
  if (already_compacted && mask_seen == full_mask) return;
  const int live = (R > 16) ? 16 : R;
  if (live <= 0) return;
  // Phase B: the exact fn_route_topk_compact_mr_fast tail over the live picks in PICK (sentinel rows skip via
  // ple < 0; each live row ends with its -1 terminator). The picking thread walks its own FN_TOPK slots with
  // lane-exact atomics, so the pair order matches fn_route_topk_compact_mr_fast bit for bit.
  const int picks = live * FN_TOPK;
  const int e_per = (FN_EXPERTS + 255) / 256;
  local int emask[FN_EXPERTS];
  local int estart[FN_EXPERTS];
  local uint rmask[16];
  local int sg_c[16], sg_g[16];
  for (int e = tid; e < FN_EXPERTS; e += 256) emask[e] = 0u;
  if (tid < 16) rmask[tid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);
  int ple = -1;
  if (tid < picks) {
    const int pr = tid / FN_TOPK, ps = tid - pr * FN_TOPK;
    const int e = PICK[(long)pr * FN_SLOTS + ps];
    ple = e - first_e;
    if (e < 0 || ple < 0 || ple >= local_e) ple = -1;
    if (ple >= 0) {
      atomic_or(&emask[ple], 1u << (uint)pr);
      atomic_or(&rmask[pr], 1u << (uint)ps);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[8];
  int cs = 0, gs = 0;
  for (int i = 0; i < e_per; i++) {
    const int e = tid * e_per + i;
    c[i] = e < local_e ? (int)popcount(emask[e]) : 0;
    cs += c[i];
    gs += c[i] > 0 ? 1 : 0;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < 16; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  for (int i = 0; i < e_per; i++) {
    const int e = tid * e_per + i;
    if (c[i] > 0) {
      EXP_GRP[g0] = (e << 22) | (c[i] << 16) | p0;
      estart[e] = p0;
      p0 += c[i];
      g0 += 1;
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = tid; i < picks; i += 256) {
    const int pr = i / FN_TOPK, ps = i - pr * FN_TOPK;
    const int e = PICK[(long)pr * FN_SLOTS + ps];
    const int silly = e - first_e;
    const int silly2 = e < 0 ? -1 : silly;
    if (pr < live && silly2 >= 0 && silly2 < local_e) {
      const int pair = estart[silly2] + __builtin_popcount(emask[silly2] & ((1u << pr) - 1u));
      ACTIVE[pair] = (pr << 14) | (ps << 10) | silly2;
      ROW_LIST[(long)pr * FN_SLOTS + __builtin_popcount(rmask[pr] & ((1u << ps) - 1u))] = pair;
    }
  }
  for (int rid = tid; rid < live; rid += 256) ROW_LIST[(long)rid * FN_SLOTS + (int)__builtin_popcount(rmask[rid] & (uint)0xFFFFu)] = -1;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int junk = (int)mask_seen; // pairing thread used the {} above; the barrier is the close of phase B
  (void)junk;
}

// fn_moe_cutoff_multi_picks: the same multislot round-robin sweep (anchors marked, never cut; depth sweep with
// the cap) applied to the 17..48-row shared verify pass, then PICK sentinels only on every cut row;
// fn_moe_compact64 / fn_moe_compact128 run unchanged right after and skip the sentinel picks (le = -1 -
// first_e < 0) and write the dead rows' -1 tails themselves. GRID: WG = 16, dims (1, 1, 1); tid 0 seeds and
// writes the mask, everyone round-trips at the single closing barrier.
KERNEL(16) void fn_moe_cutoff_multi_picks(global int *restrict PICK, global ulong *restrict LIVE_MASK, global const int *restrict MS_META, int R,
                                         int cutoff_cap, int first_e) {
  (void)first_e;
  const int tid = get_local_id(0);
  local uint seen[FN_EXPERTS / 32];
  if (R <= 0) return;
  const ulong full_mask = (R >= 64) ? ~0UL : ((1UL << R) - 1UL);
  if (tid == 0) {
    for (int x = 0; x < FN_EXPERTS / 32; x++) seen[x] = 0u;
    if (cutoff_cap < 0) cutoff_cap = 0;
    const int slots = MS_MS_I32(MS_OFF_HEADER, 0);
    if (slots > 0 && slots <= MS_MAX_SLOTS) {
      ulong mask = LIVE_MASK[0] & full_mask;
      int unique = 0;
      for (int s = 0; s < slots; s++) { // anchor rows: marked and counted, never cut
        const int r = MS_MS_I32(MS_OFF_ROW_START, s);
        if (r < 0 || r >= R) continue;
        mask |= (1UL << r);
        for (int k = 0; k < FN_TOPK; k++) unique += moe_cutoff_mark(seen, PICK[(long)r * FN_SLOTS + k]);
      }
      uint slot_cut = 0u;
      const int maxlen = MS_MS_I32(MS_OFF_HEADER, 2);
      for (int d = 1; d < maxlen && d < 48; d++) {
        for (int s = 0; s < slots; s++) {
          const int rs = MS_MS_I32(MS_OFF_ROW_START, s), len = MS_MS_I32(MS_OFF_ROW_LEN, s);
          if (d >= len || ((slot_cut >> s) & 1u) != 0u || rs < 0 || len <= 0 || rs + len > R) continue;
          const int r = rs + d;
          if (((mask >> (long)r) & 1UL) == 0UL) {
            slot_cut |= 1u << s;
            mask = moe_cutoff_clear(mask, rs + d, rs + len - 1);
            continue;
          }
          const int added = moe_cutoff_count_row(seen, PICK + (long)r * FN_SLOTS);
          if (unique + added > cutoff_cap) {
            slot_cut |= 1u << s;
            mask = moe_cutoff_clear(mask, rs + d, rs + len - 1);
          } else {
            moe_cutoff_mark_row(seen, PICK + (long)r * FN_SLOTS);
            mask |= (1UL << r);
            unique += added;
          }
        }
      }
      LIVE_MASK[0] = mask;
      if (mask != full_mask) {
        for (int r = 0; r < R && r < 64; r++) {
          if (((mask >> (long)r) & 1UL) == 0UL) {
            for (int k = 0; k < FN_TOPK; k++) PICK[(long)r * FN_SLOTS + k] = -1;
          }
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}