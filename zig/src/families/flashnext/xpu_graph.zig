//! XPU_L0_GRAPH=1: Level Zero recorded command-list replay of the 1..16-row Flash Next forward pass (decode, verify).
//!
//! The first pass of a shape records every launch and copy into one closed in-order regular list a rank. A later pass
//! of the same shape replays that list with one zeCommandQueueExecuteCommandLists a rank, so the host no longer sets
//! about 5,600 kernel arguments and appends about 560 launches a step. A recorded launch keeps its recorded arguments
//! and group counts. So every input that changes between passes is read on the device at run time:
//!   - the token ids, the PLE rows and the stream position come from pinned host memory (host_ids, host_ple,
//!     host_pos), which the pass copies to the device first;
//!   - the attention prep and QSA-select kernels are the `_dpos` copies of fn_graph_kv.cl, which read pos0 from that
//!     device int;
//!   - every grid that depends on pos0 in the immediate pass is sized for the largest pos0 of its KV bucket, and the
//!     extra work-groups return at once (the stock kernels already have these exits);
//!   - the sparse attention and the merge run with NS = 65 slices: the slices past a row's NKR return, and the merge
//!     reads only the slices that NKR covers, so NS is only a stride.
//! Everything else in a pass (buffers, weights, the sequence's caches and state) is fixed for a key: the sequence
//! address, the rows, in-place or window, the logits mode, the KV bucket and the DFlash2 taps.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");

const max_tp = ld.max_tp;

/// The number of KV buckets; bucket 0 is the dense one.
pub const buckets: usize = 6;
/// The last position end (pos0 + rows) of each bucket. Past the last one a pass runs on the immediate lists.
pub const bucket_end = [buckets]usize{ ld.attn_dense_keys, 8192, 32768, 65536, 131072, 262144 };

/// The KV bucket of a pass that ends at `pos_end` (pos0 + rows), or null past 262144 positions.
/// Bucket 0 (pos_end <= 2051) is dense: no row has more than 512 complete key blocks, so no scores and no select.
pub fn kvBucket(pos_end: usize) ?u8 {
    for (bucket_end, 0..) |end, i| if (pos_end <= end) return @intCast(i);
    return null;
}

/// The most complete key blocks of any row in `bucket` (0 for the dense bucket): bucket_end / 4.
pub fn bucketBlocks(bucket: u8) usize {
    return if (bucket == 0) 0 else bucket_end[bucket] / ld.index_ratio;
}

/// fn_qsa_pool_int8_dpos work-groups of a recorded pass of `rows` rows: at most (rows + 3) / 4 blocks complete at any
/// pos0, and one more work-group is spare. Work-groups past the last complete block return.
pub fn poolGroups(rows: usize) u32 {
    return @intCast((rows + index_ratio - 1) / index_ratio + 1);
}

/// fn_qsa_scores_int8_dpos work-group columns (grid y) in `bucket` with `nb_max` pooled blocks a row of scratch.
/// Columns at or past a tile's complete_max return.
pub fn scoreColumns(bucket: u8, nb_max: usize) u32 {
    return @intCast((@min(bucketBlocks(bucket), nb_max) + 63) / 64);
}

/// The slices of the sparse attention and the merge in a recorded pass: every row has at most 2052 keys.
pub const slices: u32 = ld.max_attn_slices;

const index_ratio = ld.index_ratio;

/// The state that decides whether a pass can replay. All must hold.
pub const Conditions = struct {
    enabled: bool, // XPU_L0_GRAPH=1 and the images loaded
    kv_int8: bool, // XPU_KV_INT8=1: the `_dpos` kernels read the int8 caches
    fast_ctrl: bool, // devs[0].kf_ctrl and acts[0].qsa_fast: the fast select is what the `_dpos` select copies
    profiling: bool, // XPU_PROFILE=1 reads each kernel's event on the host
    rows: usize,
    save_prompt_streams: bool, // a prompt-stream save goes to a caller's buffers
    graph_safe_comm: bool, // TpComm.isGraphSafe: tp 1 (the collectives wait on host-reset events)
    df_row0: usize, // DFlash2 taps that start past row 0 depend on pos0

    pub fn usable(c: Conditions) bool {
        return c.enabled and c.kv_int8 and c.fast_ctrl and !c.profiling and c.rows >= 1 and c.rows <= ld.max_verify_rows and
            !c.save_prompt_streams and c.graph_safe_comm and c.df_row0 == 0;
    }
};

/// What a recorded pass depends on beyond the device-read inputs.
pub const Key = struct {
    seq_ptr: usize,
    rows: u8,
    inplace: bool,
    logits_mode: u8,
    bucket: u8,
    has_df_taps: bool,
    is_tree: bool = false,
    moe_cutoff: bool = false,
    lazy_head: bool = false,
};

pub const Entry = struct {
    key: Key,
    lists: [max_tp]ze.H,
    last_used: u64,
};

/// Recorded passes, at most `capacity`; the least recently used one goes first. The caller destroys the lists of
/// every entry that leaves (put's return value, invalidateSeq and deinit through `dropper.drop(lists)`).
pub const GraphCache = struct {
    pub const capacity: usize = 64;

    entries: [capacity]Entry = undefined,
    len: usize = 0,
    clock: u64 = 0,

    /// The lists recorded for `key`, marked as used now.
    pub fn get(c: *GraphCache, key: Key) ?[max_tp]ze.H {
        for (c.entries[0..c.len]) |*e| if (std.meta.eql(e.key, key)) {
            c.clock += 1;
            e.last_used = c.clock;
            return e.lists;
        };
        return null;
    }

    /// Adds `key` (not in the cache). When full, the least recently used entry leaves and is returned.
    pub fn put(c: *GraphCache, key: Key, lists: [max_tp]ze.H) ?Entry {
        c.clock += 1;
        const fresh: Entry = .{ .key = key, .lists = lists, .last_used = c.clock };
        if (c.len < capacity) {
            c.entries[c.len] = fresh;
            c.len += 1;
            return null;
        }
        var lru: usize = 0;
        for (c.entries[0..c.len], 0..) |e, i| if (e.last_used < c.entries[lru].last_used) {
            lru = i;
        };
        const old = c.entries[lru];
        c.entries[lru] = fresh;
        return old;
    }

    /// Removes every entry of the sequence at `seq_ptr` (freed: its caches and state are gone) through `dropper`.
    pub fn invalidateSeq(c: *GraphCache, seq_ptr: usize, dropper: anytype) void {
        var i: usize = 0;
        while (i < c.len) {
            if (c.entries[i].key.seq_ptr == seq_ptr) {
                dropper.drop(c.entries[i].lists);
                c.len -= 1;
                c.entries[i] = c.entries[c.len];
            } else i += 1;
        }
    }

    /// Removes every entry through `dropper`.
    pub fn deinit(c: *GraphCache, dropper: anytype) void {
        for (c.entries[0..c.len]) |e| dropper.drop(e.lists);
        c.len = 0;
    }
};
