//! WP-K14f: overlapped double-buffered async host PLE staging (XPU_PLE_ASYNC=1).
//! One persistent worker thread fills pinned host PLE slabs ahead of Layer 1's H2D copy:
//! - Chunk 0: kicks off slot 0 before Embed + Layer 0, overlaps host gather with GPU Layer 0.
//! - Chunks 1..N: right after chunk t's Layer 1 H2D copy is queued, kicks off slot (1 - cur) for chunk t+1
//!   using `s.history` (already advanced past chunk t), overlapping host gather completely with Layers 1..39!
//! Because every pass finishes with `syncAll()`, slot (1 - cur) is guaranteed no longer read by any H2D copy.

const std = @import("std");
const ple = @import("xpu_ple.zig");

pub const SlotState = enum(u8) {
    idle = 0,
    pending = 1,
    ready = 2,
    failed = 3,
};

pub const Job = struct {
    ids: []const i64 = &.{},
    out: []u16 = &.{},
    pos0: u64 = 0,
    first_tok: i64 = 0,
    last_tok: i64 = 0,
    seq_ptr: u64 = 0,
    gen: u64 = 0,
};

pub const Match = struct { slot: usize, gen: u64 };

pub const PleAsync = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    ngram: *const ple.Ngram,
    slots: [2]Slot = .{ .{}, .{} },
    scratch: [2][]i64 = .{ &.{}, &.{} },
    thread: ?std.Thread = null,
    stopping: std.atomic.Value(bool) = .{ .raw = false },
    generation: u64 = 0,

    const Slot = struct {
        state: SlotState = .idle,
        job: Job = .{},
        err: ?anyerror = null,
        gen: u64 = 0,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, ngram: *const ple.Ngram, ids_len: usize) !PleAsync {
        var pa: PleAsync = .{ .io = io, .ngram = ngram };
        pa.scratch[0] = try gpa.alloc(i64, ids_len);
        errdefer gpa.free(pa.scratch[0]);
        pa.scratch[1] = try gpa.alloc(i64, ids_len);
        return pa;
    }

    pub fn deinit(self: *PleAsync, gpa: std.mem.Allocator) void {
        self.stopWorker();
        for (self.scratch) |sc| {
            if (sc.len > 0) gpa.free(sc);
        }
    }

    /// Stage a job on `slot_idx` using precomputed `ids` (copied into private scratch under lock).
    pub fn start(self: *PleAsync, slot_idx: usize, ids: []const i64, out: []u16, pos0: u64, first_tok: i64, last_tok: i64, seq_ptr: u64) !u64 {
        if (slot_idx > 1) return error.InvalidSlot;
        const s = &self.slots[slot_idx];
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (s.state == .pending) self.done_cond.waitUncancelable(self.io, &self.mutex);
        if (ids.len > self.scratch[slot_idx].len) return error.UnexpectedTensor;
        if (ids.ptr != self.scratch[slot_idx].ptr) @memcpy(self.scratch[slot_idx][0..ids.len], ids);
        self.generation += 1;
        s.job = .{
            .ids = self.scratch[slot_idx][0..ids.len],
            .out = out,
            .pos0 = pos0,
            .first_tok = first_tok,
            .last_tok = last_tok,
            .seq_ptr = seq_ptr,
            .gen = self.generation,
        };
        s.err = null;
        s.state = .pending;
        s.gen = self.generation;
        self.work_cond.signal(self.io);
        return s.gen;
    }

    /// Compute n-gram IDs directly into `scratch[slot_idx]` under lock (never advancing caller history) and start worker.
    pub fn startFromTokens(self: *PleAsync, slot_idx: usize, h: ple.Hash, history: []const i64, tokens: []const u32, out: []u16, pos0: u64, seq_ptr: u64) !u64 {
        if (slot_idx > 1) return error.InvalidSlot;
        const ids_n = tokens.len * h.heads;
        if (ids_n > self.scratch[slot_idx].len) return error.UnexpectedTensor;
        const s = &self.slots[slot_idx];
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (s.state == .pending) self.done_cond.waitUncancelable(self.io, &self.mutex);
        const dst = self.scratch[slot_idx][0..ids_n];
        try ple.computeIds(h, history, tokens, dst);
        self.generation += 1;
        s.job = .{
            .ids = dst,
            .out = out,
            .pos0 = pos0,
            .first_tok = @intCast(tokens[0]),
            .last_tok = @intCast(tokens[tokens.len - 1]),
            .seq_ptr = seq_ptr,
            .gen = self.generation,
        };
        s.err = null;
        s.state = .pending;
        s.gen = self.generation;
        self.work_cond.signal(self.io);
        return s.gen;
    }

    /// Non-blocking check: if either slot holds a pending or ready prefetched job matching this chunk's identity,
    /// return its `(slot, gen)` so the caller can await it at Layer 1 without restarting gather.
    pub fn findPrefetched(self: *PleAsync, seq_ptr: u64, pos0: u64, first_tok: i64, last_tok: i64, rows_dim: usize) ?Match {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (&self.slots, 0..) |*s, i| {
            if (s.state != .pending and s.state != .ready) continue;
            const j = s.job;
            if (j.seq_ptr == seq_ptr and j.pos0 == pos0 and j.first_tok == first_tok and j.last_tok == last_tok and j.out.len == rows_dim) {
                return .{ .slot = i, .gen = s.gen };
            }
        }
        return null;
    }

    /// Block until `(slot_idx, gen)` completes, mark it `.idle`, and return the filled slab.
    pub fn awaitAndConsume(self: *PleAsync, slot_idx: usize, gen: u64) ![]u16 {
        if (slot_idx > 1) return error.InvalidSlot;
        const s = &self.slots[slot_idx];
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (s.state == .pending and s.gen == gen) self.done_cond.waitUncancelable(self.io, &self.mutex);
        if (s.gen != gen) return error.NotStarted;
        if (s.state == .failed) {
            const err = s.err orelse error.PleFillFailed;
            s.state = .idle;
            return err;
        }
        if (s.state != .ready) return error.NotStarted;
        const buf = s.job.out;
        s.state = .idle;
        return buf;
    }

    pub fn spawnWorker(self: *PleAsync) !void {
        self.mutex.lockUncancelable(self.io);
        self.stopping.store(false, .release);
        self.mutex.unlock(self.io);
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    pub fn stopWorker(self: *PleAsync) void {
        if (self.thread) |t| {
            self.mutex.lockUncancelable(self.io);
            self.stopping.store(true, .release);
            self.work_cond.signal(self.io);
            self.done_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
            t.join();
            self.thread = null;
        }
        self.discardPending();
    }

    pub fn discardPending(self: *PleAsync) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        // Wait any currently running fill? No — just bump generation so in-flight worker won't mark ready.
        self.generation += 1;
        for (&self.slots) |*s| {
            s.state = .idle;
            s.job = .{};
            s.err = null;
            s.gen = self.generation;
        }
        self.done_cond.broadcast(self.io);
    }

    fn workerMain(self: *PleAsync) void {
        self.mutex.lockUncancelable(self.io);
        while (true) {
            if (self.stopping.load(.acquire)) break;
            var idx: ?usize = null;
            for (&self.slots, 0..) |*s, i| {
                if (s.state == .pending) {
                    idx = i;
                    break;
                }
            }
            const i = idx orelse {
                self.work_cond.waitUncancelable(self.io, &self.mutex);
                continue;
            };
            const s = &self.slots[i];
            const j = s.job;
            const job_gen = s.gen;
            const ngram = self.ngram;
            self.mutex.unlock(self.io);
            const res = ngram.fillIds(j.ids, j.out);
            self.mutex.lockUncancelable(self.io);
            if (self.stopping.load(.acquire)) {
                s.state = .idle;
                self.mutex.unlock(self.io);
                return;
            }
            if (s.state != .pending or s.gen != job_gen) {
                self.work_cond.signal(self.io);
                continue;
            }
            if (res) |_| s.state = .ready else |e| {
                s.state = .failed;
                s.err = e;
            }
            self.done_cond.broadcast(self.io);
            self.work_cond.signal(self.io);
        }
        self.mutex.unlock(self.io);
    }
};
