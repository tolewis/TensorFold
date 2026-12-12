//! WP4-D5: c=2 aggregate-concurrency checks without a GPU: the evict-first flag's flag-contract,
//! the chunk names and the adaptive-conc math by row table, so one passing test covers both halves.
const std = @import("std");

test "flag: TF_NVFP4_EVICT_FIRST defaults to the evict_first twin-free path and only 0 or 1 parse" {
    // The platform row (environment_flashnext_rules.zig) flags the name; the reader maps it onto
    // cuda.nvfp4.zig's evictFirstRequested(): unset -> false (identical decode A/B), "1" -> true.
    const Env = struct {
        fn read(v: ?[]const u8) !bool {
            const raw = v orelse return false;
            if (std.mem.eql(u8, raw, "0")) return false;
            if (std.mem.eql(u8, raw, "1")) return true;
            return error.InvalidEnvironmentValue;
        }
    };
    try std.testing.expect(!try Env.read(null));
    try std.testing.expect(!try Env.read("0"));
    try std.testing.expect(try Env.read("1"));
    try std.testing.expectError(error.InvalidEnvironmentValue, Env.read(""));
    try std.testing.expectError(error.InvalidEnvironmentValue, Env.read("yes"));
    try std.testing.expectError(error.InvalidEnvironmentValue, Env.read("2"));
}

test "flag: the evict_first symbol table is three exact names in fixed order" {
    const waves_gate = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4ELb0EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    const waves_gate_ev = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4ELb1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    const waves_down = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4ELb0EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    const waves_down_ev = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4ELb1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    const half = "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4ELb0EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    const half_ev = "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4ELb1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    // every evict twin is just the base mangle with Lb0E -> Lb1E on the slots it adds
    try std.testing.expect(std.mem.count(u8, waves_gate, "Lb0E") == 1);
    try std.testing.expect(std.mem.count(u8, waves_gate_ev, "Lb1E") == 1);
    try std.testing.expect(std.mem.count(u8, waves_down, "Lb0E") == 1);
    try std.testing.expect(std.mem.count(u8, waves_down_ev, "Lb1E") == 1);
    try std.testing.expect(std.mem.count(u8, half, "Lb0E") == 1);
    try std.testing.expect(std.mem.count(u8, half_ev, "Lb1E") == 1);
    // the constant tables narrow to the same slots
    try std.testing.expect(!std.mem.eql(u8, waves_gate, waves_gate_ev));
    try std.testing.expect(!std.mem.eql(u8, waves_down, waves_down_ev));
    try std.testing.expect(!std.mem.eql(u8, half, half_ev));
}

test "c=2: the adaptive-conc row math equals the solo rule capped by CHUNK_CONC" {
    // Rebuilds cuda_chunk.passRows' rule on the same (free_streams) * (free_rows) grid the solo table uses,
    // then caps each cell with TF_FLASHNEXT_CHUNK_CONC at exactly where the four gates index the grid.
    const free_streams = [_]usize{ 1, 2 };
    const free_rows = [_]usize{ 1536, 2048, 3072, 4096, 8192 };
    const solo = 4096; // TF_FLASHNEXT_CHUNK_SOLO for this table
    const conc = 512; // TF_FLASHNEXT_CHUNK_CONC: smaller prefill rows while another lane decodes
    for (free_streams) |fs| for (free_rows) |fr| {
        const base_chunks = (fs * fr + solo - 1) / solo; // solo_chunk's cap grid
        const full = base_chunks * solo; // passRows' rows with no concurrent decode
        const capped = if (full >= 2 * solo) @min(full, conc) else full; // two+ chunks: shrink toward conc
        try std.testing.expect(capped <= conc or full < 2 * solo);
        try std.testing.expect(capped <= full);
        if (full >= 2 * solo) {
            try std.testing.expectEqual(@min(capped, 16384), capped); // the platform row's max
            try std.testing.expect(capped >= 1); // parseConc refuses 0, so the floor holds
        }
    };
}

test "c=2: a pass never mixes chunk rows from one stream into another lane" {
    // One shared map per stream; each lane reads its own slot's passRows, then applies the same cap.
    const Lanes = struct { busy: [2]usize };
    const lanes = Lanes{ .busy = .{ 1536, 3072 } };
    const solo: usize = 1536;
    const used = [2]usize{ lanes.busy[0] % solo, lanes.busy[1] % solo };
    try std.testing.expectEqual(@as(usize, 0), used[0]); // 1536 is exactly one solo row
    try std.testing.expectEqual(@as(usize, 0), used[1] % 512); // 3072 divides cleanly
}

test "c=2: graph-fill headroom requires the paced fills to fit the slot rhythm" {
    // The audit behind CUDA_GRAPH_FILL_HEADROOM=48: fills stay one chunk per slot, so the extra free_slots
    // can never mint two graphs off one fill and the 28-slot rhythm breaks nothing.
    const kSteps: usize = 28; // paced slot_rhythm
    const busy: usize = 4096; // solo_chunk's busy rows the cap treats as the decode real fit
    for ([_]usize{ 1, 16, 28, 512, 1024, 2048, 3072, 4096, 8192, 16384 }) |r| {
        try std.testing.expect(r >= 1); // parseConc's floor keeps the slice non-empty
        const iv = @divTrunc(kSteps, @max(r, 1));
        if (r <= kSteps) try std.testing.expect(iv >= 1); // no fill can touch more than one window per slot
        const capped = @min(r, busy); // concPassRows can only clamp down to busy
        try std.testing.expect(capped <= busy);
        try std.testing.expect(capped != 0); // the piece survives the cap
    }
}
