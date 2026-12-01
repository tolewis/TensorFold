//! TF_DS_PROMPT_GEMM_ROWS: the rows over which a prompt chunk's dense linears take the prefill GEMM (else the layer's
//! own glinear group). The parsing and the path choice. Pure: no cuda import.
//! The two paths round differently, so a token's bits can differ between them. Unset, nothing changes.
//! A short prompt piece (a pass cut at a kept state, the replay cut of TF_DS_TURN_KEEP) of at most 128 rows takes the
//! group while the same rows inside a longer pass take the GEMM: a lower switch keeps such a piece on the GEMM.
const std = @import("std");

pub const gemm_env: [:0]const u8 = "TF_DS_PROMPT_GEMM_ROWS";

/// Chunks over this many rows take the prefill GEMM for the dense linears; unset: the served 128.
pub const default_gemm = 128;
/// The glinear group takes 1..128 rows; a GEMM under 16 rows would be a 1-row tile of padding.
pub const min_gemm = 16;
pub const max_gemm = 128;

pub const gemm_hint = std.fmt.comptimePrint("{s}: the rows over which a prompt chunk's dense linears take the prefill GEMM, {d} to {d} (unset: {d})", .{ gemm_env, min_gemm, max_gemm, default_gemm });

pub fn validGemm(rows: usize) bool {
    return rows >= min_gemm and rows <= max_gemm;
}

/// TF_DS_PROMPT_GEMM_ROWS's text as the GEMM's switch (error.BadPromptGemmRows: not a number or outside 16..128).
pub fn parseGemm(text: []const u8) error{BadPromptGemmRows}!usize {
    const rows = std.fmt.parseInt(usize, std.mem.trim(u8, text, " "), 10) catch return error.BadPromptGemmRows;
    if (!validGemm(rows)) return error.BadPromptGemmRows;
    return rows;
}

/// The GEMM's switch from the environment, the same read on every rank (unset: the default).
pub fn gemmFromEnv() error{BadPromptGemmRows}!usize {
    const v = std.c.getenv(gemm_env) orelse return default_gemm;
    return parseGemm(std.mem.span(v));
}

/// Whether `m` rows of a dense linear take the prefill GEMM (else the glinear group).
pub fn denseOnGemm(m: usize, gemm: usize) bool {
    return m > gemm;
}

/// The switch as the ranks' settings carry it: 0 for the default, so a rank built before the switch agrees.
pub fn wire(gemm: usize) u32 {
    return if (gemm == default_gemm) 0 else @intCast(gemm);
}

const expectEqual = std.testing.expectEqual;

test "TF_DS_PROMPT_GEMM_ROWS takes 16 to 128 rows and nothing else" {
    try expectEqual(@as(usize, 16), try parseGemm("16"));
    try expectEqual(@as(usize, 90), try parseGemm("90"));
    try expectEqual(@as(usize, 128), try parseGemm(" 128"));
    for ([_][]const u8{ "", "0", "1", "15", "129", "2048", "-16", "16.5", "x", "0x20", "32,", "99999999999999999999" }) |bad| {
        try std.testing.expectError(error.BadPromptGemmRows, parseGemm(bad));
    }
}

test "the default keeps the served path: the GEMM from 129 rows" {
    try std.testing.expect(!denseOnGemm(128, default_gemm) and denseOnGemm(129, default_gemm));
    try expectEqual(@as(u32, 0), wire(default_gemm));
    try expectEqual(@as(u32, 16), wire(16));
}

test "the dense path at 63, 64, 100, 128 and 129 rows" {
    const rows = [_]usize{ 63, 64, 100, 128, 129 };
    const unset = [_]bool{ false, false, false, false, true };
    const g64 = [_]bool{ false, false, true, true, true };
    const g16 = [_]bool{ true, true, true, true, true };
    for (rows, unset, g64, g16) |n, a, b, c| {
        try expectEqual(a, denseOnGemm(n, default_gemm));
        try expectEqual(b, denseOnGemm(n, 64));
        try expectEqual(c, denseOnGemm(n, min_gemm));
    }
}
