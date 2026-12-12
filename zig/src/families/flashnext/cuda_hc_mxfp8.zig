//! WP5-6: TF_FLASHNEXT_HC_QUANT=off|mxfp8 re-codes each HC layer's two remaining BF16 linears (the down's rows preserved, the up) into MXFP8, and TF_FLASHNEXT_HC_MIX_FAST=1 enables the vectorized HC read-out glue.
const std = @import("std");

pub const quant_flag: [:0]const u8 = "TF_FLASHNEXT_HC_QUANT";
pub const mix_fast_flag: [:0]const u8 = "TF_FLASHNEXT_HC_MIX_FAST";

/// The two accepted readings of the setting's word: `off` (the default) and `mxfp8`.
pub const Quant = enum { off, mxfp8 };

/// `off` on blank or unset; any other word is refused by error, never silently re-typed.
pub fn parseQuant(raw: ?[]const u8) error{InvalidEnvironment}!Quant {
    const raw_or = raw orelse return .off;
    const t = std.mem.trim(u8, raw_or, " \t\r\n");
    if (t.len == 0) return .off;
    return std.meta.stringToEnum(Quant, t) orelse error.InvalidEnvironment;
}

/// The begun setting's word for this process (miss, blank or empty: `off`).
pub fn quantEnv() error{InvalidEnvironment}!Quant {
    const raw = std.c.getenv(quant_flag) orelse return .off;
    return parseQuant(std.mem.span(raw));
}

/// The read-out glue flag, default off: the deliverables route mxfp8 HC through it and never touch the stock glue.
pub fn mixFastOn() bool {
    // a malformed value was already refused at startup, so the plain default stands here
    return @import("sys").environment.read(bool, mix_fast_flag, false) catch false;
}
