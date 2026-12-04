//! The checkpoint shape Flash Next serves: the 125B default, or the Qwen4-35B-A3B shape with -Dflashnext-35b=true.
const opts = @import("flashnext_options");

/// True when built with -Dflashnext-35b=true: the Qwen4-35B-A3B (qwen4_moe) checkpoint shape.
pub const is_35b: bool = opts.is_35b;

/// Layer counts: 40 layers, 30 linear (DeltaNet), 10 full-attention (every 4th).
pub const layers_n: usize = if (is_35b) 40 else 48;
pub const linear_n: usize = if (is_35b) 30 else 36;
pub const attn_n: usize = if (is_35b) 10 else 12;

/// Hidden size and the wide/low ranks of the hyper-connection.
pub const dims: usize = if (is_35b) 2048 else 2560;
pub const wide: usize = if (is_35b) 8192 else 10240;
pub const low: usize = if (is_35b) 256 else 320;

/// Experts: 256 routed (8 per token) + shared, 512 wide.
pub const experts_n: usize = if (is_35b) 256 else 512;
pub const moe_w: usize = if (is_35b) 512 else 640;
pub const slots: usize = if (is_35b) 9 else 11; // top_k + 1
pub const top_k: usize = slots - 1;

/// Attention: 16 q heads, 2 kv heads, head_dim 256.
pub const q_heads: usize = if (is_35b) 16 else 24;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 256;
pub const half: usize = 32;
pub const index_heads: usize = 4;
pub const index_dim: usize = 128;
pub const index_ratio: usize = 4;

/// GDN (DeltaNet): nk=16, nv=32, dk=128, dv=128, taps=4.
pub const gdn_nk: usize = 16;
pub const gdn_nv: usize = if (is_35b) 32 else 48;
pub const gdn_dk: usize = 128;
pub const gdn_dv: usize = 128;
pub const gdn_taps: usize = 4;

/// The output projections: proj_n (full + linear), out_k (value dim).
pub const proj_n: usize = if (is_35b) 9856 else 13952;
pub const out_k: usize = if (is_35b) 4096 else 6144;

/// Full GDN state: nv * dv * dk.
pub const state_n: usize = gdn_nv * gdn_dv * gdn_dk;

/// How many stream copies of the hidden row the engine keeps (4 both shapes).
pub const streams: usize = 4;

/// Vocab and index constants are identical in both shapes.
pub const vocab: usize = 248320;

/// Heads: full (1 rank) and half (2 ranks).
pub const heads_full = .{ .nk = gdn_nk, .nv = gdn_nv, .q = q_heads, .kv = kv_heads };
pub const heads_half = .{ .nk = gdn_nk / 2, .nv = gdn_nv / 2, .q = q_heads / 2, .kv = kv_heads / 2 };
