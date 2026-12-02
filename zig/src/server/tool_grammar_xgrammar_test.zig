//! tool_grammar's auto grammars through a real libtfgrammar (zig build test-grammar-tools), a character a token.
const std = @import("std");
const sys = @import("sys");
const lanes = @import("lanes");
const json = @import("json");
const built = @import("grammar_library");
const tool_grammar = @import("tool_grammar.zig");
const offered = @import("tool_grammar_auto_test.zig").offered;

const ascii = blk: {
    var s: [95]u8 = undefined;
    for (&s, 0..) |*c, i| c.* = @intCast(0x20 + i);
    break :blk s;
};

/// Tokens across a structural tag's edges: text into a begin, the begin into JSON, JSON into the end, the end out.
const straddles = [_][]const u8{ "ng <wea", "ther>{\"ci", "ty\":\"Oslo\"}</wea", "ther> ok" };

/// The stop token, printable ASCII, blanks and DSML's fullwidth bar (a reply a character a token), then `straddles`.
const vocab = blk: {
    var v: [ascii.len + 4 + straddles.len][]const u8 = undefined;
    v[0] = "<eos>";
    for (v[1 .. ascii.len + 1], 0..) |*t, i| t.* = ascii[i..][0..1];
    v[ascii.len + 1] = "\n";
    v[ascii.len + 2] = "\t";
    v[ascii.len + 3] = "｜";
    for (v[ascii.len + 4 ..], straddles) |*t, s| t.* = s;
    break :blk v;
};
const words = (vocab.len + 31) / 32;

pub const Lib = struct {
    f: lanes.grammar.Library,
    h: *anyopaque,

    pub fn open(a: std.mem.Allocator) !Lib {
        var dl = try sys.DynLib.open(built.library);
        var f: lanes.grammar.Library = undefined;
        const info = @typeInfo(lanes.grammar.Library).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(f, name) = if (@typeInfo(T) == .optional) dl.lookup(@typeInfo(T).optional.child, "tfg_" ++ name) else dl.lookup(T, "tfg_" ++ name) orelse return error.MissingSymbol;
        }
        var text: std.ArrayList(u8) = .empty;
        try text.appendSlice(a, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
        for (vocab, 0..) |v, i| {
            if (i > 0) try text.append(a, ',');
            try text.print(a, "{f}:{d}", .{ std.json.fmt(v, .{}), i });
        }
        try text.appendSlice(a, "}},\"decoder\":{\"type\":\"Fuse\"}}");
        var err: [512]u8 = undefined;
        const stops = [_]i32{0};
        const h = f.open(text.items.ptr, text.items.len, vocab.len, &stops, 1, &err, err.len) orelse return error.GrammarSetup;
        return .{ .f = f, .h = h };
    }

    /// Whether the grammar takes `reply` a character a token and may then stop.
    pub fn admits(l: Lib, g: *anyopaque, reply: []const u8) !bool {
        const m = l.f.matcher(g) orelse return error.Matcher;
        defer l.f.matcher_free(m);
        var i: usize = 0;
        while (i < reply.len) {
            const n = try std.unicode.utf8ByteSequenceLength(reply[i]);
            if (!try l.step(m, reply[i..][0..n])) return false;
            i += n;
        }
        return l.mayStop(m);
    }

    /// Whether the grammar takes `tokens`, each a whole vocabulary entry, and may then stop.
    pub fn takes(l: Lib, g: *anyopaque, tokens: []const []const u8) !bool {
        const m = l.f.matcher(g) orelse return error.Matcher;
        defer l.f.matcher_free(m);
        for (tokens) |t| if (!try l.step(m, t)) return false;
        return l.mayStop(m);
    }

    fn step(l: Lib, m: *anyopaque, token: []const u8) !bool {
        const id = for (vocab[1..], 1..) |v, t| {
            if (std.mem.eql(u8, v, token)) break t;
        } else return error.NotInVocab;
        return switch (l.f.accept(m, @intCast(id))) {
            1 => true,
            0 => false,
            else => error.Accept,
        };
    }

    fn mayStop(l: Lib, m: *anyopaque) !bool {
        var bits: [words]u32 = @splat(0);
        if (l.f.fill(m, @ptrCast(&bits), words) != 0) return error.Fill;
        return bits[0] & 1 != 0;
    }
};

const Case = struct { style: tool_grammar.Style, reply: []const u8, ok: bool, what: []const u8 };

fn dsml(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"" ++ name ++ "\">\n" ++ params ++ "</｜DSML｜invoke>\n</｜DSML｜function_calls>";
}

fn param(comptime key: []const u8, comptime string: bool, comptime v: []const u8) []const u8 {
    return "<｜DSML｜ parameter name=\"" ++ key ++ "\" string=\"" ++ (if (string) "true" else "false") ++ "\">" ++ v ++ "</｜DSML｜ parameter>\n";
}

fn hermes(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return "<tool_call>\n{\"name\": \"" ++ name ++ "\", \"arguments\": " ++ args ++ "}\n</tool_call>";
}

fn qwen(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "<tool_call>\n<function=" ++ name ++ ">\n" ++ params ++ "</function>\n</tool_call>";
}

fn qp(comptime key: []const u8, comptime v: []const u8) []const u8 {
    return "<parameter=" ++ key ++ ">\n" ++ v ++ "\n</parameter>\n";
}

const nested = "{\"a\":[1,{\"b\":null}]}";

const cases = [_]Case{
    .{ .style = .deepseek, .ok = true, .what = "now tz", .reply = dsml("now", param("tz", true, "UTC")) },
    .{ .style = .deepseek, .ok = true, .what = "now after text", .reply = "Let me check.\n\n" ++ dsml("now", param("tz", true, "UTC")) },
    .{ .style = .deepseek, .ok = true, .what = "now nested", .reply = dsml("now", param("tz", true, "UTC") ++ param("opts", false, nested)) },
    .{ .style = .deepseek, .ok = true, .what = "lookup valid", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", false, "2")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup n as text", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", true, "two")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup extra", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", false, "2") ++ param("x", true, "1")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup no n", .reply = dsml("lookup", param("q", true, "hi")) },
    .{ .style = .json, .ok = true, .what = "now tz", .reply = hermes("now", "{\"tz\": \"UTC\"}") },
    .{ .style = .json, .ok = true, .what = "now nested", .reply = hermes("now", "{\"tz\": \"UTC\", \"opts\": " ++ nested ++ "}") },
    .{ .style = .json, .ok = true, .what = "lookup valid", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": 2}") },
    .{ .style = .json, .ok = false, .what = "lookup n as text", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": \"two\"}") },
    .{ .style = .json, .ok = false, .what = "lookup extra", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": 2, \"x\": 1}") },
    .{ .style = .json, .ok = false, .what = "lookup no n", .reply = hermes("lookup", "{\"q\": \"hi\"}") },
    .{ .style = .xml, .ok = true, .what = "now tz", .reply = qwen("now", qp("tz", "UTC")) },
    .{ .style = .xml, .ok = true, .what = "now nested", .reply = qwen("now", qp("tz", "UTC") ++ qp("opts", nested)) },
    .{ .style = .xml, .ok = true, .what = "lookup valid", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "2")) },
    .{ .style = .xml, .ok = false, .what = "lookup n as text", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "two")) },
    .{ .style = .xml, .ok = false, .what = "lookup extra", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "2") ++ qp("x", "1")) },
    .{ .style = .xml, .ok = false, .what = "lookup no n", .reply = qwen("lookup", qp("q", "hi")) },
    .{ .style = .minimax, .ok = true, .what = "minimax valid", .reply = mm("lookup", mp("q", "hi") ++ mp("n", "2")) },
    .{ .style = .minimax, .ok = true, .what = "minimax after text", .reply = "Let me check.\n" ++ mm("lookup", mp("q", "hi") ++ mp("n", "2")) },
    .{ .style = .minimax, .ok = true, .what = "minimax free names", .reply = mm("now", mp("tz", "UTC") ++ mp("extra", "1")) },
    .{ .style = .minimax, .ok = false, .what = "minimax missing n", .reply = mm("lookup", mp("q", "hi")) },
    .{ .style = .inkling2, .ok = true, .what = "inkling2 plain text", .reply = "<|message_model|><|content_text|>Hello<|end_message|>" },
    .{ .style = .inkling2, .ok = true, .what = "inkling2 now tz", .reply = inkling("now", "{\"tz\":\"UTC\"}") },
    .{ .style = .inkling2, .ok = true, .what = "inkling2 now nested", .reply = inkling("now", "{\"tz\":\"UTC\",\"opts\":" ++ nested ++ "}") },
    .{ .style = .inkling2, .ok = true, .what = "inkling2 lookup valid", .reply = inkling("lookup", "{\"q\":\"hi\",\"n\":2}") },
    .{ .style = .inkling2, .ok = true, .what = "inkling2 text then lookup", .reply = "<|message_model|><|content_text|>Checking.<|end_message|>" ++ inkling("lookup", "{\"q\":\"hi\",\"n\":2}") },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 lookup n as text", .reply = inkling("lookup", "{\"q\":\"hi\",\"n\":\"two\"}") },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 lookup extra", .reply = inkling("lookup", "{\"q\":\"hi\",\"n\":2,\"x\":1}") },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 lookup no n", .reply = inkling("lookup", "{\"q\":\"hi\"}") },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 wrong top key", .reply = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"arguments\":{\"q\":\"hi\",\"n\":2}}<|end_message|>" },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 unoffered tool", .reply = inkling("bash_bg", "{\"command\":\"ls\"}") },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 nested opener in string", .reply = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"hi<|content_invoke_tool_json|>\",\"n\":2}}<|end_message|>" },
    .{ .style = .inkling2, .ok = false, .what = "inkling2 nested end in string", .reply = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"hi<|end_message|>\",\"n\":2}}<|end_message|>" },
};
fn inkling(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return "<|message_model|>" ++ name ++ "<|content_invoke_tool_json|>{\"name\":\"" ++ name ++ "\",\"args\":" ++ args ++ "}<|end_message|>";
}
fn mm(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "]<]minimax[>[<tool_call>\n" ++ "]<]minimax[>[<invoke name=\"" ++ name ++ "\">" ++ params ++ "]<]minimax[>[</invoke>\n" ++ "]<]minimax[>[</tool_call>";
}

fn mp(comptime key: []const u8, comptime v: []const u8) []const u8 {
    return "]<]minimax[>[<" ++ key ++ ">" ++ v ++ "]<]minimax[>[</" ++ key ++ ">";
}

test "auto tools through xgrammar: non-strict now takes any object, strict lookup only its schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const tools = (try json.parse(a, offered)).ok.array;
    var wrong: usize = 0;
    for ([_]bool{ false, true }) |parallel| for (cases) |c| {
        const text = try tool_grammar.optional(a, c.style, tools, false, parallel);
        var err: [512]u8 = undefined;
        err[0] = 0;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse {
            std.debug.print("compile {s}: {s}\n", .{ @tagName(c.style), std.mem.sliceTo(&err, 0) });
            return error.Grammar;
        };
        defer l.f.free(g);
        const got = try l.admits(g, c.reply);
        if (got == c.ok) continue;
        std.debug.print("{s} {s} (parallel {}): want {}, got {}\n", .{ @tagName(c.style), c.what, parallel, c.ok, got });
        wrong += 1;
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

/// One object of `count` optional string properties: xgrammar's compile time grows faster than the square of `count`.
fn optionalObject(a: std.mem.Allocator, count: usize) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
    for (0..count) |i| try text.print(a, "{s}\"p{d}\":{{\"type\":\"string\"}}", .{ if (i > 0) "," else "", i });
    try text.appendSlice(a, "}}");
    return text.items;
}

fn now() i64 {
    return std.Io.Clock.awake.now(std.testing.io).toMilliseconds();
}

const Schema = struct {
    l: Lib,
    text: []const u8,
    started: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    g: ?*anyopaque = null,
    err: [512]u8 = @splat(0),
    ms: i64 = 0,

    fn compile(s: *Schema) void {
        s.started.store(true, .release);
        const began = now();
        s.g = s.l.f.compile(s.l.h, @backingInt(lanes.grammar.Kind.json_schema), s.text.ptr, s.text.len, &s.err, s.err.len);
        s.ms = now() - began;
        s.done.store(true, .release);
    }
};

test "grammar compile through xgrammar: 8,000 optional properties are refused at the time limit, others compile meanwhile" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const json_schema = @backingInt(lanes.grammar.Kind.json_schema);
    var large: Schema = .{ .l = l, .text = try optionalObject(a, 8000) };
    try std.testing.expectEqual(@as(usize, 206_922), large.text.len);
    const thread = try std.Thread.spawn(.{}, Schema.compile, .{&large});
    const small_ok, const small_ms = blk: {
        while (!large.started.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        const small = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}";
        var err: [512]u8 = @splat(0);
        const began = now();
        const g = l.f.compile(l.h, json_schema, small.ptr, small.len, &err, err.len);
        defer if (g) |done| l.f.free(done);
        break :blk .{ g != null, now() - began };
    };
    const meanwhile = !large.done.load(.acquire);
    thread.join();
    if (large.g) |g| l.f.free(g);
    try std.testing.expect(small_ok and meanwhile and small_ms < 1000);
    try std.testing.expect(large.g == null and large.ms < 3000);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&large.err, 0), "2000 ms time limit") != null);
    // xgrammar cannot stop it: it runs on in its slot, and asking again joins it instead of compiling it twice
    const compiling = l.f.compiling orelse return error.MissingSymbol;
    try std.testing.expectEqual(@as(c_int, 1), compiling(l.h));
    var err: [512]u8 = @splat(0);
    const again = now();
    try std.testing.expect(l.f.compile(l.h, json_schema, large.text.ptr, large.text.len, &err, err.len) == null);
    try std.testing.expect(now() - again < 500 and std.mem.indexOf(u8, std.mem.sliceTo(&err, 0), "time limit") != null);
    try std.testing.expectEqual(@as(c_int, 1), compiling(l.h));
    const waited = now();
    while (compiling(l.h) != 0) {
        if (now() - waited > 600_000) return error.CompileNeverReturned;
        try std.Io.sleep(io, .fromMilliseconds(50), .awake);
    }
    // once it returns its slot is free, and xgrammar's cache serves the grammar it finished
    const cached = now();
    const g = l.f.compile(l.h, json_schema, large.text.ptr, large.text.len, &err, err.len) orelse return error.Grammar;
    defer l.f.free(g);
    try std.testing.expect(now() - cached < 1000);
    try std.testing.expect(try l.admits(g, "{}"));
}

const colliding_defs_tools =
    \\[{"type":"function","function":{"name":"tool_a","parameters":{"type":"object","$defs":{"Item":{"type":"string"},"Wrap":{"type":"object","properties":{"v":{"$ref":"#/$defs/Item"}},"required":["v"],"additionalProperties":false}},"definitions":{"Tag":{"enum":["v1","v2"]}},"properties":{"wrap":{"$ref":"#/$defs/Wrap"},"tag":{"$ref":"#/definitions/Tag"}},"required":["wrap","tag"],"additionalProperties":false}}},
    \\ {"type":"function","function":{"name":"tool_b","parameters":{"type":"object","$defs":{"Item":{"type":"integer"}},"properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"additionalProperties":false}}}]
;

test "inkling2 through xgrammar: colliding $defs/definitions hoist cleanly and optional/required handle thinking or skipped thinking" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const tools = (try json.parse(a, colliding_defs_tools)).ok.array;
    var err: [512]u8 = @splat(0);

    // 1. Auto optional with colliding $defs/definitions across two offered tools (after = null)
    const opt_text = try tool_grammar.optional(a, .inkling2, tools, true, false);
    const opt_g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), opt_text.ptr, opt_text.len, &err, err.len) orelse {
        std.debug.print("inkling2 defs optional compile: {s}\n", .{std.mem.sliceTo(&err, 0)});
        return error.Grammar;
    };
    defer l.f.free(opt_g);
    const call_a = "<|message_model|>tool_a<|content_invoke_tool_json|>{\"name\":\"tool_a\",\"args\":{\"wrap\":{\"v\":\"ok\"},\"tag\":\"v1\"}}<|end_message|>";
    const call_b = "<|message_model|>tool_b<|content_invoke_tool_json|>{\"name\":\"tool_b\",\"args\":{\"item\":42}}<|end_message|>";
    const think = "<|message_model|><|content_thinking|>Need to inspect.<|end_message|>";
    const prose = "<|message_model|><|content_text|>Done.<|end_message|>";
    // Both tools enforce their own distinct #/$defs/Item and #/definitions/Tag schemas
    try std.testing.expect(try l.admits(opt_g, call_a));
    try std.testing.expect(try l.admits(opt_g, call_b));
    try std.testing.expect(!try l.admits(opt_g, "<|message_model|>tool_a<|content_invoke_tool_json|>{\"name\":\"tool_a\",\"args\":{\"wrap\":{\"v\":42},\"tag\":\"v1\"}}<|end_message|>"));
    try std.testing.expect(!try l.admits(opt_g, "<|message_model|>tool_a<|content_invoke_tool_json|>{\"name\":\"tool_a\",\"args\":{\"wrap\":{\"v\":\"ok\"},\"tag\":\"v3\"}}<|end_message|>"));
    try std.testing.expect(!try l.admits(opt_g, "<|message_model|>tool_b<|content_invoke_tool_json|>{\"name\":\"tool_b\",\"args\":{\"item\":\"bad\"}}<|end_message|>"));
    // With after = null: thinking -> call, skipped thinking -> call, thinking -> plain text all work
    try std.testing.expect(try l.admits(opt_g, think ++ call_a));
    try std.testing.expect(try l.admits(opt_g, think ++ prose));
    try std.testing.expect(!try l.admits(opt_g, call_a ++ call_b)); // stop_after_first = true

    // 2. Single-tool required build with $defs + thinking = true (after = null)
    for ([_]bool{ false, true }) |parallel| {
        const req_text = try tool_grammar.buildWithThinking(a, .inkling2, tools, parallel, true);
        err[0] = 0;
        const req_g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), req_text.ptr, req_text.len, &err, err.len) orelse {
            std.debug.print("inkling2 req thinking compile: {s}\n", .{std.mem.sliceTo(&err, 0)});
            return error.Grammar;
        };
        defer l.f.free(req_g);
        try std.testing.expect(try l.admits(req_g, think ++ call_a));
        try std.testing.expect(try l.admits(req_g, call_b)); // skipped thinking -> single required call
        try std.testing.expectEqual(parallel, try l.admits(req_g, think ++ call_a ++ call_b));
        try std.testing.expectEqual(parallel, try l.admits(req_g, call_a ++ call_b));
        try std.testing.expect(!try l.admits(req_g, prose));
        try std.testing.expect(!try l.admits(req_g, think ++ prose));
        try std.testing.expect(!try l.admits(req_g, think));
    }
    const named_text = try tool_grammar.buildWithThinking(a, .inkling2, tools[0..1], false, true);
    err[0] = 0;
    const named_g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), named_text.ptr, named_text.len, &err, err.len) orelse {
        std.debug.print("inkling2 named $defs compile: {s}\n", .{std.mem.sliceTo(&err, 0)});
        return error.Grammar;
    };
    defer l.f.free(named_g);
    try std.testing.expect(try l.admits(named_g, think ++ call_a));
    try std.testing.expect(try l.admits(named_g, call_a));
    try std.testing.expect(!try l.admits(named_g, call_b));
}

const RealInkling = struct {
    const Special = struct { text: []const u8, id: u32 };
    f: lanes.grammar.Library,
    h: *anyopaque,
    words: usize,
    eos: u32,
    specials: []const Special,
    vocab: std.StringHashMapUnmanaged(u32),

    fn encode(r: *const RealInkling, a: std.mem.Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        var buf: [64]u8 = undefined;
        var i: usize = 0;
        while (i < text.len) {
            if (std.mem.startsWith(u8, text[i..], "<|")) {
                const matched = for (r.specials) |sp| {
                    if (std.mem.startsWith(u8, text[i..], sp.text)) {
                        try out.append(a, sp.id);
                        i += sp.text.len;
                        break true;
                    }
                } else false;
                if (matched) continue;
            }
            // greedy longest match over real BPE pieces (ByteLevel ASCII: space -> Ġ, \n -> Ċ, \t -> ĉ)
            var found: ?struct { id: u32, step: usize } = null;
            var end: usize = i;
            var n: usize = 0;
            while (end < text.len and end - i < 16 and n + 2 <= buf.len) {
                if (end > i and std.mem.startsWith(u8, text[end..], "<|")) break;
                const ch = text[end];
                switch (ch) {
                    ' ' => {
                        buf[n] = 0xc4;
                        buf[n + 1] = 0xa0;
                        n += 2;
                    },
                    '\n' => {
                        buf[n] = 0xc4;
                        buf[n + 1] = 0x8a;
                        n += 2;
                    },
                    '\t' => {
                        buf[n] = 0xc4;
                        buf[n + 1] = 0x89;
                        n += 2;
                    },
                    else => {
                        buf[n] = ch;
                        n += 1;
                    },
                }
                end += 1;
                if (r.vocab.get(buf[0..n])) |id| found = .{ .id = id, .step = end - i };
            }
            const pick = found orelse return error.NotInVocab;
            try out.append(a, pick.id);
            i += pick.step;
        }
        return out.items;
    }

    fn admits(r: *const RealInkling, a: std.mem.Allocator, g: *anyopaque, text: []const u8) !bool {
        const ids = try r.encode(a, text);
        const m = r.f.matcher(g) orelse return error.Matcher;
        defer r.f.matcher_free(m);
        for (ids) |id| {
            switch (r.f.accept(m, @intCast(id))) {
                1 => {},
                0 => return false,
                else => return error.Accept,
            }
        }
        const bits = try a.alloc(u32, r.words);
        @memset(bits, 0);
        if (r.f.fill(m, @ptrCast(bits.ptr), @intCast(r.words)) != 0) return error.Fill;
        return lanes.grammar.allows(bits, r.eos);
    }
};

test "inkling2 real tokenizer through xgrammar: prose unconstrained, calls admitted, Turn 78 and schema errors rejected" {
    const tok_path_c = std.c.getenv("TENSORFOLD_INKLING2_TOKENIZER") orelse return;
    const tok_path = std.mem.span(tok_path_c);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const dir = std.Io.Dir.cwd();
    const tok_bytes = try dir.readFileAlloc(io, tok_path, a, .limited(64 << 20));
    const cfg_path = try std.fs.path.join(a, &.{ std.fs.path.dirname(tok_path) orelse ".", "config.json" });
    const cfg_bytes = try dir.readFileAlloc(io, cfg_path, a, .limited(16 << 20));
    const cfg = (try json.parse(a, cfg_bytes)).ok;
    const vocab_n = @import("grammar.zig").vocabSize(cfg) orelse return error.MissingVocab;
    try std.testing.expectEqual(@as(u32, 200058), vocab_n);

    var dl = try sys.DynLib.open(built.library);
    var f: lanes.grammar.Library = undefined;
    const info = @typeInfo(lanes.grammar.Library).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(f, name) = if (@typeInfo(T) == .optional) dl.lookup(@typeInfo(T).optional.child, "tfg_" ++ name) else dl.lookup(T, "tfg_" ++ name) orelse return error.MissingSymbol;
    }
    const eos: u32 = 200006;
    const stops = [_]i32{@intCast(eos)};
    var err: [512]u8 = @splat(0);
    const h = f.open(tok_bytes.ptr, tok_bytes.len, @intCast(vocab_n), &stops, 1, &err, err.len) orelse {
        std.debug.print("real inkling2 open: {s}\n", .{std.mem.sliceTo(&err, 0)});
        return error.GrammarSetup;
    };
    defer f.close(h);
    const wcount: usize = @intCast(f.words(h));
    try std.testing.expectEqual(@as(usize, 6252), wcount);

    // Build lookup maps from real tokenizer.json
    const parsed = try std.json.parseFromSlice(std.json.Value, a, tok_bytes, .{});
    const root_obj = parsed.value.object;
    var vocab_map: std.StringHashMapUnmanaged(u32) = .empty;
    var v_it = root_obj.get("model").?.object.get("vocab").?.object.iterator();
    while (v_it.next()) |e| try vocab_map.put(a, e.key_ptr.*, @intCast(e.value_ptr.integer));
    var sp_list: std.ArrayList(RealInkling.Special) = .empty;
    for (root_obj.get("added_tokens").?.array.items) |item| {
        const o = item.object;
        try sp_list.append(a, .{ .text = o.get("content").?.string, .id = @intCast(o.get("id").?.integer) });
    }
    const r: RealInkling = .{ .f = f, .h = h, .words = wcount, .eos = eos, .specials = sp_list.items, .vocab = vocab_map };
    // Verify real Inkling 2 special token IDs
    const invoke_id = (try r.encode(a, "<|content_invoke_tool_json|>"))[0];
    const end_id = (try r.encode(a, "<|end_message|>"))[0];
    try std.testing.expectEqual(@as(u32, 200049), invoke_id);
    try std.testing.expectEqual(@as(u32, 200010), end_id);

    const real_tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"],"additionalProperties":false}}},
        \\ {"type":"function","function":{"name":"tools","parameters":{"type":"object","properties":{"args":{"type":"array","items":{"type":"string"}}},"required":["args"],"additionalProperties":false}}},
        \\ {"type":"function","function":{"name":"find_roots","parameters":{"type":"object","properties":{"app":{"type":"string"}},"required":["app"],"additionalProperties":false}}},
        \\ {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}]
    )).ok.array;

    const old_lib = lanes.grammar.swapLibrary(f);
    defer _ = lanes.grammar.swapLibrary(old_lib);

    for ([_]bool{ false, true }) |parallel| {
        const text = try tool_grammar.optional(a, .inkling2, real_tools, true, parallel);
        const began = now();
        err[0] = 0;
        const g = f.compile(h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse {
            std.debug.print("real inkling2 optional (parallel={}) compile: {s}\n", .{ parallel, std.mem.sliceTo(&err, 0) });
            return error.Grammar;
        };
        defer f.free(g);
        const compile_ms = now() - began;
        std.debug.print("REAL_INKLING2 optional (parallel={}): compiled in {d} ms\n", .{ parallel, compile_ms });

        // 1. Plain text AND thinking + plain text admitted, and EVERY step is unconstrained (all-ones mask -> null/empty)
        const think_prefix = "<|message_model|><|content_thinking|>Let me think about this.<|end_message|>";
        const prose = "<|message_model|><|content_text|>Hello<|end_message|>";
        const think_then_prose = think_prefix ++ prose;
        try std.testing.expect(try r.admits(a, g, prose));
        try std.testing.expect(try r.admits(a, g, think_then_prose));
        {
            const prose_ids = try r.encode(a, think_then_prose);
            const mh = f.matcher(g) orelse return error.Matcher;
            const matcher: lanes.grammar.Matcher = .{ .f = f, .h = mh };
            var c: lanes.grammar.Constraint = .init(matcher.rules(), wcount, null);
            defer f.matcher_free(mh);
            const bits = try a.alloc(u32, wcount);
            for (prose_ids) |tok_id| {
                @memset(bits, 0);
                try std.testing.expectEqual(@as(c_int, 0), f.fill(mh, @ptrCast(bits.ptr), @intCast(wcount)));
                try std.testing.expect(std.mem.allEqual(u32, bits, std.math.maxInt(u32)));
                try std.testing.expect((try c.next(a)) == null);
                try std.testing.expect(try c.follow(tok_id));
            }
            try std.testing.expect((try c.next(a)) == null);
            // Multi-row verify window across both thinking and prose must return empty masks (XPU_HEAD_LAZY_MR preserved)
            const mh2 = f.matcher(g) orelse return error.Matcher;
            const m2: lanes.grammar.Matcher = .{ .f = f, .h = mh2 };
            var c2: lanes.grammar.Constraint = .init(m2.rules(), wcount, null);
            defer f.matcher_free(mh2);
            const parents = try a.alloc(i32, prose_ids.len);
            for (parents, 0..) |*p, idx| p.* = @as(i32, @intCast(idx)) - 1;
            const win = try c2.window(a, prose_ids, parents, false, prose_ids.len);
            try std.testing.expectEqual(prose_ids.len, win.rows.len);
            try std.testing.expectEqual(@as(usize, 0), win.masks.len);
            try std.testing.expect(try c.follow(eos));
            try std.testing.expect(c.finished());
        }

        // 2. Valid single, thinking -> call, skipped-thinking -> call, and parallel Inkling 2 tool calls (after = null)
        const single_call = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}<|end_message|>";
        try std.testing.expect(try r.admits(a, g, single_call)); // skipped thinking -> immediately constrained
        try std.testing.expect(try r.admits(a, g, think_prefix ++ single_call)); // thinking -> tool call
        const text_then_call = "<|message_model|><|content_text|>Checking.<|end_message|>" ++ single_call;
        try std.testing.expect(try r.admits(a, g, text_then_call));
        const parallel_calls = single_call ++ "<|message_model|>find_roots<|content_invoke_tool_json|>{\"name\":\"find_roots\",\"args\":{\"app\":\"bar\"}}<|end_message|>";
        try std.testing.expectEqual(parallel, try r.admits(a, g, parallel_calls));
        try std.testing.expectEqual(parallel, try r.admits(a, g, think_prefix ++ parallel_calls));

        // 3. Turn 78 attack: mid-string token 200049 (<|content_invoke_tool_json|>) MUST have bit = 0 and be rejected
        {
            const prefix = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"find_roots";
            const ids = try r.encode(a, prefix);
            const mh = f.matcher(g) orelse return error.Matcher;
            defer f.matcher_free(mh);
            for (ids) |id| try std.testing.expectEqual(@as(c_int, 1), f.accept(mh, @intCast(id)));
            const bits = try a.alloc(u32, wcount);
            @memset(bits, 0);
            try std.testing.expectEqual(@as(c_int, 0), f.fill(mh, @ptrCast(bits.ptr), @intCast(wcount)));
            try std.testing.expect(!lanes.grammar.allows(bits, invoke_id));
            try std.testing.expect(!lanes.grammar.allows(bits, end_id));
            try std.testing.expect(!lanes.grammar.allows(bits, eos));
            try std.testing.expectEqual(@as(c_int, 0), f.accept(mh, @intCast(invoke_id)));
            try std.testing.expectEqual(@as(c_int, 0), f.accept(mh, @intCast(end_id)));
        }

        // 4. Wrong arg schema (tools called with {"command":"..."} instead of {"args":[...]}) rejected
        try std.testing.expect(!try r.admits(a, g, "<|message_model|>tools<|content_invoke_tool_json|>{\"name\":\"tools\",\"args\":{\"command\":\"guide\"}}<|end_message|>"));
        try std.testing.expect(try r.admits(a, g, "<|message_model|>tools<|content_invoke_tool_json|>{\"name\":\"tools\",\"args\":{\"args\":[\"guide\",\"deploy\"]}}<|end_message|>"));

        // 5. Malformed JSON ({"name"""":...} and backtick closing quote) rejected
        try std.testing.expect(!try r.admits(a, g, "<|message_model|>bash<|content_invoke_tool_json|>{\"name\"\"\"\":\"bash\",\"args\":{\"command\":\"ls\"}}<|end_message|>"));
        try std.testing.expect(!try r.admits(a, g, "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls`}}<|end_message|>"));

        // 6. Unoffered tool (bash_bg) rejected
        try std.testing.expect(!try r.admits(a, g, "<|message_model|>bash_bg<|content_invoke_tool_json|>{\"name\":\"bash_bg\",\"args\":{\"command\":\"sleep 1\"}}<|end_message|>"));
    }

    // 7. Required/named calls via buildWithThinking(.inkling2, ..., thinking = true) with after = null
    for ([_]bool{ false, true }) |parallel| {
        const text = try tool_grammar.buildWithThinking(a, .inkling2, real_tools, parallel, true);
        err[0] = 0;
        const g = f.compile(h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse {
            std.debug.print("real inkling2 required thinking (parallel={}) compile: {s}\n", .{ parallel, std.mem.sliceTo(&err, 0) });
            return error.Grammar;
        };
        defer f.free(g);
        const think = "<|message_model|><|content_thinking|>Plan.<|end_message|>";
        const one = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}<|end_message|>";
        const two = one ++ "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a\"}}<|end_message|>";
        const text_reply = "<|message_model|><|content_text|>Hello<|end_message|>";
        try std.testing.expect(try r.admits(a, g, think ++ one)); // thinking -> required call -> EOS
        try std.testing.expect(try r.admits(a, g, one)); // skipped thinking -> required call -> EOS (no duplicate forced!)
        try std.testing.expectEqual(parallel, try r.admits(a, g, think ++ two));
        try std.testing.expectEqual(parallel, try r.admits(a, g, two));
        try std.testing.expect(!try r.admits(a, g, text_reply));
        try std.testing.expect(!try r.admits(a, g, think ++ text_reply));
        try std.testing.expect(!try r.admits(a, g, think));
        // Turn 78 mid-string token 200049 is also rejected inside required calls
        const req_prefix = think ++ "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"find_roots";
        const req_ids = try r.encode(a, req_prefix);
        const rmh = f.matcher(g) orelse return error.Matcher;
        defer f.matcher_free(rmh);
        for (req_ids) |id| try std.testing.expectEqual(@as(c_int, 1), f.accept(rmh, @intCast(id)));
        const rbits = try a.alloc(u32, wcount);
        @memset(rbits, 0);
        try std.testing.expectEqual(@as(c_int, 0), f.fill(rmh, @ptrCast(rbits.ptr), @intCast(wcount)));
        try std.testing.expect(!lanes.grammar.allows(rbits, invoke_id));
        try std.testing.expectEqual(@as(c_int, 0), f.accept(rmh, @intCast(invoke_id)));
    }

    // 8. Colliding $defs / definitions across two offered tools on real Inkling 2 tokenizer
    {
        const defs_tools = (try json.parse(a, colliding_defs_tools)).ok.array;
        const defs_text = try tool_grammar.optional(a, .inkling2, defs_tools, true, true);
        err[0] = 0;
        const dg = f.compile(h, @backingInt(lanes.grammar.Kind.structural_tag), defs_text.ptr, defs_text.len, &err, err.len) orelse {
            std.debug.print("real inkling2 colliding $defs compile: {s}\n", .{std.mem.sliceTo(&err, 0)});
            return error.Grammar;
        };
        defer f.free(dg);
        try std.testing.expect(try r.admits(a, dg, "<|message_model|>tool_a<|content_invoke_tool_json|>{\"name\":\"tool_a\",\"args\":{\"wrap\":{\"v\":\"ok\"},\"tag\":\"v2\"}}<|end_message|>"));
        try std.testing.expect(try r.admits(a, dg, "<|message_model|>tool_b<|content_invoke_tool_json|>{\"name\":\"tool_b\",\"args\":{\"item\":7}}<|end_message|>"));
        try std.testing.expect(!try r.admits(a, dg, "<|message_model|>tool_a<|content_invoke_tool_json|>{\"name\":\"tool_a\",\"args\":{\"wrap\":{\"v\":7},\"tag\":\"v2\"}}<|end_message|>"));
        try std.testing.expect(!try r.admits(a, dg, "<|message_model|>tool_b<|content_invoke_tool_json|>{\"name\":\"tool_b\",\"args\":{\"item\":\"bad\"}}<|end_message|>"));
    }

    // 9. Scaling: 16 offered tools still compile well under the 2000 ms compile limit (single shared excludes FSM)
    var many_buf: std.ArrayList(u8) = .empty;
    try many_buf.append(a, '[');
    for (0..16) |idx| {
        if (idx > 0) try many_buf.append(a, ',');
        try many_buf.print(a, "{{\"type\":\"function\",\"function\":{{\"name\":\"tool_{d}\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"command\":{{\"type\":\"string\"}},\"timeout\":{{\"type\":\"integer\"}}}},\"required\":[\"command\"],\"additionalProperties\":false}}}}}}", .{idx});
    }
    try many_buf.append(a, ']');
    const many_tools = (try json.parse(a, many_buf.items)).ok.array;
    const many_text = try tool_grammar.optional(a, .inkling2, many_tools, true, true);
    const t0 = now();
    err[0] = 0;
    const gm = f.compile(h, @backingInt(lanes.grammar.Kind.structural_tag), many_text.ptr, many_text.len, &err, err.len) orelse {
        std.debug.print("real inkling2 16-tool compile: {s}\n", .{std.mem.sliceTo(&err, 0)});
        return error.Grammar;
    };
    defer f.free(gm);
    const many_ms = now() - t0;
    std.debug.print("REAL_INKLING2 optional 16 tools: compiled in {d} ms\n", .{many_ms});
    try std.testing.expect(many_ms < 1000);
    try std.testing.expect(try r.admits(a, gm, "<|message_model|>tool_15<|content_invoke_tool_json|>{\"name\":\"tool_15\",\"args\":{\"command\":\"ok\"}}<|end_message|>"));
}

test {
    _ = @import("structural_tag_xgrammar_test.zig");
}
