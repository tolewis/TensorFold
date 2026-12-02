//! Tool calls as a grammar in the template's markup: required or named calls, or auto replies offering strict tools.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const prompt = @import("prompt.zig");
const tool_specs = @import("tool_specs.zig");
const lfm2 = @import("tool_grammar_lfm2.zig");
const deepseek = @import("tool_grammar_deepseek.zig");
const max_text = @import("grammar.zig").max_text;
const Server = @import("server.zig").Server;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// The template's call envelope, with XML parameters or JSON arguments.
pub const Style = enum { xml, json, gemma, glm, minimax, deepseek, inkling2 };

const probe = "tfprobe_fn";
const key = "tfprobe_k";

/// Blanks around and between calls: the template's newlines, never an endless run.
const blanks = "[ \\t\\r\\n]{0,8}";

/// The most blank characters between an argument's JSON tokens (grammar.py BLANKS).
const value_blanks = 32;

/// The style of `rendered`, a turn that calls `probe` with {key: "v"}; null: markup this grammar does not write.
pub fn style(rendered: []const u8) ?Style {
    if (deepseek.isStyle(rendered, probe, key)) return .deepseek;
    if (std.mem.indexOf(u8, rendered, "<|tool_call>call:" ++ probe ++ "{") != null) return .gemma;
    if (std.mem.indexOf(u8, rendered, mm ++ "<invoke name=\"" ++ probe ++ "\">") != null) return .minimax;
    if (std.mem.indexOf(u8, rendered, "<|message_model|>" ++ probe ++ inkling_open) != null and std.mem.indexOf(u8, rendered, "\"args\"") != null) return .inkling2;
    const at = std.mem.lastIndexOf(u8, rendered, "<tool_call>") orelse return null;
    const text = rendered[at..];
    if (std.mem.indexOf(u8, text, "<function=" ++ probe ++ ">") != null and std.mem.indexOf(u8, text, "<parameter=" ++ key ++ ">") != null) return .xml;
    if (std.mem.indexOf(u8, text, "\"" ++ probe ++ "\"") != null and std.mem.indexOf(u8, text, "\"arguments\"") != null) return .json;
    if (std.mem.indexOf(u8, text, "<tool_call>" ++ probe ++ "<arg_key>" ++ key ++ "</arg_key>") != null) return .glm;
    return null;
}

/// MiniMax-M3's prefix: one call block around every invoke, each argument an element (xgrammar's minimax_m3_xml).
const mm = "]<]minimax[>[";

/// The grammar for a reply that must call one of `tools`: one call, or (`parallel`) one or more, then the end.
pub fn structure(srv: *Server, cx: *Cx, tools: []const Value, parallel: bool, thinking: bool) errors.Refused!api.Structure {
    const rendered = try probed(srv, cx);
    const s = style(rendered) orelse .json; // unrecognized markup uses the canonical call form the parser accepts
    const markup = lfm2.isStyle(rendered, probe, key);
    // measured for one call: parallel calls repeat that call's rule, and the limit counts each tool once
    const once = if (markup) try lfmBuild(cx, tools, false) else try buildWithThinking(cx.a, s, tools, false, thinking);
    try fits(cx, once);
    const text = if (!parallel) once else if (markup) try lfmBuild(cx, tools, true) else try buildWithThinking(cx.a, s, tools, true, thinking);
    const reason = try std.fmt.allocPrint(cx.a, "tool_choice \"required\" or a named function on backend '{s}'", .{srv.backendName()});
    // Inkling 2 does not prefill a thinking opener, so `after = <|end_message|>` would miss skipped-thinking calls
    // (leaving the first call unconstrained or forcing a duplicate). Its grammar handles optional leading thinking directly.
    var st = try srv.compiledStructure(cx, .structural_tag, text, reason, if (s == .inkling2) false else thinking);
    // The structure names the request's field; the sentence above words the 400.
    st.field = "tool_choice";
    return st;
}

/// An auto reply's grammar: free text or calls, strict tools' arguments in their schema; null for LFM2's markup.
pub fn optionalStructure(srv: *Server, cx: *Cx, tools: []const Value, all: bool, parallel: bool, thinking: bool) errors.Refused!?api.Structure {
    const rendered = try probed(srv, cx);
    if (lfm2.isStyle(rendered, probe, key)) return null; // its call list is one grammar rule, not a tag a trigger opens
    const s = style(rendered) orelse .json;
    const once = try optional(cx.a, s, tools, all, false);
    try fits(cx, once);
    const text = if (parallel) try optional(cx.a, s, tools, all, true) else once;
    const reason = try std.fmt.allocPrint(cx.a, "strict tools under tool_choice \"auto\" on backend '{s}'", .{srv.backendName()});
    // Inkling 2's triggered_tags triggers strictly on `<|content_invoke_tool_json|>`, keeping thinking and prose
    // unconstrained (all-ones fast path) while constraining a skipped-thinking first call immediately.
    var st = try srv.compiledStructure(cx, .structural_tag, text, reason, if (s == .inkling2) false else thinking);
    // The structure names the request's field; the sentence above words the 400.
    st.field = "tool_choice";
    return st;
}

/// The template's rendering of an assistant turn that calls `probe`; empty when it renders no such turn.
fn probed(srv: *Server, cx: *Cx) errors.Refused![]const u8 {
    const probe_turn = (try json.parse(cx.a, "[{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"call_0\", \"type\": \"function\", \"function\": {\"name\": \"" ++ probe ++ "\", \"arguments\": {\"" ++ key ++ "\": \"v\"}}}]}]")).ok;
    var scratch: Cx = .{ .a = cx.a };
    return if (prompt.renderIds(srv, &scratch, probe_turn, &.{}, false, null, false)) |ids| try srv.text.decode(cx.a, ids) else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => "",
    };
}

fn lfmBuild(cx: *Cx, tools: []const Value, parallel: bool) errors.Refused![]const u8 {
    return lfm2.build(cx.a, tools, parallel) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidSchema => cx.fail(.request, "tools: LFM2 cannot enforce a required non-keyword property or an unsupported schema constraint", .{}),
    };
}

/// A 400 before compiling when one call's grammar (each tool's name and schema once) passes grammar.zig's limit.
fn fits(cx: *Cx, once: []const u8) errors.Refused!void {
    if (once.len > max_text) return cx.fail(.request, "tools: the tools' names and schemas make a {d}-byte grammar, more than the {d} KiB a grammar may be", .{ once.len, max_text / 1024 });
}

/// TENSORFOLD_TOOL_GRAMMAR=1 (legacy TF_DSV41_TOOL_GRAMMAR): every auto tools request is held as strict tools are.
pub fn autoAllEnv() !bool {
    if (std.c.getenv("TENSORFOLD_TOOL_GRAMMAR")) |v| return std.mem.eql(u8, std.mem.trim(u8, std.mem.span(v), " "), "1");
    return @import("sys").environment.read(bool, "TF_DSV41_TOOL_GRAMMAR", false);
}

/// Whether an auto reply offering `tools` gets a grammar: a tool marked "strict": true, or `all` are held.
pub fn autoWanted(tools: []const Value, all: bool) bool {
    if (tools.len == 0) return false;
    if (all) return true;
    for (tools) |t| if (strict(t)) return true;
    return false;
}

/// OpenAI's function.strict (or a bare tool's strict) is true.
fn strict(tool: Value) bool {
    const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
    const s = function.get("strict") orelse return false;
    return s == .bool and s.bool;
}

/// The structural tag's JSON text (xgrammar's form).
pub fn build(a: Allocator, s: Style, tools: []const Value, parallel: bool) Allocator.Error![]const u8 {
    return buildWithThinking(a, s, tools, parallel, false);
}

/// `build`, with Inkling 2 permitting an optional leading `<|message_model|><|content_thinking|>...<|end_message|>` when `thinking`.
pub fn buildWithThinking(a: Allocator, s: Style, tools: []const Value, parallel: bool, thinking: bool) Allocator.Error![]const u8 {
    const one = if (s == .inkling2 and tools.len > 1) try inklingRequired(a, tools) else try anyCall(a, s, tools, true);
    const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
    if (s == .minimax) { // one block: its invokes back to back, as the template writes parallel calls
        var inner: std.ArrayList(Value) = .empty;
        try inner.appendSlice(a, &.{ ws, try constant(a, mm ++ "<tool_call>\n"), one });
        if (parallel) try inner.append(a, try node(a, "star", &.{.{ "content", one }}));
        try inner.appendSlice(a, &.{ try constant(a, mm ++ "</tool_call>"), ws });
        const block = try node(a, "sequence", &.{.{ "elements", .{ .array = inner.items } }});
        return json.stringify(a, try node(a, "structural_tag", &.{.{ "format", block }}), .{ .ascii = false, .compact = true });
    }
    var parts: std.ArrayList(Value) = .empty;
    try parts.append(a, ws);
    if (s == .inkling2 and thinking) {
        const think = try node(a, "tag", &.{
            .{ "begin", .{ .string = inkling_thinking_open } },
            .{ "content", try node(a, "any_text", &.{}) },
            .{ "end", .{ .string = inkling_close } },
        });
        const lead = try node(a, "sequence", &.{.{ "elements", try list(a, &.{ think, ws }) }});
        try parts.append(a, try node(a, "optional", &.{.{ "content", lead }}));
    }
    if (s == .deepseek) try parts.appendSlice(a, &.{ try constant(a, dsml_open), ws });
    try parts.append(a, one);
    if (parallel) try parts.append(a, try more(a, ws, one));
    try parts.append(a, ws);
    if (s == .deepseek) try parts.appendSlice(a, &.{ try constant(a, dsml_close), ws });
    const format = try node(a, "sequence", &.{.{ "elements", .{ .array = parts.items } }});
    return json.stringify(a, try node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

/// The auto structural tag: any text; the call opener starts a call tag, after which text may resume (`parallel`).
pub fn optional(a: Allocator, s: Style, tools: []const Value, all: bool, parallel: bool) Allocator.Error![]const u8 {
    const tag = if (s == .deepseek) blk: {
        const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
        const one = try anyCall(a, s, tools, all);
        var parts: std.ArrayList(Value) = .empty;
        try parts.appendSlice(a, &.{ ws, one });
        if (parallel) try parts.append(a, try more(a, ws, one));
        try parts.append(a, ws);
        const content = try node(a, "sequence", &.{.{ "elements", .{ .array = parts.items } }});
        break :blk try node(a, "tag", &.{ .{ "begin", .{ .string = dsml_open } }, .{ "content", content }, .{ "end", .{ .string = dsml_close } } });
    } else if (s == .minimax) blk: {
        const one = try anyCall(a, s, tools, all);
        const content = if (!parallel) one else try node(a, "sequence", &.{.{ "elements", try list(a, &.{ one, try node(a, "star", &.{.{ "content", one }}) }) }});
        break :blk try node(a, "tag", &.{ .{ "begin", .{ .string = mm ++ "<tool_call>\n" } }, .{ "content", content }, .{ "end", .{ .string = mm ++ "</tool_call>" } } });
    } else if (s == .inkling2) blk: {
        const content = try inklingBody(a, tools, all);
        break :blk try node(a, "tag", &.{ .{ "begin", .{ .string = inkling_open } }, .{ "content", content }, .{ "end", .{ .string = inkling_close } } });
    } else try callTag(a, s, tools, all);
    const triggers = try list(a, &.{tag.get("begin").?});
    const format = try node(a, "triggered_tags", &.{ .{ "triggers", triggers }, .{ "tags", try list(a, &.{tag}) }, .{ "stop_after_first", .{ .bool = !parallel } } });
    return json.stringify(a, try node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

const dsml_open = "<｜DSML｜function_calls>";
const dsml_close = "</｜DSML｜function_calls>";
const inkling_thinking_open = "<|message_model|><|content_thinking|>";
const inkling_open = "<|content_invoke_tool_json|>";
const inkling_close = "<|end_message|>";
const inkling_excludes = [_][]const u8{ inkling_open, inkling_close };

/// One call to any of `tools`; arguments in their schema when `all` or the tool is strict, else any JSON object.
fn anyCall(a: Allocator, s: Style, tools: []const Value, all: bool) Allocator.Error!Value {
    const calls = try a.alloc(Value, tools.len);
    for (tools, calls) |t, *c| {
        const constrained = all or strict(t);
        c.* = try call(a, s, try tool_specs.toolName(a, t), if (constrained) try parameters(a, t) else try anyObject(a), constrained);
    }
    if (calls.len == 1) return calls[0];
    return node(a, "or", &.{.{ "elements", .{ .array = calls } }});
}

/// Zero or more further calls, each after blanks.
fn more(a: Allocator, ws: Value, one: Value) Allocator.Error!Value {
    return node(a, "star", &.{.{ "content", try node(a, "sequence", &.{.{ "elements", try list(a, &.{ ws, one }) }}) }});
}

/// A call tag for the non-DSML styles: the opener all calls share, what follows it in each call, the closer.
fn callTag(a: Allocator, s: Style, tools: []const Value, all: bool) Allocator.Error!Value {
    const open: []const u8 = if (s == .gemma) "<|tool_call>" else "<tool_call>";
    const bodies = try a.alloc(Value, tools.len);
    var close: []const u8 = "";
    for (tools, bodies) |t, *b| {
        const parts = (try anyCall(a, s, &.{t}, all)).get("elements").?.array;
        close = parts[parts.len - 1].strField("value").?;
        var body: std.ArrayList(Value) = .empty;
        const rest = parts[0].strField("value").?[open.len..];
        if (rest.len > 0) try body.append(a, try constant(a, rest));
        try body.appendSlice(a, parts[1 .. parts.len - 1]);
        b.* = try node(a, "sequence", &.{.{ "elements", .{ .array = body.items } }});
    }
    const content = if (bodies.len == 1) bodies[0] else try node(a, "or", &.{.{ "elements", .{ .array = bodies } }});
    return node(a, "tag", &.{ .{ "begin", .{ .string = open } }, .{ "content", content }, .{ "end", .{ .string = close } } });
}

/// One call to `name`: <tool_call>, the name and its arguments in the template's style, </tool_call>.
fn call(a: Allocator, s: Style, name: []const u8, schema: Value, constrained: bool) Allocator.Error!Value {
    const ws = try node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
    const elements = switch (s) {
        .deepseek => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, "<｜DSML｜invoke name=\"{s}\">", .{name})),
            ws,
            try arguments(a, schema, "deepseek_v4_1_xml"),
            ws,
            try constant(a, "</｜DSML｜invoke>"),
        }),
        .xml => try list(a, &.{
            try constant(a, "<tool_call>"),                                        ws,
            try constant(a, try std.fmt.allocPrint(a, "<function={s}>", .{name})), try arguments(a, schema, "qwen_xml"),
            try constant(a, "</function>"),                                        ws,
            try constant(a, "</tool_call>"),
        }),
        .gemma => try list(a, &.{ try constant(a, try std.fmt.allocPrint(a, "<|tool_call>call:{s}", .{name})), try arguments(a, schema, "json"), try constant(a, "<tool_call|>") }),
        .json => blk: {
            const props = try json.newObject(a);
            const fixed = try json.newObject(a);
            try fixed.put(a, "const", .{ .string = name });
            try props.put(a, "name", .{ .object = fixed });
            try props.put(a, "arguments", schema);
            const whole = try json.newObject(a);
            try whole.put(a, "type", .{ .string = "object" });
            try whole.put(a, "properties", .{ .object = props });
            try whole.put(a, "required", try list(a, &.{ .{ .string = "name" }, .{ .string = "arguments" } }));
            break :blk try list(a, &.{ try constant(a, "<tool_call>"), ws, try arguments(a, .{ .object = whole }, "json"), ws, try constant(a, "</tool_call>") });
        },
        .minimax => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, mm ++ "<invoke name=\"{s}\">", .{name})),
            if (constrained) try arguments(a, schema, "minimax_m3_xml") else try node(a, "regex", &.{.{ "pattern", .{ .string = "[\\s\\S]*" } }}),
            try constant(a, mm ++ "</invoke>\n"),
        }),
        // GLM's template writes NAME<arg_key>K</arg_key><arg_value>V</arg_value>... with no blanks: xgrammar's glm_xml
        .glm => try list(a, &.{
            try constant(a, try std.fmt.allocPrint(a, "<tool_call>{s}", .{name})), try arguments(a, schema, "glm_xml"),
            try constant(a, "</tool_call>"),
        }),
        // Inkling 2 writes <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
        .inkling2 => blk: {
            const root_defs = try json.newObject(a);
            const clean = try hoistToolSchema(a, schema, 0, root_defs);
            const whole = try inklingWhole(a, name, clean);
            if (root_defs.count() > 0) try whole.object.put(a, "$defs", .{ .object = root_defs });
            break :blk try list(a, &.{
                try constant(a, try std.fmt.allocPrint(a, "<|message_model|>{s}" ++ inkling_open, .{name})),
                try argumentsExcluding(a, whole, "json", &inkling_excludes),
                try constant(a, inkling_close),
            });
        },
    };
    return node(a, "sequence", &.{.{ "elements", elements }});
}

/// Whether `v` contains a `#/$defs/` or `#/definitions/` `$ref` string anywhere beneath it.
fn hasLocalRef(v: Value) bool {
    return switch (v) {
        .object => |obj| for (obj.keys(), obj.values()) |k, val| {
            if (std.mem.eql(u8, k, "$ref") and val == .string and
                (std.mem.startsWith(u8, val.string, "#/$defs/") or std.mem.startsWith(u8, val.string, "#/definitions/")))
                break true;
            if (hasLocalRef(val)) break true;
        } else false,
        .array => |arr| for (arr) |item| {
            if (hasLocalRef(item)) break true;
        } else false,
        else => false,
    };
}

fn rewriteRef(a: Allocator, ref: []const u8, idx: usize) Allocator.Error!Value {
    const defs = "#/$defs/";
    if (std.mem.startsWith(u8, ref, defs))
        return .{ .string = try std.fmt.allocPrint(a, "#/$defs/t{d}_d_{s}", .{ idx, ref[defs.len..] }) };
    const old_defs = "#/definitions/";
    if (std.mem.startsWith(u8, ref, old_defs))
        return .{ .string = try std.fmt.allocPrint(a, "#/$defs/t{d}_def_{s}", .{ idx, ref[old_defs.len..] }) };
    return .{ .string = ref };
}

/// Recursively rewrite `#/$defs/` and `#/definitions/` `$ref` pointers for tool `idx` without mutating `v`.
fn rewriteRefs(a: Allocator, v: Value, idx: usize) Allocator.Error!Value {
    return switch (v) {
        .object => |obj| blk: {
            const out = try json.newObject(a);
            for (obj.keys(), obj.values()) |k, val| {
                const next = if (std.mem.eql(u8, k, "$ref") and val == .string)
                    try rewriteRef(a, val.string, idx)
                else
                    try rewriteRefs(a, val, idx);
                try out.put(a, k, next);
            }
            break :blk .{ .object = out };
        },
        .array => |arr| blk: {
            const out = try a.alloc(Value, arr.len);
            for (arr, out) |item, *dst| dst.* = try rewriteRefs(a, item, idx);
            break :blk .{ .array = out };
        },
        else => v,
    };
}

/// Hoist top-level `$defs` and `definitions` from tool `idx`'s `schema` into `root_defs` under collision-free
/// prefixes (`t{idx}_d_` / `t{idx}_def_`), rewriting `$ref` pointers recursively and stripping them from `schema`.
fn hoistToolSchema(a: Allocator, schema: Value, idx: usize, root_defs: *json.Object) Allocator.Error!Value {
    if (schema != .object) return schema;
    const obj = schema.object;
    const has_defs = obj.get("$defs") != null or obj.get("definitions") != null;
    if (!has_defs and !hasLocalRef(schema)) return schema;
    const out = try json.newObject(a);
    for (obj.keys(), obj.values()) |k, val| {
        if (std.mem.eql(u8, k, "$defs") and val == .object) {
            for (val.object.keys(), val.object.values()) |dk, dv| {
                const key_name = try std.fmt.allocPrint(a, "t{d}_d_{s}", .{ idx, dk });
                try root_defs.put(a, key_name, try rewriteRefs(a, dv, idx));
            }
            continue;
        }
        if (std.mem.eql(u8, k, "definitions") and val == .object) {
            for (val.object.keys(), val.object.values()) |dk, dv| {
                const key_name = try std.fmt.allocPrint(a, "t{d}_def_{s}", .{ idx, dk });
                try root_defs.put(a, key_name, try rewriteRefs(a, dv, idx));
            }
            continue;
        }
        const next = if (std.mem.eql(u8, k, "$ref") and val == .string)
            try rewriteRef(a, val.string, idx)
        else
            try rewriteRefs(a, val, idx);
        try out.put(a, k, next);
    }
    return .{ .object = out };
}

/// Inkling 2's call object: `{"name": <const name>, "args": <schema>}` with no extra top-level keys.
fn inklingWhole(a: Allocator, name: []const u8, schema: Value) Allocator.Error!Value {
    const props = try json.newObject(a);
    const fixed = try json.newObject(a);
    try fixed.put(a, "const", .{ .string = name });
    try props.put(a, "name", .{ .object = fixed });
    try props.put(a, "args", schema);
    const whole = try json.newObject(a);
    try whole.put(a, "type", .{ .string = "object" });
    try whole.put(a, "properties", .{ .object = props });
    try whole.put(a, "required", try list(a, &.{ .{ .string = "name" }, .{ .string = "args" } }));
    try whole.put(a, "additionalProperties", .{ .bool = false });
    return .{ .object = whole };
}

/// One `json_schema` node over all offered Inkling 2 tools (`anyOf` when several) so `excludes` compiles once in O(1),
/// with each tool's `$defs` / `definitions` hoisted to the schema root under collision-free prefixes.
fn inklingBody(a: Allocator, tools: []const Value, all: bool) Allocator.Error!Value {
    const wholes = try a.alloc(Value, tools.len);
    const root_defs = try json.newObject(a);
    for (tools, wholes, 0..) |t, *w, idx| {
        const constrained = all or strict(t);
        const name = try tool_specs.toolName(a, t);
        const raw = if (constrained) try parameters(a, t) else try anyObject(a);
        const clean = try hoistToolSchema(a, raw, idx, root_defs);
        w.* = try inklingWhole(a, name, clean);
    }
    const schema = if (wholes.len == 1) blk: {
        if (root_defs.count() > 0) try wholes[0].object.put(a, "$defs", .{ .object = root_defs });
        break :blk wholes[0];
    } else blk: {
        const o = try json.newObject(a);
        try o.put(a, "anyOf", .{ .array = wholes });
        if (root_defs.count() > 0) try o.put(a, "$defs", .{ .object = root_defs });
        break :blk Value{ .object = o };
    };
    return argumentsExcluding(a, schema, "json", &inkling_excludes);
}

/// One required Inkling 2 call across multiple offered tools. Shares one `anyOf` `json_schema` node instead of
/// coupling each header to its own `json_schema` node because `excludes` compiles once per node (~130 ms/node,
/// hitting the 2 s compile limit at 16+ tools vs ~160 ms total at 30 tools); `reply_text.zig` parses JSON `"name"`.
fn inklingRequired(a: Allocator, tools: []const Value) Allocator.Error!Value {
    const headers = try a.alloc(Value, tools.len);
    for (tools, headers) |t, *h| {
        const name = try tool_specs.toolName(a, t);
        h.* = try constant(a, try std.fmt.allocPrint(a, "<|message_model|>{s}" ++ inkling_open, .{name}));
    }
    const elements = try list(a, &.{
        try node(a, "or", &.{.{ "elements", .{ .array = headers } }}),
        try inklingBody(a, tools, true),
        try constant(a, inkling_close),
    });
    return node(a, "sequence", &.{.{ "elements", elements }});
}

/// The tool's parameter schema (OpenAI's function.parameters, a bare tool's parameters or input_schema).
fn parameters(a: Allocator, tool: Value) Allocator.Error!Value {
    const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
    for ([_][]const u8{ "parameters", "input_schema" }) |k| if (function.get(k)) |p| if (p == .object) return p;
    const empty = try json.newObject(a);
    try empty.put(a, "type", .{ .string = "object" });
    try empty.put(a, "properties", .{ .object = try json.newObject(a) });
    return .{ .object = empty };
}

/// A tool that is not strict takes any JSON object, open explicitly: structural tags compile schemas in strict mode.
fn anyObject(a: Allocator) Allocator.Error!Value {
    return node(a, "object", &.{.{ "additionalProperties", .{ .bool = true } }});
}

fn arguments(a: Allocator, schema: Value, style_name: []const u8) Allocator.Error!Value {
    return node(a, "json_schema", &.{ .{ "json_schema", schema }, .{ "style", .{ .string = style_name } }, .{ "max_whitespace_cnt", try json.intValue(a, value_blanks) } });
}

fn argumentsExcluding(a: Allocator, schema: Value, style_name: []const u8, excludes: []const []const u8) Allocator.Error!Value {
    const vals = try a.alloc(Value, excludes.len);
    for (excludes, vals) |e, *v| v.* = .{ .string = e };
    return node(a, "json_schema", &.{
        .{ "json_schema", schema },
        .{ "style", .{ .string = style_name } },
        .{ "max_whitespace_cnt", try json.intValue(a, value_blanks) },
        .{ "excludes", .{ .array = vals } },
    });
}

fn constant(a: Allocator, text: []const u8) Allocator.Error!Value {
    return node(a, "const_string", &.{.{ "value", .{ .string = text } }});
}

fn list(a: Allocator, items: []const Value) Allocator.Error!Value {
    return .{ .array = try a.dupe(Value, items) };
}

/// {"type": kind, fields...}.
pub fn node(a: Allocator, kind: []const u8, entries: []const struct { []const u8, Value }) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "type", .{ .string = kind });
    for (entries) |e| try o.put(a, e[0], e[1]);
    return .{ .object = o };
}

test "the probe call's markup picks the style" {
    try std.testing.expectEqual(Style.xml, style("<think></think><tool_call>\n<function=tfprobe_fn>\n<parameter=tfprobe_k>\nv\n</parameter>\n</function>\n</tool_call>\n").?);
    try std.testing.expectEqual(Style.json, style("<tool_call>\n{\"name\": \"tfprobe_fn\", \"arguments\": {\"tfprobe_k\": \"v\"}}\n</tool_call>").?);
    try std.testing.expectEqual(Style.gemma, style("<|tool_call>call:tfprobe_fn{tfprobe_k:<|\"|>v<|\"|>}<tool_call|>").?);
    try std.testing.expectEqual(Style.glm, style("</think><tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>").?);
    try std.testing.expectEqual(Style.minimax, style("</mm:think>" ++ mm ++ "<tool_call>\n" ++ mm ++ "<invoke name=\"tfprobe_fn\">" ++ mm ++ "<tfprobe_k>v" ++ mm ++ "</tfprobe_k>" ++ mm ++ "</invoke>\n" ++ mm ++ "</tool_call>").?);
    try std.testing.expectEqual(Style.inkling2, style("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>x<|end_message|><|message_model|>tfprobe_fn<|content_invoke_tool_json|>{\"name\":\"tfprobe_fn\",\"args\":{\"tfprobe_k\":\"v\"}}<|end_message|><|content_model_end_sampling|>").?);
}

test "Inkling 2 required grammar uses args, additionalProperties false, excludes, and parallel policy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"parameters\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}, \"required\": [\"command\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"now\"}}]")).ok;
    const single = try build(a, .inkling2, tools.array[0..1], false);
    for ([_][]const u8{
        "\"value\":\"<|message_model|>bash<|content_invoke_tool_json|>\"",
        "\"const\":\"bash\"",
        "\"args\":{",
        "\"required\":[\"name\",\"args\"]",
        "\"additionalProperties\":false",
        "\"excludes\":[\"<|content_invoke_tool_json|>\",\"<|end_message|>\"]",
        "\"value\":\"<|end_message|>\"",
    }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"arguments\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    const many = try build(a, .inkling2, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"value\":\"<|message_model|>now<|content_invoke_tool_json|>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
}

test "MiniMax-M3's grammar: one call block, invokes in minimax_m3_xml, more of them only with parallel calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]")).ok;
    const single = try build(a, .minimax, tools.array, false);
    for ([_][]const u8{ "<tool_call>\\n", "<invoke name=\\\"get_weather\\\">", "minimax_m3_xml", "</invoke>\\n", "</tool_call>" }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, try build(a, .minimax, tools.array, true), "\"type\":\"star\"") != null);
}

test "a required call's grammar names every offered tool and its schema; one call without parallel" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"now\"}}]")).ok;
    const many = try build(a, .xml, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"value\":\"<function=get_weather>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"value\":\"<function=now>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"style\":\"qwen_xml\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"required\":[\"city\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
    const single = try build(a, .json, tools.array[0..1], false);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null and std.mem.indexOf(u8, single, "\"type\":\"or\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"const\":\"get_weather\"") != null);
    const glm = try build(a, .glm, tools.array[0..1], false);
    try std.testing.expect(std.mem.indexOf(u8, glm, "\"value\":\"<tool_call>get_weather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, glm, "\"style\":\"glm_xml\"") != null);
}

test "GLM required tools keep their name, schema and parallel policy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const picked = style("<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>") orelse return error.TestExpectedStyle;
    try std.testing.expectEqualStrings("glm", @tagName(picked));
    const tools = (try json.parse(a, "[{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}},{\"name\":\"clock\"}]")).ok;
    const single = try build(a, picked, tools.array[0..1], false);
    for ([_][]const u8{ "<tool_call>weather", "glm_xml", "city", "</tool_call>" }) |text| try std.testing.expect(std.mem.indexOf(u8, single, text) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "clock") == null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    const many = try build(a, picked, tools.array, true);
    try std.testing.expect(std.mem.indexOf(u8, many, "<tool_call>clock") != null);
    try std.testing.expect(std.mem.indexOf(u8, many, "\"type\":\"star\"") != null);
}

test {
    _ = @import("tool_grammar_deepseek_test.zig");
    _ = @import("tool_grammar_auto_test.zig");
}
