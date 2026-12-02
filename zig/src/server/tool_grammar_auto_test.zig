//! tool_choice auto with strict tools: text or calls, strict arguments in their schema, the rest free JSON objects.
const std = @import("std");
const json = @import("json");
const grammar = @import("tool_grammar.zig");
const parse = @import("tool_parse.zig");
const Value = json.Value;

/// Strict lookup(q, n) beside non-strict now(tz), also walked through a real libtfgrammar.
pub const offered =
    \\[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}},"required":["q","n"],"additionalProperties":false}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}]
;

fn value(a: std.mem.Allocator, text: []const u8) !Value {
    return (try json.parse(a, text)).ok;
}

/// The json_schema node of one call sequence: the element whose type is json_schema.
fn schemaOf(call: Value) Value {
    for (call.get("elements").?.array) |part| if (part.typeIs("json_schema")) return part.get("json_schema").?;
    unreachable;
}

test "auto tools: a strict tool asks for a grammar, non-strict tools only with the knob, and an explicit false is not strict" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    try std.testing.expect(grammar.autoWanted(tools, false));
    try std.testing.expect(!grammar.autoWanted(tools[1..], false));
    try std.testing.expect(grammar.autoWanted(tools[1..], true));
    try std.testing.expect(!grammar.autoWanted(&.{}, true));
    const off = try value(a, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":false}},{\"name\":\"g\",\"strict\":\"true\"}]");
    try std.testing.expect(!grammar.autoWanted(off.array, false));
    try std.testing.expect(grammar.autoWanted((try value(a, "[{\"name\":\"g\",\"strict\":true}]")).array, false));
}

test "auto tools: DeepSeek's optional call block holds the strict tool to its schema and leaves the other free" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    for ([_]bool{ false, true }) |parallel| {
        const root = try value(a, try grammar.optional(a, .deepseek, tools, false, parallel));
        try std.testing.expectEqualStrings("structural_tag", root.strField("type").?);
        const format = root.get("format").?;
        try std.testing.expectEqualStrings("triggered_tags", format.strField("type").?);
        try std.testing.expectEqualStrings("<｜DSML｜function_calls>", format.get("triggers").?.array[0].string);
        try std.testing.expectEqual(!parallel, format.get("stop_after_first").?.bool);
        try std.testing.expect(format.get("at_least_one") == null);
        const tag = format.get("tags").?.array[0];
        try std.testing.expectEqualStrings("<｜DSML｜function_calls>", tag.strField("begin").?);
        try std.testing.expectEqualStrings("</｜DSML｜function_calls>", tag.strField("end").?);
        const parts = tag.get("content").?.get("elements").?.array;
        try std.testing.expectEqual(@as(usize, if (parallel) 4 else 3), parts.len);
        const choices = parts[1].get("elements").?.array;
        try std.testing.expectEqual(@as(usize, 2), choices.len);
        try std.testing.expectEqualStrings("<｜DSML｜invoke name=\"lookup\">", choices[0].get("elements").?.array[0].strField("value").?);
        const strict = schemaOf(choices[0]);
        try std.testing.expectEqualStrings("q", strict.get("required").?.array[0].string);
        try std.testing.expect(!strict.get("additionalProperties").?.bool);
        const free = schemaOf(choices[1]);
        try std.testing.expectEqualStrings("object", free.strField("type").?);
        try std.testing.expect(free.get("properties") == null and free.get("required") == null);
        try std.testing.expect(free.get("additionalProperties").?.bool);
    }
    const held = try value(a, try grammar.optional(a, .deepseek, tools, true, true));
    const choices = held.get("format").?.get("tags").?.array[0].get("content").?.get("elements").?.array[1].get("elements").?.array;
    try std.testing.expectEqualStrings("tz", schemaOf(choices[1]).get("required").?.array[0].string);
}

test "auto tools: the other styles open one call tag at their shared opener and keep each tool's name after it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    const Case = struct { style: grammar.Style, begin: []const u8, end: []const u8, first: ?[]const u8 };
    for ([_]Case{
        .{ .style = .xml, .begin = "<tool_call>", .end = "</tool_call>", .first = null },
        .{ .style = .json, .begin = "<tool_call>", .end = "</tool_call>", .first = null },
        .{ .style = .gemma, .begin = "<|tool_call>", .end = "<tool_call|>", .first = "call:lookup" },
        .{ .style = .glm, .begin = "<tool_call>", .end = "</tool_call>", .first = "lookup" },
    }) |c| {
        const text = try grammar.optional(a, c.style, tools, false, true);
        const format = (try value(a, text)).get("format").?;
        try std.testing.expectEqualStrings("triggered_tags", format.strField("type").?);
        try std.testing.expectEqualStrings(c.begin, format.get("triggers").?.array[0].string);
        const tag = format.get("tags").?.array[0];
        try std.testing.expectEqualStrings(c.begin, tag.strField("begin").?);
        try std.testing.expectEqualStrings(c.end, tag.strField("end").?);
        const bodies = tag.get("content").?.get("elements").?.array;
        try std.testing.expectEqual(@as(usize, 2), bodies.len);
        if (c.first) |first| try std.testing.expectEqualStrings(first, bodies[0].get("elements").?.array[0].strField("value").?);
        const strict = schemaOf(bodies[0]);
        if (c.style == .json) {
            try std.testing.expectEqualStrings("lookup", strict.get("properties").?.get("name").?.strField("const").?);
            try std.testing.expectEqualStrings("q", strict.get("properties").?.get("arguments").?.get("required").?.array[0].string);
            try std.testing.expect(schemaOf(bodies[1]).get("properties").?.get("arguments").?.get("required") == null);
        } else {
            try std.testing.expectEqualStrings("q", strict.get("required").?.array[0].string);
            try std.testing.expect(schemaOf(bodies[1]).get("required") == null);
        }
        try std.testing.expect(std.mem.indexOf(u8, text, "\"value\":\"" ++ "<tool_call>") == null);
    }
    const xml = try grammar.optional(a, .xml, tools[0..1], false, false);
    try std.testing.expect(std.mem.indexOf(u8, xml, "\"value\":\"<function=lookup>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, xml, "\"stop_after_first\":true") != null);
}

test "auto tools: Inkling 2 triggers on <|content_invoke_tool_json|> with args schema and excludes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    for ([_]bool{ false, true }) |parallel| {
        const root = try value(a, try grammar.optional(a, .inkling2, tools, false, parallel));
        try std.testing.expectEqualStrings("structural_tag", root.strField("type").?);
        const format = root.get("format").?;
        try std.testing.expectEqualStrings("triggered_tags", format.strField("type").?);
        try std.testing.expectEqualStrings("<|content_invoke_tool_json|>", format.get("triggers").?.array[0].string);
        try std.testing.expectEqual(!parallel, format.get("stop_after_first").?.bool);
        const tag = format.get("tags").?.array[0];
        try std.testing.expectEqualStrings("<|content_invoke_tool_json|>", tag.strField("begin").?);
        try std.testing.expectEqualStrings("<|end_message|>", tag.strField("end").?);
        const content = tag.get("content").?;
        try std.testing.expectEqualStrings("json_schema", content.strField("type").?);
        const excludes = content.get("excludes").?.array;
        try std.testing.expectEqual(@as(usize, 2), excludes.len);
        try std.testing.expectEqualStrings("<|content_invoke_tool_json|>", excludes[0].string);
        try std.testing.expectEqualStrings("<|end_message|>", excludes[1].string);
        const choices = content.get("json_schema").?.get("anyOf").?.array;
        try std.testing.expectEqual(@as(usize, 2), choices.len);
        try std.testing.expectEqualStrings("lookup", choices[0].get("properties").?.get("name").?.strField("const").?);
        try std.testing.expectEqualStrings("q", choices[0].get("properties").?.get("args").?.get("required").?.array[0].string);
        try std.testing.expect(!choices[0].get("additionalProperties").?.bool);
        try std.testing.expect(choices[1].get("properties").?.get("args").?.get("required") == null);
        try std.testing.expect(choices[1].get("properties").?.get("args").?.get("additionalProperties").?.bool);
    }
    // all = true holds every offered tool (both strict lookup and non-strict now) to its schema
    const held = try value(a, try grammar.optional(a, .inkling2, tools, true, true));
    const held_choices = held.get("format").?.get("tags").?.array[0].get("content").?.get("json_schema").?.get("anyOf").?.array;
    try std.testing.expectEqual(@as(usize, 2), held_choices.len);
    try std.testing.expectEqualStrings("q", held_choices[0].get("properties").?.get("args").?.get("required").?.array[0].string);
    try std.testing.expectEqualStrings("tz", held_choices[1].get("properties").?.get("args").?.get("required").?.array[0].string);

    const single = try value(a, try grammar.optional(a, .inkling2, tools[0..1], true, false));
    const single_content = single.get("format").?.get("tags").?.array[0].get("content").?;
    try std.testing.expectEqualStrings("json_schema", single_content.strField("type").?);
    try std.testing.expect(single_content.get("json_schema").?.get("anyOf") == null);
    try std.testing.expectEqualStrings("lookup", single_content.get("json_schema").?.get("properties").?.get("name").?.strField("const").?);

    // buildWithThinking adds an optional leading thinking tag only when thinking is true
    const req_off = try grammar.buildWithThinking(a, .inkling2, tools, false, false);
    try std.testing.expect(std.mem.indexOf(u8, req_off, "<|content_thinking|>") == null);
    const req_on = try grammar.buildWithThinking(a, .inkling2, tools, false, true);
    try std.testing.expect(std.mem.indexOf(u8, req_on, "\"type\":\"optional\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, req_on, "<|message_model|><|content_thinking|>") != null);
}

test "auto tools: Inkling 2 hoists colliding $defs and definitions to root $defs without clobbering" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const colliding = (try value(a,
        \\[{"type":"function","function":{"name":"tool_a","parameters":{"type":"object","$defs":{"Item":{"type":"string"},"Wrap":{"type":"object","properties":{"v":{"$ref":"#/$defs/Item"}},"required":["v"],"additionalProperties":false}},"definitions":{"Tag":{"enum":["v1","v2"]}},"properties":{"wrap":{"$ref":"#/$defs/Wrap"},"tag":{"$ref":"#/definitions/Tag"}},"required":["wrap","tag"],"additionalProperties":false}}},
        \\ {"type":"function","function":{"name":"tool_b","parameters":{"type":"object","$defs":{"Item":{"type":"integer"}},"properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"additionalProperties":false}}}]
    )).array;
    const root = try value(a, try grammar.optional(a, .inkling2, colliding, true, true));
    const schema = root.get("format").?.get("tags").?.array[0].get("content").?.get("json_schema").?;
    const defs = schema.get("$defs").?;
    try std.testing.expectEqualStrings("string", defs.get("t0_d_Item").?.strField("type").?);
    try std.testing.expectEqualStrings("#/$defs/t0_d_Item", defs.get("t0_d_Wrap").?.get("properties").?.get("v").?.strField("$ref").?);
    try std.testing.expectEqualStrings("v1", defs.get("t0_def_Tag").?.get("enum").?.array[0].string);
    try std.testing.expectEqualStrings("integer", defs.get("t1_d_Item").?.strField("type").?);
    const branches = schema.get("anyOf").?.array;
    const args0 = branches[0].get("properties").?.get("args").?;
    try std.testing.expect(args0.get("$defs") == null and args0.get("definitions") == null);
    try std.testing.expectEqualStrings("#/$defs/t0_d_Wrap", args0.get("properties").?.get("wrap").?.strField("$ref").?);
    try std.testing.expectEqualStrings("#/$defs/t0_def_Tag", args0.get("properties").?.get("tag").?.strField("$ref").?);
    const args1 = branches[1].get("properties").?.get("args").?;
    try std.testing.expect(args1.get("$defs") == null);
    try std.testing.expectEqualStrings("#/$defs/t1_d_Item", args1.get("properties").?.get("item").?.strField("$ref").?);
    // single-tool required call also hoists $defs to the root of whole
    const single = try value(a, try grammar.build(a, .inkling2, colliding[0..1], false));
    const single_schema = single.get("format").?.get("elements").?.array[1].get("elements").?.array[1].get("json_schema").?;
    try std.testing.expectEqualStrings("string", single_schema.get("$defs").?.get("t0_d_Item").?.strField("type").?);
    try std.testing.expect(single_schema.get("properties").?.get("args").?.get("$defs") == null);
}

test "auto tools: required grammars are unchanged and a reply with text before DSML calls still parses" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    const required = try value(a, try grammar.build(a, .deepseek, tools, false));
    try std.testing.expectEqualStrings("sequence", required.get("format").?.strField("type").?);
    const choices = required.get("format").?.get("elements").?.array[3].get("elements").?.array;
    try std.testing.expectEqualStrings("tz", schemaOf(choices[1]).get("required").?.array[0].string);
    const reply = "Let me check.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    const result = try parse.parse(a, reply, tools, null);
    try std.testing.expect(std.mem.indexOf(u8, result.content, "Let me check.") != null);
    try std.testing.expectEqual(@as(usize, 1), result.calls.?.len);
    try std.testing.expectEqualStrings("lookup", result.calls.?[0].get("function").?.strField("name").?);
}
