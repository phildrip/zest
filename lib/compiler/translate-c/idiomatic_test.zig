const std = @import("std");
const testing = std.testing;
const aro = @import("aro");
const Translator = @import("Translator.zig");

pub const TestOpts = struct {
    idiomatic: bool = true,
    pub_static: bool = true,
    func_bodies: bool = true,
    keep_macro_literals: bool = true,
    default_init: bool = true,
    command_line_macros: ?[]const u8 = null,
    c_standard: ?[]const u8 = null,
};

/// Translate an in-memory C snippet using Aro + Translator and verify the output
/// parses cleanly with `std.zig.Ast.parse` (zero syntax errors).
pub fn translateSnippet(gpa: std.mem.Allocator, c_source: []const u8, opts: TestOpts) ![]u8 {
    var arena_inst = std.heap.ArenaAllocator.init(gpa);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    var diagnostics: aro.Diagnostics = .{ .output = .ignore };
    defer diagnostics.deinit();

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();

    var comp = try aro.Compilation.init(.{
        .gpa = gpa,
        .arena = arena,
        .io = testing.io,
        .diagnostics = &diagnostics,
        .environ_map = &env_map,
    });
    defer comp.deinit();

    if (opts.c_standard) |std_name| {
        try comp.langopts.setStandard(std_name);
    }

    const source = try comp.addSourceFromBuffer("snippet.c", c_source);
    const builtin_macros = try comp.generateBuiltinMacros(.include_system_defines);
    const cmd_macros: ?aro.Source = if (opts.command_line_macros) |defs|
        try comp.addSourceFromBuffer("<command line>", defs)
    else
        null;

    var pp = try aro.Preprocessor.init(&comp, .{ .base_file = source.id });
    defer pp.deinit();

    try pp.preprocessSources(.{
        .main = source,
        .builtin = builtin_macros,
        .command_line = cmd_macros,
    });

    var c_tree = try pp.parse();
    defer c_tree.deinit();

    try testing.expectEqual(@as(u32, 0), diagnostics.errors);

    const rendered = try Translator.translate(.{
        .gpa = gpa,
        .comp = &comp,
        .pp = &pp,
        .tree = &c_tree,
        .module_libs = true,
        .pub_static = opts.pub_static,
        .func_bodies = opts.func_bodies,
        .keep_macro_literals = opts.keep_macro_literals,
        .default_init = opts.default_init,
        .strict_flex_arrays = .@"2",
        .idiomatic = opts.idiomatic,
    });
    errdefer gpa.free(rendered);

    // Every translated file MUST be syntactically valid Zig.
    const z_src = try gpa.dupeSentinel(u8, rendered, 0);
    defer gpa.free(z_src);
    var parsed = try std.zig.Ast.parse(gpa, z_src, .{ .mode = .zig });
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), parsed.errors.len);

    return rendered;
}

test "default mode preserves backwards-compatible preamble and builtin macros" {
    const out = try translateSnippet(testing.allocator, "int add(int a, int b) { return a + b; }\n", .{
        .idiomatic = false,
    });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const __helpers") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __STDC__") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub export fn add") != null);
}

test "idiomatic lazy preamble omits unused __root, __builtin, __helpers" {
    const out = try translateSnippet(testing.allocator,
        \\#define USER_MAGIC 42
        \\int add(int a, int b) {
        \\    return a + b + USER_MAGIC;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "const __root") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __builtin") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __helpers") == null);
    // Builtin macros filtered out, user macros kept.
    try testing.expect(std.mem.indexOf(u8, out, "__STDC__") == null);
    try testing.expect(std.mem.indexOf(u8, out, "__FLT_DENORM_MIN__") == null);
    try testing.expect(std.mem.indexOf(u8, out, "USER_MAGIC") != null);
}

test "idiomatic preserves hex and binary integer literal radices" {
    const out = try translateSnippet(testing.allocator,
        \\unsigned int mask_fn(unsigned int x) {
        \\    unsigned int crc = 0xFFFFFFFFu;
        \\    unsigned int poly = 0xEDB88320u;
        \\    unsigned int bits = 0b101010u;
        \\    return (crc ^ x ^ poly) & bits;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "0xFFFFFFFF") != null);
    try testing.expect(std.mem.indexOf(u8, out, "0xEDB88320") != null);
    try testing.expect(std.mem.indexOf(u8, out, "0b101010") != null);
    try testing.expect(std.mem.indexOf(u8, out, "4294967295") == null);
    try testing.expect(std.mem.indexOf(u8, out, "3988292384") == null);
}

test "idiomatic simplifies comptime shift RHS and positive-const signed remainder" {
    const out = try translateSnippet(testing.allocator,
        \\unsigned int shifts(unsigned int x) {
        \\    return (x >> 1) ^ (x << 3);
        \\}
        \\int mod_pos(int x) {
        \\    return x % 4;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "x >> 1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "x << 3") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@intCast") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@rem(") != null);
    try testing.expect(std.mem.indexOf(u8, out, "signedRemainder") == null);
}

test "idiomatic simplifies do-while(0) without break and preserves do-while(0) with break" {
    const out = try translateSnippet(testing.allocator,
        \\int simple_do(int x) {
        \\    do {
        \\        x += 1;
        \\    } while (0);
        \\    return x;
        \\}
        \\int break_do(int x) {
        \\    do {
        \\        if (x > 5) break;
        \\        x += 10;
        \\    } while (0);
        \\    return x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // simple_do should NOT contain a `while (true)` loop.
    const simple_start = std.mem.indexOf(u8, out, "fn simple_do") orelse return error.MissingSimpleDo;
    const break_start = std.mem.indexOf(u8, out, "fn break_do") orelse return error.MissingBreakDo;
    const simple_body = out[simple_start..break_start];
    try testing.expect(std.mem.indexOf(u8, simple_body, "while") == null);

    // break_do MUST still support `break`.
    const break_body = out[break_start..];
    try testing.expect(std.mem.indexOf(u8, break_body, "break") != null);
}

test "idiomatic cleans up pointer null comparisons and redundant @as on literals" {
    const out = try translateSnippet(testing.allocator,
        \\struct Node { int value; struct Node *next; };
        \\int check_ptr(const struct Node *p, unsigned int x) {
        \\    if (p != (void*)0) {
        \\        return p->value + (int)(x & 1u);
        \\    }
        \\    return 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@ptrCast(@alignCast(@constCast(") == null);
    try testing.expect(std.mem.indexOf(u8, out, "!= null") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@as(c_uint, 1)") == null);
}

test "idiomatic avoids redundant double-@as and unsigned widening bitCast noise" {
    const out = try translateSnippet(testing.allocator,
        \\typedef unsigned char uint8_t;
        \\typedef unsigned int uint32_t;
        \\uint32_t xor_byte(uint32_t crc, const uint8_t *data, unsigned long i) {
        \\    crc ^= data[i];
        \\    return crc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "@bitCast(@as(c_int,") == null);
    try testing.expect(std.mem.indexOf(u8, out, "@as(c_int, @as(c_int,") == null);
}

test "idiomatic safety: signed int8_t to uint32_t preserves sign-extension bitCast" {
    const out = try translateSnippet(testing.allocator,
        \\typedef signed char int8_t;
        \\typedef unsigned int uint32_t;
        \\uint32_t widen_signed(int8_t s) {
        \\    return (uint32_t)s;
        \\}
        \\uint32_t xor_signed(uint32_t crc, const int8_t *data, unsigned long i) {
        \\    crc ^= data[i];
        \\    return crc;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const widen_start = std.mem.indexOf(u8, out, "fn widen_signed") orelse return error.MissingWiden;
    const xor_start = std.mem.indexOf(u8, out, "fn xor_signed") orelse return error.MissingXor;
    try testing.expect(std.mem.indexOf(u8, out[widen_start..xor_start], "@bitCast") != null);
    try testing.expect(std.mem.indexOf(u8, out[xor_start..], "@bitCast") != null);
}

test "idiomatic safety: non-positive and runtime signed remainder keep signedRemainder" {
    const out = try translateSnippet(testing.allocator,
        \\int mod_neg(int x) { return x % -4; }
        \\int mod_zero(int x) { return x % 0; }
        \\int mod_rt(int x, int y) { return x % y; }
        \\int mod_bool_lhs(int a, int b) { return (a < b) % 4; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const neg_start = std.mem.indexOf(u8, out, "fn mod_neg") orelse return error.MissingNeg;
    const zero_start = std.mem.indexOf(u8, out, "fn mod_zero") orelse return error.MissingZero;
    const rt_start = std.mem.indexOf(u8, out, "fn mod_rt") orelse return error.MissingRt;
    const bool_start = std.mem.indexOf(u8, out, "fn mod_bool_lhs") orelse return error.MissingBool;

    try testing.expect(std.mem.indexOf(u8, out[neg_start..zero_start], "signedRemainder") != null);
    try testing.expect(std.mem.indexOf(u8, out[zero_start..rt_start], "signedRemainder") != null);
    try testing.expect(std.mem.indexOf(u8, out[rt_start..bool_start], "signedRemainder") != null);
    try testing.expect(std.mem.indexOf(u8, out[bool_start..], "@rem(") != null);
    try testing.expect(std.mem.indexOf(u8, out[bool_start..], "@intFromBool") != null);
    // Because signedRemainder IS used, lazy preamble MUST emit __helpers.
    try testing.expect(std.mem.indexOf(u8, out, "pub const __helpers") != null);
    try testing.expect(std.mem.indexOf(u8, out, "const __root") == null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __builtin") == null);
}

test "idiomatic safety: runtime and out-of-range shifts keep @intCast; compound shifts simplify" {
    const out = try translateSnippet(testing.allocator,
        \\unsigned int sh_rt(unsigned int x, unsigned int n) { return x << n; }
        \\unsigned int sh_oob(unsigned int x) { return x << 32; }
        \\unsigned int sh_neg(unsigned int x) { return x >> -1; }
        \\unsigned int sh_compound(unsigned int x) {
        \\    x >>= 2;
        \\    x <<= 4;
        \\    return x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const rt_start = std.mem.indexOf(u8, out, "fn sh_rt") orelse return error.MissingRt;
    const oob_start = std.mem.indexOf(u8, out, "fn sh_oob") orelse return error.MissingOob;
    const neg_start = std.mem.indexOf(u8, out, "fn sh_neg") orelse return error.MissingNeg;
    const cmp_start = std.mem.indexOf(u8, out, "fn sh_compound") orelse return error.MissingCmp;

    try testing.expect(std.mem.indexOf(u8, out[rt_start..oob_start], "@intCast") != null);
    try testing.expect(std.mem.indexOf(u8, out[oob_start..neg_start], "@intCast") != null);
    try testing.expect(std.mem.indexOf(u8, out[neg_start..cmp_start], "@intCast") != null);
    try testing.expect(std.mem.indexOf(u8, out[cmp_start..], ">>= 2") != null);
    try testing.expect(std.mem.indexOf(u8, out[cmp_start..], "<<= 4") != null);
    try testing.expect(std.mem.indexOf(u8, out[cmp_start..], "@intCast") == null);
}

test "idiomatic safety: do-while(0) with continue or switch-continue preserves loop" {
    const out = try translateSnippet(testing.allocator,
        \\int cont_do(int x) {
        \\    do {
        \\        if (x > 5) continue;
        \\        x += 10;
        \\    } while (0);
        \\    return x;
        \\}
        \\int switch_cont_do(int x) {
        \\    do {
        \\        switch (x) {
        \\            case 1: continue;
        \\            default: break;
        \\        }
        \\        x += 10;
        \\    } while (0);
        \\    return x;
        \\}
        \\int inner_loop_break_do(int x) {
        \\    do {
        \\        while (x > 0) {
        \\            if (x == 3) break;
        \\            x -= 1;
        \\        }
        \\    } while (0);
        \\    return x;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const cont_start = std.mem.indexOf(u8, out, "fn cont_do") orelse return error.MissingCont;
    const sw_start = std.mem.indexOf(u8, out, "fn switch_cont_do") orelse return error.MissingSw;
    const inner_start = std.mem.indexOf(u8, out, "fn inner_loop_break_do") orelse return error.MissingInner;

    try testing.expect(std.mem.indexOf(u8, out[cont_start..sw_start], "while (true)") != null);
    try testing.expect(std.mem.indexOf(u8, out[sw_start..inner_start], "while (true)") != null);
    // inner_loop_break_do has an inner `while (x > 0)` but NO outer `while (true)`.
    try testing.expect(std.mem.indexOf(u8, out[inner_start..], "while (true)") == null);
}

test "idiomatic safety: pointer comparisons with non-null void*, &x, function, and null==null" {
    const out = try translateSnippet(testing.allocator,
        \\struct Node { int v; };
        \\void helper_fn(void) {}
        \\int cmp_non_null(const struct Node *p, const void *q) {
        \\    return p == q;
        \\}
        \\int cmp_null_lhs(const struct Node *p) {
        \\    return (void*)0 != p;
        \\}
        \\int cmp_addr_of(int x) {
        \\    return &x != (void*)0;
        \\}
        \\int cmp_func_ptr(void) {
        \\    return helper_fn != (void*)0;
        \\}
        \\int cmp_both_null(void) {
        \\    return (void*)0 == (void*)0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const non_null_start = std.mem.indexOf(u8, out, "fn cmp_non_null") orelse return error.MissingNonNull;
    const null_lhs_start = std.mem.indexOf(u8, out, "fn cmp_null_lhs") orelse return error.MissingNullLhs;
    const addr_start = std.mem.indexOf(u8, out, "fn cmp_addr_of") orelse return error.MissingAddr;
    const func_start = std.mem.indexOf(u8, out, "fn cmp_func_ptr") orelse return error.MissingFunc;
    const both_start = std.mem.indexOf(u8, out, "fn cmp_both_null") orelse return error.MissingBoth;

    // Comparing against non-null void* MUST keep pointer cast.
    try testing.expect(std.mem.indexOf(u8, out[non_null_start..null_lhs_start], "@ptrCast") != null);
    // Null on LHS simplifies to `null != p`.
    try testing.expect(std.mem.indexOf(u8, out[null_lhs_start..addr_start], "null != p") != null);
    // &x is non-optional `*c_int` in Zig -> must NOT emit `&x != null`.
    try testing.expect(std.mem.indexOf(u8, out[addr_start..func_start], "&x != null") == null);
    // helper_fn is `fn()` in Zig -> must NOT emit `helper_fn != null`.
    try testing.expect(std.mem.indexOf(u8, out[func_start..both_start], "helper_fn != null") == null);
    // (void*)0 == (void*)0 must NOT emit invalid Zig `null == null`.
    try testing.expect(std.mem.indexOf(u8, out[both_start..], "null == null") == null);
}

test "idiomatic lazy preamble emits __builtin and __root when actually referenced" {
    const out_builtin = try translateSnippet(testing.allocator,
        \\int leading_zeros(unsigned int x) {
        \\    return __builtin_clz(x);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out_builtin);

    try testing.expect(std.mem.indexOf(u8, out_builtin, "pub const __builtin") != null);
    try testing.expect(std.mem.indexOf(u8, out_builtin, "const __root") == null);
    try testing.expect(std.mem.indexOf(u8, out_builtin, "pub const __helpers") == null);

    const out_root = try translateSnippet(testing.allocator,
        \\struct widget { int value; };
        \\int widget_get(const struct widget *w) {
        \\    return w->value;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out_root);

    try testing.expect(std.mem.indexOf(u8, out_root, "const __root = @This();") != null);
    try testing.expect(std.mem.indexOf(u8, out_root, "pub const __builtin") == null);
    try testing.expect(std.mem.indexOf(u8, out_root, "pub const __helpers") == null);
}

test "idiomatic keeps command-line -D macros and resolves builtin macro uses to values" {
    const out = try translateSnippet(testing.allocator,
        \\int get_vals(void) {
        \\    return CMD_DEFINE + __STDC__;
        \\}
    , .{
        .idiomatic = true,
        .command_line_macros = "#define CMD_DEFINE 7\n",
    });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "pub const CMD_DEFINE") != null);
    try testing.expect(std.mem.indexOf(u8, out, "__STDC__") == null);
}

test "idiomatic literal radix handles uppercase 0X/0B and C23 digit separators" {
    const out = try translateSnippet(testing.allocator,
        \\unsigned int big_mask(unsigned int x) {
        \\    unsigned int a = 0X12'34'AB'CDu;
        \\    unsigned int b = 0B1100'0011u;
        \\    return (x ^ a) & b;
        \\}
    , .{ .idiomatic = true, .c_standard = "c23" });
    defer testing.allocator.free(out);

    try testing.expect(std.mem.indexOf(u8, out, "0x1234ABCD") != null);
    try testing.expect(std.mem.indexOf(u8, out, "0b11000011") != null);
}

test "idiomatic safety: binary literal @as stripping preserves typed 1+2, bool peer, sizeof peer" {
    const out = try translateSnippet(testing.allocator,
        \\int lit_lit(void) { return 1 + 2; }
        \\int bool_peer(int a, int b) { return (a < b) == 2; }
        \\unsigned long sizeof_peer(void) { return sizeof(int) + 1; }
        \\int lhs_lit(int x) { return 0 < x; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const ll_start = std.mem.indexOf(u8, out, "fn lit_lit") orelse return error.MissingLL;
    const bp_start = std.mem.indexOf(u8, out, "fn bool_peer") orelse return error.MissingBP;
    const sp_start = std.mem.indexOf(u8, out, "fn sizeof_peer") orelse return error.MissingSP;
    const lh_start = std.mem.indexOf(u8, out, "fn lhs_lit") orelse return error.MissingLH;

    // 1 + 2 MUST NOT become bare comptime_int `1 + 2`
    try testing.expect(std.mem.indexOf(u8, out[ll_start..bp_start], "@as(") != null);
    // (a < b) == 2 MUST keep `@as(c_int, 2)` because `@intFromBool` is `u1`
    try testing.expect(std.mem.indexOf(u8, out[bp_start..sp_start], "@as(c_int, 2)") != null);
    // sizeof(int) + 1 MUST keep `@as` because `@sizeOf` is `comptime_int`
    try testing.expect(std.mem.indexOf(u8, out[sp_start..lh_start], "@as(") != null);
    // 0 < x cleanly strips `@as` on LHS
    try testing.expect(std.mem.indexOf(u8, out[lh_start..], "0 < x") != null);
}

test "idiomatic safety (R1-1): side-effecting comma/ternary expressions are never dropped by constIntValue" {
    const out = try translateSnippet(testing.allocator,
        \\int side_effect(void);
        \\int do_comma(int x) {
        \\    do {
        \\        x += 1;
        \\    } while (side_effect(), 0);
        \\    return x;
        \\}
        \\unsigned int shift_comma(unsigned int x) {
        \\    return x << (side_effect(), 2);
        \\}
        \\int mod_comma(int x) {
        \\    return x % (side_effect(), 4);
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const do_start = std.mem.indexOf(u8, out, "fn do_comma") orelse return error.MissingDo;
    const sh_start = std.mem.indexOf(u8, out, "fn shift_comma") orelse return error.MissingSh;
    const mod_start = std.mem.indexOf(u8, out, "fn mod_comma") orelse return error.MissingMod;

    // side_effect() MUST be preserved in all three functions.
    try testing.expect(std.mem.indexOf(u8, out[do_start..sh_start], "side_effect()") != null);
    try testing.expect(std.mem.indexOf(u8, out[sh_start..mod_start], "side_effect()") != null);
    try testing.expect(std.mem.indexOf(u8, out[mod_start..], "side_effect()") != null);
    try testing.expect(std.mem.indexOf(u8, out[mod_start..], "signedRemainder") != null);
}

test "idiomatic safety (R1-2): builtin macros referenced by user/header macros are retained" {
    const out = try translateSnippet(testing.allocator,
        \\#define CHAR_BIT __CHAR_BIT__
        \\#define IS_LITTLE (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        \\int dummy(void) { return 0; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Referenced builtin macros MUST be retained so user/header macros compile.
    try testing.expect(std.mem.indexOf(u8, out, "pub const __CHAR_BIT__") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const CHAR_BIT = __CHAR_BIT__") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __BYTE_ORDER__") != null);
    try testing.expect(std.mem.indexOf(u8, out, "pub const __ORDER_LITTLE_ENDIAN__") != null);
    try testing.expect(std.mem.indexOf(u8, out, "@compileError") == null);
    // Unreferenced builtin macros MUST still be filtered out.
    try testing.expect(std.mem.indexOf(u8, out, "__STDC__") == null);
    try testing.expect(std.mem.indexOf(u8, out, "__FLT_DENORM_MIN__") == null);
}

test "idiomatic safety (R1-3): u1/if/block peers keep @as on literals and @rem widens narrow lhs" {
    const out = try translateSnippet(testing.allocator,
        \\void foo(void);
        \\int f1(int a, int b) { return (a ? (b < 0) : (b > 5)) + 2; }
        \\int f2(int a, int b, int c, int d) { return ((a < b) | (c < d)) == 2; }
        \\int f3(int a, int b, int c, int d) { return ((a < b) | (c < d)) % 4; }
        \\int f4(int a, int b, int c, int d) { return ((a < b) | (c < d)) + 1; }
        \\int f5(void) { return (foo(), 1) + 2; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const f1_start = std.mem.indexOf(u8, out, "fn f1") orelse return error.MissingF1;
    const f2_start = std.mem.indexOf(u8, out, "fn f2") orelse return error.MissingF2;
    const f3_start = std.mem.indexOf(u8, out, "fn f3") orelse return error.MissingF3;
    const f4_start = std.mem.indexOf(u8, out, "fn f4") orelse return error.MissingF4;
    const f5_start = std.mem.indexOf(u8, out, "fn f5") orelse return error.MissingF5;

    try testing.expect(std.mem.indexOf(u8, out[f1_start..f2_start], "@as(c_int, 2)") != null);
    try testing.expect(std.mem.indexOf(u8, out[f2_start..f3_start], "@as(c_int, 2)") != null);
    // f3 must widen the u1 lhs to c_int before @rem(..., 4).
    try testing.expect(std.mem.indexOf(u8, out[f3_start..f4_start], "@rem(@as(c_int,") != null);
    // f4 must keep @as(c_int, 1) to prevent silent u1 overflow!
    try testing.expect(std.mem.indexOf(u8, out[f4_start..f5_start], "@as(c_int, 1)") != null);
    // f5 must keep @as(c_int, 2) because comma-block yields comptime_int 1.
    try testing.expect(std.mem.indexOf(u8, out[f5_start..], "@as(c_int, 2)") != null);
}

test "idiomatic safety (R1-4): macro-backed literal of different C int type keeps @as" {
    const out = try translateSnippet(testing.allocator,
        \\#define ONE 1
        \\unsigned int add_one(unsigned int x) { return ONE + x; }
        \\int eq_one(unsigned int x) { return ONE == x; }
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    const add_start = std.mem.indexOf(u8, out, "fn add_one") orelse return error.MissingAdd;
    const eq_start = std.mem.indexOf(u8, out, "fn eq_one") orelse return error.MissingEq;

    // ONE is @as(c_int, 1); using it with c_uint MUST keep @as(c_uint, ONE).
    try testing.expect(std.mem.indexOf(u8, out[add_start..eq_start], "@as(c_uint, ONE)") != null);
    try testing.expect(std.mem.indexOf(u8, out[eq_start..], "@as(c_uint, ONE)") != null);
}

test "idiomatic safety (R1-5): do-while(0) with break inside __builtin_expect stmt_expr preserves loop" {
    const out = try translateSnippet(testing.allocator,
        \\int builtin_break(int n) {
        \\    while (n > 0) {
        \\        do {
        \\            if (__builtin_expect(({ if (n == 2) break; 1; }), 1)) {
        \\                n -= 1;
        \\            }
        \\        } while (0);
        \\        n -= 10;
        \\    }
        \\    return n;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must keep `while (true)` for the inner do-while(0) so `break` targets it, not `while (n > 0)`.
    try testing.expect(std.mem.indexOf(u8, out, "while (true)") != null);
}

test "idiomatic safety (R1-6): parenthesized explicit cast in comma expr keeps @as and opaque types are not equal" {
    const ast = @import("ast.zig");
    try testing.expect(!ast.typeNodesEqual(ast.Node.Tag.opaque_literal.init(), ast.Node.Tag.opaque_literal.init()));

    const out = try translateSnippet(testing.allocator,
        \\void foo(void);
        \\int comma_paren_cast(long long x) {
        \\    return (foo(), ((int)x)) > 0;
        \\}
    , .{ .idiomatic = true });
    defer testing.allocator.free(out);

    // Must keep @as(c_int, @truncate(x)) instead of leaving untyped @truncate(x) in block.
    try testing.expect(std.mem.indexOf(u8, out, "@as(c_int, @truncate(x))") != null);
}
